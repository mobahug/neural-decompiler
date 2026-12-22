"""Independent, full-sequence check with native Hugging Face model blocks.

Audit every contrast and the local value vectors on a stratified sample.
No routine from the two-token implementation is imported.
"""
from collections import defaultdict
import time

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F
import transformers

from study import (HF, LOCAL, MODELS, PY, TOKEN, WORK, arrays, check, finish,
                   load, pinned, private, rows, sha, start, verify)
from reference import load as load_net, predict

FILES = [*HF, "native.py", "test-index.json", "extensions.md",
         *(k+e for k in ("lock", "raw", "given", "judge") for e in (".json", ".npz"))]
NAMES = ("ordinary", "donor", "empty", "subject", "successor", "pair", "values",
         "subject_v", "successor_v", "keys", "all_prefix")


def sample(index, raw, given):
    cells = defaultdict(list)
    for i, r in enumerate(index):
        group = r["split"] if r["split"] != "ud" else r["group"]
        cells[group, r["labels"][r["subject"]]].append(i)
    ix = [i for cell in cells.values() for i in cell[:2]]
    if len(ix) != 16:
        raise ValueError("two per sample, source and number")
    # Include the first two position disagreements per model when available.
    for m in MODELS:
        diff = raw[m+"_position"] != given[m+"_position"]
        ix.extend(np.flatnonzero(diff)[:2].tolist())
    return np.array(sorted(set(ix)))


def guess(model, readout, ids, tokenizer, params):
    """Reconstruct the learned token choice from native attention and gradients."""
    with torch.enable_grad():
        x = model.get_input_embeddings()(ids[None]).detach().requires_grad_()
        d = model(inputs_embeds=x, use_cache=False, output_attentions=True, return_dict=True)
        a = torch.stack([u[0].detach() for u in d.attentions])
        c = F.linear(d.last_hidden_state[:, -1], readout)
        grad, = torch.autograd.grad(c[0, 0]-c[0, 1], x)
    sensitivity = -(grad[0]@params["axis"])
    pieces = [tokenizer.decode([i]).strip().casefold() for i in ids.tolist()]
    att = a[:, :, -1].reshape(-1, len(ids))
    def score(i):
        if not pieces[i].isalpha():
            return -np.inf
        category = float(i > 0 and pieces[i-1] == "the")
        f = torch.cat((att[:, i].sqrt(), att[:, i+1].sqrt(), sensitivity[i:i+1].asinh(),
                       torch.tensor([category])))
        return (f.double()@params["reader"]).item()
    best = max(range(len(ids)-2), key=score)
    return best, pieces, a


class Audit:
    def __init__(self, m, net, readout, output):
        self.m, self.net, self.readout = m, net, readout
        self.names = output
        self.params = {k.removeprefix(m+"_"): torch.from_numpy(v) for k, v in arrays("lock.npz").items()
                       if k.startswith(m+"_")}
        self.tokenizer = Tokenizer.from_file(str(pinned(LOCAL, TOKEN[m])))
        self.lock = load("lock.json")["summary"][m]

    def attach(self):
        net = self.net
        blocks = net.layers if self.m == PY else net.h
        hooks = [net.get_input_embeddings().register_forward_hook(self.begin)]
        for l, b in enumerate(blocks):
            if self.m == PY:
                qkv, wo = b.attention.query_key_value, b.attention.dense
            else:
                qkv, wo = b.attn.c_attn, b.attn.c_proj
            hooks.extend([qkv.register_forward_hook(self.swap(l)),
                          wo.register_forward_pre_hook(self.route(l)),
                          b.mlp.register_forward_hook(self.mlp)])
        return hooks

    def begin(self, module, args, value):
        x = value.clone()
        for i, (name, s, sign, gain, _) in self.edits.items():
            if name in ("zero", "static", "static_j"):
                continue
            axis = self.params["orthogonal" if name == "random" else "axis"]
            x[i, s] += sign*gain*axis
        return x

    def swap(self, l):
        def replace(module, inputs, outputs):
            y = outputs.clone()
            b, t = y.shape[:2]
            if self.m == PY:
                slot = y.view(b, t, 16, 3, 64)
            else:
                slot = y.view(b, t, 3, 16, 64).transpose(2, 3)
            s = self.s
            for j, k in enumerate(NAMES[2:], 2):
                if k == "empty":
                    continue
                pos = {"subject": s, "subject_v": s, "successor": s+1, "successor_v": s+1,
                       "all_prefix": slice(None, -1)}.get(k, slice(s, s+2))
                columns = slice(1, 2) if k == "keys" else slice(2, 3) if k in (
                    "values", "subject_v", "successor_v") else slice(1, 3)
                slot[j, pos, :, columns] = slot[1, pos, :, columns]
            self.dv = {}
            self.delta.append((slot[1, s:s+2, :, 2]-slot[0, s:s+2, :, 2]).clone())
            for i, (name, u, sign, gain, offset) in self.edits.items():
                if name.startswith("whole_"):
                    continue
                p = slice(u, u+2)
                self.dv[i] = slot[i, p, :, 2]-slot[0, p, :, 2]
                if name in ("frozen", "live") and offset == len(NAMES):
                    self.generated[name].append(self.dv[i])
                if name not in ("live", "live_f_gain", "frozen_kv", "live_s", "live_j"):
                    slot[i, p, :, 1] = slot[0, p, :, 1]
                if name in ("only_s", "drop_j", "live_s"):
                    slot[i, u+1, :, 1:] = slot[0, u+1, :, 1:]
                if name in ("isolate_j", "live_j", "live_j_v"):
                    slot[i, u, :, 1:] = slot[0, u, :, 1:]
                if name in ("static", "static_j", "hybrid"):
                    for r in ([0, 1] if name == "static" else [1]):
                        slot[i, u+r, :, 2] = slot[0, u+r, :, 2]+sign*gain*self.params["mean_value"][l, r]
            return y
        return replace

    def route(self, l):
        def before_projection(module, inputs):
            z = inputs[0]
            y = z.clone()
            y[2:len(NAMES), :-1] = z[0, :-1]
            for i, (name, u, _, _, offset) in self.edits.items():
                if name.startswith("whole_"):
                    continue
                y[i, :-1] = z[0, :-1]
                if name.startswith("live"):
                    source = i if name == "live_f_gain" else offset+self.names.index("live")
                    y[i, u:u+2] = z[source, u:u+2]
                elif name not in ("static", "static_j", "zero"):
                    a = self.att[l, :, u:u+2, u:u+2].clone()
                    if name == "mean_edge":
                        a[:, 1, 0] = self.params["mean_attention"][l]
                    if name == "drop_j":
                        a[:, 1, 0] = 0.
                    dy = torch.einsum("hij,jhd->ihd", a, self.dv[i])
                    y[i, u:u+2] += dy.reshape(2, -1)
            return (y,)
        return before_projection

    def mlp(self, module, inputs, outputs):
        y = outputs.clone()
        for i, (name, u, _, _, _) in self.edits.items():
            if name == "no_mlp":
                y[i, u:u+2] = outputs[0, u:u+2]
        return y

    @torch.no_grad()
    def run(self, tokens, s, replacement, guess_position):
        ids = torch.tensor(tokens)
        found, words, self.att = guess(self.net, self.readout, ids, self.tokenizer, self.params)
        if found != guess_position:
            raise ValueError(("independent role choice", found, guess_position))
        self.s = s
        self.edits = {}
        self.generated = defaultdict(list)
        self.delta = []
        gain = self.lock["gain"]
        g, h = self.lock["whole_gain"]
        all_pos = [s] if found == s else [s, found]
        for j, u in enumerate(all_pos):
            offset = len(NAMES)+j*len(self.names)
            sign = -1 if words[u].endswith("s") else 1
            for k, name in enumerate(self.names):
                scale = gain.get(name, gain["live"] if name.startswith("live") else gain["frozen"])
                if name in ("live_f_gain", "frozen_f_gain", "whole_f"):
                    scale = h
                if name == "whole_p":
                    scale = g
                self.edits[offset+k] = (name, u, sign, scale, offset)
        x = ids[None].repeat(len(NAMES)+len(self.edits), 1)
        x[1, s] = int(replacement)
        handles = self.attach()
        try:
            result, _ = predict(self.net, self.readout, x)
        finally:
            for hook in handles:
                hook.remove()
        c = result[:len(NAMES)]
        given = result[len(NAMES):len(NAMES)+len(self.names)]
        raw = result[-len(self.names):]
        dv = torch.stack([torch.stack(self.generated[k]) for k in ("frozen", "live")])
        return np.concatenate((c, given, raw)), dv.numpy(), torch.stack(self.delta)


def compare(m, indices, oracle, raw, given, result):
    x = np.column_stack((oracle[m+"_c"], oracle[m+"_donor"], oracle[m+"_reference"],
                         oracle[m+"_all_prefix"], given[m+"_edited"], raw[m+"_edited"]))
    return check(result, x[indices], "full-sequence intervention")


def run(m, indices, tokens, pos, replacements, oracle, raw, given, output, t):
    net, readout = load_net(m)
    audit = Audit(m, net, readout, output)
    path = WORK/(m+"-signals.npy")
    if sha(path) != verify("given")["checks"][m]["signals"]:
        raise ValueError("signals")
    v = np.load(path, mmap_mode="r", allow_pickle=False)
    checks = dict(vector=0., target_norm=0.)
    results = []
    for j, i in enumerate(indices):
        y, dv, actual = audit.run(tokens[i], pos[i], replacements[i], int(raw[m+"_position"][i]))
        results.append(y)
        checks["vector"] = max(checks["vector"], check(dv, v[i], "value vector"))
        expected = np.sqrt(oracle[m+"_energy"][i, 0, 0, :, :, 0])
        observed = actual.double().square().sum((-1, -2)).sqrt().numpy()
        checks["target_norm"] = max(checks["target_norm"], check(observed, expected, "true displacement"))
        if j % 5 == 0:
            print(m, "Transformers", j, round(time.monotonic()-t, 1))
    result = np.stack(results)
    checks["contrast"] = compare(m, indices, oracle, raw, given, result)
    print(m, checks)
    return {m+"_contrast": result}, checks


if __name__ == "__main__":
    info, t = start("native", FILES)
    for k in ("lock", "raw", "given", "judge"):
        verify(k)
    output = load("given.json")["outputs"]
    truth = load("judge.json")["truth"]
    assert tuple(truth) == NAMES[2:-1]
    raw, given, oracle = (arrays(k+".npz") for k in ("raw", "given", "judge"))
    indices = sample(rows("test-index"), raw, given)
    tokens, pos, scoring = (private(k) for k in ("recipient", "address", "scoring"))
    data, checks = {"indices": indices}, {}
    for m in MODELS:
        vals, checks[m] = run(m, indices, tokens[m], pos[m], scoring[m], oracle, raw, given, output, t)
        data.update(vals)
    finish("native", info, t, data, checks=checks, transformers=transformers.__version__,
           columns=list(NAMES)+[k+"_"+s for k in ("given", "raw") for s in output])
