"""An independent full-sequence Transformers implementation.

Swap projected keys and values *before* any rotary embedding. The native
attention module does all scoring and mixing. Its output on earlier tokens
is restored to the recipient before W_O so only the last token is treated.
Neither the primary backend nor its attention routines are imported here.
"""
from collections import defaultdict
import time

import numpy as np
from safetensors.torch import load_file
import torch
import transformers
from transformers import GPT2Config, GPT2Model, GPTNeoXConfig, GPTNeoXModel

from common import (PY, GPT, MODELS, LOCAL, WEIGHT, TARGETS, arrays, finish, pinned, read, settings,
                    sha, start, verify)
from corpus import cache
from proposals import PROPOSE, ACROSS, LOCAL_KV, details
from cross_inputs import sample, names, compare

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def load(model):
    w = load_file(pinned(LOCAL, WEIGHT[model]))
    if model == PY:
        config_path = LOCAL/"pythia-config.json"
        if sha(config_path) != read("hf-pin.json")[config_path.name]["sha256"]:
            raise ValueError("Pythia config")
        cfg = GPTNeoXConfig.from_json_file(str(config_path))
        cls = GPTNeoXModel
        # The old checkpoint serialized some derived buffers.
        ignore = (".attention.bias", ".attention.masked_bias", ".attention.rotary_emb.inv_freq")
        state = {k.removeprefix("gpt_neox."): v for k, v in w.items()
                 if k.startswith("gpt_neox.") and not k.endswith(ignore)}
        head = w["embed_out.weight"]
    else:
        cfg = GPT2Config.from_json_file(str(pinned(LOCAL, "medium-config.json")))
        cls = GPT2Model
        state = {k: v for k, v in w.items() if not k.endswith(".attn.bias")}
        head = w["wte.weight"]
    cfg._attn_implementation = "eager"
    net = cls(cfg).eval().float()
    net.load_state_dict(state, strict=True)
    return net, head[list(TARGETS[model])].float()


def predict(model, readout, ids, attentions=False):
    d = model(input_ids=ids, use_cache=False, output_attentions=attentions, return_dict=True)
    logits = torch.nn.functional.linear(d.last_hidden_state[:, -1], readout).double()
    return (logits[:, 0]-logits[:, 1]).numpy(), d.attentions


class Reference:
    def __init__(self, m, net, readout, lock):
        self.model, self.net, self.readout, self.lock = m, net, readout, lock
        self.values = {}
        self.hooks = []
        layers = net.layers if m == PY else net.h
        for i, layer in enumerate(layers):
            if m == PY:
                qkv, out = layer.attention.query_key_value, layer.attention.dense
            else:
                qkv, out = layer.attn.c_attn, layer.attn.c_proj
            self.hooks.extend([qkv.register_forward_hook(self.keys_values(i)),
                               out.register_forward_pre_hook(self.mixtures(i))])

    def close(self):
        for h in self.hooks:
            h.remove()

    def keys_values(self, layer):
        def replace(module, inputs, outputs):
            y = outputs.clone()
            b, t, _ = y.shape
            if self.model == PY:
                slots = y.view(b, t, 16, 3, 64)
            else:
                slots = y.view(b, t, 3, 16, 64).transpose(2, 3)
            for name in settings(self.model):
                l, h = self.lock[name]["site"]
                if l == layer:
                    self.values[name] = slots[:2, self.s:self.s+2, h, 2].double().clone()
            for item, head, pos in self.replace[layer]:
                slots[item, pos, head, 1:] = slots[1, pos, head, 1:]
            return y
        return replace

    def mixtures(self, layer):
        def restore(module, inputs):
            z = inputs[0].clone()
            z[2:, :-1] = z[0, :-1].clone()
            for i, head, delta in self.add[layer]:
                z[i, -1, head*64:(head+1)*64] += torch.as_tensor(delta)
            return (z,)
        return restore

    def paired(self, row, prior, order):
        token = row["models"][self.model]
        self.s = s = token["ends"][row["subject"]]
        self.replace, self.add = defaultdict(list), defaultdict(list)
        names_in_order = names(self.model)
        ids = torch.tensor(token["ids"])[None].repeat(len(names_in_order), 1)
        ids[1, s] = token["replacement"]
        # The reference donor is an ordinary full forward at batch index one.
        locations = {"all": slice(None, -1), "subject": s, "successor": s+1, "both": slice(s, s+2)}
        kv = {"whole": "all", "subject_kv": "subject", "successor_kv": "successor", "both_kv": "both"}
        for k in ACROSS:
            if k != "none":
                for l in range(24):
                    i = names_in_order.index("all_"+k)
                    self.replace[l].append((i, slice(None), locations[k]))
        for name in settings(self.model):
            l, head = self.lock[name]["site"]
            for k in LOCAL_KV:
                i = names_in_order.index(name+"_"+k)
                self.replace[l].append((i, head, locations[kv[k]]))
            for j, k in enumerate(PROPOSE):
                i = names_in_order.index(name+"_"+k)
                self.add[l].append((i, head, prior[name+"_delta"][order, j]))
        c, att = predict(self.net, self.readout, ids, True)
        avg = torch.stack([x[0, :, -1].double() for x in att]).mean((0, 1)).numpy()
        out = {self.model+"_paired": c, self.model+"_average": np.pad(avg, (0, 64-len(avg)))}
        for name in settings(self.model):
            l, h = self.lock[name]["site"]
            a = att[l][0, h, -1].double()
            u, v = self.values[name]
            out[name+"_att"] = np.pad(a.numpy(), (0, 64-len(a)))
            out[name+"_q"] = (a[s:s+2]@(v-u)).numpy()
        return out


@torch.no_grad()
def main():
    info, t = start("reference", ["corpus.py", "proposals.py", "calibration.py", "index.json",
                                  "cross_inputs.py", "reference.py", "development.json",
                                  "forecast.json", "forecast.npz", "measured.json", "measured.npz",
                                  "hf-pin.json"])
    info["transformers"] = transformers.__version__
    lock = verify("development")["lock"]
    verify("forecast")
    verify("measured")
    prior = arrays("forecast.npz")
    rows = cache()["rows"]
    ix, _ = details(rows)
    pairs, plain = sample(rows)
    result = defaultdict(list)
    for model in MODELS:
        net, readout = load(model)
        for i in plain:
            c, _ = predict(net, readout, torch.tensor(rows[i]["models"][model]["ids"])[None])
            result[model+"_plain"].append(c.item())
        ref = Reference(model, net, readout, lock)
        for i in pairs:
            values = ref.paired(rows[i], prior, int(np.searchsorted(ix, i)))
            for k, v in values.items():
                result[k].append(v)
            print(model, i, round(time.monotonic()-t, 1))
        ref.close()
        del ref, net
    data = {k: np.stack(v) for k, v in result.items()}
    difference = compare(rows, prior, arrays("measured.npz"), data)
    finish("reference", info, t, data, checks=difference, pairs=pairs, plain=plain,
           columns={m: names(m) for m in MODELS})
    print(difference)


if __name__ == "__main__":
    main()
