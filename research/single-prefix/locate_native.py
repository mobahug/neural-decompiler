"""Independent native audit of the shortlist, two shift directions and all source choices."""
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from study import HF, LOCAL, MODELS, PY, TOKEN, WORK, arrays, check, finish, load, pinned, rows, sha, start, verify
from reference import load as load_net, predict

FILES = [*HF, "locate_native.py", "locate-plan.md", "difficult.json", "difficult-index.json",
         *(k+e for k in ("lock", "located", "located-judge") for e in (".json", ".npz"))]


def fetch(kind):
    path = WORK/("difficult-"+kind+".json")
    if sha(path) != load("difficult.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def identify(net, readout, ids, words, axis, theta):
    with torch.enable_grad():
        x = net.get_input_embeddings()(ids[None]).detach().requires_grad_()
        d = net(inputs_embeds=x, use_cache=False, output_attentions=True, return_dict=True)
        c = d.last_hidden_state[0, -1]@(readout[0]-readout[1])
        grad, = torch.autograd.grad(c, x)
        a = torch.stack([u[0, :, -1].detach() for u in d.attentions]).flatten(0, 1)
    scores = []
    sensitivity = -(grad[0]@axis)
    for i in range(len(ids)-2):
        if not words[i].isalpha():
            continue
        category = torch.tensor([float(i > 0 and words[i-1] == "the")])
        f = torch.cat((a[:, i].sqrt(), a[:, i+1].sqrt(), sensitivity[i:i+1].asinh(), category))
        scores.append((i, float(f.double()@theta)))
    scores.sort(key=lambda t: -t[1])
    top = (scores+[scores[0]]*2)[:3]
    return np.array([v[0] for v in top]), np.array([v[1] for v in top])


@torch.no_grad()
def direct(m, net, weight, seq, s, token, tokenizer, axis, gain, theta):
    x = torch.tensor(seq)
    words = [tokenizer.decode([i]).strip().casefold() for i in seq]
    pos, scores = identify(net, weight, x, words, axis, theta)
    ids = x[None].repeat(15, 1)
    ids[1, s] = int(token)
    # Rows 0 and 1 are ordinary, 2 reads true S and J, 3:9 receive shifts,
    # 9:15 read the changed two positions from those continuous full passes.
    def begin(module, args, value):
        y = value.clone()
        for i, j in enumerate(pos):
            sign = -1 if words[j].endswith("s") else 1
            y[3+i, j] += sign*gain*axis
            y[6+i, j] -= sign*gain*axis
        return y

    def swap(module, args, outputs):
        y = outputs.clone()
        b, t = y.shape[:2]
        kv = (y.view(b, t, 16, 3, 64)[:, :, :, 1:] if m == PY
              else y.view(b, t, 3, 16, 64).transpose(2, 3)[:, :, :, 1:])
        kv[2, s:s+2] = kv[1, s:s+2]
        for i, j in enumerate(np.tile(pos, 2)):
            kv[9+i, j:j+2] = kv[3+i, j:j+2]
        return y

    def mix(module, args):
        y = args[0].clone()
        y[2, :-1] = args[0][0, :-1]
        y[9:, :-1] = args[0][0, :-1]
        return (y,)

    hooks = [net.get_input_embeddings().register_forward_hook(begin)]
    for b in (net.layers if m == PY else net.h):
        q, wo = ((b.attention.query_key_value, b.attention.dense) if m == PY else (b.attn.c_attn, b.attn.c_proj))
        hooks.extend((q.register_forward_hook(swap), wo.register_forward_pre_hook(mix)))
    try:
        c, _ = predict(net, weight, ids)
    finally:
        for h in hooks:
            h.remove()
    return pos, scores, np.concatenate((c[:6], c[9:]))


def run(m, net, weight, seq, pos, opposite, prior, ref, index):
    w = arrays("lock.npz")
    params = load("lock.json")["summary"][m]
    assert params["gain"]["live"] == params["whole_gain"][1]
    codec = Tokenizer.from_file(str(pinned(LOCAL, TOKEN[m])))
    ix = [i for pl in (0, 1) for i in [i for i, d in enumerate(index)
                                       if d["labels"][d["subject"]] == pl][:3]]
    disagree = np.flatnonzero(prior[m+"_rank"][:, 1] != 0)
    ix = np.array(sorted(set(ix+disagree[:3].tolist())))
    got = []
    for i in ix:
        got.append(direct(m, net, weight, seq[i], pos[i], opposite[i], codec, torch.from_numpy(w[m+"_axis"]),
                          params["gain"]["live"], torch.from_numpy(w[m+"_reader"])))
    top, scores, actual = [np.stack(x) for x in zip(*got, strict=True)]
    np.testing.assert_array_equal(top, prior[m+"_options"][ix])
    expected = np.column_stack((ref[m+"_c"], ref[m+"_donor"], ref[m+"_reference"][:, 3],
                                prior[m+"_whole"], prior[m+"_pair"], prior[m+"_reverse"]))
    errors = dict(contrast=check(actual, expected[ix], "audited scores"),
                  rank=check(scores, prior[m+"_reader"][ix], "reader log odds"))
    return {m+"_scores": actual, m+"_indices": ix, m+"_reader": scores, m+"_positions": top}, errors


if __name__ == "__main__":
    info, t = start("located-native", FILES)
    verify("located-judge")
    verify("located")
    tokens, pos, opposite = (fetch(k) for k in ("recipient", "address", "scoring"))
    prior, ref, index = arrays("located.npz"), arrays("located-judge.npz"), rows("difficult-index")
    data, checks = {}, {}
    for m in MODELS:
        net, weight = load_net(m)
        vals, checks[m] = run(m, net, weight, tokens[m], pos[m], opposite[m], prior, ref, index)
        data.update(vals)
        print(m, checks[m], round(time.monotonic()-t, 1))
        del net
    finish("located-native", info, t, data, checks=checks)
