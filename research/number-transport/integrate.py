"""Run one prefix at a time through the pure rule, batching only transformer math."""
from __future__ import annotations

import sys
import time

import numpy as np

import compact
import scalar
import solo_fit
from contracts import (L, TEST, checked, digest, finish, groups, load_npz, prior, start,
                       validate, write_npz)
from matched import MATCH
from solo_inputs import SOLO

NAMES = TEST+MATCH+SOLO
ARMS = ("sum", "constant", "two", "zero")
FILES = ["integration-plan.md", "compact.py", "integrate.py", "integration_score.py",
         "transport.py", "scalar_live.py", "solo-lock.json", "matched.json", "solo-tokens.json",
         "window-edits.json", "matched-edits.json", "solo-measure.json", "../agreement-transfer/network.py"]


def all_frames():
    return {**groups(), **scalar.groups(), **solo_fit.frames()}


def rule(pieces, attention, params):
    try:
        index, plural, vector = compact.from_prefix(pieces, attention)
    except ValueError:
        return -1, -1, np.zeros((4, 64))
    sign = 1 if plural else -1
    weights = attention[index:index+2]
    two = sign*np.dot(weights, params["two"])*compact.DIRECTION
    fixed = sign*params["constant"][0]*compact.DIRECTION
    return index, int(plural), np.stack([vector, fixed, two, np.zeros(64)])


def apply_edits(net, bank, changes):
    import torch
    from scalar_live import BLOCK, SECTION
    from transport import mix, update

    out = net.layers[BLOCK]["attention.dense.weight"][:, SECTION]
    x = bank.x[BLOCK+1][:, None]+torch.as_tensor(changes, dtype=torch.float32)@out.T
    for l in range(BLOCK+1, L):
        w = net.layers[l]
        x = update(w, x, mix(w, x, bank, l))
    return net.contrast(x).numpy()


def main(path, tokenizer):
    import tokenizers
    from transport import Network, batches

    info, t = start(["integrated.npz", "integrated.json"], FILES)
    if digest(tokenizer) != prior.TOKENIZER:
        raise ValueError("tokenizer pin")
    codec = tokenizers.Tokenizer.from_file(str(tokenizer))
    info["tokenizers"] = tokenizers.__version__
    params = validate("solo-lock.json")["params"]
    for name in ("window-edits", "matched-edits", "solo-measure"):
        validate(name+".json")
    grps, net, data, checks = all_frames(), Network(path), {}, {}
    base = {}
    for filename in ("window-forecast", "matched-forecast", "solo-forecast"):
        base.update({k: v for k, v in load_npz(filename+".npz").items() if k.endswith("_c")})
    tokens = sorted({i for g in NAMES for row in grps[g]["tokens"] for i in row})
    pieces = {i: codec.decode([i]) for i in tokens}
    for g in NAMES:
        group = grps[g]
        cs, ys, selected, stored, start_index = [], [], [], [], 0
        for b in batches(net, group):
            earlier = b.attention[compact.LAYER][:, compact.HEAD]
            row = np.column_stack([earlier.numpy(), (1-earlier.sum(-1)).numpy()]).astype(float)
            edits = []
            for i, a in enumerate(row):
                sentence = [pieces[q] for q in group["tokens"][start_index+i]]
                index, plural, edit = rule(sentence, a, params)
                selected.append([index, plural])
                edits.append(edit)
            stored.append(row)
            start_index += len(row)
            ys.append(apply_edits(net, b, np.asarray(edits)))
            cs.append(b.c.numpy())
        y = data[g+"_y"] = np.concatenate(ys)
        c = data[g+"_c"] = np.concatenate(cs)
        data[g+"_selection"] = np.array(selected, dtype=np.int16)
        data[g+"_row"] = np.concatenate(stored)
        checks[g] = dict(ordinary=checked(c, base[g+"_c"], "ordinary"),
                         zero=checked(y[:, -1], c, "zero"))
        print(g, len(c), round(time.monotonic()-t, 1))
    write_npz("integrated.npz", data)
    finish(info, t, "integrated.json", ["integrated.npz"], checks=checks, order=ARMS,
           pieces={str(k): v for k, v in pieces.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
