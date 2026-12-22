"""Independent three-row propagation at every eligible token, in both directions."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from study import BACKEND, MODELS, WORK, check, finish, load, private, sha, start
from prefix import batches, plain
from rule import Rule, three_positions
from search_logic import SAMPLES, STRATEGIES, choose

FILES = [*BACKEND, "minimal-plan.md", "prefix.py", "rule.py", "small.json", "small.npz",
         "shortlist.py", "search_logic.py", "search.py", "verbs.json", "difficult.json"]
PAD = 64


def seq(sample, m):
    if sample == "stress":
        r = private("recipient")[m]
        n = load("inputs.json")["samples"]
        first = n["fresh"]["n"]
        return r[first:first+n["stress"]["n"]]
    name = "difficult" if sample == "difficult" else "verbs"
    path = WORK/(name+"-recipient.json")
    if sha(path) != load(name+".json")["private"]["recipient"]:
        raise ValueError(name)
    d = load(path)
    return d[m] if sample == "difficult" else d[sample][m]


def guard(event, args):
    if event == "open" and isinstance(args[0], str):
        name = Path(args[0]).name
        if name.endswith(("-index.json", "scoring.json", "address.json")) or (
                name.endswith(".npz") and name not in ("small.npz", "searched.npz")):
            raise PermissionError(args[0])


def one(p, ids):
    base = plain(p.net, ids, p.axis)
    valid, signs, scores = p.candidates(ids, base)
    row, col = np.where(valid)
    b = torch.from_numpy(row).long()
    pos = torch.from_numpy(col).long()
    u = torch.from_numpy(signs[row, col]).float()[:, None]*p.gain*p.axis
    v = torch.cat((u, -u))
    pred = []
    for bi, pi, shift in zip(b.repeat(2).split(128), pos.repeat(2).split(128), v.split(128), strict=True):
        pred.append(three_positions(p.net, base, bi, pi, shift))
    forward, reverse = np.split(np.concatenate(pred), 2)
    result = dict(valid=valid, sign=signs, prior=np.where(valid, scores, 0.),
                  sensitivity=base.sensitivity.numpy()[:, :valid.shape[1]].astype(float))
    for k, part in (("forward", forward), ("reverse", reverse)):
        result[k] = np.zeros_like(scores)
        result[k][row, col] = part
    out = {k: np.pad(v, ((0, 0), (0, PAD-v.shape[1]))) for k, v in result.items()}
    out["c"] = base.c.numpy()
    out.update(choose(out))
    return out


def run(p, sample, seqs, t):
    out = {}
    seen = np.zeros(len(seqs), int)
    for j, (ix, ids) in enumerate(batches(seqs, cap=24)):
        result = one(p, ids)
        for k, v in result.items():
            if k not in out:
                out[k] = np.empty((len(seqs), *v.shape[1:]), dtype=v.dtype)
            out[k][ix] = v
        seen[ix] += 1
        if j % 20 == 0:
            print(sample, p.model, j, seen.sum(), round(time.monotonic()-t, 1))
    np.testing.assert_array_equal(seen, 1)
    return {sample+"_"+p.model+"_"+k: v for k, v in out.items()}, int(out["valid"].sum())


if __name__ == "__main__":
    info, t = start("searched", FILES)
    sys.addaudithook(guard)
    data, counts = {}, {}
    for m in MODELS:
        for sample in SAMPLES:
            p = Rule(m, sample if sample in ("have", "include") else "be")
            out, counts[sample+"_"+m] = run(p, sample, seq(sample, m), t)
            data.update(out)
            del p
    finish("searched", info, t, data, methods=STRATEGIES, sample=SAMPLES, candidates=counts)
