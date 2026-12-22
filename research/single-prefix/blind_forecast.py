"""An unassisted search and a directed forecast on untouched contexts."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from study import BACKEND, MODELS, WORK, arrays, check, finish, load, sha, start
from prefix import batches, plain
from recurrence import Arm, coefficients, intervene
from gates import MASKS, READ, evaluate, masks
from extras import whole
from rule import Rule, three_positions
from trace_edges import ranks
from shortlist import short

FILES = [*BACKEND, "blind-plan.md", "blind-data.json", "rule.py", "small.json", "small.npz", "prefix.py",
         "trace_edges.py", "connections.csv", "gates.py", "recurrence.py", "extras.py", "shortlist.py",
         "roles.py", "lock.json", "lock.npz", "blind_forecast.py"]
STRATEGIES = ("all", "unrestricted", "reader", "strongest")
CONTROLS = ("static_j", "frozen", "frozen_kv", "live", "whole_p")
PAD = 64


def guard(event, args):
    if event == "open" and isinstance(args[0], str):
        name = Path(args[0]).name
        if name.endswith(("-index.json", "scoring.json", "address.json")) or name in ("fit.json", "tune.json"):
            raise PermissionError(args[0])
        if name.endswith(".npz") and name not in ("lock.npz", "small.npz", "blind-predictions.npz"):
            raise PermissionError(args[0])


def search(p, ids, base):
    """No gradient, selector score, second prefix or subject annotation."""
    assert base.sensitivity is None
    valid, sign, _ = p.candidates(ids, base, ranked=False)
    row, col = np.where(valid)
    pair, full = np.zeros(valid.shape), np.zeros(valid.shape)
    cap = min(96, 512//base.size)
    for start_at in range(0, len(row), cap):
        i, j = row[start_at:start_at+cap], col[start_at:start_at+cap]
        r, pos = torch.from_numpy(i).long(), torch.from_numpy(j).long()
        labels = sign[i, j]
        shift = torch.from_numpy(labels).float()[:, None]*p.gain*p.axis
        pair[i, j] = three_positions(p.net, base, r, pos, shift)
        full[i, j] = whole(p.net, base.x[0][r], j, labels, p.axis, [p.gain])[:, 0]
    def pick(a):
        return np.where(valid, sign*(base.c.numpy()[:, None]-a), -np.inf).argmax(1)
    return dict(valid=valid, sign=sign, pair=pair, full=full), pick(pair), pick(full)


def one(p, ids, params, grid, lock):
    base = plain(p.net, ids)
    out, pos, other = search(p, ids, base)
    s = out["sign"][np.arange(len(ids)), pos]
    shift = torch.from_numpy(s).float()[:, None]*p.gain*p.axis
    gated = evaluate(p.net, base, pos, shift, grid)
    g = lock["gain"]
    assert g["live"] == p.gain == lock["whole_gain"][1]
    controls, _ = intervene(p.net, base, pos, s, params, [
        Arm(k, g["frozen"] if k == "frozen_kv" else g[k]) for k in CONTROLS[:-1]])
    alt = whole(p.net, base.x[0], pos, s, p.axis, [lock["whole_gain"][0]])
    check(gated[:, MASKS.index("closed"), 0], base.c.numpy(), "closed")
    check(gated[:, MASKS.index("open"), 1], controls[:, CONTROLS.index("live")], "gated vs recurrence")
    check(gated[:, MASKS.index("open"), 1], out["pair"][np.arange(len(ids)), pos], "gated vs direct")

    # Only the two comparison strategies use the learned selector.
    ranked = plain(p.net, ids, p.axis)
    valid, sign, prior = p.candidates(ids, ranked)
    np.testing.assert_array_equal(valid, out["valid"])
    np.testing.assert_array_equal(sign, out["sign"])
    check(base.c.numpy(), ranked.c.numpy(), "gradient enabled")
    top = short(valid, prior)
    impact = sign*(base.c.numpy()[:, None]-out["pair"])
    best = np.take_along_axis(impact, top, axis=1).argmax(1)
    choices = np.column_stack((pos, other, top[:, 0], top[np.arange(len(ids)), best]))
    out["prior"] = np.where(valid, prior, 0.)
    out = {k: np.pad(v, ((0, 0), (0, PAD-v.shape[1]))) for k, v in out.items()}
    out.update(c=base.c.numpy(), gated=gated, controls=np.column_stack((controls, alt)), choices=choices)
    return out


def run(m, seqs, t):
    p = Rule(m)
    params = coefficients(arrays("lock.npz"), m)
    np.testing.assert_array_equal(params["axis"].numpy(), p.axis.numpy())
    lock = load("lock.json")["summary"][m]
    grid = torch.from_numpy(masks(ranks(m)))
    out = {}
    seen = np.zeros(len(seqs), int)
    for j, (ix, ids) in enumerate(batches(seqs, cap=20)):
        result = one(p, ids, params, grid, lock)
        for k, v in result.items():
            if k not in out:
                out[k] = np.empty((len(seqs), *v.shape[1:]), dtype=v.dtype)
            out[k][ix] = v
        seen[ix] += 1
        if j % 8 == 0:
            print(m, j, seen.sum(), round(time.monotonic()-t, 1))
    np.testing.assert_array_equal(seen, 1)
    return {m+"_"+k: v for k, v in out.items()}


if __name__ == "__main__":
    info, t = start("blind-predictions", FILES)
    sys.addaudithook(guard)
    path = WORK/"blind-recipient.json"
    if sha(path) != load("blind-data.json")["private"]["recipient"]:
        raise ValueError("input cache differs")
    seqs = load(path)
    data = {}
    for model in MODELS:
        data.update(run(model, seqs[model], t))
    finish("blind-predictions", info, t, data, masks=MASKS, read=READ, strategies=STRATEGIES, controls=CONTROLS)
