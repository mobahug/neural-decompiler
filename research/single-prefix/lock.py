"""Compress the fitted state, including the additional controls, before evaluation."""
import time

import numpy as np
import torch

from study import MODELS, BACKEND, arrays, check, finish, private, start, verify
from prefix import Model, batches, dictionary, plain
from recurrence import GRID, MODES
from roles import WIDTH, PICKS, fit, features
from extras import EXTRA, other_picks, quadratic, small_features, whole
from baselines import DIRECT

FILES = [*BACKEND, "fitted.json", "fitted.npz", "tuned.json", "tuned.npz",
         "extras.py", "lock.py", "prefix.py", "roles.py", "recurrence.py", "baselines.py"]
ALLOWED = ("axis", "orthogonal", "mean_value", "mean_attention", "reader", *("coef_"+k for k in DIRECT))


def best_heads(f, ptr, y):
    wins = np.zeros((2, WIDTH), int)
    for a, b, target in zip(ptr[:-1], ptr[1:], y, strict=True):
        u, v = f[a:b, :WIDTH], f[a:b, WIDTH:2*WIDTH]
        wins[0] += (u.argmax(0)+a == target)
        wins[1] += (np.hypot(u, v).argmax(0)+a == target)
    return wins.argmax(1)


def train(d, truth):
    out = {k: d[k] for k in ALLOWED}
    x, p, y = d["features"], d["ptr"], d["target"]
    heads = best_heads(x, p, y)
    f = small_features(x, heads)
    out["heads"] = heads
    out["tiny"], a = fit(f[:, :2], p, y)
    out["small"], b = fit(f, p, y)
    target = np.column_stack((d["reference"][:, truth.index("pair")], d["donor"]))
    effects = d["sign"][:, None]*(d["c"][:, None]-target)
    xs = quadratic(d["c"], d["sign"], d["gap"], d["sensitivity"])
    out["quadratic"] = np.linalg.lstsq(xs, effects, rcond=None)[0]
    return out, dict(tiny=a, small=b, heads=[divmod(int(h), 16) for h in heads])


def scale(m, out, rows, d, truth, t):
    net = Model(m)
    axis = torch.from_numpy(out["axis"])
    pieces = dictionary(m)
    tokens = [r["models"][m]["ids"] for r in rows]
    sweep = np.full((len(tokens), len(GRID)), np.nan)
    picks = np.full((len(tokens), len(EXTRA)), -1, int)
    pos = d["position"]
    for j, (ix, ids) in enumerate(batches(tokens, cap=16, tokens=210)):
        state = plain(net, ids, axis)
        valid, f = features(ids, pieces, state)
        picks[ix] = other_picks(ids.numpy(), pieces, valid, f, out["heads"], out["tiny"], out["small"])
        sweep[ix] = whole(net, state.x[0], pos[ix], d["sign"][ix], axis, GRID)
        if j % 15 == 0:
            print(m, "unrestricted", j, round(time.monotonic()-t, 1))
    checks = check(sweep[:, 0], d["c"], "ordinary")
    y = np.column_stack((d["reference"][:, truth.index("pair")], d["donor"]))
    err = np.abs(sweep[:, None]-y[:, :, None]).mean(0)
    gains = [GRID[int(j)] for j in err.argmin(1)]
    return dict(zero=checks, whole_errors=err.tolist(), whole_gain=gains,
                controls=dict(zip(EXTRA, (picks == pos[:, None]).mean(0).tolist(), strict=True)))


def subset(data, m):
    return {k[len(m)+1:]: v for k, v in data.items() if k.startswith(m+"_")}


if __name__ == "__main__":
    info, t = start("lock", [*FILES, "extensions.md"])
    verify("fitted")
    tuned = verify("tuned")
    fit_data, dev = arrays("fitted.npz"), arrays("tuned.npz")
    rows = private("tune")
    data, summary = {}, {}
    for m in MODELS:
        params, stats = train(subset(fit_data, m), tuned["truth"])
        data.update({m+"_"+k: val for k, val in params.items()})
        extra = scale(m, params, rows, subset(dev, m), tuned["truth"], t)
        summary[m] = dict(gain=tuned["summary"][m]["gain"], **stats, **extra)
        print(m, summary[m])
    finish("lock", info, t, data, summary=summary, modes=MODES, picks=PICKS+EXTRA,
           direct=DIRECT+("quadratic",), parameters=sorted(params))
