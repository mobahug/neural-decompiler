"""Learn which S-to-J connections matter, using ordinary fit prefixes only."""
import time

import numpy as np
import torch

from study import BACKEND, MODELS, arrays, check, finish, load, private, start
from prefix import H, L, Model, batches, dictionary, plain
from roles import sign
from gates import MASKS, simulate, masks

QUADRATURE = 8
RANK = ("integral", "attention", "value_norm")
BASE = [*BACKEND, "gates.py", "prefix.py", "roles.py", "recurrence.py", "route-plan.md",
        "lock.json", "lock.npz", "reserve.json"]
FILES = [*BASE, "fit-index.json", "rank_edges.py"]


def integrate(net, state, pos, s, shift):
    b = len(pos)
    points = (torch.arange(QUADRATURE)+.5)/QUADRATURE
    g = points[None, :, None, None].expand(b, -1, L, H).clone().requires_grad_()
    scores, proxy = simulate(net, state, pos, shift, g, g, proxies=True)
    total = (-scores[..., 0]*s[:, None]).sum()
    grad, = torch.autograd.grad(total, g)
    with torch.no_grad():
        ends = torch.tensor([0., 1.])[None, :, None, None].expand(b, -1, L, H)
        end = simulate(net, state, pos, shift, ends, ends)[0].squeeze(-1)
        effect = s*(end[:, 0]-end[:, 1])
    importance = torch.cat((grad.mean(1, keepdim=True), proxy), 1)
    return dict(importance=importance.numpy(), true_integral=effect.numpy(), ordinary=state.c.numpy(),
                closed=end[:, 0].numpy(), midpoint=scores.detach().numpy()[..., 0])


def fit(m, rows, info, data, t):
    net = Model(m)
    axis = torch.from_numpy(data[m+"_axis"])
    gain = info["summary"][m]["gain"]["live"]
    words = dictionary(m)
    tokens = [r["models"][m]["ids"] for r in rows]
    pos = np.array([r["models"][m]["ends"][r["subject"]] for r in rows])
    out = {}
    for j, (ix, ids) in enumerate(batches(tokens, cap=16)):
        s = torch.from_numpy(sign(ids, pos[ix], words))
        state = plain(net, ids)
        result = integrate(net, state, pos[ix], s, gain*s[:, None]*axis)
        for k, x in result.items():
            if k not in out:
                out[k] = np.full((len(rows), *x.shape[1:]), np.nan)
            out[k][ix] = x
        if j % 10 == 0:
            print(m, "integral", j, round(time.monotonic()-t, 1))
    mean = out["importance"].mean(0).reshape(len(RANK), -1)
    out["order"] = np.argsort(-mean, kind="stable")
    out["gates"] = masks(out["order"])
    residue = out["importance"][:, 0].sum((1, 2))-out["true_integral"]
    denom = np.abs(out["true_integral"]).mean()
    top = out["order"][0, :16]
    checks = dict(closed=check(out["ordinary"], out["closed"], "closed"),
                  quadrature_mae=float(np.abs(residue).mean()), relative=float(np.abs(residue).mean()/denom),
                  top16=[divmod(int(i), H) for i in top], signed=float(out["true_integral"].mean()))
    return {m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("ranked", FILES)
    rows = private("fit")
    first = {}
    for j, r in enumerate(rows):
        first.setdefault(r["lemma"], j)
    index = np.array(list(first.values()))
    assert len(index) == 278
    sample = [rows[i] for i in index]
    lock, params = load("lock.json"), arrays("lock.npz")
    data, checks = {"fit_indices": index}, {}
    for m in MODELS:
        vals, checks[m] = fit(m, sample, lock, params, t)
        data.update(vals)
        print(m, checks[m])
    finish("ranked", info, t, data, checks=checks, quadrature=QUADRATURE, ranking=RANK, masks=MASKS)
