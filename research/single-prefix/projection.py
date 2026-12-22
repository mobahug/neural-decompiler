"""Separate actual hidden changes into a predicted direction and its complement."""
import time

import numpy as np
import torch

from study import BACKEND, MODELS, WORK, arrays, check, finish, load, private, sha, start, verify
from prefix import L, Model, advance, batches, plain, positions, sources, start_query
from counterfactual import alternate

METHODS = ("frozen", "live", "static")
ENDPOINTS = ("values", "subject_v", "successor_v")
PARTS = ("parallel", "residual")
FILES = [*BACKEND, "projection.py", "projection-plan.md", "prefix.py", "counterfactual.py", "extensions.md",
         *(k+e for k in ("lock", "given", "judge") for e in (".json", ".npz"))]


@torch.no_grad()
def intervention(net, ids, pos, replacement, u, beta):
    base = plain(net, ids)
    donor = plain(net, alternate(ids, pos, replacement))
    p = positions(pos, base.size)
    masks = torch.tensor([[1., 1.], [1., 0.], [0., 1.]])
    n = len(ENDPOINTS)*(1+len(METHODS)*len(PARTS))
    x = start_query(base, n)
    orth = torch.zeros(len(ids), len(METHODS), 2, dtype=torch.float64)
    for l in range(L):
        d = sources(donor.v[l], p)-sources(base.v[l], p)
        parallel = (u[:, :, l].double()*beta[..., None, None]).float()
        residual = d[:, None]-parallel
        orth += (parallel.double()*residual.double()).sum((-1, -2))
        part = torch.stack((parallel, residual), 2).flatten(1, 2)
        v = torch.cat((d[:, None], part), 1)
        updates = (v[:, :, None]*masks[:, :, None, None]).flatten(1, 2)
        x = advance(net, base, l, x, p, updates)
    return net.contrast(x).numpy().reshape(len(ids), -1, 3), orth.numpy()


def run(m, tokens, pos, replacement, t):
    path = WORK/(m+"-signals.npy")
    if sha(path) != verify("given")["checks"][m]["signals"]:
        raise ValueError("signals")
    frozen = np.load(path, mmap_mode="r", allow_pickle=False)
    signs = arrays("given.npz")[m+"_sign"]
    params = load("lock.json")["summary"][m]
    template = arrays("lock.npz")[m+"_mean_value"]*params["gain"]["static"]
    truth = arrays("judge.npz")
    labels = load("judge.json")
    assert tuple(labels["vectors"]) == METHODS
    energy = truth[m+"_energy"][:, :, 0].sum(2)
    a, b, d, _ = np.moveaxis(energy, -1, 0)
    beta = np.divide(d, b, out=np.zeros_like(b), where=b > 0)
    score = np.full((len(tokens), 1+len(METHODS)*len(PARTS), len(ENDPOINTS)), np.nan)
    orth = np.full_like(beta, np.nan)
    net = Model(m)
    for j, (ix, ids) in enumerate(batches(tokens)):
        avg = signs[ix].astype("f4")[:, None, None, None, None]*template
        u = torch.from_numpy(np.concatenate((frozen[ix], avg[:, None]), 1))
        score[ix], orth[ix] = intervention(net, ids, pos[ix], replacement[ix], u, torch.from_numpy(beta[ix]))
        if j % 20 == 0:
            print(m, "projection", j, round(time.monotonic()-t, 1))
    want = truth[m+"_reference"][:, [labels["truth"].index(k) for k in ENDPOINTS]]
    errors = dict(ordinary_values=check(score[:, 0], want, "value swap"),
                  projection_orthogonality=float(np.max(abs(orth)/np.maximum(a, 1e-12))))
    if errors["projection_orthogonality"] > 1e-5:
        raise ValueError(errors)
    data = dict(beta=beta, reference=score[:, 0], score=score[:, 1:].reshape(len(tokens), 3, 2, 3), orthogonal=orth)
    return {m+"_"+k: v for k, v in data.items()}, errors


if __name__ == "__main__":
    info, t = start("projected", FILES)
    verify("judge")
    tokens, pos, repl = (private(k) for k in ("recipient", "address", "scoring"))
    data, checks = {}, {}
    for m in MODELS:
        vals, checks[m] = run(m, tokens[m], np.asarray(pos[m]), np.asarray(repl[m]), t)
        data.update(vals)
        print(m, checks[m])
    finish("projected", info, t, data, checks=checks, methods=METHODS, endpoints=ENDPOINTS, parts=PARTS)
