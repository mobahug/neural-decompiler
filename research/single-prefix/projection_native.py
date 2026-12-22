"""Independent projection coefficients and interventions through native attention."""
import time

import numpy as np
import torch
import transformers

from study import HF, MODELS, PY, WORK, arrays, check, finish, load, private, sha, start, verify
from reference import load as load_net, predict

FILES = [*HF, "projection-plan.md", "projection_native.py",
         *(k+e for k in ("native", "lock", "given", "projected") for e in (".json", ".npz"))]


@torch.no_grad()
def direct(m, net, weight, seq, s, token, predicted):
    ids = torch.tensor(seq)[None].repeat(2, 1)
    ids[1, s] = int(token)
    layers = net.layers if m == PY else net.h
    def kv(b):
        return ((b.attention.query_key_value, b.attention.dense) if m == PY
                else (b.attn.c_attn, b.attn.c_proj))
    def slot(x):
        b, t = x.shape[:2]
        return (x.view(b, t, 16, 3, 64)[:, s:s+2, :, 2] if m == PY
                else x.view(b, t, 3, 16, 64)[:, s:s+2, 2])

    bank = []
    def collect(module, args, y):
        bank.append(slot(y).clone())
    hooks = [kv(block)[0].register_forward_hook(collect) for block in layers]
    try:
        predict(net, weight, ids)
    finally:
        for h in hooks:
            h.remove()
    d = torch.stack([x[1]-x[0] for x in bank]).double()
    beta = torch.zeros(3, 2, dtype=torch.float64)
    projection = []
    for j, source in enumerate(predicted.double()):
        components = []
        for p in (0, 1):
            target = d[:, p].flatten()
            u = source[:, p].flatten()
            if u.norm() > 0:
                unit = u/u.norm()
                beta[j, p] = (target@unit)/u.norm()
            components.append(beta[j, p]*source[:, p])
        projected = torch.stack(components, 1)
        projection.extend((projected, d-projected))
    all_changes = [d]+projection

    def change(l):
        def replace(module, args, x):
            y = x.clone()
            v = slot(y)
            for i, block in enumerate(all_changes):
                j = 1+3*i
                v[j] += block[l].float()
                v[j+1, 0] += block[l, 0].float()
                v[j+2, 1] += block[l, 1].float()
            return y
        return replace

    def restore(module, args):
        y = args[0].clone()
        y[1:, :-1] = args[0][0, :-1]
        return (y,)

    hooks = []
    for l, b in enumerate(layers):
        pre, post = kv(b)
        hooks.extend((pre.register_forward_hook(change(l)), post.register_forward_pre_hook(restore)))
    try:
        c, _ = predict(net, weight, ids[:1].repeat(1+len(all_changes)*3, 1))
    finally:
        for h in hooks:
            h.remove()
    return c[1:].reshape(-1, 3), beta.numpy()


def run(m, indices, seq, pos, opposite, prior, t):
    net, weight = load_net(m)
    path = WORK/(m+"-signals.npy")
    if sha(path) != verify("given")["checks"][m]["signals"]:
        raise ValueError("signals")
    u = np.load(path, mmap_mode="r", allow_pickle=False)
    s = arrays("given.npz")[m+"_sign"]
    avg = arrays("lock.npz")[m+"_mean_value"]*load("lock.json")["summary"][m]["gain"]["static"]
    calc, beta = [], []
    for j, i in enumerate(indices):
        stacked = np.concatenate((u[i], (float(s[i])*avg)[None]))
        result, coefficient = direct(m, net, weight, seq[i], pos[i], opposite[i], torch.from_numpy(stacked))
        calc.append(result)
        beta.append(coefficient)
        if j % 6 == 0:
            print(m, "native projection", j, round(time.monotonic()-t, 1))
    calc, beta = np.stack(calc), np.stack(beta)
    target = np.concatenate((prior[m+"_reference"][:, None], prior[m+"_score"].reshape(len(seq), 6, 3)), 1)
    checks = dict(contrast=check(calc, target[indices], "projected value effects"),
                  coefficient=check(beta, prior[m+"_beta"][indices], "projection factor"))
    return {m+"_score": calc, m+"_beta": beta}, checks


if __name__ == "__main__":
    info, t = start("projection-audit", FILES)
    verify("projected")
    verify("native")
    ix = arrays("native.npz")["indices"]
    prior = arrays("projected.npz")
    tokens, pos, repl = (private(k) for k in ("recipient", "address", "scoring"))
    data, checks = {"indices": ix}, {}
    for m in MODELS:
        vals, checks[m] = run(m, ix, tokens[m], pos[m], repl[m], prior, t)
        data.update(vals)
        print(m, checks[m])
    finish("projection-audit", info, t, data, checks=checks, transformers=transformers.__version__)
