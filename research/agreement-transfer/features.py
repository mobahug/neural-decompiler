"""Prediction inputs from ordinary recipients and donors only. No layer replay."""
from itertools import combinations

import numpy as np
import torch

from network import H, K, L, exchange


def dla(model, cache):
    """Signed change in c under direct residual addition, fixing the last norm scale."""
    read = model.final["ln.weight"].double() * (model.read[0].double() - model.read[1].double())
    read -= read.mean()
    scale = (cache[f"x{L}"][:, -1].double().var(-1, correction=0) + 1e-5).sqrt()
    rows = []
    for l, w in enumerate(model.layers):
        axis = (read @ w["attention.dense.weight"].double()).reshape(H, K)
        z = cache[f"z{l}"].double().reshape(-1, H, K)
        rows.append(((exchange(z)-z)*axis).sum(-1)/scale[:, None])
    return torch.cat(rows, dim=1).numpy()


def attention(cache):
    return torch.cat([cache[f"a{l}"][:, :, 1] for l in range(L)], dim=1).double().numpy()


def panel(heads):
    return [(h,) for h in sorted(heads)] + list(combinations(sorted(heads), 2))


def oriented(c, other):
    """Positive if the edit favors the donor's grammatical number."""
    c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
    return ((np.asarray(other, dtype=np.float64).reshape(-1, 2) - c)*[-1, 1]).reshape(-1)


def inputs(model, cache, heads, axes=None):
    """One projection per head. Choose axes only on D, then freeze."""
    c = cache["c"].numpy()
    a, d = attention(cache), dla(model, cache)
    out = {"c": c.tolist(), "head": {}}
    for label in sorted(heads):
        l, h = int(label[1:3]), int(label[5:])
        j = l*H+h
        z = cache[f"z{l}"][:, h*K:(h+1)*K].double().numpy()
        diff = z[1::2]-z[::2]
        m = diff.mean(axis=0) if axes is None else np.asarray(axes[label])
        ss = m @ m
        x = (diff @ m) / ss if ss > 0 else np.zeros(len(diff))
        out["head"][label] = {"axis": m.tolist(), "x": x.repeat(2).tolist(),
                              "attention": a[:, j].tolist(),
                              "dla": (d[:, j].reshape(-1, 2)*[-1, 1]).reshape(-1).tolist()}
    return out
