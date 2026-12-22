"""Controller-free two-token read and matched observational comparisons."""
from __future__ import annotations

import numpy as np

from contracts import DEV, H, K, PREVIOUS

READER = 10*H+1
MASS = ("window", "noun", "next", "left", "old", "twelve", "all")
HARD = ("first", "middle", "last", "comma", "delimiter")
LOCATORS = MASS + HARD
METHODS = MASS + ("winner",) + HARD + ("majority", "mean", "direct", "z_ridge", "six_ridge")


def numbers(n):
    return 1-2*((np.arange(n)[:, None] >> np.arange(3)) & 1)


def roles(g, feats):
    ids, pos = np.asarray(g["tokens"]), np.asarray(g["positions"])
    idx = np.arange(ids.shape[1])
    marker = np.where(np.isin(ids, (13, 326)), idx, -1).max(1)
    choices = {k: feats[k].argmax(1) for k in MASS}
    choices.update({k: np.full(len(ids), i) for i, k in enumerate(HARD[:3])})
    choices["comma"] = (ids == 13).any(1).astype(int)
    choices["delimiter"] = (pos > marker[:, None]).argmax(1)
    return choices


def variables(g, feats):
    choice = roles(g, feats)
    n = len(g["tokens"])
    s = numbers(n)
    out = {k: (s*feats[k]).sum(1) for k in MASS}
    out["winner"] = s[np.arange(n), choice["window"]]
    for k in HARD:
        out[k] = s[np.arange(n), choice[k]]
    out.update(majority=np.sign(s.sum(1)), mean=np.zeros(n), direct=feats["direct"],
               z_ridge=feats["z"], six_ridge=np.column_stack([s*feats[k] for k in ("noun", "next")]))
    return out, np.column_stack([choice[k] for k in LOCATORS])


def train(grps, records):
    batches = []
    for g in DEV:
        f, _ = variables(grps[g], records[g])
        # Deliberately give the perfect test surface cue the true development
        # labels for a fair estimate of the common scale of its logit scores.
        f["comma"] = numbers(len(f["mean"]))[:, grps[g]["controller"]]
        batches.append(f)
    y = np.concatenate([records[g]["c"] for g in DEV])
    fit = {}
    for k in METHODS:
        x = np.concatenate([b[k] for b in batches]).astype(float)
        if x.ndim == 1:
            x = x[:, None]
        center = x.mean(0)
        scale = np.maximum(1e-10, x.std(0))
        z = (x-center)/scale
        if k.endswith("_ridge"):
            coef = np.linalg.solve(z.T@z+10*np.eye(z.shape[1]), z.T@(y-y.mean()))
        else:
            coef = np.linalg.lstsq(z, y-y.mean(), rcond=None)[0] if k != "mean" else np.zeros(1)
        slope = coef/scale
        fit[k] = dict(b=float(y.mean()-center@slope), w=slope.tolist())
    return fit


def predict(g, feats, params):
    raw, choice = variables(g, feats)
    output = np.column_stack([raw[k].reshape(len(choice), -1)@np.asarray(params[k]["w"])+params[k]["b"]
                              for k in METHODS])
    return output, choice


def compressed(model, bank, heads):
    """Ordinary attention and head read only. No grammatical labels."""
    import torch

    out = torch.stack(bank.attention, 1)
    out = torch.cat([out, 1.-out.sum(-1, keepdim=True)], -1).double()
    a = out.reshape(len(bank.c), -1, out.shape[-1])
    layer, h = divmod(READER, H)
    z = bank.z[layer].reshape(-1, H, K)[:, h].double()
    gamma = model.final["ln.weight"].double()
    u = gamma * (model.read[0].double()-model.read[1].double())
    w = model.layers[layer]["attention.dense.weight"][:, h*K:(h+1)*K].double()
    return dict(one=a[:, READER].numpy(), old=a[:, PREVIOUS].sum(1).numpy(),
                twelve=a[:, heads].sum(1).numpy(), all=a.sum(1).numpy(), z=z.numpy(),
                direct=(z@((u-u.mean())@w)).numpy(), c=bank.c.numpy())


def extract(g, raw):
    pos = np.asarray(g["positions"])
    a = raw["one"]
    return dict(window=a[:, pos]+a[:, pos+1], noun=a[:, pos], next=a[:, pos+1],
                left=a[:, pos]+a[:, pos-1], **{k: raw[k][:, pos] for k in MASS[4:]},
                z=raw["z"], direct=raw["direct"], c=raw["c"])
