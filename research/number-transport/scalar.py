"""Array formulas for the one-dimensional causal and observational comparisons."""
from __future__ import annotations

import numpy as np

from contracts import HERE, digest, read
from window_rule import METHODS, numbers, predict, extract

HASH = "088e05babde42ad260b88b4dc20c6e9e15a7b20eabb2ca2c2fae213d078ef159"
DIRECTIONS = ("gradient", "logit", "mean")
ARMS = ("whole", "pairKV", "pairV", "other63", *DIRECTIONS, "noun", "successor", "zero")
FORECAST = (*DIRECTIONS, "zero", "constant", "fraction", "attention", "ordinary")
OBS = METHODS+("syntax",)


def groups():
    if digest(HERE/"matched.json") != HASH:
        raise ValueError("matched stimuli changed")
    return read("matched.json")["groups"]


def unit(a):
    a = np.asarray(a, dtype=np.float64)
    if np.linalg.norm(a) < 1e-10:
        raise ValueError("zero direction")
    return a/np.linalg.norm(a)


def donors(n):
    if n % 8:
        raise ValueError("incomplete number masks")
    return np.arange(n)[:, None] ^ np.array([1, 2, 4])


def arguments(feats, dirs):
    """Single scalars from unedited paired states, for all noun flips."""
    c = feats["c"]
    s, ix = numbers(len(c)), donors(len(c))
    q = feats["parts"].astype(float).sum(2)
    u = np.asarray(dirs, dtype=float)
    raw = {k: -s*(q@d) for k, d in zip(DIRECTIONS, u, strict=True)}
    raw["attention"] = feats["mass"]
    ordinary = feats["z"]@u[1]
    raw["ordinary"] = s*(ordinary[:, None]-ordinary[ix])
    raw["fraction"] = s*(c[:, None]-c[ix])
    return raw


def calibrate(rows, grps, dev, dirs):
    from window_rule import READER

    xs, ys = {}, []
    for g, feats in rows.items():
        j = grps[g]["controller"]
        s = numbers(len(feats["c"]))[:, j]
        ys.append(s*(feats["c"]-dev[g+"_single"][:, READER]))
        for k, v in arguments(feats, dirs).items():
            xs.setdefault(k, []).append(v[:, j])
    target = np.concatenate(ys)
    gain = {"constant": float(target.mean()), "zero": 0.}
    for key, series in xs.items():
        x = np.concatenate(series)
        gain[key] = float(target.mean()/x.mean() if key == "fraction" else (x@target)/(x@x))
    return gain


def forecast(feats, dirs, gain):
    f = arguments(feats, dirs)
    f["constant"] = f["zero"] = np.ones_like(f["attention"])
    return np.stack([f[k]*gain[k] for k in FORECAST], -1)


def observe(g, raw, fit):
    """Only noun positions and ordinary states enter these forecasts."""
    x = extract(g, raw)
    prop, roles = predict(g, x, fit)
    ids = np.asarray(g["tokens"])
    that = (ids == 326).argmax(1)
    positions = np.asarray(g["positions"])
    rank = np.where(that == positions[0]+1, 0, (positions[None, :] > that[:, None]).argmax(1))
    syntax = numbers(len(ids))[np.arange(len(ids)), rank]*fit["comma"]["w"][0]+fit["comma"]["b"]
    return np.column_stack([prop, syntax]), np.column_stack([roles, rank])


def bundle(prefix, arrays):
    return {k[len(prefix)+1:]: v for k, v in arrays.items() if k.startswith(prefix+"_")}
