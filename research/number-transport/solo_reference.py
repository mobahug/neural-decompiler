"""Independently recompute ordinary attention, the proposed edits and the outcomes."""
import sys
import time

import numpy as np

from contracts import TOL, finish, load_npz, start, validate, write_npz
from reference import get_model, ref
from solo_fit import ARMS, frames
from solo_inputs import SOLO

FILES = ["reference.py", "solo_reference.py", "solo_fit.py", "solo-lock.json", "solo-tokens.json",
         "solo-forecast.json", "solo-measure.json", "../position-followup/model.py",
         "../position-followup/inputs.py"]


def forward(net, frame, lock):
    ids = np.asarray(frame["tokens"][:8])
    b, t = ids.shape
    x = net.embed[ids].astype(np.float32)
    causal = np.tri(t, dtype=bool)
    idx = frame["controller"]
    pos = frame["positions"][idx]
    flip = np.arange(b) ^ (1 << idx)
    sign = np.where(np.arange(b) & (1 << idx), -1., 1.)
    unit = np.asarray(lock["directions"])
    p = lock["params"]
    for l, w in enumerate(net.layers):
        positions = np.broadcast_to(np.arange(t), x.shape[:2])
        q, k, v = [o.transpose(0, 2, 1, 3) for o in ref.projections(x, w, positions)]
        att = ref.attention_weights(q@k.swapaxes(-1, -2), causal)
        z = (att@v).transpose(0, 2, 1, 3)
        if l == 10:
            key, value = k[:, 1].copy(), v[:, 1].copy()
            key[:, :-1], value[:, :-1] = k[flip, 1, :-1], v[flip, 1, :-1]
            pat = ref.attention_weights(q[:, 1, -1:] @ key.swapaxes(-1, -2), causal[-1:])
            whole = (pat @ value)[:, 0]
            a, h = att[:, 1, -1, pos:pos+2].astype(float).T
            changes = {}
            for name, u in zip(("two", "two_logit", "two_mean"), unit, strict=True):
                value = p[name][0]*a+p[name][1]*h
                changes[name] = (-sign*value)[:, None]*u
            changes["constant"] = (-sign*p["constant"][0])[:, None]*unit[0]
            changes["noun"] = (-sign*p["noun"][0]*a)[:, None]*unit[0]
            changes["sum"] = (-sign*p["sum"][0]*(a+h))[:, None]*unit[0]
            changes["zero"] = 0.
            delta = a[:, None]*(v[flip, 1, pos]-v[:, 1, pos])
            delta += h[:, None]*(v[flip, 1, pos+1]-v[:, 1, pos+1])
            for i, name in enumerate(("gradient", "logit", "mean")):
                changes[name] = delta@np.outer(unit[i], unit[i])
                changes["scaled_"+name] = changes[name]*lock["gains"][i]
            variants = [z]
            for name in ARMS:
                edited = z.copy()
                edited[:, -1, 1] = whole if name == "whole" else z[:, -1, 1]+changes[name]
                variants.append(edited)
            x, z = np.tile(x, (len(variants), 1, 1)), np.concatenate(variants)
        x = ref.finish(x, w, z)
    return net.contrast(x[:, -1]).reshape(-1, b).T


def expected(g, f, y):
    return np.column_stack([f[g+"_c"][:8], y[g][:8]])


def main(path):
    info, t = start(["solo-check.json", "solo-check.npz"], FILES)
    lock = validate("solo-lock.json")
    validate("solo-measure.json")
    validate("solo-forecast.json")
    f, y = load_npz("solo-forecast.npz"), load_npz("solo-measure.npz")
    net, grps, rows, errors = get_model(path), frames(), {}, {}
    for g in SOLO:
        rows[g] = forward(net, grps[g], lock)
        errors[g] = float(np.max(np.abs(rows[g]-expected(g, f, y))))
        print(g, rows[g].size, errors[g], round(time.monotonic()-t, 1))
    maximum = max(errors.values())
    write_npz("solo-check.npz", rows)
    finish(info, t, "solo-check.json", ["solo-check.npz"], checks=errors,
           n=sum(v.size for v in rows.values()), maximum=maximum, passed=maximum <= TOL)
    if not maximum <= TOL:
        raise SystemExit("Full sequence check failed")


if __name__ == "__main__":
    main(sys.argv[1])
