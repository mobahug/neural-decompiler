"""Separate full-sequence NumPy two-position calculation including per-row choices."""
import sys
import time

import numpy as np

from contracts import (DEV, HERE, TEST, TOL, finish, groups, load_npz, start, validate, write_npz)
from reference import get_model, ref
from window_defs import ARMS

FILES = ["reference.py", "window_reference.py", "window-forecast.json", "window-edits.json",
         "window_defs.py", "../position-followup/model.py", "../position-followup/inputs.py"]


def specified(g, choice, arm, layer):
    sel = np.zeros((8, 16, g["length"], 1), dtype=bool)
    s = g["positions"][g["controller"]]
    j = s+1
    earlier = list(range(g["length"]-1))
    other = [i for i in earlier if i not in (s, j)]
    if arm == "blind":
        for i, index in enumerate(choice):
            left = g["positions"][index]
            sel[i, :, left:min(left+2, len(earlier))] = True
    elif arm.startswith("head"):
        if layer == 10:
            subset = {"head": earlier, "headS": [s], "headJ": [j],
                      "headSJ": [s, j], "headRest": other}[arm]
            sel[:, 1, subset] = True
    else:
        subset = {"J": [j], "SJ": [s, j], "rest": other,
                  "exceptJ": [i for i in earlier if i != j], "skip": [s, s+2]}[arm]
        sel[:, :, subset] = True
    return sel


def run(net, g, choice):
    ids = np.asarray(g["tokens"][:8])
    b, t = ids.shape
    x = np.tile(net.embed[ids].astype(np.float32), (1+len(ARMS), 1, 1))
    pos = np.broadcast_to(np.arange(t), x.shape[:2])
    causal = np.tri(t, dtype=bool)
    donor = np.arange(b) ^ (2 ** g["controller"])
    for layer, w in enumerate(net.layers):
        q, k, v = [a.transpose(0, 2, 1, 3) for a in ref.projections(x, w, pos)]
        a = ref.attention_weights(q@k.swapaxes(-1, -2), causal)
        z = (a@v).transpose(0, 2, 1, 3)
        if layer == 10:
            observed = a[:b, 1, -1].copy()
            heads = z[:b, -1, 1].copy()
        for i, arm in enumerate(ARMS, 1):
            sl = slice(i*b, (i+1)*b)
            take = specified(g, choice, arm, layer)
            newkeys = np.where(take, k[donor], k[sl])
            newvalues = np.where(take, v[donor], v[sl])
            logits = q[sl, :, -1:]@newkeys.swapaxes(-1, -2)
            a_last = ref.attention_weights(logits, causal[-1:])
            z[sl, -1] = (a_last@newvalues)[:, :, 0]
        x = ref.finish(x, w, z)
    return dict(c=net.contrast(x[:, -1]).reshape(len(ARMS)+1, b).T, one=observed, z=heads)


def expected(g, pred, raw):
    return dict(c=np.column_stack([pred[g+"_c"][:8], raw[g][:8]]),
                one=pred[g+"_one"][:8], z=pred[g+"_z"][:8])


def main(path):
    info, t = start(["window-check.npz", "window-check.json"], FILES)
    validate("window-forecast.json")
    validate("window-edits.json")
    pred, raw = load_npz("window-forecast.npz"), load_npz("window-edits.npz")
    net, grps, results, errors = get_model(path), groups(), {}, {}
    for g in DEV + TEST:
        truth = expected(g, pred, raw)
        output = run(net, grps[g], pred[g+"_choice"][:8, 0])
        results.update({g+"_"+k: v for k, v in output.items()})
        errors[g] = {k: float(np.abs(truth[k]-v).max()) for k, v in output.items()}
        print(g, errors[g], round(time.monotonic()-t, 1))
    maximum = max(d["c"] for d in errors.values())
    write_npz("window-check.npz", results)
    finish(info, t, "window-check.json", ["window-check.npz"], checks=errors,
           n=(len(DEV)+len(TEST))*8*(len(ARMS)+1), maximum=maximum, passed=maximum <= TOL)
    if not maximum <= TOL:
        raise SystemExit("Full sequence check failed")


if __name__ == "__main__":
    main(sys.argv[1])
