"""Audit live edges with a separate full-sequence NumPy reader.

There is no final-token cache, torch, batched-variant self broadcast, head
shortcut or production mask construction. The first 8 examples per frame
exercise both directions and all number combinations.
"""
import sys
import time

import numpy as np

from contracts import (BAND, DEV, H, HERE, KEYVAL, L, PRIMARY, SOURCE, TEST, TOL, WEIGHTS,
                       columns, digest, finish, groups, load_npz, plans, start, validate, write_npz)

sys.path.append(str(HERE.parent/"position-followup"))
import model as ref  # noqa: E402

FILES = ["reference.py", "model.json", "development.npz", "measured.json", "measured.npz",
         "../position-followup/model.py", "../position-followup/inputs.py"]


def get_model(weights):
    if digest(weights) != WEIGHTS:
        raise ValueError("weights")
    old = ref.nouns
    try:
        ref.nouns = lambda: [(310, 403)]
        return ref.Pythia(weights)
    finally:
        ref.nouns = old


def substitute(g, e, layer):
    a, _, end = g["positions"]
    if g["controller"] == 1:
        a = g["positions"][1]
    src = ([a], range(a+1, end), [end], range(end+1, g["length"]-1))
    take = np.zeros((H, g["length"]), bool)
    if layer in [i for i in range(L) if e.layers & (2**i)]:
        for j, positions in enumerate(src):
            if e.sources & (2**j):
                take[:, list(positions)] = True
        if e.heads is not None:
            for h in range(H):
                if H*layer+h not in e.heads:
                    take[h] = False
    return take[None, :, :, None]


def reference(net, g, edits):
    ids = np.asarray(g["tokens"][:8])
    b, t = ids.shape
    x = np.tile(net.embed[ids].astype(np.float32), (1+len(edits), 1, 1))
    pos = np.broadcast_to(np.arange(t), x.shape[:2])
    causal = np.tri(t, dtype=bool)
    donor = np.arange(b) ^ (2 ** g["controller"])
    for layer, w in enumerate(net.layers):
        q, k, v = [a.transpose(0, 2, 1, 3) for a in ref.projections(x, w, pos)]
        weights = ref.attention_weights(q@k.swapaxes(-1, -2), causal)
        z = (weights@v).transpose(0, 2, 1, 3)
        for i, e in enumerate(edits, 1):
            sl = slice(i*b, (i+1)*b)
            take = substitute(g, e, layer)
            key = np.where(take, k[donor], k[sl]) if "k" in e.kind else k[sl]
            value = np.where(take, v[donor], v[sl]) if "v" in e.kind else v[sl]
            score = q[sl, :, -1:] @ key.swapaxes(-1, -2)
            a = ref.attention_weights(score, causal[-1:])
            z[sl, -1] = (a @ value)[:, :, 0]
        x = ref.finish(x, w, z)
    return net.contrast(x[:, -1]).reshape(len(edits)+1, b).T


def cases(name, lock, raw):
    dev = name in DEV
    all_edits = plans(None if dev else lock["heads"])
    chosen = SOURCE+KEYVAL+BAND
    if not dev:
        chosen += [e for e in all_edits if e.name in (PRIMARY, "bypass")]
    expected = np.column_stack([raw[name+"_c"][:8], raw[name+"_edits"][:8, columns(all_edits, chosen)]])
    if dev:
        # Independently hit the isolated-head shortcut in early, middle and late blocks.
        from contracts import Edit
        sites = [0, 171, 218, 383]
        chosen += [Edit("one"+str(h), heads=(h,)) for h in sites]
        expected = np.column_stack([expected, raw[name+"_single"][:8, sites]])
    return chosen, expected


def main(path):
    info, t = start(["reference.npz", "reference.json"], FILES)
    lock = validate("model.json")
    validate("measured.json")
    dev = load_npz("development.npz")
    test = load_npz("measured.npz")
    net, grps, results, errors = get_model(path), groups(), {}, {}
    for g in DEV + TEST:
        edits, expected = cases(g, lock, dev if g in DEV else test)
        actual = results[g] = reference(net, grps[g], edits)
        err = np.abs(actual-expected)
        errors[g] = dict(n=err.size, maximum=float(err.max()), mean=float(err.mean()),
                         columns=["plain"]+[e.name for e in edits])
        print(g, err.size, err.max(), round(time.monotonic()-t, 1))
    maximum = max(d["maximum"] for d in errors.values())
    write_npz("reference.npz", results)
    finish(info, t, "reference.json", ["reference.npz"], checks=errors,
           n=sum(d["n"] for d in errors.values()), maximum=maximum, passed=maximum <= TOL)
    if not maximum <= TOL:
        raise SystemExit("Full sequence check failed")


if __name__ == "__main__":
    main(sys.argv[1])
