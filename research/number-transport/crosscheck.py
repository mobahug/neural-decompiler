"""A second path from arrays to headline estimates. Only standard library and NumPy.

Rebuild signed effects by explicit paired row indices. Calculate the source
allocation with factorial weights and bootstrap intervals with resampled
indices instead of multiplicity matrices. No project imports.
"""
from pathlib import Path
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def rows(name):
    with np.load(HERE/(name+".npz"), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def eq(actual, recorded):
    np.testing.assert_allclose(actual, recorded, rtol=1e-10, atol=1e-10)


def resample(n, stratified=False):
    rng = np.random.default_rng(20261222)
    idx = rng.integers(16 if stratified else n, size=(10000, n))
    if stratified:
        idx[:, 16:] += 16
    return idx


def bounds(a):
    return np.percentile(a, [2.5, 97.5])


def compare(matrix, expected, stratified=False):
    ix = resample(len(matrix), stratified)
    boot = matrix[ix].mean(1)
    eq(bounds(boot[:, 1:].min(1)-boot[:, 0]), expected["advantage_ci"])
    e = matrix.mean(0)
    eq(1-e[0]/min(e[1:]), expected["improvement"])


def primary():
    res = read("results")["estimates"]["all"]
    win = read("window-results")["estimates"]["all"]
    main, obs, w = rows("measured"), rows("forecast"), rows("window-edits")
    prog = read("forecast")
    cols = [read("measured")["measured"].index(k) for k in prog["scored"]]
    methods = prog["methods"][:-1]
    names = ("N1s", "N1l", "N2s", "N2l", "W1s", "W1l", "W2s", "W2l")
    full, src, two, estimate = [], [], [], []
    for g in names:
        y = main[g+"_edits"]
        c = main[g+"_c"]
        f, e = [], []
        for i in range(len(c)):
            other = i ^ (1 if g[1] == "1" else 2)
            sign = 1 if other > i else -1
            f.append(sign*(c[i]-c[other]))
            e.append(sign*(c[i]-y[i]))
            two.append(sign*(c[i]-w[g][i, 1]))
        f, e = np.array(f), np.array(e)
        full.append(f)
        a = np.zeros((len(f), 4))
        for bit in (1, 2, 4, 8):
            for m in range(16):
                if m & bit:
                    continue
                weight = 1/(4*math.comb(3, m.bit_count()))
                a[:, bit.bit_length()-1] += weight*(e[:, m+bit]-e[:, m])
        src.append(a)
        estimate.append(np.abs(obs[g+"_predictions"][:, :, :-1]-e[:, cols, None]).mean(1))
    by_family = np.asarray(estimate).reshape(8, 40, 24, len(methods)).mean((0, 2))
    eq(by_family.mean(0), [res["forecast"]["mae"][k] for k in methods])
    compare(by_family, res["forecast"])
    f = np.asarray(full).reshape(8, 40, 24).mean((0, 2))
    vals = np.asarray(src).reshape(8, 40, 24, 4).mean((0, 2))
    ix = resample(40)
    for k, v in zip(("subject", "interior", "last_noun", "gap"), vals.T, strict=True):
        eq(v.mean()/f.mean(), res[k]["share"])
        eq(bounds(v[ix].sum(1)/f[ix].sum(1)), res[k]["ci"])
    eq(np.mean(two)/f.mean(), win["paths"]["SJ"]["share"])
    print("All 7680 full changes, four factorial shares, two-position share and forecast comparison agree")


def extended():
    for m in (True, False):
        name = "matched" if m else "solo"
        n = 32 if m else 48
        names = [f"{'M' if m else 'U'}{j}{end}" for j in (1, 2, 3) for end in ("am" if m else "sp")]
        raw = rows("matched-edits" if m else "solo-measure")
        target = read(name+"-results")["estimates"]["all"]
        ordinary = rows(name+"-forecast")
        dev, magnitude = [], []
        for g in names:
            j = int(g[1])-1
            y = raw[g][:, j] if m else raw[g]
            # Distance between edited contrasts is exactly the MAE between
            # their signed changes, without any need to form a donor sign.
            dev.append(np.abs(y-y[:, [0]]))
            # Use the original contrast. The no-op rerun can differ by roundoff.
            magnitude.append(np.abs(y[:, 0]-ordinary[g+"_c"]))
        d = np.asarray(dev).reshape(6, n, 8, -1).mean((0, 2))
        if m:
            compare(d[:, 4:7], target["comparison"], True)
            eq(d[:, 4].mean()/np.mean(magnitude), target["arms"]["gradient"]["relative_mae"])
        else:
            compare(d[:, 1:8], target["single"])
            compare(d[:, 8:11], target["copied"])
            eq(d[:, 4].mean()/np.mean(magnitude), target["arms"]["sum"]["relative_mae"])
        print(name, "absolute distances and paired reselected comparisons agree")


if __name__ == "__main__":
    primary()
    extended()
