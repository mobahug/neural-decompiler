"""Independent check from rounded CSV alone, with an alternate cluster calculation."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHYSICAL = ["zero", "only_s", "static", "hybrid"]
DIRECT = ["constant", "regression", "derivative", "reflect"]
EXTRA = DIRECT+["quadratic"]
EDGES = ["attention", "value_norm", "first_layer", "last_layer", "random"]


def read(name):
    with (HERE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def samples(records):
    out = defaultdict(list)
    for r in records:
        out[r["sample"], r["model"]].append(r)
    return out


def column(rows, k):
    return np.array([float(r[k]) for r in rows])


def weights(rows):
    group = defaultdict(list)
    for j, r in enumerate(rows):
        group[r["cluster"]].append(j)
    keys = sorted(group)
    n = len(keys)
    rng = np.random.default_rng(20261224)
    w = np.empty((10000, len(rows)), float)
    inverse = np.array([keys.index(r["cluster"]) for r in rows])
    for j in range(len(w)):
        ix = rng.integers(0, n, size=n)
        w[j] = np.bincount(ix, minlength=n)[inverse]
    return w/w.sum(1, keepdims=True)


def same(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-8, rtol=1e-8)


def compare(loss, boot, names, candidate, controls, record):
    j = names.index(candidate)
    ids = [names.index(k) for k in controls]
    best = loss[:, ids].mean(0)
    expected = loss[:, j].mean()
    same(min(best), record["best_mae"])
    same(expected, record["mae"])
    same(1-expected/min(best), record["reduction"])
    sample = boot[:, ids].min(1)-boot[:, j]
    same(np.quantile(sample, [.025, .975]), [record["lower"], record["upper"]])


def main_checks():
    cells = samples(read("observations.csv"))
    comparisons = samples(read("comparisons.csv"))
    tested = 0
    for key, rows in cells.items():
        w = weights(rows)
        s = np.array([1 if d["number"] == "singular" else -1 for d in rows])
        c = column(rows, "c")
        for arm in ("given", "raw"):
            for target in ("pair", "full", "successor"):
                y = column(rows, target)
                if target == "successor":
                    names = ["static_j", "isolate_j", "live_j", "live_j_v"]
                    alternatives = {"static_j": ["static_j"]}
                else:
                    names = ["frozen", "live", "whole"]+PHYSICAL+EXTRA
                    alternatives = dict(physical=PHYSICAL, score=DIRECT, score_extended=EXTRA,
                        simple=PHYSICAL+EXTRA, unrestricted=["whole"], responsive=["live"], fixed=["frozen"],
                        all_simple=PHYSICAL+EXTRA+["whole"], all_controls=PHYSICAL+EXTRA+["whole", "live"])
                def field(k):
                    if k == "whole":
                        k = "whole_"+target[0]
                    if k in EXTRA:
                        k = target+"_"+k
                    return arm+"_"+k
                x = np.stack([column(rows, field(k)) for k in names], 1)
                loss = abs(y[:, None]-x)
                boot = w@loss
                for d in comparisons[key]:
                    if d["target"] != target or d["arm"] != arm:
                        continue
                    method = d["method"]
                    j = names.index(method)
                    same(y.mean(), d["truth"])
                    same(x[:, j].mean()/y.mean(), d["recovery"])
                    same(loss[:, j].sum()/abs(y).sum(), d["relative"])
                    edited, desired = c-s*x[:, j], c-s*y
                    same((np.sign(edited) == np.sign(desired)).mean(), d["agreement"])
                    hit = (c*edited < 0) & (c*desired < 0)
                    same(hit.sum(), d["hit"])
                    same((c*desired < 0).sum()-hit.sum(), d["missed"])
                    same((c*edited < 0).sum()-hit.sum(), d["false"])
                    compare(loss, boot, names, method, alternatives[d["comparison"]], d)
                    tested += 1
    assert tested == sum(map(len, comparisons.values()))
    print("Verified", tested, "main paired comparisons, including CIs, verb agreement and switch counts.")


def extra_checks():
    cells = samples(read("reserve.csv"))
    result = json.loads((HERE/"sparse.json").read_bytes())["results"]
    tested = 0
    for (_, m), rows in cells.items():
        w = weights(rows)
        for arm in ("predicted", "actual"):
            for target in ("successor", "pair"):
                d = result[m][arm][target]
                names = ["keep_16"]+EDGES
                y = column(rows, target)
                def change(k):
                    return column(rows, arm+"_"+target+"_"+k)
                loss = np.column_stack([abs(change(k)-y) for k in names[:-1]]+
                                       [np.mean([abs(change("random_"+str(j))-y) for j in range(8)], 0)])
                ci = d["advantage"]
                compare(loss, w@loss, names, "keep_16", EDGES, dict(best_mae=ci["loss"], mae=ci["candidate"],
                        lower=ci["ci"][0], upper=ci["ci"][1], reduction=ci["reduction"]))
                same(abs(change("remove_16")).sum()/abs(y).sum(), d["methods"]["remove_16"]["remaining"])
                same(change("keep_16").sum()/y.sum(), d["methods"]["keep_16"]["recovery"])
                tested += 1
    print("Verified", tested, "reserve comparisons, including estimated and actual gates.")


if __name__ == "__main__":
    main_checks()
    extra_checks()
