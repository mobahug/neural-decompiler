"""Paired inference on each previously untrained verb contrast."""
import numpy as np

from study import MODELS, SEED, arrays, finish, load, rows, start, verify
from score import CONDITIONS, TARGETS, compare, mean, recovery, roles, successor
from resample import B, Bootstrap, bounds

FILES = ["resample.py", "score.py", "verb_score.py", "verbs-plan.md", "verbs-index.json", "verbs.json",
         *(k+e for k in ("verbs-raw", "verbs-given", "verbs-judge") for e in (".json", ".npz"))]


def gates(sign, c, y, z, names, boot):
    result = {}
    actual = sign*(c-y)
    for i, k in enumerate(names):
        x = z[:, i, 0]
        cell = recovery(sign, c, y, x, boot)
        cell["remaining"] = mean(abs(c-x))/mean(abs(actual))
        num, den = boot.totals(np.column_stack((abs(c-x), abs(actual)))).T
        cell["remaining_ci"] = bounds(num/den)
        result[k] = cell
    keep, remove = result["keep_16"], result["remove_16"]
    enough = (mean(actual) > .5 and .8 <= keep["recovery"] <= 1.2 and keep["relative"] <= .35
              and max(v["relative"] for v in keep["by_number"].values()) <= .50)
    necessary = mean(actual) > .5 and remove["remaining"] <= .35
    return dict(methods=result, sufficiency=bool(enough), necessity=bool(necessary), circuit=bool(enough and necessary))


def measure(m, ix, a, boot, settings, labels):
    sign = np.array([1-2*r["labels"][r["subject"]] for r in ix])
    subject = np.array([r[m]["pos"] for r in ix])
    raw, given, ref = a["raw"], a["given"], a["judge"]
    np.testing.assert_array_equal(given["position"], subject)
    np.testing.assert_array_equal(given["sign"], sign)
    np.testing.assert_array_equal(raw["choices"], given["choices"])
    c = ref["c"]
    truth = {k: ref["reference"][:, j] for j, k in enumerate(labels["truth"])}
    truth["full"] = ref["donor"]
    f = sign*(c-truth["full"])
    acc = [mean(c[sign == t]*t > 0) for t in (1, -1)]
    ok = mean(acc) >= .7 and mean(f) > 1 and mean(f > 0) >= .75
    observed = dict(singular=acc[0], plural=acc[1], balanced=mean(acc), full=mean(f),
                    positive=mean(f > 0), passed=bool(ok))
    groups = dict(observed=observed, role=roles(raw, settings["picks"], subject, sign, boot),
                  literal_accuracy=mean(raw["literal_position"] == subject),
                  same_source=mean(raw["literal_position"] == raw["position"]))
    for label in CONDITIONS:
        groups[label] = {target: compare(sign, c, truth, a[label], settings["outputs"],
                                         settings["direct"], target, boot) for target in TARGETS}
        groups[label]["successor"] = successor(sign, c, truth, a[label], settings["outputs"], boot)
    groups["literal"] = {k: {op: recovery(sign, c, truth[k], raw["literal"][:, j], boot)
                             for j, op in enumerate(settings["literal"])} for k in TARGETS}
    for label, src in (("predicted", given), ("actual", ref)):
        groups[label] = gates(sign, c, truth["successor"], src["gated"], labels["masks"], boot)
    return groups


def compute(verbose=True):
    settings = load("verbs-raw.json")
    labels = load("verbs-judge.json")
    index = rows("verbs-index")
    data = {k: arrays("verbs-"+k+".npz") for k in ("raw", "given", "judge")}
    out = {}
    for family in load("verbs.json")["samples"]:
        ix = [r for r in index if r["split"] == family]
        boot = Bootstrap([r["cluster"] for r in ix])
        out[family] = dict(rows=len(ix), clusters=boot.k)
        for m in MODELS:
            prefix = family+"_"+m+"_"
            sub = {k: {n[len(prefix):]: v for n, v in d.items() if n.startswith(prefix)} for k, d in data.items()}
            d = measure(m, ix, sub, boot, settings, labels)
            out[family][m] = d
            if verbose:
                print(family, m, "accuracy", round(d["observed"]["balanced"], 3),
                      "reader", round(d["role"]["accuracy"]["reader"], 3), "literal", round(d["literal_accuracy"], 3))
                for arm in CONDITIONS:
                    for k in TARGETS:
                        print(arm, k, "relative error", {v: round(d[arm][k]["methods"][v]["relative"], 3)
                                                        for v in ("frozen", "live", "whole")})
    return out


if __name__ == "__main__":
    info, t = start("verbs-score", FILES)
    for name in ("verbs-raw", "verbs-given", "verbs-judge"):
        verify(name)
    finish("verbs-score", info, t, results=compute(), seed=SEED, replicates=B)
