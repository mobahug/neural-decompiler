"""Evaluate the three-row calculation on previously tested examples."""
import numpy as np

from study import MODELS, SEED, arrays, check, finish, load, rows, start, verify
from score import mean, recovery
from resample import B, Bootstrap, bounds, delta
from search_logic import SAMPLES, STRATEGIES, choose
from shrink import representation
from verify import same

FILES = ["minimal-plan.md", "search_score.py", "search_logic.py", "shortlist.py", "score.py", "resample.py",
         "shrink.py", "small.json", "small.npz", "verbs.json", "difficult-index.json", "test-index.json",
         "verbs-index.json", *(n+e for n in ("searched", "located", "located-judge", "raw", "judge", "lock",
                                              "verbs-raw", "verbs-judge") for e in (".json", ".npz"))]


def part(d, m):
    return {k[len(m)+1:]: v for k, v in d.items() if k.startswith(m+"_")}


def reference(name):
    if name == "stress":
        index = rows("test-index")
        j = np.flatnonzero([r["split"] == name for r in index])
        d = arrays("raw.npz")
        a = {m: {k: v[j] for k, v in part(d, m).items()} for m in MODELS}
        main = arrays("judge.npz")
        t = {m: main[m+"_reference"][j, 3] for m in MODELS}
        return [index[i] for i in j], a, t
    verb = name != "difficult"
    stem = "verbs" if verb else "located"
    index = [r for r in rows(("verbs" if verb else name)+"-index") if r["split"] == name]
    data = arrays(("verbs-raw" if verb else stem)+".npz")
    q = arrays(stem+"-judge.npz")
    key = lambda m: name+"_"+m if verb else m
    return index, {m: part(data, key(m)) for m in MODELS}, {m: q[key(m)+"_reference"][:, 3] for m in MODELS}


def analyze(index, m, d, original, truth, boot):
    checks = dict(ordinary=check(original["c"], d["c"], "ordinary"))
    for name, a in choose(d).items():
        np.testing.assert_array_equal(a, d[name])
    if index[0]["split"] == "difficult":
        np.testing.assert_array_equal(original["options"], d["top"])
        for k, col in (("pair", "forward"), ("reverse", "reverse")):
            checks[k] = check(original[k], np.take_along_axis(d[col], d["top"], axis=1), k)
    else:
        np.testing.assert_array_equal(original["position"], d["top"][:, 0])
        checks["winner"] = check(original["edited"][:, 1], d["edited"][:, 0], "independent three-row edit")
    pos = np.array([r[m]["pos"] for r in index])
    s = np.array([1-2*r["labels"][r["subject"]] for r in index])
    estimates, losses, wrong, methods = {}, {}, {}, {}
    for j, k in enumerate(STRATEGIES):
        estimates[k] = d["edited"][:, j]
        good = d["position"][:, j] == pos
        wrong[k] = 1.-good
        losses[k] = abs(estimates[k]-truth)
        methods[k] = dict(accuracy=mean(good), ci=bounds(boot.means(good)), count=int(good.sum()),
                          pair=recovery(s, d["c"], truth, estimates[k]))
    comparisons = {}
    for k in ("reader", "all", "all_symmetric", "gradient_three", "combined"):
        comparisons[k] = dict(accuracy=delta(boot, wrong, "strongest", [k]),
                              pair=delta(boot, losses, "strongest", [k], s))
    stats = dict(rows=len(index), candidates=int(d["valid"].sum()), checks=checks, methods=methods,
                 top3=mean((d["top"] == pos[:, None]).any(1)), comparisons=comparisons)
    return stats


def compute(verbose=True):
    params, meta = representation()
    for k, v in arrays("small.npz").items():
        np.testing.assert_array_equal(v, params[k])
    same(meta, load("small.json")["parameters"])
    d = arrays("searched.npz")
    result = {}
    for name in SAMPLES:
        index, prior, truth = reference(name)
        boot = Bootstrap([r["cluster"] for r in index])
        result[name] = {}
        for m in MODELS:
            r = analyze(index, m, part(d, name+"_"+m), prior[m], truth[m], boot)
            result[name][m] = r
            if verbose:
                print(name, m, {k: (round(v["accuracy"], 3), round(v["pair"]["mae"], 3))
                                for k, v in r["methods"].items()}, r["checks"])
    return result


if __name__ == "__main__":
    info, t = start("search-results", FILES)
    verify("searched")
    finish("search-results", info, t, results=compute(), seed=SEED, replicates=B)
