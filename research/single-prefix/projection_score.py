"""Paired comparisons of the causal projection and orthogonal remainder."""
import numpy as np

from study import MODELS, SAMPLES, SEED, arrays, finish, load, rows, start, verify
from score import mean
from resample import B, Bootstrap, bounds, delta

FILES = ["resample.py", "score.py", "projection-plan.md", "projection_score.py", "test-index.json",
         *(k+e for k in ("projected", "judge", "given") for e in (".json", ".npz"))]


def analyze(s, c, target, proj, label, boot):
    y = s*(c-target)
    result = dict(mean=mean(y), absolute=mean(abs(y)), methods={})
    loss = {}
    for j, k in enumerate(label["methods"]):
        par, rem = (s[:, None]*(c[:, None]-proj[:, j])).T
        diff = abs(y-par)
        loss[k] = diff
        ratio, rel, left = mean(par)/mean(y), mean(diff)/mean(abs(y)), mean(abs(rem))/mean(abs(y))
        t, a, p, e, r = boot.totals(np.column_stack((y, abs(y), par, diff, abs(rem)))).T
        result["methods"][k] = dict(retention=ratio, relative=rel, remaining=left,
            retention_ci=bounds(p/t), relative_ci=bounds(e/a), remaining_ci=bounds(r/a),
            remainder_mean=mean(rem), interaction=mean(y-par-rem),
            passed=bool(mean(y) > .5 and .8 <= ratio <= 1.2 and rel <= .25 and left <= .35))
    result["live_vs_static"] = delta(boot, loss, "live", ["static"], s)
    return result


def compute(verbose=True):
    label = load("projected.json")
    truth = load("judge.json")["truth"]
    data, orig = arrays("projected.npz"), arrays("judge.npz")
    index = rows("test-index")
    out = {}
    for sample in SAMPLES:
        ix = np.array([i for i, r in enumerate(index) if r["split"] == sample])
        subset = [index[i] for i in ix]
        bs = Bootstrap([r["cluster"] for r in subset])
        s = np.array([1-2*r["labels"][r["subject"]] for r in subset])
        out[sample] = {}
        for m in MODELS:
            c = orig[m+"_c"][ix]
            out[sample][m] = {}
            for j, name in enumerate(label["endpoints"]):
                v = data[m+"_score"][ix, :, :, j]
                target = orig[m+"_reference"][ix, truth.index(name)]
                d = analyze(s, c, target, v, label, bs)
                out[sample][m][name] = d
                if verbose:
                    print(sample, m, name, {k: (round(r["retention"], 3), round(r["relative"], 3),
                        round(r["remaining"], 3), r["passed"]) for k, r in d["methods"].items() if k != "frozen"})
    return out


if __name__ == "__main__":
    info, t = start("projection-results", FILES)
    verify("judge")
    verify("projected")
    finish("projection-results", info, t, results=compute(), seed=SEED, replicates=B)
