"""Additional challenge after seeing the primary table.

Give the simpler comparison every physical ablation with the same input,
including frozen attention with key changes. Exclude only the candidate
and its same-method re-scaling. Use the same code on the additional verb
contrasts without selecting new procedures.
"""
import numpy as np

from study import MODELS, SAMPLES, arrays, emit, load, rows
from resample import Bootstrap, delta

TESTS = {"pair": ("live", "live_f_gain"), "full": ("whole_f", "whole_p")}


def evaluate(source):
    prefix = "verbs-" if source == "verbs" else ""
    index = rows("verbs-index" if prefix else "test-index")
    labels = load(prefix+"raw.json")
    data = {k: arrays(prefix+k+".npz") for k in ("raw", "given", "judge")}
    groups = list(load("verbs.json")["samples"]) if prefix else SAMPLES
    result = {}
    for group in groups:
        sub = [r for r in index if r["split"] == group]
        ix = np.arange(len(sub)) if prefix else np.flatnonzero([r["split"] == group for r in index])
        sign = np.array([1-2*r["labels"][r["subject"]] for r in sub])
        boot = Bootstrap([r["cluster"] for r in sub])
        result[group] = {}
        for m in MODELS:
            base = (group+"_" if prefix else "")+m+"_"
            r = result[group][m] = {}
            for mode in ("raw", "given"):
                physical = data[mode][base+"edited"][ix]
                score_only = data[mode][base+"direct"][ix]
                r[mode] = {}
                for j, (target, (candidate, duplicate)) in enumerate(TESTS.items()):
                    y = (data["judge"][base+"reference"][ix, 3] if target == "pair" else
                         data["judge"][base+"donor"][ix])
                    losses = {k: abs(physical[:, i]-y) for i, k in enumerate(labels["outputs"]) if k != duplicate}
                    losses.update({k: abs(score_only[:, j, i]-y) for i, k in enumerate(labels["direct"])})
                    all_other = [k for k in losses if k != candidate]
                    r[mode][target] = delta(boot, losses, candidate, all_other, sign)
                r[mode]["frozen_vs_mean_edge"] = delta(boot, {
                    k: abs(physical[:, labels["outputs"].index(k)]-data["judge"][base+"reference"][ix, 3])
                    for k in ("frozen", "mean_edge")}, "frozen", ["mean_edge"], sign)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbs", action="store_true")
    args = parser.parse_args()
    result = evaluate("verbs" if args.verbs else "main")
    emit(("verbs-" if args.verbs else "")+"challenge.json", result)
    for k, models in result.items():
        for m, r in models.items():
            for j in ("raw", "given"):
                print(k, m, j, {t: (d["best"], round(d["reduction"], 4), d["passed"]) for t, d in r[j].items()})
