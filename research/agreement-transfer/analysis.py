"""Reproduce the fixed analysis offline with NumPy and the saved measurements."""
import sys

import numpy as np

from forecast import BASELINES, METHODS, PRIMARY, names, observed, predict
from stimuli import HERE, digest, load, save

GROUPS = ("L", "P", "R")
CONTROLS = ("top", "attention", "dla", "greedy")
BOTH = "P+R"
DOMINANT = "L13.H10+L22.H11"
SLICES = {"all": [0, 1, 2, 3], "conflict": [1, 2], "match": [0, 3], "install": [0, 2], "block": [1, 3]}
DRAWS = np.random.Generator(np.random.PCG64(20261222)).integers(60, size=(10000, 60))
COUNTS = np.array([np.bincount(d, minlength=60) for d in DRAWS])/60


def average(a):
    """Mean over all dimensions except independent lexical families."""
    return np.asarray(a).reshape(60, -1).mean(1)


def interval(a):
    return [float(x) for x in np.percentile(a, [2.5, 97.5], method="linear")]


def summary(a):
    values = average(a)
    return {"mean": float(values.mean()), "ci": interval(COUNTS @ values),
            "max_individual": float(np.max(a))}


def competition(loss, target, controls):
    """Input shape per method [family, template, recipient cell, ...]."""
    output = {}
    for part, cols in SLICES.items():
        by_family = {m: average(a[:, :, cols]) for m, a in loss.items()}
        means = {m: float(v.mean()) for m, v in by_family.items()}
        best = min(controls, key=lambda x: (means[x], x))
        gain = means[best]-means[target]
        trials = np.column_stack([by_family[m] for m in controls])-by_family[target][:, None]
        boot = (COUNTS @ trials).min(1)
        output[part] = {"mae": means, "best": best, "saved": gain, "ci_saved": interval(boot),
                        "relative_reduction": gain/means[best] if means[best] else None}
    return output


def carry(c, edited):
    plain = np.asarray(c).reshape(-1, 2)
    full = plain[:, 0]-plain[:, 1]
    good = full >= 1
    e = np.asarray(edited).reshape(-1, 2)
    ins, blk = [np.full(len(full), -np.inf) for _ in range(2)]
    ins[good] = (plain[good, 0]-e[good, 0])/full[good]
    blk[good] = (e[good, 1]-plain[good, 1])/full[good]
    rec = (ins+blk)/2
    med, mi, mb = (float(np.median(v)) for v in (rec, ins, blk))
    count = int((rec >= .5).sum())
    donor = plain[:, ::-1]
    result = {"n": len(full), "strong": int(good.sum()), "count": count,
              "mae_to_donor": float(np.abs(e-donor).mean()),
              "edited_favors_donor_grammar": int(((e*[-1, 1]) > 0).sum()),
              "carries_numerically": bool(good.sum() >= 100 and med >= .60 and count >= 90 and min(mi, mb) >= .50)}
    for label, value in zip(("recovery", "install", "block"), (med, mi, mb)):
        result[label] = value if np.isfinite(value) else None
    return result


def selection(freeze, ordinary, actual):
    stats = {}
    errors, third = {}, {}
    for group in GROUPS:
        c = np.array(ordinary[group]["inputs"]["c"]).reshape(60, 4)
        donor = c[:, [1, 0, 3, 2]]
        scores = {m: np.asarray(actual[group]["+".join(arm)]).reshape(60, 4)
                  for m, arm in freeze["sets"].items()}
        stats[group] = {m: carry(c, v) for m, v in scores.items()}
        for entry in stats[group].values():
            entry["carries"] = bool(ordinary[group]["measures"]["passes"] and entry["carries_numerically"])
        errors[group] = {m: np.abs(scores[m]-donor) for m in ("md2", *CONTROLS)}
        third[group] = np.abs(scores["md2"]-scores["top_2"])
    diffs = {s: summary(a) for s, a in third.items()}
    diffs[BOTH] = summary(np.stack([third["P"], third["R"]], axis=1))
    diffs["small"] = diffs[BOTH]["ci"][1] < .1
    match = {}
    for name, groups in subsets():
        losses = {m: np.stack([errors[g][m] for g in groups], axis=1) for m in errors["P"]}
        match[name] = competition(losses, "md2", CONTROLS)
    transfers = {m: all(stats[g][m]["carries"] for g in "PR") for m in freeze["sets"]}
    beats = transfers["md2"] and match[BOTH]["all"]["ci_saved"][0] > 0 and match[BOTH]["conflict"]["saved"] > 0
    return {"by_template": stats, "transfer": transfers, "md2_better": beats,
            "comparison": match, "third_head_impact": diffs}


def subsets():
    return (("L", "L"), ("P", "P"), ("R", "R"), (BOTH, "PR"))


def sign_acc(actual, pred):
    keep = np.abs(actual) >= .10
    count = int(keep.sum())
    success = int(((pred*actual > 0) & keep).sum())
    return {"count": count, "correct": success, "accuracy": success/count if count else None}


def prediction_panel(freeze, ordinary, actual, groups, pairs):
    """Panels [family, template, cell, pair]. Test singles used only for diagnostics."""
    fitted = freeze["params"]
    forecasts = {g: ordinary[g]["predictions"] for g in groups}
    truth = {g: observed(ordinary[g]["inputs"]["c"], actual[g]) for g in groups}

    def tensor(fn):
        return np.stack([np.column_stack([fn(g, p) for p in pairs]).reshape(60, 4, len(pairs))
                         for g in groups], axis=1)

    joint = tensor(lambda g, p: truth[g][p])
    singles = tensor(lambda g, p: sum(truth[g][h] for h in p.split("+")))
    outputs = {m: tensor(lambda g, p: forecasts[g][p][m]) for m in METHODS}
    interaction = joint-singles
    product = outputs[PRIMARY]-outputs["add_signals"]
    median_I = tensor(lambda g, p: np.tile([r["median_I"] for r in fitted["cells"][p]], 60))
    errors = {m: np.abs(joint-pred) for m, pred in outputs.items()}
    result = competition(errors, PRIMARY, BASELINES)
    result["mean_abs_y"] = float(np.abs(joint).mean())
    result["sign_y"] = {m: sign_acc(joint, pred) for m, pred in outputs.items()}
    comparison = {"product": np.abs(interaction-product), "zero": np.abs(interaction),
                  "median_I": np.abs(interaction-median_I)}
    result["interaction"] = {
        "mae": {m: float(v.mean()) for m, v in comparison.items()},
        "signed_mean": float(interaction.mean()), "positive_share": float((interaction > 0).mean()),
        "product_sign": sign_acc(interaction, product),
        "paired_gain_over_zero": summary(comparison["zero"]-comparison["product"]),
        "oracle_sum_mae": float(np.abs(joint-singles).mean()),
    }
    return result


def prediction_pass(results, ordinary):
    pooled = results[BOTH]
    a = pooled["all"]
    e = pooled["interaction"]["mae"]
    tests = {"behavior": all(ordinary[g]["measures"]["passes"] for g in "PR"),
             "pair_magnitude": all(results[g]["mean_abs_y"] >= .50 for g in "PR"),
             "interaction_magnitude": e["zero"] >= .1,
             "twenty_percent": a["relative_reduction"] is not None and a["relative_reduction"] >= .20,
             "positive_lower_bound": a["ci_saved"][0] > 0,
             "conflict_gain": pooled["conflict"]["saved"] > 0,
             "beats_zero_interaction": e["product"] < e["zero"]}
    return {**tests, "win": all(tests.values())}


def analyze(freeze, ordinary, actual):
    named = names(freeze["params"]["heads"])
    pairs = [p for p in named if "+" in p]
    for g in GROUPS:
        if sorted(actual[g]) != freeze["arms"]:
            raise ValueError("arm mismatch")
        if predict(ordinary[g]["inputs"], freeze["params"]) != ordinary[g]["predictions"]:
            raise ValueError("forecast mismatch")
        if not all(len(v) == 240 and np.isfinite(v).all() for v in actual[g].values()):
            raise ValueError("invalid observed results")
    results = {name: prediction_panel(freeze, ordinary, actual, groups, pairs) for name, groups in subsets()}
    dominant = {name: prediction_panel(freeze, ordinary, actual, groups, [DOMINANT]) for name, groups in subsets()}
    solo = {}
    for name, groups in subsets():
        data = {g: observed(ordinary[g]["inputs"]["c"], actual[g]) for g in groups}
        solo[name] = {m: float(np.mean([np.abs(data[g][h]-ordinary[g]["predictions"][h][m])
                                       for g in groups for h in freeze["params"]["heads"]])) for m in METHODS}
    return {"behavior": {g: ordinary[g]["measures"] for g in GROUPS},
            "selection": selection(freeze, ordinary, actual), "prediction": results,
            "decision": prediction_pass(results, ordinary), "dominant_pair": dominant,
            "singleton_mae": solo, "calls": {"test_ordinary": 720, "test_edits": 720*len(freeze["arms"]),
                                            "primary_paired_edits": 480*len(pairs), "test_families": 60}}


def report():
    files = ("lock.json", "predictions.json", "edits.json")
    freeze, ordinary, actual = [load(f) for f in files]
    for source, dependent in [(files[0], ordinary), (files[0], actual), (files[1], actual)]:
        if digest(HERE/source) != dependent["run"]["files"][source]:
            raise ValueError(f"{source} provenance mismatch")
    return {"files": {f: digest(HERE/f) for f in files}, **analyze(freeze, ordinary, actual)}


if __name__ == "__main__":
    result = report()
    save(sys.argv[1], result)
    print("Transfer", result["selection"]["transfer"])
    print("MD-2 superior", result["selection"]["md2_better"])
    print("Forecast", result["decision"])
    print(result["prediction"][BOTH]["all"])
