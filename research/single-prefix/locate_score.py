"""Test the three-candidate procedure against other subject choices."""
import numpy as np

from study import MODELS, SEED, arrays, finish, load, rows, start, verify
from score import mean, recovery
from resample import B, Bootstrap, bounds, delta
from shortlist import PICKS, choose

FILES = ["resample.py", "score.py", "shortlist.py", "locate_score.py", "locate-plan.md", "difficult-index.json",
         *(k+e for k in ("located", "located-judge") for e in (".json", ".npz"))]


def analyze(m, p, ref, index, boot):
    labels = load("located.json")
    s = np.array([1-2*r["labels"][r["subject"]] for r in index])
    pos = np.array([r[m]["pos"] for r in index])
    c = ref["c"]
    ranks = choose(p)
    np.testing.assert_array_equal(ranks, p["rank"])
    loc = np.take_along_axis(p["options"], ranks, axis=1)
    np.testing.assert_array_equal(loc, p["position"])
    np.testing.assert_array_equal(loc[:, 0], p["ordinary_choices"][:, 0])
    available = (p["options"] == pos[:, None]).any(1)
    correct = {k: loc[:, j] == pos for j, k in enumerate(PICKS)}
    for j, k in enumerate(labels["selectors"]):
        correct[k] = p["ordinary_choices"][:, j] == pos
    loss = {k: 1.-v for k, v in correct.items()}
    cheap = [*labels["selectors"], "margin", "gradient_sum"]
    original = delta(boot, loss, "causal", ["reader"])
    comp = delta(boot, loss, "causal", cheap)
    accuracy = {k: mean(v) for k, v in correct.items()}
    ci = {k: bounds(boot.means(v)) for k, v in correct.items()}
    good = accuracy["causal"] >= .9 and original["ci"][0] > 0 and comp["ci"][0] > 0
    number = {g: {k: mean(v[s == a]) for k, v in correct.items()} for g, a in (("singular", 1), ("plural", -1))}
    result = dict(n=len(pos), shortlist_recall=mean(available), accuracy=accuracy, ci=ci, by_number=number,
                  passed=bool(good), original=original, cheaper=comp,
                  corrected=int((correct["causal"] & ~correct["reader"]).sum()),
                  spoiled=int((~correct["causal"] & correct["reader"]).sum()))
    for kind in ("pair", "full"):
        y = ref["reference"][:, 3] if kind == "pair" else ref["donor"]
        result[kind] = dict(target=mean(s*(c-y)), methods={})
        effects = p["pair" if kind == "pair" else "whole"]
        estimates = np.take_along_axis(effects, ranks, axis=1)
        losses = {}
        for j, k in enumerate(PICKS):
            losses[k] = abs(estimates[:, j]-y)
            result[kind]["methods"][k] = recovery(s, c, y, estimates[:, j], boot)
        result[kind]["original"] = delta(boot, losses, "causal", ["reader"], s)
        result[kind]["best_other"] = delta(boot, losses, "causal", [k for k in PICKS if k != "causal"], s)
    result["practical"] = bool(good and result["pair"]["original"]["passed"])
    return result


def compute(verbose=True):
    index = rows("difficult-index")
    boot = Bootstrap([r["cluster"] for r in index])
    pred, truth = arrays("located.npz"), arrays("located-judge.npz")
    out = {}
    for m in MODELS:
        def sub(d):
            return {k[len(m)+1:]: v for k, v in d.items() if k.startswith(m+"_")}
        r = out[m] = analyze(m, sub(pred), sub(truth), index, boot)
        if verbose:
            print(m, "top 3", r["shortlist_recall"], "accuracy", {k: round(r["accuracy"][k], 3) for k in PICKS})
            print("pair", r["pair"]["original"], "full", r["full"]["original"], "pass", r["practical"])
    return out


if __name__ == "__main__":
    info, t = start("located-score", FILES)
    verify("located")
    verify("located-judge")
    finish("located-score", info, t, results=compute(), seed=SEED, replicates=B)
