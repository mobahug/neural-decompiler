"""Paired assessment of proposed and counterfactual S-to-J connections."""
import numpy as np

from study import MODELS, SEED, arrays, finish, load, rows, start, verify
from resample import B, Bootstrap, bounds, delta
from score import mean, recovery

FILES = ["resample.py", "score.py", "edge_score.py", "route-plan.md", "reserve.json", "reserve-index.json",
         *(k+e for k in ("ranked", "masked", "ablation") for e in (".json", ".npz"))]
PLAIN = ("attention", "value_norm", "first_layer", "last_layer", "random")


def assess(c, y, sign, scores, names, boot):
    effect = sign*(c-y)
    absolute = mean(abs(effect))
    estimates = {}
    loss = {}
    for j, k in enumerate(names):
        x = scores[:, j]
        d = recovery(sign, c, y, x, boot if k in ("open", "keep_16", "remove_16", "values", "keys") else None)
        d["remaining"] = mean(abs(c-x))/absolute
        if k.startswith("remove"):
            num, den = boot.totals(np.column_stack((abs(c-x), abs(effect)))).T
            d["remaining_ci"] = bounds(num/den)
        estimates[k] = d
        loss[k] = abs(x-y)
    loss["random"] = np.stack([loss[k] for k in names if k.startswith("random_")]).mean(0)
    advantage = delta(boot, loss, "keep_16", PLAIN, sign)
    sufficient = estimates["keep_16"]
    necessary = estimates["remove_16"]
    active = mean(effect) > .5
    ok = active and (.8 <= sufficient["recovery"] <= 1.2 and sufficient["relative"] <= .35 and
                     max(e["relative"] for e in sufficient["by_number"].values()) <= .50)
    needed = active and necessary["remaining"] <= .35
    return dict(target=mean(effect), absolute=absolute, target_ci=bounds(boot.means(effect)),
                methods=estimates, random_mae=mean(loss["random"]), sufficiency=bool(ok),
                necessity=bool(needed), circuit=bool(needed and ok), advantage=advantage)


def compute(verbose=True):
    index = rows("reserve-index")
    boot = Bootstrap([r["cluster"] for r in index])
    s = np.array([1-2*r["labels"][r["subject"]] for r in index])
    pred, target = arrays("masked.npz"), arrays("ablation.npz")
    labels = load("ablation.json")
    out = {}
    for m in MODELS:
        c = target[m+"_c"]
        np.testing.assert_array_equal(pred[m+"_sign"], s)
        ref = target[m+"_reference"]
        out[m] = {}
        for arm, scores in (("predicted", pred[m+"_pred"]), ("actual", target[m+"_causal"])):
            cells = {}
            for j, endpoint in enumerate(labels["read"]):
                y = ref[:, labels["truth"].index(endpoint)]
                cells[endpoint] = assess(c, y, s, scores[:, :, j], labels["masks"], boot)
            out[m][arm] = cells
            if verbose:
                d = cells["successor"]
                a = d["methods"]
                print(m, arm, "J", round(d["target"], 3),
                      "relative", {k: round(a[k]["relative"], 3)
                                   for k in ("open", "keep_16", "values", "keys", "attention", "value_norm")},
                      "remaining", round(a["remove_16"]["remaining"], 3),
                      "advantage", round(d["advantage"]["reduction"], 3), "circuit", d["circuit"])
        out[m]["circuit"] = all(out[m][arm]["successor"]["circuit"] for arm in ("predicted", "actual"))
    return out


if __name__ == "__main__":
    info, t = start("sparse", FILES)
    for k in ("ablation", "masked", "ranked"):
        verify(k)
    finish("sparse", info, t, results=compute(), seed=SEED, replicates=B)
