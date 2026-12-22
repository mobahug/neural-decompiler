"""Prespecified comparisons for the complete unaided program."""
import numpy as np

from study import MODELS, SEED, arrays, finish, load, rows, start, verify
from score import mean, recovery
from edge_score import assess
from resample import B, Bootstrap, bounds, delta

FILES = ["blind-plan.md", "blind-index.json", "blind-data.json", "blind_score.py", "resample.py",
         "score.py", "route-plan.md", "edge_score.py", *(k+e for k in ("blind-predictions", "blind-judge")
                                                    for e in (".json", ".npz"))]


def extract(data, m):
    return {k[len(m)+1:]: v for k, v in data.items() if k.startswith(m+"_")}


def analyze(index, m, p, q, meta, labels, boot):
    sign = np.array([1-2*r["labels"][r["subject"]] for r in index])
    pos = np.array([r[m]["pos"] for r in index])
    trial = np.arange(len(pos))
    c = q["c"]
    j = q["reference"][:, labels["truth"].index("successor")]
    y = q["reference"][:, labels["truth"].index("pair")]
    z = q["donor"]
    ctr = {name: p["controls"][:, i] for i, name in enumerate(meta["controls"])}
    location, wrong, pair_loss, full_loss = {}, {}, {}, {}
    for k, name in enumerate(meta["strategies"]):
        chosen = p["choices"][:, k]
        good = chosen == pos
        yp, zp = p["pair"][trial, chosen], p["full"][trial, chosen]
        wrong[name] = 1.-good
        pair_loss[name] = abs(yp-y)
        full_loss[name] = abs(zp-z)
        location[name] = dict(count=int(good.sum()), accuracy=mean(good), ci=bounds(boot.means(good)),
                              sign=mean(p["sign"][trial, chosen] == sign),
                              pair=recovery(sign, c, y, yp, boot), full=recovery(sign, c, z, zp, boot))
    comparisons = {}
    for name in meta["strategies"][1:]:
        comparisons[name] = dict(location=delta(boot, wrong, "all", [name]),
                                 pair=delta(boot, pair_loss, "all", [name], sign),
                                 full=delta(boot, full_loss, "all", [name], sign))

    masks = labels["masks"]
    paths = {}
    for k, scores in (("blind", p["gated"]), ("assisted", q["assisted"]), ("actual", q["causal"])):
        paths[k] = assess(c, j, sign, scores[:, :, 0], masks, boot)
    guess = p["choices"][:, 0]
    keep = p["gated"][:, masks.index("keep_16"), 0]
    err = abs(keep-j)
    path_test = dict(static=recovery(sign, c, j, ctr["static_j"], boot),
                     advantage=delta(boot, dict(keep=err, static=abs(ctr["static_j"]-j)), "keep", ["static"], sign),
                     missed_share=float(err[guess != pos].sum()/err.sum()))
    methods = {k: ctr[k] for k in ("frozen", "frozen_kv", "whole_p")}
    live = p["pair"][trial, guess]
    methods["live"] = live
    pair = dict(methods={k: recovery(sign, c, y, v, boot) for k, v in methods.items()},
                advantage=delta(boot, {k: abs(v-y) for k, v in methods.items()}, "live",
                                ["frozen", "frozen_kv", "whole_p"], sign))
    methods = dict(whole=p["full"][trial, guess], live=live, own=p["full"][trial, p["choices"][:, 1]])
    losses = {k: abs(v-z) for k, v in methods.items()}
    full = dict(methods={k: recovery(sign, c, z, v, boot) for k, v in methods.items()},
                advantage=delta(boot, losses, "whole", ["live", "own"], sign),
                vs_live=delta(boot, losses, "whole", ["live"], sign))
    success = (location["all"]["accuracy"] >= .9 and paths["blind"]["circuit"] and paths["actual"]["circuit"])
    return dict(n=len(index), ordinary_accuracy=mean(sign*c > 0), eligible=int(p["valid"].sum()),
                locations=location, comparisons=comparisons, successor=paths, static=path_test,
                pair=pair, full=full, passed=bool(success))


def compute(verbose=True):
    idx = rows("blind-index")
    boot = Bootstrap([r["cluster"] for r in idx])
    p, q = arrays("blind-predictions.npz"), arrays("blind-judge.npz")
    meta, labels = load("blind-predictions.json"), load("blind-judge.json")
    assert labels["masks"] == meta["masks"] and labels["read"] == meta["read"]
    results = {}
    for m in MODELS:
        a = analyze(idx, m, extract(p, m), extract(q, m), meta, labels, boot)
        results[m] = a
        if verbose:
            print(m, "pass", a["passed"], "locations", {k: r["count"] for k, r in a["locations"].items()})
            for name, d in a["successor"].items():
                stats = d["methods"]
                print(name, "retained, relative error, remaining", stats["keep_16"]["recovery"],
                      stats["keep_16"]["relative"], stats["remove_16"]["remaining"], d["circuit"])
            for name in ("pair", "full"):
                print(name, {k: round(v["mae"], 4) for k, v in a[name]["methods"].items()})
    return dict(results, joint=all(r["passed"] for r in results.values()))


if __name__ == "__main__":
    info, t = start("blind-score", FILES)
    for k in ("blind-predictions", "blind-judge"):
        verify(k)
    finish("blind-score", info, t, results=compute(), seed=SEED, replicates=B)
