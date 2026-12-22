"""Plot-ready absolute effects on a common scale for keeping or removing connections."""
import numpy as np

from study import MODELS, arrays, load, rows, verify
from resample import Bootstrap, bounds
from export import write
from verify import same


def table():
    labels = verify("ablation")
    result = verify("sparse")["results"]
    data = arrays("ablation.npz")
    boot = Bootstrap([r["cluster"] for r in rows("reserve-index")])
    out = []
    for model in MODELS:
        c = data[model+"_c"]
        full = abs(c-data[model+"_reference"][:, labels["truth"].index("successor")])
        total = boot.totals(full)
        for k in (1, 4, 8, 16, 32, 64):
            for case in ("keep", "remove"):
                name = case+"_"+str(k)
                score = data[model+"_causal"][:, labels["masks"].index(name), labels["read"].index("successor")]
                size = abs(c-score)
                ratio = size.sum()/full.sum()
                ci = bounds(boot.totals(size)/total)
                prior = result[model]["actual"]["successor"]["methods"][name]
                same(ratio, prior["remaining"])
                if case == "remove":
                    same(ci, prior["remaining_ci"])
                out.append(dict(model=model, connections=k, intervention=case, rows=len(c), stems=boot.k,
                                mean_absolute_effect=size.mean(), unmodified=full.mean(),
                                share=ratio, lower=ci[0], upper=ci[1]))
    return out


if __name__ == "__main__":
    write("budgets.csv", table())
