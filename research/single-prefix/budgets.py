"""Plot-ready absolute effects on a common scale for keeping or removing connections."""
import numpy as np

from study import MODELS, arrays, load, rows, verify
from resample import Bootstrap, bounds
from export import write
from verify import same


def table(sample="reserve", mode="actual"):
    if (sample, mode) not in (("reserve", "actual"), ("blind", "actual"), ("blind", "blind")):
        raise ValueError((sample, mode))
    main = sample == "reserve"
    labels = verify("ablation" if main else "blind-judge")
    result = verify("sparse" if main else "blind-score")["results"]
    data = arrays("ablation.npz" if main else "blind-judge.npz")
    if mode == "blind":
        verify("blind-predictions")
        forecasts = arrays("blind-predictions.npz")
    boot = Bootstrap([r["cluster"] for r in rows(sample+"-index")])
    out = []
    for model in MODELS:
        c = data[model+"_c"]
        full = abs(c-data[model+"_reference"][:, labels["truth"].index("successor")])
        total = boot.totals(full)
        gated = data[model+"_causal"] if mode == "actual" else forecasts[model+"_gated"]
        record = result[model]["actual"]["successor"] if main else result[model]["successor"][mode]
        for k in (1, 4, 8, 16, 32, 64):
            for case in ("keep", "remove"):
                name = case+"_"+str(k)
                score = gated[:, labels["masks"].index(name), labels["read"].index("successor")]
                size = abs(c-score)
                ratio = size.sum()/full.sum()
                ci = bounds(boot.totals(size)/total)
                prior = record["methods"][name]
                same(ratio, prior["remaining"])
                if case == "remove":
                    same(ci, prior["remaining_ci"])
                out.append(dict(model=model, connections=k, intervention=case, rows=len(c), stems=boot.k,
                                mean_absolute_effect=size.mean(), unmodified=full.mean(),
                                share=ratio, lower=ci[0], upper=ci[1]))
    return out


if __name__ == "__main__":
    write("budgets.csv", table())
    write("blind-budgets.csv", [dict(mode=mode, **r) for mode in ("actual", "blind")
                               for r in table("blind", mode)])
