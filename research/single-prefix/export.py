"""Readable, anonymized row tables and precomputed comparisons. Requires NumPy only."""
import csv
import io

import numpy as np

from study import HERE, MODELS, SAMPLES, arrays, load, rows
from score import CONDITIONS, TARGETS, METHODS, datasets


def write(name, values):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=values[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in values:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v for k, v in r.items()})
    dest = HERE/name
    buf = f.getvalue().encode()
    if dest.exists():
        if dest.read_bytes() != buf:
            raise ValueError(f"{name} differs")
    else:
        with dest.open("xb") as file:
            file.write(buf)
    print(name, len(values), "rows")


def description(i, r, m):
    return dict(sample=r["split"], row=i, model=m, corpus=r["group"], prefix=r["prefix"],
                cluster=r["cluster"], stem=r["lemma"], number="plural" if r["labels"][r["subject"]] else "singular",
                conflict=int(r["conflict"]), earlier_noun=int(r["subject"] > 0),
                preposition=int(r["immediate_preposition"]) if "immediate_preposition" in r else "",
                next_tag=r.get("immediate_pos", ""), after_the=int(r["after_the"]) if "after_the" in r else "",
                length=r[m]["n"], subject=r[m]["pos"])


def ledger():
    index, data = datasets()
    settings, oracle = load("raw.json"), load("judge.json")
    out = []
    for m in MODELS:
        for i, r in enumerate(index):
            row = description(i, r, m)
            s = 1-2*r["labels"][r["subject"]]
            c = data["judge"][m+"_c"][i]
            row.update(c=c, full=s*(c-data["judge"][m+"_donor"][i]))
            for k, v in zip(oracle["truth"], data["judge"][m+"_reference"][i], strict=True):
                row[k] = s*(c-v)
            for k, choice in zip(settings["picks"], data["raw"][m+"_choices"][i], strict=True):
                row["pick_"+k] = choice
            row["raw_sign"] = data["raw"][m+"_sign"][i]
            for arm in CONDITIONS:
                z = data[arm]
                for k, v in zip(settings["outputs"], z[m+"_edited"][i], strict=True):
                    row[arm+"_"+k] = s*(c-v)
                for j, target in enumerate(TARGETS):
                    for k, v in zip(settings["direct"], z[m+"_direct"][i, j], strict=True):
                        row[arm+"_"+target+"_"+k] = s*(c-v)
            out.append(row)
    return out


def comparisons():
    result = load("score.json")["results"]
    out = []
    for sample in SAMPLES:
        for m in MODELS:
            for arm in CONDITIONS:
                for target in (*TARGETS, "successor"):
                    cell = result[sample][m][arm][target]
                    for method in cell["tests"]:
                        d = cell["methods"][method]
                        tests = (cell["tests"][method] if target != "successor"
                                 else {"static_j": cell["tests"][method]})
                        for name, test in tests.items():
                            out.append(dict(sample=sample, model=m, arm=arm, target=target, method=method,
                                comparison=name, n=result[sample]["rows"], truth=cell["target"],
                                estimate=d["mean"], recovery=d["recovery"], mae=d["mae"], relative=d["relative"],
                                singular=d["by_number"]["singular"]["relative"],
                                plural=d["by_number"]["plural"]["relative"], agreement=d["agreement"],
                                switches=d["switches"]["observed"], hit=d["switches"]["hit"],
                                missed=d["switches"]["missed"], false=d["switches"]["false"], best=test["best"],
                                best_mae=test["loss"], advantage=test["difference"],
                                lower=test["ci"][0], upper=test["ci"][1], reduction=test["reduction"],
                                recovery_pass=int(d["passed"]) if target != "successor" else "",
                                advantage_pass=int(test["passed"]) if target != "successor" else "",
                                successor_pass=int(test["passed"]) if target == "successor" else ""))
    return out


def reserve():
    index = rows("reserve-index")
    pred, ref = arrays("masked.npz"), arrays("ablation.npz")
    labels = load("ablation.json")
    out = []
    for m in MODELS:
        for i, r in enumerate(index):
            row = description(i, r, m)
            s = 1-2*r["labels"][r["subject"]]
            c = ref[m+"_c"][i]
            row.update(c=c, full=s*(c-ref[m+"_donor"][i]))
            for k, v in zip(labels["truth"], ref[m+"_reference"][i], strict=True):
                row[k] = s*(c-v)
            for arm, scores in (("predicted", pred[m+"_pred"]), ("actual", ref[m+"_causal"])):
                for j, name in enumerate(labels["read"]):
                    for k, v in zip(labels["masks"], scores[i, :, j], strict=True):
                        row[arm+"_"+name+"_"+k] = s*(c-v)
            out.append(row)
    return out


def connections():
    data = arrays("ranked.npz")
    out = []
    for m in MODELS:
        z = data[m+"_importance"].mean(0).reshape(3, -1)
        order = data[m+"_order"]
        for rank, h in enumerate(order[0], 1):
            out.append(dict(model=m, layer=h//16, head=h%16, rank=rank, retained=int(rank <= 16),
                            contribution=z[0, h], attention=z[1, h], value_proxy=z[2, h],
                            attention_rank=int(np.where(order[1] == h)[0][0]+1),
                            value_rank=int(np.where(order[2] == h)[0][0]+1)))
    return out


def main():
    write("observations.csv", ledger())
    write("comparisons.csv", comparisons())
    write("reserve.csv", reserve())
    write("connections.csv", connections())


if __name__ == "__main__":
    main()
