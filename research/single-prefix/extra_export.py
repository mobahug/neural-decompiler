"""Readable numeric evidence for the three diagnostic extensions."""
import numpy as np

from study import MODELS, arrays, load, rows
from export import description, write
from verify import sub


def verbs():
    labels = load("verbs-raw.json")
    ref = load("verbs-judge.json")
    index = rows("verbs-index")
    d = {k: arrays("verbs-"+k+".npz") for k in ("raw", "given", "judge")}
    out = []
    for family in load("verbs.json")["samples"]:
        subset = [r for r in index if r["split"] == family]
        for m in MODELS:
            a = {k: sub(v, family+"_"+m) for k, v in d.items()}
            for i, r in enumerate(subset):
                row = description(i, r, m)
                s = 1-2*r["labels"][r["subject"]]
                c = a["judge"]["c"][i]
                row.update(new_stem=int(r["new_stem"]), c=c, full=s*(c-a["judge"]["donor"][i]))
                for k, val in zip(ref["truth"], a["judge"]["reference"][i], strict=True):
                    row[k] = s*(c-val)
                for k, val in zip(labels["picks"], a["raw"]["choices"][i], strict=True):
                    row["pick_"+k] = val
                row["literal_position"] = a["raw"]["literal_position"][i]
                for k, val in zip(labels["literal"], a["raw"]["literal"][i], strict=True):
                    row["literal_"+k] = s*(c-val)
                for mode in ("raw", "given"):
                    for k, val in zip(labels["outputs"], a[mode]["edited"][i], strict=True):
                        row[mode+"_"+k] = s*(c-val)
                    for j, goal in enumerate(("pair", "full")):
                        for k, val in zip(labels["direct"], a[mode]["direct"][i, j], strict=True):
                            row[mode+"_"+goal+"_"+k] = s*(c-val)
                for mode in ("given", "judge"):
                    for k, val in zip(ref["masks"], a[mode]["gated"][i, :, 0], strict=True):
                        row[mode+"_successor_"+k] = s*(c-val)
                out.append(row)
    return out


def difficult():
    labels = load("located.json")
    index = rows("difficult-index")
    d, q = arrays("located.npz"), arrays("located-judge.npz")
    out = []
    for m in MODELS:
        p = sub(d, m)
        for i, r in enumerate(index):
            row = description(i, r, m)
            s = 1-2*r["labels"][r["subject"]]
            c = p["c"][i]
            row.update(c=c, pair=s*(c-q[m+"_reference"][i, 3]), full=s*(c-q[m+"_donor"][i]))
            for k, v in zip(labels["selectors"], p["ordinary_choices"][i], strict=True):
                row["pick_"+k] = v
            for j in range(3):
                for k in ("options", "reader", "sign", "gradient", "pair", "reverse", "whole"):
                    v = p[k][i, j]
                    row[k+"_"+str(j)] = s*(c-v) if k in ("pair", "reverse", "whole") else v
            for k, rank in zip(labels["methods"], p["rank"][i], strict=True):
                row["choice_"+k] = p["options"][i, rank]
                row["pair_"+k] = s*(c-p["pair"][i, rank])
                row["full_"+k] = s*(c-p["whole"][i, rank])
            out.append(row)
    return out


def projections():
    labels = load("projected.json")
    index = rows("test-index")
    pred, target = arrays("projected.npz"), arrays("judge.npz")
    out = []
    for m in MODELS:
        for i, r in enumerate(index):
            row = description(i, r, m)
            s = 1-2*r["labels"][r["subject"]]
            c = row["c"] = target[m+"_c"][i]
            for j, name in enumerate(labels["endpoints"]):
                row[name] = s*(c-target[m+"_reference"][i, 4+j])
                for k, method in enumerate(labels["methods"]):
                    for g, part in enumerate(labels["parts"]):
                        row["_".join((name, method, part))] = s*(c-pred[m+"_score"][i, k, g, j])
            for k, method in enumerate(labels["methods"]):
                for j, pos in enumerate(("S", "J")):
                    row["coefficient_"+method+"_"+pos] = pred[m+"_beta"][i, k, j]
            out.append(row)
    return out


if __name__ == "__main__":
    write("verbs.csv", verbs())
    write("difficult.csv", difficult())
    write("projections.csv", projections())
