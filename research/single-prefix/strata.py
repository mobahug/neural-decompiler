"""Descriptive error analysis added after inspecting the subject choices.

The same rows can belong to several strata. No subgroup is used to
select the procedure or to change the decision gates.
"""
import numpy as np

from study import MODELS, SAMPLES, arrays, emit, load, rows
from score import mean


def groups(index, sel):
    earlier = np.array([r["subject"] > 0 for r in index])
    conflict = np.array([bool(r["conflict"]) for r in index])
    result = dict(all=np.ones(len(index), bool), earlier=earlier, no_earlier=~earlier,
                  conflict=conflict, no_conflict=~conflict, located=sel, missed=~sel)
    if index[0]["split"] != "ud":
        prep = np.array([r["immediate_preposition"] for r in index])
        article = np.array([r["after_the"] for r in index])
        part = np.array([r["immediate_pos"] in ("VBN", "VBG") for r in index])
        result.update(preposition=prep, other=~prep, participle=part, after_the=article, other_previous=~article,
                      earlier_prep=earlier & prep, earlier_other=earlier & ~prep, first_prep=~earlier & prep,
                      first_other=~earlier & ~prep)
    else:
        for name in ("ewt", "gum"):
            result[name] = np.array([r["group"] == name for r in index])
    return result


def summarize(actual, x, y, ids, choice):
    output = load("given.json")["outputs"]
    truth = load("judge.json")["truth"]
    result = {}
    ordinary = actual["c"][ids]
    for name in ("pair", "full"):
        t = actual["donor"][ids] if name == "full" else actual["reference"][ids, truth.index("pair")]
        cell = dict(absolute=mean(abs(ordinary-t)))
        for method in ("frozen", "live", "whole_f"):
            given = abs(y["edited"][ids, output.index(method)]-t)
            raw = abs(x["edited"][ids, output.index(method)]-t)
            err = mean(raw)
            cell[method] = dict(raw=err, given=mean(given), difference=err-mean(given),
                                error_on_missed=float(raw[~choice[ids]].sum()/raw.sum()))
        result[name] = cell
    return result


def compute():
    index = rows("test-index")
    raw, given, judge = [arrays(k+".npz") for k in ("raw", "given", "judge")]
    summary = {}
    for sample in SAMPLES:
        which = np.array([i for i, r in enumerate(index) if r["split"] == sample])
        subset = [index[i] for i in which]
        row = {}
        for m in MODELS:
            def data(d):
                return {k[len(m)+1:]: v[which] for k, v in d.items() if k.startswith(m+"_")}
            x, y, a = data(raw), data(given), data(judge)
            distance = x["position"]-y["position"]
            hit = distance == 0
            same_number = x["sign"] == y["sign"]
            d = {}
            for name, ids in groups(subset, hit).items():
                if ids.sum() == 0:
                    continue
                d[name] = dict(n=int(ids.sum()), right=int(hit[ids].sum()), accuracy=mean(hit[ids]),
                               preceding=int((distance[ids] == -1).sum()), same_number=mean(same_number[ids]),
                               **summarize(a, x, y, ids, hit))
            row[m] = d
        summary[sample] = row
    return summary


if __name__ == "__main__":
    result = compute()
    emit("strata.json", result)
    for k in SAMPLES:
        for m in MODELS:
            a = result[k][m]
            print(k, m, "missed", a["missed"]["n"], "preceding", a["missed"]["preceding"],
                  "live P loss on misses", round(a["all"]["pair"]["live"]["error_on_missed"], 3))
