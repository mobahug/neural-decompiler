"""Evaluate the two secondary checks without changing the primary decisions."""
import numpy as np

from common import SITES, MODELS, arrays, compact, finish, read, settings, start, verify
from inference import (PRIMARY, Bootstrap, behavior, groups, interventions, locate_table,
                       location_scores, physical, strict_scores)
from proposals import details, location, model_for


def eligible(rows, pred):
    _, sign = details(rows)
    cluster = np.array([r["cluster"] for r in rows])
    kept = []
    for r in rows:
        possible = [j for j in range(len(r["labels"]))
                    if all(r[m]["ends"][j]+2 < r[m]["n"] for m in MODELS)]
        kept.append(possible if len(possible) >= 2 and r["subject"] in possible else [])
    complete = np.array([bool(v) for v in kept])
    atomic = np.array([all(r[m]["width"] == 1 for m in MODELS) for r in rows])
    candidates = {}
    for name in SITES:
        m = model_for(name)
        att = pred[name+"_att"].astype(float)
        avg = pred[m+"_average"].astype(float)
        choices = pred[name+"_choices"].copy()
        for i in np.flatnonzero(complete):
            r, ix = rows[i], np.array(kept[i])
            n = r[m]["n"]
            pos = np.asarray(r[m]["ends"])[ix]
            picks = location(att[i, :n], avg[i, :n], pos)
            if pos[picks[0]] != compact.locate(att[i, :n], pos):
                raise ValueError("rule mismatch")
            choices[i] = ix[list(picks)]
        candidates[name] = (location_scores(rows, m, choices, sign),
                            location_scores(rows, m, pred[name+"_choices"], sign))
    results = {}
    for group in PRIMARY:
        mask = groups(rows)[group] & complete
        res = results[group] = {}
        for label, idx in (("eligible", mask), ("single_token", mask & atomic)):
            bs = Bootstrap(cluster[idx])
            res[label] = {}
            for name, ((a, b, _), (c, d, _)) in candidates.items():
                res[label][name] = dict(restricted=locate_table(a, b, idx, bs),
                                        original=locate_table(c, d, idx, bs))
    return results


def attested(rows, prior, measured):
    ix, sign = details(rows)
    np.testing.assert_array_equal(ix, np.arange(len(rows)))
    cluster = np.array([r["cluster"] for r in rows])
    conflict = np.array([r["conflict"] for r in rows])
    multi = np.array([len(r["labels"]) >= 2 for r in rows])
    all_rows = np.ones(len(rows), bool)
    full_bs, role_bs = Bootstrap(cluster), Bootstrap(cluster[multi])
    ordinary, causal = {}, {}
    for m in MODELS:
        c = prior[m+"_c"]
        ordinary[m+"_all"] = behavior(c, sign)
        baseline = physical(c, prior[m+"_donor"], sign, measured[m+"_across"], full_bs)
        causal[m+"_model"] = baseline
        for name in settings(m):
            role, verb, _ = location_scores(rows, m, prior[name+"_choices"], sign)
            ordinary[name] = dict(parser_all=strict_scores(rows, m, prior[name+"_strict"], sign, all_rows),
                                  multi=locate_table(role, verb, multi, role_bs),
                                  conflict=locate_table(role, verb, conflict))
            tags = {"conflict": conflict, "no_conflict": ~conflict}
            causal[name] = interventions(c, sign, measured[name+"_edit"], baseline, tags, full_bs)
    return dict(ordinary=ordinary, causal=causal)


def evaluate():
    restricted = eligible(read("index.json")["rows"], arrays("forecast.npz"))
    twins = attested(read("twins-index.json")["rows"], arrays("twins-forecast.npz"), arrays("twins-measured.npz"))
    return dict(eligible=restricted, attested=twins)


if __name__ == "__main__":
    runs = ("forecast", "twins-forecast", "twins-measured", "twins-reference")
    info, t = start("sensitivity", ["index.json", "twins-index.json", "sensitivity.py", "sensitivity-plan.md",
                                   "proposals.py", "inference.py", "calibration.py",
                                   *[r+ext for r in runs for ext in (".json", ".npz")]])
    for r in runs:
        verify(r)
    results = evaluate()
    finish("sensitivity", info, t, **results)
    for g in PRIMARY:
        for name, table in results["eligible"][g]["eligible"].items():
            print(g, name, table["restricted"]["n"], table["restricted"]["role"])
    print({name: results["attested"]["causal"][name]["tests"]["sum"]["both"] for name in SITES})
