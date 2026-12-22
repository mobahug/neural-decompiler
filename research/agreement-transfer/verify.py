"""Verify the archive without a model, tensor libraries, network access or Git history."""
import math
from itertools import combinations
from statistics import median

import numpy as np

from analysis import report
from audit import export
from followup import extra_checks
from forecast import fit
from stimuli import HERE, key, load


def compare(x, y):
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise ValueError("key mismatch")
        for k, v in x.items():
            compare(v, y[k])
    elif isinstance(x, (list, tuple)):
        for a, b in zip(x, y, strict=True):
            compare(a, b)
    elif isinstance(x, float):
        if not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError((x, y))
    elif x != y:
        raise ValueError((x, y))


def replay_ranks():
    """Reconstruct D evidence independently using row indices and medians."""
    d = load("discovery.json")
    c = np.array(load("development.json")["c"]).ravel()
    f = load("stimuli.json")["groups"]["D"]
    order = sorted(range(36), key=lambda i: key("102|split|"+f[i]["id"]))
    anchors = [4*i+2*(j % 2) for j, i in enumerate(order)]
    for name, ix in zip(("D1", "D2"), (anchors[:18], anchors[18:])):
        compare([i+t for i in ix for t in (0, 1)], d["anchor_rows"][name])
    for i in anchors:
        if c[i]-c[i+1] < 1:
            raise ValueError("anchor unexpectedly weak")
    rows = {}
    for batch in d["ledger"]:
        compare(batch["edits"], len(batch["rows"])*len(batch["c"]))
        for label, scores in batch["c"].items():
            for ix, score in zip(batch["rows"], scores, strict=True):
                if (label, ix) in rows:
                    raise ValueError("duplicate observation")
                rows[label, ix] = score
    compare(len(rows), d["costs"]["distinct_head_edits"])

    def recovery(label, ix):
        return float(median(.5*(1+(rows[label, i+1]-rows[label, i])/(c[i]-c[i+1])) for i in ix))

    for layer, scores in d["profile_c"].items():
        rec = [.5*(1+(scores[2*j+1]-scores[2*j])/(c[i]-c[i+1])) for j, i in enumerate(anchors)]
        compare(float(median(rec)), d["r_c"][layer])
    def rank(table):
        return sorted(table, key=lambda h: (-table[h], h))

    singletons = {f"L{l:02d}.H{h:02d}": recovery(f"L{l:02d}.H{h:02d}", anchors[:18])
                  for l in range(24) for h in range(16)}
    compare(singletons, d["singleton_d1"])
    ranked = rank(singletons)
    compare(ranked[:6], d["panel_heads"])
    compare(sorted(ranked[:3]), d["sets"]["top"])
    for m, source in [("attention", "subject_attention"), ("dla", "dla")]:
        compare(sorted(rank(d[source])[:3]), d["sets"][m])
    for arm, rec in d["paths"].items():
        compare([recovery(arm, part) for part in (anchors[:18], anchors[18:])], rec)
    path = []
    for stage in d["stages"]:
        path.extend(stage["heads"])
        if not path:
            continue
        r = d["paths"]["+".join(sorted(path))]
        if r[0] >= .7:
            if r[1] < .6:
                raise ValueError("D2")
            compare(sorted(path), d["sets"]["md2"])
            break
    else:
        raise ValueError("first pass differs")
    greedy = [ranked[0]]
    for size in range(2, 9):
        pool = (combinations(ranked[:8], 2) if size == 2 else
                [greedy+[x] for x in ranked[:10] if x not in greedy])
        values = {"+".join(sorted(a)): recovery("+".join(sorted(a)), anchors[:18]) for a in pool}
        greedy = rank(values)[0].split("+")
        compare(greedy, d["curves"]["greedy"][size-1])
    compare(fit(d), load("lock.json")["params"])


def main():
    replay_ranks()
    table, sensitivity = export()
    if table.encode() != (HERE/"families.csv").read_bytes():
        raise ValueError("family export changed")
    compare(sensitivity, load("sensitivity.json"))
    compare(extra_checks(), load("followup.json"))
    report_now = report()
    compare(report_now, load("results.json"))
    print("Verified search measurements, ranks, fitted constants, forecasts, full scoring and family audit.")
    print("Transfer", report_now["selection"]["transfer"]["md2"],
          "MD-2 superior", report_now["selection"]["md2_better"],
          "prediction win", report_now["decision"]["win"])


if __name__ == "__main__":
    main()
