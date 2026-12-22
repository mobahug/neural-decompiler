"""An independent check of headline numbers from the two CSV files.

No imports from the experiment. Aggregate the rounded, public row ledger
and resample by directly gathering the selected document/lemma totals.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def report(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)


def resample(labels, err):
    # The inputs here are already absolute errors in nats. The last column
    # tracks row counts and the same cluster draws serve every alternative.
    vals = np.column_stack([err, np.ones(len(err))])
    clusters = np.array([vals[labels == k].sum(0) for k in sorted(set(labels))])
    k = len(clusters)
    rng = np.random.default_rng(20261223)
    draws = []
    for _ in range(100):
        block = clusters[rng.integers(k, size=(100, k))].sum(1)
        draws.append(block[:, :-1]/block[:, -1:])
    return np.concatenate(draws)


def compare(row, names, e, draws, plural):
    ctl = int(np.argmin(e[:, 1:].mean(0)))+1
    assert row["strongest"] == names[ctl]
    a, b = e[:, 0].mean(), e[:, ctl].mean()
    d = draws[:, 0]
    best = draws[:, 1:].min(1)
    lo, hi = np.quantile(best-d, [.025, .975])
    percent = np.quantile(100*(1-d/best), [.025, .975])
    expected = [float(row[k]) for k in ("error", "strongest_error", "difference_nats", "low_nats",
                                        "high_nats", "improvement_pct", "low_pct", "high_pct")]
    close([a, b, b-a, lo, hi, 100*(1-a/b), *percent], expected)
    ok = a <= .9*b and lo > 0
    for part in (plural, ~plural):
        ok = ok and e[part, 0].mean() < e[part, 1:].mean(0).min()
    assert int(ok) == int(row["advantage_pass"])


def check_one(rows, summary, table):
    region, m, method = summary["sample"], summary["model"], summary["rule"]
    local = "pythia" if m == "pythia" else "gpt2_local"
    cluster = np.array([r["cluster"] for r in rows])
    assert len(set(cluster)) == int(summary["clusters"]) and len(rows) == int(summary["n"])
    plural = np.array([r["number"] == "pl" for r in rows])
    def values(k):
        return np.array([float(r[k]) for r in rows])
    full = values(m+"_F")
    close(full.mean(), table["full"])
    if method == "sum":
        target = values(local+"_d_whole")
        basic = ["sum", "zero", "constant", "noun", "successor"]
        labels = basic+["two", "logit_sum", "mean_sum"]
        x = np.column_stack([np.abs(values(local+"_d_"+k)-target) for k in labels])
        detail = table[local]
        close([target.mean(), np.abs(target).mean(), x[:, 0].mean()/np.abs(target).mean()],
              [detail["head"], detail["abs_head"], detail["arms"]["sum"]["relative_mae"]])
    else:
        basic = ["pair", "subject", "second", "last", "uniform"]
        labels = basic+["attention"]+(["preposition"] if region == "participle" else [])
        x = np.column_stack([values(m+"_uniform_absolute_error") if k == "uniform"
                             else np.abs(values(m+"_all_"+k)-full) for k in labels])
        recovered = values(m+"_all_pair").mean()/full.mean()
        rel = x[:, 0].mean()/np.abs(full).mean()
        rest = np.abs(values(m+"_all_rest")).mean()/np.abs(full).mean()
        close([recovered, rel, rest], [table["arms"]["pair"]["share"],
                                     table["arms"]["pair"]["relative_mae"], table["pair_absence"]])
        assert bool(.8 <= recovered <= 1.2 and rel <= .25 and rest <= .20) == table["recovered"]
    boot = resample(cluster, x)
    return labels, len(basic), x, boot, plural


def main():
    if not __debug__:
        raise ValueError("enable assertions")
    obs, estimates = read("observations.csv"), read("comparisons.csv")
    assert len(obs) == len({r["prefix_id"] for r in obs}) == 4202
    assert sum(r["paired"] == "1" for r in obs) == 2073
    assert len(estimates) == 32
    general = report("ordinary")["scores"]
    main = report("results")["scores"]
    main["twins"] = report("sensitivity")["attested"]["causal"]
    route = report("route-results")["scores"]
    check = report("challenge-results")["scores"]
    by_group = {
        "ud": [r for r in obs if r["dataset"] == "main" and r["source"] in ("ewt", "gum")],
        "wiki": [r for r in obs if r["dataset"] == "main" and r["source"] == "wiki"],
        "twins": [r for r in obs if r["dataset"] == "twins"],
        "participle": [r for r in obs if r["source"] == "participle"],
        "preposition": [r for r in obs if r["source"] == "preposition"],
    }
    for g in ("ud", "wiki"):
        rows = by_group[g]
        for m, head in (("pythia", "pythia"), ("gpt2", "gpt2_local")):
            matches = [float(r[m+"_c"])*(1 if r["number"] == "sg" else -1) > 0 for r in rows]
            assert sum(matches) == general[g][m+"_all"]["correct"]
            multi = [r for r in rows if int(r["nouns"]) > 1]
            close(np.mean([r[head+"_pick_window"] == r["subject"] for r in multi]),
                  general[g][head]["multi"]["role"]["window"])
    visited = set()
    for rec in estimates:
        g, m, rule = rec["sample"], rec["model"], rec["rule"]
        key = (g, m, rule)
        if key in visited:
            continue
        visited.add(key)
        rows = [r for r in by_group[g] if r["paired"] == "1"]
        if rule == "pair":
            rows = [r for r in rows if min(int(r[a+"_partners"]) for a in ("pythia", "gpt2")) >= 2]
            table = check[g][m] if g in check else route[g]["two"][m]
        else:
            table = dict(main[g], full=main[g][m+"_model"]["full"])
        labels, n, x, boot, plural = check_one(rows, rec, table)
        for group, count in (("basic", n), ("all", len(labels))):
            selected = [z for z in estimates if (z["sample"], z["model"], z["rule"], z["controls"])
                        == (*key, group)]
            assert len(selected) == 1
            compare(selected[0], labels[:count], x[:, :count], boot[:, :count], plural)
    assert len(visited) == 16
    switches = report("switches")
    for group, group_rows in by_group.items():
        rows = [r for r in group_rows if r["two_or_more_partners"] == "1"]
        for model, head in (("pythia", "pythia"), ("gpt2", "gpt2_local")):
            values = switches[group][model]
            columns = {k: model+"_all_"+k for k in ("pair", "rest", "subject")}
            columns["full"] = model+"_F"
            if group in check:
                columns["preposition"] = model+"_all_preposition"
            else:
                columns.update({k: head+"_d_"+k for k in ("whole", "sum", "projection")})
            margin = np.array([float(r[model+"_c"])*(1 if r["number"] == "sg" else -1) for r in rows])
            assert len(margin) == values["n"] and (margin > 0).sum() == values["initially_correct"]
            flip = {k: (margin > 0) & (margin < [float(r[col]) for r in rows]) for k, col in columns.items()}
            for name, changes in flip.items():
                assert changes.sum() == values["edits"][name]["switches"]
                assert (changes & flip["full"]).sum() == values["edits"][name]["shared_with_full"]
    print("Independently checked 4,202 rows, 2,073 paired inputs and 32 comparisons including intervals")


if __name__ == "__main__":
    main()
