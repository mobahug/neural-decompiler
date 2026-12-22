"""Paired, frame-level summaries from the sealed raw contrasts. No forward pass."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from inputs import HERE, SETS, digest, population
from patches import shares
from replay import save

SEED, DRAWS = 106410, 10_000


def distribution(x, index):
    m = np.median(x[index], axis=1)
    return {"median": float(np.median(x)), "ci": np.quantile(m, [0.025, 0.975]).tolist(),
            "positive": int(np.count_nonzero(x > 0)), "min": float(x.min()), "max": float(x.max())}


def samples(n):
    return np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(DRAWS, n))


def recoveries(group, data):
    ids, _, _ = population(group)
    if ids != data["ids"]:
        raise ValueError("unexpected frames")
    c = np.array(data["plain"])
    if c.shape != (2 * len(ids),) or not np.isfinite(c).all() or np.min(abs(c[1::2] - c[::2])) < 0.1:
        raise ValueError("plain contrasts")
    group_arms = {}
    for key, raw in data["c"].items():
        v = np.array(raw)
        if v.shape != c.shape or not np.isfinite(v).all():
            raise ValueError(key)
        group_arms[key] = shares(c, v)
    if len(group_arms) != 53:
        raise ValueError("arm count")
    return group_arms


def comparisons(r):
    c = r["self.C"]
    s = r["via.H02"]
    removed = c - r["rest.H02"]
    diffs = {
        "C_minus_A": c - r["self.A"], "C_minus_B": c - r["self.B"],
        "C_minus_AB": c - r["self.AB"], "ABC_minus_C": r["self.ABC"] - c,
        "ABC_minus_sum": r["self.ABC"] - c - r["self.A"] - r["self.B"],
        "value_half_margin": r["selfV.C"] - 0.5 * c,
        "value_minus_weight": r["selfV.C"] - r["selfW.C"],
        "V_W_interaction": c - r["selfV.C"] - r["selfW.C"],
        "H02_removed": removed, "via_half_margin": s - 0.5 * c,
        "removed_half_margin": removed - 0.5 * c,
        "via_minus_direct": s - r["via.H02.direct"],
        "via_minus_value": s - r["viaV.H02"],
        "via_minus_cue_sender": s - r["via.H02.cue"],
        "via_minus_pair": s - r["via.pair"],
        "via_complement_interaction": s - r["via.H02.cue"] - r["via.H02.other"],
    }
    for i in range(16):
        h = f"H{i:02d}"
        if i != 2:
            diffs["H02_minus_" + h] = s - r["via." + h]
    # The joint effect need not be additive. Average the marginal over the
    # six insertion orders, within each frame, as a descriptive sensitivity.
    for h in "ABC":
        margins = []
        for perm in itertools.permutations("ABC"):
            before = perm[:perm.index(h)]
            after = before + (h,)
            margins.append(r["self." + "".join(sorted(after))] -
                           (r["self." + "".join(sorted(before))] if before else 0))
        diffs["shapley_" + h] = np.mean(margins, axis=0)
    if not np.allclose(sum(diffs["shapley_" + h] for h in "ABC"), r["self.ABC"], rtol=0, atol=1e-12):
        raise ValueError("self allocation")
    return diffs


def decide(stats):
    a, d = stats["arms"], stats["paired"]
    checks = {
        "receiver": {
            "C_at_least_0.05": a["self.C"]["rec"]["median"] >= 0.05,
            "C_minus_A_at_least_0.03": d["C_minus_A"]["median"] >= 0.03,
            "C_minus_B_at_least_0.03": d["C_minus_B"]["median"] >= 0.03,
            "AB_abs_median_below_0.03": abs(a["self.AB"]["rec"]["median"]) < 0.03,
            "C_positive_at_least_27": a["self.C"]["rec"]["positive"] >= 27,
        },
        "value": {
            "half_retained": d["value_half_margin"]["median"] >= 0,
            "beats_weight": d["value_minus_weight"]["median"] > 0,
        },
        "sender": {
            "half_retained": d["via_half_margin"]["median"] >= 0,
            "half_removed": d["removed_half_margin"]["median"] >= 0,
            "positive_at_least_27": a["via.H02"]["rec"]["positive"] >= 27,
            **{f"beats_H{i:02d}_by_0.01": d[f"H02_minus_H{i:02d}"]["median"] >= 0.01
               for i in range(16) if i != 2},
        },
    }
    passed = {k: all(v.values()) for k, v in checks.items()}
    return {"checks": checks, "screens": passed, "all_pass": all(passed.values())}


def summarize(raw):
    if set(raw["sets"]) != set(SETS):
        raise ValueError("population")
    sets, all_rec = {}, {}
    for group in SETS:
        data = raw["sets"][group]
        ix = samples(len(data["ids"]))
        a = recoveries(group, data)
        r = {k: v["rec"] for k, v in a.items()}
        all_rec[group] = r
        plain = np.array(data["plain"])
        sets[group] = {
            "n": len(data["ids"]), "shift": distribution(plain[1::2] - plain[::2], ix),
            "arms": {k: {m: distribution(z, ix) for m, z in v.items()} for k, v in a.items()},
            "paired": {k: distribution(v, ix) for k, v in comparisons(r).items()},
        }
    pairs = [[j.split("-")[-1] for j in raw["sets"][name]["ids"]] for name in SETS[:2]]
    if pairs[0] != pairs[1]:
        raise ValueError("paired rows")
    by_gap = {k: distribution(all_rec["C6-d2"][k] - all_rec["C6-d1"][k], samples(36))
              for k in all_rec["C6-d2"]}
    return {"seed": SEED, "draws": DRAWS, "sets": sets, "c6_d2_minus_d1": by_gap,
            "decision_C6_d2": decide(sets["C6-d2"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.raw.read_bytes())
    if raw["run"]["code"]["summarize.py"] != digest(HERE / "summarize.py"):
        raise ValueError("summary program changed since collection")
    result = summarize(raw)
    save(args.output, {"raw_sha256": digest(args.raw), **result})
    print(json.dumps(result["decision_C6_d2"], indent=2))


if __name__ == "__main__":
    main()
