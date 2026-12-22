"""Evaluate the interaction plan separately on both older sets, retaining negative results."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from extra_sets import PANEL, paired_rows, panel
from inputs import HERE, digest
from interaction import ALL_SETS, OTHERS
from patches import shares
from replay import save
from summarize import distribution, samples


def allocate(r):
    # Bits 1, 2 and 4 identify the pure value, weight and product terms.
    out = {}
    for bit, name in [(1, "value"), (2, "weight"), (4, "product")]:
        contributions = []
        for perm in itertools.permutations((1, 2, 4)):
            before = sum(perm[:perm.index(bit)])
            contributions.append(r[f"mix.{before+bit}"] - r[f"mix.{before}"])
        out["allocation." + name] = np.mean(contributions, axis=0)
    return out


def metrics(r):
    a, b, joint = r["H02"], r["H10"], r["pair.H10"]
    downstream = r["mix.0"] - a - b
    upstream = joint - r["mix.0"]
    parts = allocate(r)
    if np.max(abs(sum(parts.values()) - upstream)) > 0.001:
        raise ValueError("interaction allocation did not sum")
    x = {
        "A": a, "B": b, "joint": joint, "self": r["self"],
        "gain": joint - a, "interaction": joint - a - b,
        "pair_half_margin": joint - 0.5 * r["self"],
        "at_C": upstream, "downstream": downstream, "down_minus_C": downstream - upstream,
        "direct.A": r["direct.A"], "direct.B": r["direct.B"], "direct.AB": r["direct.AB"],
        "direct.interaction": r["direct.AB"] - r["direct.A"] - r["direct.B"],
        **parts,
    }
    for h in OTHERS:
        x["alone." + h] = r[h]
        x["gain." + h] = r["pair." + h] - a
        x["interaction." + h] = r["pair." + h] - a - r[h]
        if h != "H10":
            x["B_over." + h] = joint - r["pair." + h]
    return x


def criteria(stats):
    margin = {k: v["median"] for k, v in stats.items() if k.startswith("B_over.")}
    if len(margin) != 14:
        raise ValueError("missing partner")
    return {
        "gain": stats["gain"]["median"] >= 0.005 and stats["gain"]["positive"] >= 27,
        "interaction": stats["interaction"]["median"] >= 0.003 and stats["interaction"]["positive"] >= 27,
        "specificity": min(margin.values()) >= 0.003,
        "pair_gt_half": stats["pair_half_margin"]["median"] > 0,
        "downstream_larger": stats["down_minus_C"]["median"] > 0,
    }


def frame_metrics(group, data):
    ids, _, _ = panel(group)
    c = np.array(data["plain"])
    if (ids != data["ids"] or c.shape != (2*len(ids),) or len(data["c"]) != 43
            or not np.isfinite(c).all() or not np.all(c[::2] - c[1::2] >= 0.1)):
        raise ValueError(group)
    all_shares = {name: shares(c, np.array(values)) for name, values in data["c"].items()}
    directed = {m: metrics({k: v[m] for k, v in all_shares.items()}) for m in ("ins", "blk", "rec")}
    directed["nat"] = {k: v * (c[::2] - c[1::2]) for k, v in directed["rec"].items()}
    for k in directed["rec"]:
        if not np.allclose((directed["ins"][k]+directed["blk"][k])/2, directed["rec"][k], atol=1e-10):
            raise ValueError("directions differ")
    return directed


def summary(raw):
    out, values = {}, {}
    if set(raw["sets"]) != set(ALL_SETS):
        raise ValueError("incomplete")
    for group in ALL_SETS:
        data = raw["sets"][group]
        ix = samples(len(data["ids"]))
        x = frame_metrics(group, data)
        values[group] = x["rec"]
        stats = {m: {k: distribution(v, ix) for k, v in scores.items()
                     if m == "rec" or not k.startswith(("alone.", "gain.", "interaction.", "B_over."))}
                 for m, scores in x.items()}
        out[group] = {"n": len(data["ids"]), **stats}
        if group in PANEL:
            out[group]["criteria"] = criteria(stats["rec"])
    first, second = paired_rows()
    matched = {}
    ix = samples(len(first))
    for k in values["C4"]:
        a, b = values["C4"][k][first], values["C2"][k][second]
        matched[k] = {"C4": distribution(a, ix), "C2": distribution(b, ix), "C2-C4": distribution(b-a, ix)}
    return {"sets": out, "matched_35": matched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.raw.read_bytes())
    if raw["run"]["code"]["interaction_summary.py"] != digest(HERE / "interaction_summary.py"):
        raise ValueError("summary program changed since collection")
    result = summary(raw)
    save(args.output, {"raw_sha256": digest(args.raw), **result})
    for k in PANEL:
        print(k, result["sets"][k]["criteria"])


if __name__ == "__main__":
    main()
