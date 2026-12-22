"""Paired clamp and additive-state summaries. All statistical units are frames."""
import argparse
import json
from pathlib import Path

import numpy as np

from c3 import population
from clamps import CLAMPS, PANEL, SWAPS, TRACE
from inputs import HERE, digest
from patches import shares
from replay import save
from summarize import distribution, samples


def measures(r):
    a, b, joint = (r[s] for s in SWAPS)
    j = joint-a-b
    out = {"A": a, "B": b, "AB": joint, "J": j}
    for key in CLAMPS:
        ac, bc, abc = (r[f"{key}.{s}"] for s in SWAPS)
        jc = abc-ac-bc
        out[key + ".AB"] = abc
        out[key + ".J"] = jc
        out[key + ".change"] = j-jc
        out[key + ".abs_change"] = abs(j-jc)
    out["half_margin"] = out["H04.J"] - 0.5*j
    for l in TRACE:
        out[f"D{l}"] = r[f"D{l}"]-a-b
        if l < 24:
            out[f"step{l}"] = r[f"D{l}"] - r[f"D{l+1}"]
    out["abs_D24"] = abs(out["D24"])
    check = sum(out[f"step{l}"] for l in range(8, 24)) + out["D24"]
    if not np.allclose(j, check, rtol=0, atol=0.002):
        raise ValueError("telescope")
    return out


def criteria(s):
    return {
        "positive_interaction": s["J"]["median"] >= 0.05 and s["J"]["positive"] >= 27,
        "retains_half": s["half_margin"]["median"] > 0,
        "small_self_change": s["self.abs_change"]["median"] < 0.02,
        "positive_AB_clamped": s["H04.AB"]["median"] >= 0.15 and s["H04.AB"]["positive"] >= 27,
        "small_final_interaction": s["abs_D24"]["median"] < 0.02,
    }


def frame_metrics(group, data):
    if data["ids"] != population(group)[0] or len(data["c"]) != 77:
        raise ValueError("inputs")
    c = np.array(data["plain"])
    if not np.all(c[::2] - c[1::2] >= 0.1):
        raise ValueError("unexpected sign or weak row")
    s = {k: shares(c, np.array(v)) for k, v in data["c"].items()}
    output = {m: measures({k: v[m] for k, v in s.items()}) for m in ("ins", "blk", "rec")}
    output["nat"] = {k: v*(c[::2]-c[1::2]) for k, v in output["rec"].items()}
    return output


def summary(raw):
    stats = {}
    if set(raw["sets"]) != set(PANEL):
        raise ValueError("groups")
    for group in PANEL:
        rows = raw["sets"][group]
        ix = samples(len(rows["ids"]))
        data = frame_metrics(group, rows)
        stats[group] = {m: {k: distribution(v, ix) for k, v in a.items()
                            if m == "rec" or not k.startswith("H") or k.startswith("H04.")}
                        for m, a in data.items()}
    return {"sets": stats, "criteria_C3": criteria(stats["C3"]["rec"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.raw.read_bytes())
    if raw["run"]["code"]["clamp_summary.py"] != digest(HERE / "clamp_summary.py"):
        raise ValueError("summary program changed")
    result = summary(raw)
    save(args.output, {"raw_sha256": digest(args.raw), **result})
    print(result["criteria_C3"])


if __name__ == "__main__":
    main()
