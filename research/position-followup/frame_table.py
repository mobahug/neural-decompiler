"""Join the three studies by original frame ID. Blank cells were not measured in that stage."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from c3 import population, source
from clamp_summary import frame_metrics as clamp_metrics
from clamps import PANEL
from extra_sets import rows
from inputs import EXP, HERE
from interaction_summary import frame_metrics as pair_metrics
from summarize import recoveries

DIRECTIONS = ("rec", "ins", "blk")
PATHS = ("A", "B", "joint", "self", "gain", "interaction", "at_C", "downstream")
MODEL = ("A", "B", "AB", "J", "H04.AB", "H04.J", "self.J", "cue.J", "all.J", "D24")


def frames(group):
    if group == "C3":
        return source("confirmation-103.json")["frames"]
    if group in ("C4", "C2"):
        return rows(group)
    frozen = json.loads((EXP / "frames-106.json").read_bytes())
    if group == "E6-d2":
        return frozen["e6"]
    return [r[group[-2:]] for r in frozen["c6"]]


def table():
    first, second, third = [json.loads((HERE / f).read_bytes())["sets"] for f in
                            ("contrasts.json", "interactions.json", "clamp-contrasts.json")]
    for g in PANEL:
        ids = population(g)[0]
        self_part = recoveries(g, first[g]) if g in first else None
        paired = pair_metrics(g, second[g]) if g in second else None
        clamped = clamp_metrics(g, third[g])
        yes = third[g]["plain"]
        for i, frame in enumerate(frames(g)):
            if frame["frame_id"] != ids[i]:
                raise ValueError("alignment")
            row = {"group": g, "id": ids[i], "prompt": frame["text_template"],
                   "one_nat": yes[2*i], "two_nat": yes[2*i+1], "shift_nat": yes[2*i+1]-yes[2*i]}
            for m in DIRECTIONS:
                for k in ("self.A", "self.B", "self.C", "self.ABC", "selfV.C", "selfW.C"):
                    row[f"source_{k}_{m}"] = self_part[k][m][i] if self_part else None
                for k in PATHS:
                    row[f"path_{k}_{m}"] = paired[m][k][i] if paired else None
                for k in MODEL:
                    row[f"network_{k}_{m}"] = clamped[m][k][i]
            yield {k: (round(float(x), 9) if isinstance(x, (float, np.floating)) else x) for k, x in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(table())
    if len(data) != 199 or len({(r["group"], r["id"]) for r in data}) != 199:
        raise ValueError("coverage")
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
