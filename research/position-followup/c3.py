"""103's previously evaluated adjacent frames as a separate panel."""
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from extra_replay import PANEL_FILES
from extra_sets import panel
from inputs import HEADS, ROOT, digest
from model import Batch, Pythia
from patches import replacements, score, shares
from replay import save, stamp

PINS_103 = {
    "confirmation-103.json": "84f9908d8228873d179f3dd6600d6a8bd3b4263a4c1af967ee313db389a1ccc0",
    "preregistration-lock.json": "b90f5f41deff21f557e7eb6abcef5ee7317bf9dd2769742d867d0a761784174f",
    "confirm-result.json": "a03332d849eb26adfc533ee18d6f45810de922c119a1eb72e79800043a1ed230",
}
C3_FILES = (*PANEL_FILES, "c3.py", "clamp-plan.md")


def source(name):
    p = ROOT / "experiments/103-multi-stage-read-discovery" / name
    if digest(p) != PINS_103[name]:
        raise ValueError(f"{name} changed")
    return json.loads(p.read_bytes())


def population(name):
    if name != "C3":
        return panel(name)
    ids, sequences = [], []
    for r in source("confirmation-103.json")["frames"]:
        if (len(r["prefix_ids"]) != r["p_c"] or r["p_t"] != r["p_c"] + 1
                or len(r["suffix_ids"]) != 1 or r["cue_ids"] != {"sg": 581, "pl": 767}):
            raise ValueError("invalid input")
        ids.append(r["frame_id"])
        for c in ("sg", "pl"):
            sequences.append(r["prefix_ids"] + [r["cue_ids"][c]] + r["suffix_ids"])
    if ids != source("preregistration-lock.json")["frames"] or len(set(ids)) != 36:
        raise ValueError("C3 membership")
    return ids, sequences, 1


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = stamp(C3_FILES)
    ids, seqs, _ = population("C3")
    ref = source("confirm-result.json")["results"]["p410"]["score"]
    if ref["weak"] or not ref["precondition"]["met"]:
        raise ValueError("weak frames")
    locked = source("preregistration-lock.json")["models"]["p410"]["arms"]
    definitions = {k: locked[k] for k in ("T", "LOO-L07", "LOO-L17")}
    if sorted(definitions["T"]) != sorted(HEADS):
        raise ValueError("read")
    batch = Batch(Pythia(args.weights), seqs)
    arms = {k: replacements(batch, [HEADS[h] for h in hs], "whole", 1) for k, hs in definitions.items()}
    checks = {}
    for k, c in score(batch, arms).items():
        errors = {}
        for m, x in shares(batch.plain, c).items():
            old = [ref["per_frame"][k][m][j] for j in ids]
            e = float(np.max(abs(x - old)))
            if not 0 <= e <= 0.002:
                raise ValueError((k, m, e))
            errors[m] = e
        checks[k] = errors
    print(checks)
    save(args.output, {"run": run, "archive": PINS_103, "n": 324, "arms": definitions, "max_abs": checks})


if __name__ == "__main__":
    main()
