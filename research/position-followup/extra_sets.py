"""Previously executed frame sets for the interaction analysis. No untested sentences."""
import json

import numpy as np

from inputs import HEADS, HERE, ROOT, SETS, digest, population
from patches import replacements, score, shares

PANEL = ("C4", "C2")
STAGE_ONE = "b2f1eccf18ba7d5c85c0f9bac3be27024e70193545f796d5dd2b5fa10952639d"
FILES = {
    "C4": ("104-read-specificity-controls", "confirmation-104.json", "frames",
           "1f12f47827c2d4a0e25647ce6189e359f2379581601498a47a2ea516c03e32c6",
           "81a8d9d5806a9478bc701e9f83ddd5d97704558cb2c55e912239a45c7bf4ff4d",
           "447a210ba4b0c94783d354396339ca19fd704ebce28ac5b90c67509412497a83"),
    "C2": ("105-cross-template-read", "frames-105.json", "c2",
           "acc267ec121da4c91c90140e1c13c8161baf097a0d1b92fe5889f23d2c1b1cca",
           "8f5d9e703af3c8b24b492b61d49ed13f97ce080e0d772cc2527bbbd040fe3183",
           "b420df23b8a760450c0b5c0e9bd9e77dc7242a708e8b48c1c99f2383c85421f9"),
}


def read(name, which):
    folder, frames, _, *pins = FILES[name]
    path = ROOT / "experiments" / folder / [frames, "preregistration-lock.json", "confirm-result.json"][which]
    if digest(path) != pins[which]:
        raise ValueError(f"{path.name} differs from the original")
    return json.loads(path.read_bytes())


def rows(name):
    return read(name, 0)[FILES[name][2]]


def paired_rows():
    first = rows("C4")
    pairs = []
    for j, r in enumerate(rows("C2")):
        if r["paired"] is not None:
            i = [s["number"] for s in first].index(r["paired"])
            if r["suffix_ids"] != first[i]["suffix_ids"]:
                raise ValueError("unmatched adjective")
            pairs.append((i, j))
    if len(pairs) != 35 or len({i for i, _ in pairs}) != 35:
        raise ValueError("expected 35 pairs")
    return tuple(map(list, zip(*pairs, strict=True)))


def panel(name):
    if name in SETS:
        ids, seqs, _ = population(name)
        return ids, seqs, int(name[-1])
    ids, seqs = [], []
    for r in rows(name):
        ids.append(r["frame_id"])
        if (r["p_c"] != len(r["prefix_ids"]) or r["p_t"] != r["p_c"] + 1
                or len(r["suffix_ids"]) != 1 or r["cue_ids"] != {"sg": 581, "pl": 767}):
            raise ValueError("frame")
        seqs.extend([r["prefix_ids"] + [cue] + r["suffix_ids"] for cue in [581, 767]])
    if len(set(ids)) != 36:
        raise ValueError("set size")
    return ids, seqs, 1


def archive_gate(name, batch, ids):
    locked = read(name, 1)["models"]["p410"]["sets"]
    relevant = {k: v for k, v in locked.items() if v and set(v).issubset(HEADS)}
    reference = read(name, 2)["results"]["p410"]["score"]
    if (len(relevant) != 5 or sum(set(v) == set(HEADS) for v in relevant.values()) != 1
            or reference["weak"] or reference["precondition"]["count"] != 36):
        raise ValueError("unexpected archive")
    arms = {k: replacements(batch, [HEADS[h] for h in hs], "whole", 1) for k, hs in relevant.items()}
    errors = {}
    for key, x in score(batch, arms).items():
        ref = reference["per_set"][key]
        actual = shares(batch.plain, x)
        errors[key] = {m: float(np.max(np.abs(a - [ref[m][fid] for fid in ids]))) for m, a in actual.items()}
    if not all(0 <= error <= 0.002 for item in errors.values() for error in item.values()):
        raise ValueError(errors)
    return {"sets": relevant, "max_abs": errors, "n": len(arms) * len(ids) * 3}


def stage_one():
    path = HERE / "contrasts.json"
    if digest(path) != STAGE_ONE:
        raise ValueError("stage-one contrasts changed")
    return json.loads(path.read_bytes())["sets"]
