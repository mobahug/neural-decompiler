"""Only spent 106 rows. The original freeze is the token source, never a tokenizer re-run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments/106-position-test"
MODEL = "EleutherAI/pythia-410m-deduped"
REVISION = "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"
WEIGHTS = "e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae"
PINS = {
    EXP / "frames-106.json": "56bc4722f4cc255fc7bc3595ed63b82c59d9968eec94428c41e75882259a86e7",
    EXP / "confirm-result.json": "ad49ae366b89659d03845e142b922a63299c0e662ef6486fee36baa19a1e4be1",
    EXP / "exploration-106.json": "3554be11601da7e4d499fda3608d22887b43c0b97f42e1814175faba67bde0db",
    ROOT / "screening/behavior-candidates/manifest-v1.json":
        "1ca39caf57b16d75a3bf0587414fe090d7ad4b7aeac14cd195fd39d96b5bc6a6",
    ROOT / "experiments/006-low-rank-cue-decompilation/confirmation-v1.json":
        "f508f78deb7b3a7b1ccd9cb14ee1bb79313ef47c108daa9ce05a7305e31e2e60",
    ROOT / "experiments/020-readout-decompilation/confirmation-v1.json":
        "de4ebb7b25eb3022a72ad202a623bd62fafc80268a9178250cb94f7ea96a38b9",
}
SETS = ("C6-d2", "C6-d1", "E6-d2")
HEADS = {"L07.H02": (7, 2), "L07.H10": (7, 10), "L17.H04": (17, 4)}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    if digest(path) != PINS[path]:
        raise ValueError(f"source differs from pin: {path.name}")
    return json.loads(path.read_bytes())


def nouns():
    order = read(ROOT / "experiments/020-readout-decompilation/confirmation-v1.json")["exposed_noun_keys"]
    pairs = {}
    manifest = read(ROOT / "screening/behavior-candidates/manifest-v1.json")
    for case in manifest["cases"]:
        if case["candidate_id"] != "regular-plural":
            continue
        x = case["conditions"]["x_a"]
        pair = x["a_token_ids"], x["b_token_ids"]
        if pairs.setdefault(case["lexical_key"], pair) != pair:
            raise ValueError("inconsistent noun forms")
    more = read(ROOT / "experiments/006-low-rank-cue-decompilation/confirmation-v1.json")
    if len(pairs) != 60 or len(more["nouns"]) != 20:
        raise ValueError("wrong source counts")
    for row in more["nouns"]:
        pairs[row["lexical_key"]] = [row["sg_id"]], [row["pl_id"]]
    omitted = [k for k in order if any(len(ids) != 1 for ids in pairs[k])]
    if len(set(order)) != len(order) or len(order) != 80 or omitted != ["peach"]:
        raise ValueError("noun contract")
    return [(pairs[k][0][0], pairs[k][1][0]) for k in order if k not in omitted]


def population(name):
    if name not in SETS:
        raise ValueError(name)
    frozen = read(EXP / "frames-106.json")
    if name == "E6-d2":
        rows = frozen["e6"]
        score = read(EXP / "exploration-106.json")["models"]["p410"]["score"]["d2"]
    else:
        distance = name[-2:]
        rows = [r[distance] for r in frozen["c6"]]
        score = read(EXP / "confirm-result.json")["results"]["p410"]["score"][distance]
    ids = [row["frame_id"] for row in rows]
    if ids != score["frames"] or len(set(ids)) != (19 if name == "E6-d2" else 36) or score["weak"]:
        raise ValueError("frame alignment or weak rows")
    sequences = []
    for row in rows:
        if (row["cue_ids"] != {"sg": 581, "pl": 767} or row["p_c"] != len(row["prefix_ids"])
                or row["p_t"] - row["p_c"] != int(name[-1])
                or (name.endswith("2") and row["suffix_ids"][0] != 1077)):
            raise ValueError(row)
        for key in ("sg", "pl"):
            seq = row["prefix_ids"] + [row["cue_ids"][key]] + row["suffix_ids"]
            if len(seq) != row["p_t"] + 1:
                raise ValueError(row)
            sequences.append(seq)
    return ids, sequences, score
