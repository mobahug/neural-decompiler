"""Remove a running receiver's response to a patch and trace the pair's interaction by layer."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from c3 import C3_FILES, PINS_103, population
from inputs import HERE, digest
from interaction import ALL_SETS
from model import Batch, L, Pythia, finish
from patches import shares, swap
from replay import save, stamp

PANEL = ("C3", *ALL_SETS)
SWAPS = ("A", "B", "AB")
HEADS17 = [f"H{h:02d}" for h in range(16)]
CLAMPS = (*HEADS17, "all", "self", "cue")
TRACE = tuple(range(8, 25))
CODE = (*C3_FILES, "interaction.py", "summarize.py", "clamps.py", "clamp_summary.py")
OLDER = "86fe0268865747bc2907c3e27bb349f1c42d155a76ada529a82ce952a634c4b6"


def states(batch):
    """The three swaps affected the target after block 7. Other positions are unchanged."""
    st = batch.states[7]
    a, b = [batch.project(swap(st.z[:, h]) - st.z[:, h], 7, h) for h in (2, 10)]
    x = batch.states[8].x + np.stack([a, b, a+b])
    path = {8: x}
    for l in range(8, L):
        z, attn, value = batch.attention(x, l)
        if l == 17:
            branch = (z, attn, value)
        x = finish(x, batch.model.layers[l], z)
        path[l+1] = x
    return path, branch


def restore(batch, branch, gap):
    """Add the difference between the original and the running output at the adjective."""
    z, a, v = branch
    st = batch.states[17]
    deltas = {}
    for h, key in enumerate(HEADS17):
        deltas[key] = batch.project(st.z[:, h] - z[:, :, h], 17, h)
    deltas["all"] = sum(deltas.values())
    for key, pos in [("self", -1), ("cue", -gap-1)]:
        base = st.values[:, 4, pos]
        changed = v[:, :, 4] if key == "self" else base
        delta = st.attention[:, 4, pos, None] * base - a[:, :, 4, pos, None] * changed
        deltas[key] = batch.project(delta, 17, 4)
    return deltas


def collect(batch, gap):
    path, branch = states(batch)
    delta = restore(batch, branch, gap)
    contrasts = dict(zip(SWAPS, batch.model.contrast(path[L]), strict=True))
    clamped = np.concatenate([path[18] + delta[name] for name in CLAMPS])
    y = batch.model.contrast(batch.advance(clamped, 18, L))
    for k, row in zip((f"{s}.{v}" for s in CLAMPS for v in SWAPS), y, strict=True):
        contrasts[k] = row
    # Roll all the additive counterfactuals forward together, adding one new row at each boundary.
    running = None
    for l in TRACE:
        a, b, both = path[l]
        base = batch.states[l].x if l < L else batch.last
        joint = a + (b-base)
        running = joint[None] if running is None else np.concatenate([running, joint[None]])
        if l < L:
            running = batch.advance(running, l, l+1)
    contrasts.update(zip([f"D{l}" for l in TRACE], batch.model.contrast(running), strict=True))
    if len(contrasts) != 77 or not all(np.isfinite(v).all() for v in contrasts.values()):
        raise ValueError("coverage or finite contrast")
    return contrasts


def checks(batch, c, data, ids):
    def discrepancy(a, b):
        return max(float(np.max(abs(a[m]-b[m]))) for m in ("ins", "blk", "rec"))
    effects = {k: shares(batch.plain, v) for k, v in c.items()}
    closure = discrepancy(effects["AB"], effects["D8"])
    overlap = {}
    if data is not None:
        if ids != data["ids"]:
            raise ValueError("frame ids")
        for arm in SWAPS:
            previous = shares(np.asarray(data["plain"]), np.asarray(data["c"]["direct." + arm]))
            overlap[arm] = discrepancy(effects[arm], previous)
    if not (closure <= 0.002 and all(v <= 0.002 for v in overlap.values())):
        raise ValueError((closure, overlap))
    return {"D8_vs_joint": closure, "overlap": overlap}


def gate(record, run):
    if (record["archive"] != PINS_103 or record["n"] != 324 or
            record["run"]["code"] != {k: run["code"][k] for k in C3_FILES} or
            set(record["max_abs"]) != {"T", "LOO-L07", "LOO-L17"} or
            not all(0 <= v[m] <= 0.002 for v in record["max_abs"].values() for m in ("ins", "blk", "rec"))):
        raise ValueError("C3 replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or digest(HERE / "interactions.json") != OLDER:
        raise ValueError("existing file or mismatched stage two")
    t = time.perf_counter()
    meta = stamp(CODE)
    meta.update(stage_two_sha256=OLDER, replay_sha256=digest(args.replay))
    gate(json.loads(args.replay.read_bytes()), meta)
    previous = json.loads((HERE / "interactions.json").read_bytes())["sets"]
    model = Pythia(args.weights)
    sets = {}
    for group in PANEL:
        ids, seqs, gap = population(group)
        batch = Batch(model, seqs)
        c = collect(batch, gap)
        test = checks(batch, c, previous.get(group), ids)
        sets[group] = {"ids": ids, "plain": batch.plain.tolist(), "checks": test,
                       "c": {k: x.tolist() for k, x in c.items()}}
        print(group, round(time.perf_counter()-t, 1), "s", test, flush=True)
    save(args.output, {"run": meta, "sets": sets})


if __name__ == "__main__":
    main()
