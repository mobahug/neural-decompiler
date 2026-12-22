"""Two-sender interaction with a fixed A, 15 candidates, and an additive-output control."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from extra_replay import PANEL_FILES
from extra_sets import FILES, PANEL, STAGE_ONE, panel, stage_one
from inputs import HEADS, SETS, digest
from model import Batch, Pythia
from patches import edit, replacements, score, shares, swap
from replay import save, stamp

HEAD_IDS = [f"H{i:02d}" for i in range(16)]
OTHERS = [n for n in HEAD_IDS if n != "H02"]
PAIRS = ["pair." + n for n in OTHERS]
ALL_SETS = (*PANEL, *SETS)
CODE = (*PANEL_FILES, "interaction.py", "summarize.py", "interaction_summary.py")


def terms(a, v):
    """Four a,v combinations stacked along axis zero in order 0, A, B, AB."""
    z = a * v
    def cross(x):
        return x[3] - x[1] - x[2] + x[0]
    value = a[0] * cross(v)
    weight = v[0] * cross(a)
    product = cross((a - a[0]) * (v - v[0]))
    additive = z[1] + z[2] - z[0]
    if np.max(np.abs(additive + value + weight + product - z[3])) > 1e-8:
        raise ValueError("interaction identity")
    return [additive + (value if i & 1 else 0) + (weight if i & 2 else 0) + (product if i & 4 else 0)
            for i in range(8)]


def arms(batch, gap):
    """Only one head's self contribution is transplanted for the path arms."""
    orig = batch.states[7].z
    delta = {n: batch.project(swap(orig[:, i]) - orig[:, i], 7, i) for i, n in enumerate(HEAD_IDS)}
    for n in OTHERS:
        delta["pair." + n] = delta["H02"] + delta[n]
    changed = batch.states[8].x + np.stack(list(delta.values()))
    x = batch.advance(changed, 8, 17)
    _, a, v = batch.attention(x, 17)
    receiver = batch.states[17]
    a0 = receiver.attention[:, 4, -1:]
    v0 = receiver.values[:, 4, -1]
    aa = dict(zip(delta, a[:, :, 4, -1:], strict=True))
    vv = dict(zip(delta, v[:, :, 4], strict=True))
    z0 = a0 * v0
    base = receiver.z[:, 4]

    def insert(z):
        return {(17, 4): base + (z - z0).astype(np.float32)}

    fixed = {name: insert(aa[name] * vv[name]) for name in delta}
    fixed["self"] = {(17, 4): edit(receiver, 4, "self", gap)}
    abc = ("H02", "H10", "pair.H10")
    weights = np.stack([a0, *(aa[n] for n in abc)]).astype(float)
    values = np.stack([v0, *(vv[n] for n in abc)]).astype(float)
    for i, z in enumerate(terms(weights, values)):
        fixed[f"mix.{i}"] = insert(z)
    # Direct effects are measured in separate runs, with no receiver fixed.
    direct = {n: {(7, i): swap(orig[:, i]) for i in subset} for n, subset in
              [("direct.A", [2]), ("direct.B", [10]), ("direct.AB", [2, 10])]}
    out = score(batch, fixed, first=17)
    out.update(score(batch, direct))
    if len(out) != 43:
        raise ValueError(len(out))
    return out


def agreement(batch, outputs, ids, group):
    def diff(x, y):
        return max(float(np.max(abs(x[k] - y[k]))) for k in ("ins", "blk", "rec"))
    effects = {k: shares(batch.plain, c) for k, c in outputs.items()}
    closure = diff(effects["mix.7"], effects["pair.H10"])
    overlap = {}
    if group in SETS:
        earlier = stage_one()[group]
        if ids != earlier["ids"]:
            raise ValueError("original id order")
        for arm, original in [("self", "self.C"), ("pair.H10", "via.pair"),
                              *((h, "via." + h) for h in HEAD_IDS)]:
            old = shares(np.asarray(earlier["plain"]), np.asarray(earlier["c"][original]))
            overlap[arm] = diff(effects[arm], old)
    if not (closure <= 0.001 and all(e <= 0.002 for e in overlap.values())):
        raise ValueError((closure, overlap))
    return {"closure_max": closure, "overlap": overlap}


def check_replay(record, meta):
    if (set(record["sets"]) != set(PANEL) or json.loads(json.dumps(FILES)) != record["archive"]
            or record["run"]["code"] != {k: meta["code"][k] for k in PANEL_FILES}
            or any(meta[k] != record["run"][k] for k in ("weight_sha256", "sources", "numpy", "python"))):
        raise ValueError("replay does not cover this version")
    for g in PANEL:
        item = record["sets"][g]
        if (item["n"] != 540 or len(item["max_abs"]) != 5
                or not any(set(hs) == set(HEADS) for hs in item["sets"].values())
                or not all(0 <= v[k] <= 0.002 for v in item["max_abs"].values() for k in ("ins", "blk", "rec"))):
            raise ValueError("invalid replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    t = time.perf_counter()
    meta = stamp(CODE)
    meta.update(stage_one_sha256=STAGE_ONE, panel_replay_sha256=digest(args.replay))
    check_replay(json.loads(args.replay.read_bytes()), meta)
    model = Pythia(args.weights)
    sets = {}
    for name in ALL_SETS:
        ids, seqs, gap = panel(name)
        batch = Batch(model, seqs)
        outputs = arms(batch, gap)
        checks = agreement(batch, outputs, ids, name)
        sets[name] = {"ids": ids, "plain": batch.plain.tolist(), "checks": checks,
                      "c": {k: c.tolist() for k, c in outputs.items()}}
        print(name, len(ids), round(time.perf_counter() - t, 1), "s", checks["closure_max"], flush=True)
    save(args.output, {"run": meta, "sets": sets})


if __name__ == "__main__":
    main()
