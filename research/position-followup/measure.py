"""Collect the pre-specified follow-up, using a passing replay of the archived measurements."""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from inputs import HEADS, SETS, digest, population
from model import Batch, Pythia
from patches import edit, replacements, score, swap
from replay import BOUND, TOL, save, stamp

SITES = {"A": HEADS["L07.H02"], "B": HEADS["L07.H10"], "C": HEADS["L17.H04"]}
SENDER = [f"H{h:02d}" for h in range(16)] + ["pair", "H02.cue", "H02.other", "H02.direct"]
FILES = (*BOUND, "measure.py", "summarize.py")


def gate(data, meta):
    if (data["passed"] is not True or set(data["sets"]) != set(SETS) or data["tolerances"] != TOL
            or data["run"]["code"] != {k: meta["code"][k] for k in BOUND}
            or any(data["run"][k] != meta[k] for k in ("sources", "model", "revision", "weight_sha256",
                                                        "dtype", "numpy", "python", "blas_threads_env"))):
        raise ValueError("replay or provenance")
    for group, record in data["sets"].items():
        n = 19 if group == "E6-d2" else 36
        counts = {"shift": n, "shares": n * 3 * (16 if group.endswith("2") else 2),
                  "attention": n * 8, "all_sources": 2 * n, "no_change": 2 * n}
        if (record["passed"] is not True or set(record["checks"]) != set(TOL) or record["frames"] != n
                or any(c["n"] != counts[k] or not 0 <= c["max_abs"] <= TOL[k]
                       for k, c in record["checks"].items())):
            raise ValueError(f"{group} incomplete or failing replay")


def self_arms(batch, distance):
    out = {}
    for size in (1, 2, 3):
        for names in itertools.combinations(SITES, size):
            sites = [SITES[n] for n in names]
            out["self." + "".join(names)] = replacements(batch, sites, "self", distance)
    for part in ("selfV", "selfW", "prefixV"):
        out[part + ".C"] = replacements(batch, [SITES["C"]], part, distance)
    return out


def sender_inputs(batch, distance):
    """Output at layer 7 is additive in heads. Change just the selected write at the last token."""
    early = batch.states[7]
    delta = {f"H{h:02d}": batch.project(swap(early.z[:, h]) - early.z[:, h], 7, h) for h in range(16)}
    delta["pair"] = delta["H02"] + delta["H10"]
    delta["H02.cue"] = batch.project(edit(early, 2, "cue", distance) - early.z[:, 2], 7, 2)
    delta["H02.other"] = delta["H02"] - delta["H02.cue"]
    changed = batch.states[8].x + np.stack([delta[n] for n in SENDER[:-1]])
    x17 = batch.advance(changed, 8, 17)
    direct = batch.states[17].x + delta["H02"]
    return np.concatenate([x17, direct[None]], axis=0)


def incoming(batch, x17, distance):
    """Transplant one part of the receiver. The downstream replay uses a plain input at 17."""
    receiver = batch.states[17]
    z, a, v = batch.attention(x17, 17)
    att, val = a[:, :, 4], v[:, :, 4]
    r_att = receiver.attention[:, 4]
    r_val = receiver.values[:, 4]
    base = receiver.z[:, 4]
    old = r_att[:, -1:] * r_val[:, -1]
    new = att[:, :, -1:] * val
    effects = {}
    for i, sender in enumerate(SENDER):
        # For a one recipient the first hybrid is one with the two sender.
        # Its paired row is two with the one sender, used as the ablated donor.
        effects["via." + sender] = base + (new[i] - old)
        effects["rest." + sender] = base + (swap(new[i]) - old)
    h = SENDER.index("H02")
    effects["viaV.H02"] = base + r_att[:, -1:] * (val[h] - r_val[:, -1])
    effects["viaWhole.H02"] = z[h, :, 4]
    cue = -distance - 1
    # The sender only changes the last token. The earlier cue value is identical.
    effects["viaCue.H02"] = base + (att[h, :, cue] - r_att[:, cue])[:, None] * r_val[:, cue]
    return effects


def measure(batch, distance):
    # All interventions begin from a plain recipient. No sender output leaks around H04.
    c = score(batch, self_arms(batch, distance), first=7)
    if np.max(abs(c["prefixV.C"] - batch.plain)) > TOL["no_change"]:
        raise ValueError("prefix value negative control")
    x17 = sender_inputs(batch, distance)
    isolated = incoming(batch, x17, distance)
    fixed = {name: {SITES["C"]: value} for name, value in isolated.items()}
    c.update(score(batch, fixed, first=17))
    if len(c) != 53:
        raise ValueError("incomplete intervention ledger")
    return {"plain": batch.plain.tolist(), "c": {k: x.tolist() for k, x in c.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    t = time.perf_counter()
    meta = stamp(FILES)
    meta["replay_sha256"] = digest(args.replay)
    gate(json.loads(args.replay.read_bytes()), meta)
    model = Pythia(args.weights)
    sets = {}
    for name in SETS:
        ids, sequences, _ = population(name)
        batch = Batch(model, sequences)
        sets[name] = {"ids": ids, **measure(batch, int(name[-1]))}
        print(name, len(ids), "frames measured", round(time.perf_counter() - t, 1), "s", flush=True)
    save(args.output, {"run": meta, "sets": sets})


if __name__ == "__main__":
    main()
