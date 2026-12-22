"""Replay a bounded set of archived 106 measurements, without running a 106 phase."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from inputs import HERE, HEADS, MODEL, PINS, REVISION, ROOT, SETS, WEIGHTS, digest, population
from model import Batch, Pythia
from patches import reference_arms, score, shares

BOUND = ("protocol.md", "data-note.md", "inputs.py", "model.py", "patches.py", "replay.py")
TOL = {"shift": 0.005, "attention": 0.001, "shares": 0.002, "no_change": 0.001, "all_sources": 0.001}


def stamp(files):
    return {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": MODEL, "revision": REVISION, "weight_sha256": WEIGHTS,
        "code": {name: digest(HERE / name) for name in files},
        "sources": {p.relative_to(ROOT).as_posix(): h for p, h in PINS.items()},
        "platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
        "blas_threads_env": os.environ.get("OPENBLAS_NUM_THREADS"), "dtype": "float32",
    }


def save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def compare(batch, ids, distance, ref):
    record = {k: {"n": 0, "max_abs": -1} for k in TOL}

    def check(key, x, y, field):
        a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if a.shape != b.shape or not np.isfinite(a - b).all():
            raise ValueError(f"{field} shape or finiteness")
        k = int(np.argmax(abs(a - b)))
        e = float(abs(a[k] - b[k]))
        record[key]["n"] += int(a.size)
        if e > record[key]["max_abs"]:
            record[key].update(max_abs=e, field=field, frame=ids[k if a.size == len(ids) else k // 2],
                               observed=float(a[k]), expected=float(b[k]))

    check("shift", batch.plain[1::2] - batch.plain[::2], [ref["full"][j] for j in ids], "two-one")
    for where, data in ref["attention_per_frame"].items():
        col = {"cue": -distance - 1, "mid": -2, "offset2": -3}[where]
        rows = {h: batch.states[i].attention[:, n, col].astype(float).reshape(-1, 2).mean(1)
                for h, (i, n) in HEADS.items()}
        rows["T"] = np.mean(list(rows.values()), axis=0)
        if set(rows) != set(data):
            raise ValueError(where)
        for h, values in rows.items():
            check("attention", values, [data[h][j] for j in ids], f"{h}/{where}")

    observed = score(batch, reference_arms(batch, distance, ref))
    check("no_change", observed.pop("no-change"), batch.plain, "target replay")
    check("all_sources", observed.pop("all-sources"), observed["T-whole"], "all vs whole")
    for arm, c in observed.items():
        for label, values in shares(batch.plain, c).items():
            expected = ref["per_arm"][arm][label]
            check("shares", values, [expected[j] for j in ids], f"{arm}/{label}")
    return {"frames": len(ids), "arms": list(observed), "checks": record,
            "passed": all(0 <= v["max_abs"] <= TOL[k] for k, v in record.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    t = time.perf_counter()
    meta = stamp(BOUND)
    model = Pythia(args.weights)
    records = {}
    for name in SETS:
        ids, seqs, ref = population(name)
        batch = Batch(model, seqs)
        records[name] = compare(batch, ids, int(name[-1]), ref)
        print(name, round(time.perf_counter() - t, 1), records[name]["passed"],
              {k: v["max_abs"] for k, v in records[name]["checks"].items()}, flush=True)
    ok = all(r["passed"] for r in records.values())
    save(args.output, {"run": meta, "tolerances": TOL, "sets": records, "passed": ok})
    if not ok:
        raise SystemExit("replay failed")


if __name__ == "__main__":
    main()
