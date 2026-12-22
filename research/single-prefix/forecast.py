"""Collect first the raw guesses and then the address-assisted predictions."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from study import BACKEND, HERE, MODELS, WORK, check, finish, private, sha, start
from prefix import H, K, L, batches
from recurrence import CACHE
from one import Predictor, OUTPUTS, SELECTORS, READOUTS

FILES = [*BACKEND, "extensions.md", "prefix.py", "roles.py", "baselines.py", "recurrence.py", "extras.py",
         "one.py", "forecast.py", "lock.json", "lock.npz"]


def guard(kind):
    """Fail on accidental reads of restricted files, including either donor source."""
    denied = [WORK/f for f in ("fit.json", "tune.json", "scoring.json")]
    if kind == "raw":
        denied.append(WORK/"address.json")
    denied += [HERE/f for f in ("fit-index.json", "tune-index.json", "test-index.json", "fitted.npz",
                                "tuned.npz", "raw.npz", "given.npz", "judge.npz")]
    restricted = set(p.resolve() for p in denied if p != HERE/(kind+".npz"))
    def audit(event, args):
        if event == "open" and isinstance(args[0], str):
            if (args[1] is None or "r" in args[1]) and Path(args[0]).resolve() in restricted:
                raise PermissionError(args[0])
    sys.addaudithook(audit)


def run(kind, m, rows, pos, t):
    predictor = Predictor(m)
    data = {}
    keep = kind == "given"
    if keep:
        path = WORK/(m+"-signals.npy")
        if path.exists():
            raise FileExistsError(path)
        v = np.lib.format.open_memmap(path, mode="w+", dtype="float32",
                                      shape=(len(rows), len(CACHE), L, 2, H, K))
    seen = np.zeros(len(rows), int)
    for count, (ix, ids) in enumerate(batches(rows)):
        supplied = None if pos is None else pos[ix]
        result, cache = predictor.predict_ids(ids, supplied, keep)
        for k, part in result.items():
            if k not in data:
                data[k] = np.full((len(rows), *part.shape[1:]), -1 if part.dtype.kind in "iu" else np.nan,
                                  dtype=int if part.dtype.kind in "iu" else float)
            data[k][ix] = part
        if keep:
            values = cache.numpy()
            if not np.isfinite(values).all():
                raise ValueError("nonfinite signal")
            v[ix] = values
        seen[ix] += 1
        if count % 20 == 0:
            print(m, kind, count, seen.sum(), round(time.monotonic()-t, 1))
    np.testing.assert_array_equal(seen, 1)
    np.testing.assert_array_equal(data["position"], data["choices"][:, 0] if pos is None else pos)
    err = check(data["edited"][:, OUTPUTS.index("zero")], data["c"], "ordinary")
    checks = dict(n=len(rows), zero=err)
    if keep:
        v.flush()
        del v
        checks["signals"] = sha(path)
    return {m+"_"+k: a for k, a in data.items()}, checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("raw", "given"))
    kind = p.parse_args().kind
    info, t = start(kind, FILES+(["raw.json"] if kind == "given" else []))
    guard(kind)
    rows = private("recipient")
    pos = private("address") if kind == "given" else None
    data, checks = {}, {}
    for m in MODELS:
        vals, checks[m] = run(kind, m, rows[m], None if pos is None else np.asarray(pos[m]), t)
        data.update(vals)
        print(m, checks[m])
    finish(kind, info, t, data, checks=checks, outputs=OUTPUTS, picks=SELECTORS, direct=READOUTS,
           vectors=CACHE if kind == "given" else [])
