"""Shared file contracts and task scoring. NumPy only."""
import datetime as dt
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from protocol import HERE, PATTERNS, ROOT, WEIGHTS, digest, read

MANIFEST = "a1fce49bb820fa2779cdda190b54ecc72689032307d19ed904443468f7f8bada"
CORE = ("design.md", "manifest.json", "protocol.py", "records.py",
        "../agreement-transfer/stimuli.py", "../agreement-transfer/network.py")


def guard(*paths):
    for p in paths:
        if (HERE / p).exists():
            raise FileExistsError(p)


def manifest():
    if digest(HERE/"manifest.json") != MANIFEST:
        raise ValueError("unrecognized manifest")
    return read("manifest.json")


def run(files):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if git("status", "--porcelain"):
        raise ValueError("commit inputs before running")
    manifest()
    return {"commit": git("rev-parse", "HEAD"), "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "weights": WEIGHTS, "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "files": {p: digest(HERE/p) for p in (*CORE, *files)}}


def validate(meta):
    for p, sha in meta["files"].items():
        if digest(HERE/p) != sha:
            raise ValueError("changed input: "+p)


def write_arrays(name, arrays):
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("nonfinite data")
    with (HERE/name).open("xb") as f:
        np.savez_compressed(f, **arrays)


def arrays(name):
    with np.load(HERE/name, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def numbers(nrows, width):
    if nrows % (1 << width):
        raise ValueError("incomplete factorial cells")
    return 1.-2.*((np.arange(nrows)[:, None] >> np.arange(width)) & 1)


def partners(nrows, width):
    return np.arange(nrows)[:, None] ^ (1 << np.arange(width))


def task(code, c):
    width, role = len(PATTERNS[code][1]), int(code[1])-1
    n = numbers(len(c), width)
    s = n[:, role]
    mixed = n.min(1) != n.max(1)
    hard = (n.sum(1)*s == 2-width)
    correct = c*s > 0
    sg = s == 1
    gap = c[sg]-c[~sg]
    if not np.all(np.flatnonzero(sg) ^ (1 << role) == np.flatnonzero(~sg)):
        raise ValueError("flip mismatch")
    mixed_acc = float(correct[mixed].mean())
    by_sign = [float(correct[mixed & (s == value)].mean()) for value in (1, -1)]
    med, pos = float(np.median(gap)), float((gap > 0).mean())
    return {"n": len(c), "correct": int(correct.sum()), "mixed": int(mixed.sum()),
            "mixed_correct": int(correct[mixed].sum()), "mixed_acc": mixed_acc,
            "mixed_sg_pl": by_sign, "hard": int(hard.sum()), "hard_acc": float(correct[hard].mean()),
            "median_gap": med, "positive_fraction": pos,
            "pass": mixed_acc >= .60 and min(by_sign) >= .50 and med >= 1. and pos >= .75}
