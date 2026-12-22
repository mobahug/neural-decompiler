"""Disk contracts for the single-prefix experiment."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent/"natural-transfer"
sys.path.insert(1, str(PREV))
from common import PY, GPT, MODELS, LOCAL, key, sha, pinned, WEIGHT, TOKEN, TARGETS  # noqa: E402,F401
from common import check  # noqa: E402,F401

WORK = LOCAL.parent/"single-prefix"
TOL = .005
SEED = 20261224
SAMPLES = ("fresh", "stress", "ud")
SOURCE = ("../natural-transfer/sources.json", "../natural-transfer/hf-pin.json",
          "../natural-transfer/common.py", "../number-transport/compact.py", "../number-transport/solo-lock.json")
BACKEND = ("../natural-transfer/engine.py", "../agreement-transfer/network.py", "../agreement-transfer/stimuli.py")
HF = ("../natural-transfer/reference.py", "../natural-transfer/cross_inputs.py",
      "../natural-transfer/proposals.py", "../natural-transfer/calibration.py", "../natural-transfer/corpus.py")


def load(p):
    return json.loads((HERE/p).read_bytes())


def emit(p, value, compact=False):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=None if compact else 1,
                      separators=(",", ":") if compact else None)+"\n"
    dest = HERE/p
    if dest.exists():
        if dest.read_bytes() != data.encode("utf-8"):
            raise ValueError(f"{dest.name} differs")
        return
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)


def finite(a):
    for k, v in a.items():
        if not np.isfinite(v).all():
            raise ValueError(k)
    return a


def arrays(p):
    with np.load(HERE/p, allow_pickle=False) as f:
        return finite({k: f[k] for k in f.files})


def start(name, files):
    if any((HERE/(name+ext)).exists() for ext in (".npz", ".json")):
        raise FileExistsError(name)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("commit frozen code and inputs before collection")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = ["study.py", "design.md", "inputs.json", *SOURCE, *files]
    info = dict(commit=head, utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                files={f: sha(HERE/f) for f in inputs}, python=sys.version, numpy=np.__version__)
    if "torch" in sys.modules:
        import torch
        info.update(torch=torch.__version__, threads=torch.get_num_threads(), device="cpu", dtype="float32")
    return info, time.monotonic()


def finish(name, info, t, data=None, **kw):
    if data is not None:
        with (HERE/(name+".npz")).open("xb") as f:
            np.savez_compressed(f, **finite(data))
        info["artifact"] = sha(HERE/(name+".npz"))
    info["seconds"] = time.monotonic()-t
    emit(name+".json", dict(run=info, **kw))


def verify(name):
    d = load(name+".json")
    for f, h in d["run"]["files"].items():
        if sha(HERE/f) != h:
            raise ValueError((name, f))
    if "artifact" in d["run"] and sha(HERE/(name+".npz")) != d["run"]["artifact"]:
        raise ValueError(name)
    return d


def private(name):
    path = WORK/(name+".json")
    expected = load("inputs.json")["private"][name]
    if sha(path) != expected:
        raise ValueError(name)
    return load(path)


def rows(name):
    return load(name+".json")["rows"]
