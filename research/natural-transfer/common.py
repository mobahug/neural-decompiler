"""Disk contracts shared by both model readers and the offline analysis."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"number-transport"
ROOT = HERE.parents[1]
sys.path.append(str(OLD))
import compact  # noqa: E402

PY, GPT = "pythia", "gpt2"
MODELS = (PY, GPT)
SITES = ("pythia", "gpt2_literal", "gpt2_refit", "gpt2_local")


def settings(m):
    return SITES[:1] if m == PY else SITES[1:]


ORIGINAL = (10, 1)
TARGETS = {PY: (310, 403), GPT: (318, 389)}
WEIGHT = {PY: "../410.safetensors", GPT: "medium-model.safetensors"}
TOKEN = {PY: "../410-tokenizer.json", GPT: "medium-tokenizer.json"}
LOCAL = HERE.parents[3]/"work"/"natural"
PINS = ("../number-transport/compact.py", "../number-transport/solo-lock.json",
        "../number-transport/axes.npz", "../number-transport/tokens.json")
TOL = .005


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(name):
    return json.loads((HERE/name).read_bytes())


def save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
    with (HERE/path).open("x", encoding="utf-8", newline="\n") as f:
        f.write(text+"\n")


def pinned(root, name):
    path = Path(root)/name
    if sha(path) != read("sources.json")[name]["sha256"]:
        raise ValueError(f"pin mismatch {name}")
    return path


def arrays(path):
    with np.load(HERE/path, allow_pickle=False) as store:
        result = {k: store[k] for k in store.files}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError(path)
    return result


def pack(name, data):
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("nonfinite outputs")
    with (HERE/name).open("xb") as f:
        np.savez_compressed(f, **data)


def start(name, files):
    if any((HERE/f"{name}.{ext}").exists() for ext in ("json", "npz")):
        raise FileExistsError(name)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("uncommitted inputs")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = ["common.py", "sources.json", "design.md", *PINS, *files]
    meta = dict(commit=git, utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                files={p: sha(HERE/p) for p in inputs}, python=sys.version, numpy=np.__version__)
    if "torch" in sys.modules:
        import torch
        meta.update(torch=torch.__version__, threads=torch.get_num_threads(), device="cpu", dtype="float32")
    return meta, time.monotonic()


def finish(name, info, begin, data=None, **kw):
    if data is not None:
        pack(name+".npz", data)
        info["artifact"] = sha(HERE/(name+".npz"))
    info["seconds"] = time.monotonic()-begin
    save(name+".json", dict(run=info, **kw))


def verify(name):
    d = read(name+".json")
    for f, h in d["run"]["files"].items():
        if sha(HERE/f) != h:
            raise ValueError((name, f))
    if "artifact" in d["run"] and sha(HERE/(name+".npz")) != d["run"]["artifact"]:
        raise ValueError(name)
    return d


def check(a, b, label):
    diff = np.abs(np.asarray(a)-np.asarray(b))
    m = float(diff.max(initial=0))
    if not np.isfinite(m) or m > TOL:
        raise ValueError((label, m))
    return m
