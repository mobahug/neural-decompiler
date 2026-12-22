"""Named edge interventions, contrast algebra and write-once run receipts."""
from __future__ import annotations

import datetime as dt
import platform
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np

from stimulus import DEV, HERE, ROOT, TEST, WEIGHTS, digest, prior, read, save

L, H, K = 24, 16, 64
ALL = (1 << L)-1
BANDS = [63 << (6*i) for i in range(4)]
PREVIOUS = [13*H+10, 16*H+12, 22*H+11]
MANIFEST = "3ca40817b4631de23f8ce942cbb4e18d328336f24c95244f37a8c1c8120e93fa"
TOL = .005


class Edit(NamedTuple):
    name: str
    sources: int = 15
    layers: int = ALL
    kind: str = "kv"
    heads: tuple | None = None


SOURCE = [Edit(f"s{i}", i) for i in range(16)]
KEYVAL = [Edit(k, kind=k) for k in ("k", "v")]
BAND = [Edit(f"band{i}", layers=b) for i, b in enumerate(BANDS)]
REST = [Edit(f"rest{i}", layers=b ^ ALL) for i, b in enumerate(BANDS)]
DEPTH = [Edit(f"depth{i}", layers=(1 << i)-1) for i in range(L+1)]
LOCAL = [SOURCE[i] for i in (1, 10, 4, 14, 5, 11)] + KEYVAL + [SOURCE[-1]]
ARMS = LOCAL[:-1] + BAND + REST
PRIMARY = "transport"
SELECTORS = (PRIMARY, "attention", "movement", "direct", "single")
FORECASTS = (PRIMARY, "zero", "subject", "median", "fraction", "ridge", "mass",
             "direct12", "direct384", "transport384")


def selective(lists):
    return [Edit(key, heads=tuple(lists[key])) for key in SELECTORS] + [
        Edit("bypass", heads=tuple(sorted(set(range(L*H))-set(lists[PRIMARY])))),
        Edit("old", heads=tuple(PREVIOUS))]


def plans(lists=None):
    return SOURCE + KEYVAL + BAND + REST + DEPTH + (selective(lists) if lists else [])


def source_bits(g):
    a, p = g["positions"][g["controller"]], g["positions"][2]
    return np.array([0 if i < a else 1 if i == a else 2 if i < p else 4 if i == p else 8
                     for i in range(g["length"]-1)])


def layer_mask(g, plans, layer):
    """[k/v, head, variant, earlier token] masks for the last query only."""
    bits = source_bits(g)
    out = np.zeros((2, H, len(plans), len(bits)), bool)
    for i, e in enumerate(plans):
        if e.layers >> layer & 1:
            heads = slice(None) if e.heads is None else [h for h in range(H) if layer*H+h in e.heads]
            for j, channel in enumerate("kv"):
                if channel in e.kind:
                    out[j, heads, i] = (bits & e.sources) != 0
    return out


def groups():
    if digest(HERE/"tokens.json") != MANIFEST:
        raise ValueError("manifest hash")
    return read("tokens.json")["groups"]


def pair(g, n=None):
    i = np.arange(len(g["tokens"]) if n is None else n)
    bit = 1 << g["controller"]
    return i ^ bit, np.where(i & bit, -1., 1.)


def effects(g, c, edit):
    donor, s = pair(g, len(c))
    return s*(c-c[donor]), s[:, None]*(c[:, None]-edit)


def columns(edits, subset):
    return [edits.index(e) for e in subset]


def checked(a, b, label):
    error = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    if not np.isfinite(error) or error > TOL:
        raise ValueError((label, error))
    return error


def check_edits(g, c, y, edits):
    donor, _ = pair(g, len(c))

    def get(sub):
        return y[:, columns(edits, sub)]

    keys, values = get(KEYVAL).T
    out = dict(clean=checked(c, get([SOURCE[0], DEPTH[0]]).T, "clean"),
               whole=checked(c[donor], get([SOURCE[-1], DEPTH[-1]]).T, "donor"),
               sources=checked(get(SOURCE), get(SOURCE)[donor, ::-1], "source complements"),
               channels=checked(keys, values[donor], "k/v complements"),
               bands=checked(get(BAND), get(REST)[donor], "band complements"),
               first6=checked(get(DEPTH)[:, 6], get(BAND)[:, 0], "depth 6"),
               first18=checked(get(DEPTH)[:, 18], get(REST)[:, 3], "depth 18"))
    if g["positions"][2]+2 == g["length"]:
        out["empty_gap"] = checked(get(SOURCE)[:, :8], get(SOURCE)[:, 8:], "empty gap")
    if len(edits) > len(plans()):
        named = {e.name: v for e, v in zip(edits, y.T, strict=True)}
        out["bypass"] = checked(named[PRIMARY], named["bypass"][donor], "head complements")
    return out


def load_npz(name):
    with np.load(HERE/name, allow_pickle=False) as dat:
        return {k: dat[k] for k in dat.files}


def write_npz(name, data):
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("nonfinite outputs")
    with (HERE/name).open("xb") as f:
        np.savez_compressed(f, **data)


def start(outputs, files):
    if any((HERE/n).exists() for n in outputs):
        raise FileExistsError(outputs)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("commit all inputs before collection")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    info = dict(commit=commit, utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                files={n: digest(HERE/n) for n in ["tokens.json", "contracts.py", "stimulus.py", *files]},
                python=sys.version, os=platform.platform(), numpy=np.__version__, weights=WEIGHTS,
                model=prior.MODEL, revision=prior.REVISION)
    if "torch" in sys.modules:
        import torch
        import safetensors
        info.update(torch=torch.__version__, safetensors=safetensors.__version__,
                    threads=torch.get_num_threads(), device="cpu", dtype="float32")
    return info, time.monotonic()


def finish(info, start_time, name, files, **values):
    info.update(seconds=time.monotonic()-start_time, artifacts={n: digest(HERE/n) for n in files})
    save(HERE/name, dict(run=info, **values))


def validate(name):
    record = read(name)
    for category in ("files", "artifacts"):
        for n, sha in record["run"][category].items():
            if digest(HERE/n) != sha:
                raise ValueError((name, n))
    return record
