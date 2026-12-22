"""Pinned Pythia-410M, CPU, float32, unpadded fixed length batches, no BOS.

The sole entry point for unedited prompts verifies the token manifest. Each target
has both subject variants. The final token of the prefix predicts the following verb.
"""
from __future__ import annotations

import datetime as dt
import platform
import subprocess
import sys
from pathlib import Path

import safetensors
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from stimuli import HERE, MODEL, REVISION, ROOT, WEIGHTS, digest, load

MANIFEST = "bc78795569dd302d9280c7bfe2e7d580b5d4a204fd0a559cda4103cd0f69a77e"
N, H, K, L = 1024, 16, 64, 24
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def run_info(names, clean=True):
    if clean and subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("commit protocol and inputs before collection")
    return {"commit": revision(), "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "files": {name: digest(HERE / name) for name in names},
            "python": sys.version, "torch": torch.__version__, "safetensors": safetensors.__version__,
            "os": platform.platform(), "threads": torch.get_num_threads(),
            "model": MODEL, "revision": REVISION, "weight_sha256": WEIGHTS,
            "stimuli_sha256": MANIFEST, "device": "cpu", "dtype": "float32"}


def rows(group):
    if digest(HERE / "stimuli.json") != MANIFEST:
        raise ValueError("stimuli differ from the token-only freeze")
    return load("stimuli.json")["groups"][group]


def exchange(x):
    return x.reshape(-1, 2, *x.shape[1:]).flip(1).reshape_as(x)


def norm(w, name, x):
    return F.layer_norm(x, (N,), w[name+".weight"], w[name+".bias"], 1e-5)


def dense(w, name, x):
    return F.linear(x, w[name+".weight"], w[name+".bias"])


def rope(x, pos):
    angle = torch.outer(pos.float(), 10000 ** (-torch.arange(8).float()/8))
    u, v = x[..., :8], x[..., 8:16]
    return torch.cat((u*angle.cos()-v*angle.sin(), v*angle.cos()+u*angle.sin(), x[..., 16:]), -1)


def projections(w, x, pos):
    projected = dense(w, "attention.query_key_value", norm(w, "input_layernorm", x))
    q, k, v = projected.reshape(*x.shape[:-1], H, 3, K).unbind(-2)
    q, k, v = [a.transpose(-3, -2) for a in (q, k, v)]
    return rope(q, pos), rope(k, pos), v


def mlp(w, x):
    return dense(w, "mlp.dense_4h_to_h", F.gelu(dense(w, "mlp.dense_h_to_4h", norm(w, "post_attention_layernorm", x))))


def block(w, x):
    pos = torch.arange(x.shape[-2])
    q, k, v = projections(w, x, pos)
    scores = (q @ k.transpose(-2, -1)) / 8
    mask = torch.triu(torch.ones(len(pos), len(pos), dtype=torch.bool), diagonal=1)
    a = scores.masked_fill(mask, -torch.inf).softmax(-1)
    z = (a @ v).transpose(-3, -2).reshape_as(x)
    y = (dense(w, "attention.dense", z) + mlp(w, x)) + x
    return y, k, v, a, z


class Network:
    def __init__(self, path):
        if digest(path) != WEIGHTS:
            raise ValueError("checkpoint differs from pin")
        tensors = load_file(path)
        self.emb = tensors["gpt_neox.embed_in.weight"]
        self.read = tensors["embed_out.weight"][[310, 403]].float()
        self.final = {"ln."+s: tensors["gpt_neox.final_layer_norm."+s].float() for s in ("weight", "bias")}
        self.layers = []
        for l in range(L):
            p = f"gpt_neox.layers.{l}."
            w = {k[len(p):]: v.float() for k, v in tensors.items() if k.startswith(p)
                 and k != p+"attention.bias" and k.endswith((".weight", ".bias"))}
            if len(w) != 12:
                raise ValueError(l)
            self.layers.append(w)

    def contrast(self, x):
        out = F.linear(norm(self.final, "ln", x), self.read).double()
        return out[..., 0] - out[..., 1]

    def plain(self, group):
        tokens = torch.tensor([t for f in rows(group) for t in f["tokens"]])
        x = self.emb[tokens].float()
        out = {"tokens": tokens, "x0": x}
        for l, w in enumerate(self.layers):
            x, k, v, a, z = block(w, x)
            out.update({f"x{l+1}": x, f"k{l}": k, f"v{l}": v, f"a{l}": a[:, :, -1], f"z{l}": z[:, -1]})
        out["c"] = self.contrast(x[:, -1])
        if not torch.isfinite(out["c"]).all():
            raise ValueError("nonfinite plain run")
        return {k: v.contiguous().clone() for k, v in out.items()}


def capture(model, group, folder):
    path = Path(folder) / f"plain-{group}.safetensors"
    if path.exists():
        raise FileExistsError(path)
    state = model.plain(group)
    save_file(state, path)
    return state, digest(path)


def cached(folder, group, sha):
    path = Path(folder) / f"plain-{group}.safetensors"
    if digest(path) != sha:
        raise ValueError("cache authentication")
    return load_file(path)
