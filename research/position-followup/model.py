"""An offline, forward-only NumPy reader for the one pinned Pythia checkpoint.

The plain pass is dense. An intervention can only change the final position, so
earlier positions' K,V tensors can be reused exactly. No Transformers or pickle.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inputs import WEIGHTS, digest, nouns

D, H, K, L = 1024, 16, 64, 24
F = np.float32


def gelu(x):
    """Gaussian error linear unit, using the system libm erf, no tanh approximation."""
    a = (x.astype(np.float64) / math.sqrt(2)).ravel()
    e = np.fromiter(map(math.erf, a), np.float64, count=a.size).reshape(x.shape)
    return (x * (0.5 + 0.5 * e)).astype(F)


def linear(x, weights, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def norm(x, weights, name):
    xc = x - x.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + F(1e-5))
    return (xc / scale) * weights[name + ".weight"] + weights[name + ".bias"]


def rotate(x, positions):
    """NeoX split-half RoPE on the first 16 coordinates only."""
    a = positions[..., None, None] * (10000.0 ** (-np.arange(8) / 8.0))
    c, s = np.cos(a).astype(F), np.sin(a).astype(F)
    lo, hi = x[..., :8], x[..., 8:16]
    return np.concatenate([lo * c - hi * s, hi * c + lo * s, x[..., 16:]], axis=-1)


def attention_weights(logits, mask):
    masked = np.where(mask, logits * F(0.125), -np.inf)
    unnorm = np.exp(masked - masked.max(axis=-1, keepdims=True))
    return unnorm / unnorm.sum(axis=-1, keepdims=True)


def projections(x, layer, positions):
    z = norm(x, layer, "input_layernorm")
    qkv = linear(z, layer, "attention.query_key_value").reshape(*x.shape[:-1], H, 3, K)
    q, k, v = (qkv[..., i, :] for i in range(3))
    return rotate(q, positions), rotate(k, positions), v


def finish(x, layer, z):
    """Attention and MLP both read x (parallel residual)."""
    out = linear(z.reshape(x.shape), layer, "attention.dense")
    y = norm(x, layer, "post_attention_layernorm")
    y = gelu(linear(y, layer, "mlp.dense_h_to_4h"))
    return (out + linear(y, layer, "mlp.dense_4h_to_h")) + x


class Pythia:
    def __init__(self, path):
        path = Path(path)
        # Bind the complete, non-executable tensor file before interpreting its header.
        if digest(path) != WEIGHTS:
            raise ValueError("Pythia-410M file differs from 103's pin")
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        raw = np.memmap(path, mode="r", dtype="u1", offset=n + 8)

        def tensor(name):
            meta = header[name]
            start, end = meta["data_offsets"]
            if meta["dtype"] != "F16":
                raise ValueError(name)
            return raw[start:end].view("<f2").reshape(meta["shape"])

        self.embed = tensor("gpt_neox.embed_in.weight")
        self.final = {f"ln.{k}": tensor(f"gpt_neox.final_layer_norm.{k}").astype(F)
                      for k in ("weight", "bias")}
        # Softmax cancels within each pair. The average difference commutes
        # with the linear unembedding. Compute the difference in float64.
        pairs = tensor("embed_out.weight")[np.array(nouns())].astype(np.float64)
        self.read = (pairs[:, 0] - pairs[:, 1]).mean(axis=0)
        self.layers = []
        for i in range(L):
            p = f"gpt_neox.layers.{i}."
            block = {name[len(p):]: tensor(name).astype(F) for name in header
                     if name.startswith(p) and name[len(p):] != "attention.bias"
                     and name.endswith((".weight", ".bias"))}
            if len(block) != 12:
                raise ValueError((i, list(block)))
            self.layers.append(block)

    def contrast(self, x):
        return norm(x, self.final, "ln").astype(np.float64) @ self.read


@dataclass
class State:
    """Plain target input, K,V at all keys and target attention/output."""
    x: np.ndarray                 # [batch,D]
    keys: np.ndarray              # [batch,H,length,K]
    values: np.ndarray            # [batch,H,length,K]
    attention: np.ndarray         # [batch,H,length]
    z: np.ndarray                 # [batch,H,K]


class Batch:
    """Rows are paired, one then two. Prompts are left-padded and always end at -1."""
    def __init__(self, model, sequences):
        self.model = model
        width = max(map(len, sequences))
        self.n = len(sequences)
        ids = np.zeros((self.n, width), dtype=np.int64)
        for i, seq in enumerate(sequences):
            ids[i, -len(seq):] = seq
        self.pos = np.arange(width)[None, :] - width + np.array(list(map(len, sequences)))[:, None]
        self.valid = self.pos >= 0
        # Padded queries can attend only to themselves. All real queries ignore padding.
        mask = (np.tri(width, dtype=bool)[None, :, :] & self.valid[:, None, :]) | np.eye(width, dtype=bool)
        x = model.embed[ids].astype(F)
        self.states = []
        for layer in model.layers:
            q, k, v = (a.transpose(0, 2, 1, 3) for a in projections(x, layer, self.pos))
            att = attention_weights(q @ k.swapaxes(-1, -2), mask[:, None, :, :])
            z = (att @ v).transpose(0, 2, 1, 3)
            self.states.append(State(x[:, -1].copy(), k, v, att[:, :, -1].copy(), z[:, -1].copy()))
            x = finish(x, layer, z)
        self.last = x[:, -1].copy()
        self.plain = model.contrast(self.last)
        if not np.isfinite(self.plain).all() or np.any(np.abs(self.plain[1::2] - self.plain[::2]) < 0.1):
            raise ValueError("nonfinite or weak shift")

    def attention(self, x, i):
        """For [variants,batch,D] targets use fresh Q,K,V and cached earlier tokens."""
        st = self.states[i]
        q, k, v = projections(x, self.model.layers[i], self.pos[:, -1])
        logits = np.einsum("rbhd,bhsd->rbhs", q, st.keys)
        logits[..., -1] = (q * k).sum(axis=-1)
        att = attention_weights(logits, self.valid[:, None, :])
        z = np.einsum("rbhs,bhsd->rbhd", att[..., :-1], st.values[:, :, :-1])
        z += att[..., -1:] * v
        return z, att, v

    def advance(self, x, start, stop, fixed=None):
        """Run layers [start,stop). fixed maps (layer,head) to (variant indices, replacement z)."""
        for i in range(start, stop):
            z, _, _ = self.attention(x, i)
            if fixed:
                for (j, h), (indices, targets) in fixed.items():
                    if j == i:
                        z[indices, :, h] = targets
            x = finish(x, self.model.layers[i], z)
        return x

    def project(self, delta, layer, head):
        """Map one head's change from head space into the residual stream."""
        w = self.model.layers[layer]["attention.dense.weight"]
        return delta @ w[:, head * K:(head + 1) * K].T
