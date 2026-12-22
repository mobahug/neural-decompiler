"""Two CPU backends with the same final-query intervention interface."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from common import GPT, HERE, LOCAL, PY, TARGETS, WEIGHT, pinned

sys.path.append(str(HERE.parent/"agreement-transfer"))
from network import Network, projections, dense, mlp, K, H, L, N  # noqa: E402

BATCH = 48
FILES = ["engine.py", "corpus.py", "../agreement-transfer/network.py", "../agreement-transfer/stimuli.py"]


def ln(x, w, name):
    return F.layer_norm(x, (N,), w[name+".weight"], w[name+".bias"], 1e-5)


class Model:
    def __init__(self, m, folder=LOCAL):
        self.m = m
        if m == PY:
            net = Network(folder/WEIGHT[m])
            self.emb, self.read, self.layers = net.emb, net.read, net.layers
            self.final = net.final
        elif m == GPT:
            w = load_file(pinned(folder, WEIGHT[m]))
            self.emb, self.pos = w["wte.weight"], w["wpe.weight"]
            self.read = self.emb[list(TARGETS[m])]
            self.final = {"ln."+s: w["ln_f."+s] for s in ("weight", "bias")}
            self.layers = []
            for l in range(L):
                p = f"h.{l}."
                self.layers.append({k[len(p):]: v for k, v in w.items() if k.startswith(p)})
            if self.emb.shape != (50257, 1024) or self.emb.dtype != torch.float32:
                raise ValueError("unexpected GPT-2 checkpoint")
        else:
            raise ValueError(m)

    def inputs(self, ids):
        x = self.emb[ids].float()
        if self.m == GPT:
            x = x+self.pos[:x.shape[1]]
        return x

    def qkv(self, l, x, positions):
        w = self.layers[l]
        if self.m == PY:
            return projections(w, x, positions)
        values = ln(x, w, "ln_1")@w["attn.c_attn.weight"] + w["attn.c_attn.bias"]
        return tuple(v.reshape(*x.shape[:-1], H, K).transpose(-3, -2) for v in values.chunk(3, -1))

    def out_matrix(self, l):
        w = self.layers[l]
        return w["attention.dense.weight"] if self.m == PY else w["attn.c_proj.weight"].T

    def finish(self, l, x, z):
        w = self.layers[l]
        if self.m == PY:
            return (dense(w, "attention.dense", z)+mlp(w, x))+x
        # GPT-2 has serial attention and MLP residuals. Its Conv1D weights
        # are stored input-by-output, unlike NeoX's linear layers.
        h = x+(z@w["attn.c_proj.weight"]+w["attn.c_proj.bias"])
        a = ln(h, w, "ln_2")@w["mlp.c_fc.weight"] + w["mlp.c_fc.bias"]
        a = .5*a*(1+torch.tanh(math.sqrt(2/math.pi)*(a+.044715*a.pow(3))))
        return h+(a@w["mlp.c_proj.weight"]+w["mlp.c_proj.bias"])

    def contrast(self, x):
        y = F.linear(ln(x, self.final, "ln"), self.read).double()
        return y[..., 0]-y[..., 1]

    def logit_axis(self, site):
        l, h = site
        grad = (self.read[0].double()-self.read[1].double())*self.final["ln.weight"].double()
        w = self.out_matrix(l)[:, h*K:(h+1)*K].double()
        return ((grad-grad.mean())@w).numpy()


@dataclass
class Bank:
    x: list
    q: list
    k: list
    v: list
    att: list
    z: list
    c: torch.Tensor
    size: int


def attention(q, k, v, causal):
    scores = (q @ k.transpose(-2, -1))/8
    a = scores.masked_fill(causal, -torch.inf).softmax(-1)
    z = (a@v).transpose(1, 2).reshape(len(q), q.shape[2], N)
    return z, a


def ordinary(net, ids, derivatives=False):
    """For calibration differentiate c with respect to the mixed output before W_O."""
    x = net.inputs(torch.as_tensor(ids))
    x.requires_grad_(derivatives)
    t = x.shape[1]
    bank = Bank([], [], [], [], [], [], None, t)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
    positions = torch.arange(t)
    tape = []
    for l in range(L):
        bank.x.append(x[:, -1].detach().contiguous())
        q, k, v = net.qkv(l, x, positions)
        z, a = attention(q, k, v, mask)
        if derivatives:
            tape.append(z)
        bank.q.append(q[:, :, -1].detach().contiguous())
        bank.k.append(k.detach().contiguous())
        bank.v.append(v.detach().contiguous())
        bank.att.append(a[:, :, -1].detach().contiguous())
        bank.z.append(z[:, -1].detach().contiguous())
        x = net.finish(l, x, z)
    c = net.contrast(x[:, -1])
    bank.c = c.detach()
    if derivatives:
        grads = torch.autograd.grad(c.sum(), tape)
        return bank, torch.stack([u[:, -1].double().sum(0).reshape(H, K) for u in grads])
    return bank


def local_all(bank, l, donors, n):
    """Full earlier K/V swap for every head, with the original query and self."""
    k = torch.cat((bank.k[l][donors, :, :-1], bank.k[l][:n, :, -1:]), dim=2)
    v = torch.cat((bank.v[l][donors, :, :-1], bank.v[l][:n, :, -1:]), dim=2)
    a = ((bank.q[l][:n, :, None]@k.transpose(-1, -2))/8).softmax(-1)
    return (a@v)[:, :, 0]


def observed(bank, site, s, donors):
    """Two attention weights and value changes for ordinary rows and ordinary donors."""
    l, h = site
    n = len(s)
    r = torch.arange(n)[:, None]
    p = torch.as_tensor(s)[:, None]+torch.arange(2)
    mass = bank.att[l][r, h, p]
    delta = bank.v[l][donors[:, None], h, p]-bank.v[l][r, h, p]
    parts = mass[..., None]*delta
    return mass.double().numpy(), parts.numpy(), bank.z[l][:n].reshape(n, H, K)[:, h].double().numpy()


def batches(dataset, model, eligible_only=False):
    rows = dataset["rows"]
    bins = defaultdict(list)
    for i, row in enumerate(rows):
        if not eligible_only or row["paired"]:
            bins[len(row["models"][model]["ids"]), row["paired"]].append(i)
    for (length, paired), ids in sorted(bins.items()):
        capacity = max(8, min(BATCH, 1000//length)) if paired else max(8, min(2*BATCH, 2000//length))
        for lo in range(0, len(ids), capacity):
            ix = np.array(ids[lo:lo+capacity])
            source = [rows[i]["models"][model] for i in ix]
            x = np.array([s["ids"] for s in source])
            subject = np.array([s["ends"][rows[i]["subject"]] for s, i in zip(source, ix, strict=True)])
            if paired:
                alt = x.copy()
                alt[np.arange(len(ix)), subject] = [s["replacement"] for s in source]
                if not ((x != alt).sum(1) == 1).all() or not (subject <= length-3).all():
                    raise ValueError("misaligned pair")
                x = np.concatenate([x, alt])
            yield ix, x, subject, paired


def later(net, bank, l, x, masks=None):
    """One step at t. Each variant has a live self vector and fixed earlier positions."""
    n = len(x)
    q, self_k, self_v = net.qkv(l, x, torch.tensor([bank.size-1]))
    k, v = bank.k[l][:n, :, :-1], bank.v[l][:n, :, :-1]
    scores = q @ k.transpose(-2, -1)
    if masks is not None:
        dk, dv = bank.k[l][n:, :, :-1], bank.v[l][n:, :, :-1]
        scores = torch.where(masks, q@dk.transpose(-2, -1), scores)
    self_score = (q*self_k).sum(-1, keepdim=True)
    pattern = (torch.cat([scores, self_score], dim=-1)/8).softmax(-1)
    a = pattern[..., :-1]
    if masks is None:
        prefix = a@v
    else:
        prefix = a.masked_fill(masks, 0.)@v+a.masked_fill(~masks, 0.)@dv
    z = (prefix+pattern[..., -1:]*self_v).transpose(1, 2).reshape_as(x)
    return net.finish(l, x, z)


def at_site(net, bank, site, changes):
    """Add changes before the head's output projection, then recompute every later block."""
    n, variants, _ = changes.shape
    l, h = site
    z = bank.z[l][:n, None].expand(-1, variants, -1).clone()
    z[..., h*K:(h+1)*K] += changes
    x = net.finish(l, bank.x[l][:n, None], z)
    for step in range(l+1, L):
        x = later(net, bank, step, x)
    return net.contrast(x).numpy()
