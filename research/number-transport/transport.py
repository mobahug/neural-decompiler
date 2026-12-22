"""Ordinary traces, local forecasts and live final-token interventions.

The variant dimension becomes a batch of queries against ONE earlier prefix
per recipient. Only the self row evolves differently for each intervention.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from contracts import H, K, L, LOCAL, checked, layer_mask, pair, source_bits
from network import Network, block, dense, mlp, projections  # noqa: F401

BATCH = 96
N = K*H


@dataclass
class Trace:
    x: list
    kv: list
    attention: list
    z: list
    c: torch.Tensor
    donor: torch.Tensor
    sign: torch.Tensor
    pos: torch.Tensor


@torch.no_grad()
def ordinary(net, g, ids):
    donor, sign = pair(g, len(ids))
    x = net.emb[torch.as_tensor(ids)].float()
    xs, kv, attention, z = [x[:, -1].contiguous()], [], [], []
    for w in net.layers:
        x, k, v, a, head = block(w, x)
        xs.append(x[:, -1].contiguous())
        kv.append((k[:, :, :-1].contiguous(), v[:, :, :-1].contiguous()))
        attention.append(a[:, :, -1, :-1].contiguous())
        z.append(head[:, -1].contiguous())
    return Trace(xs, kv, attention, z, net.contrast(xs[-1]), torch.tensor(donor),
                 torch.tensor(sign).float(), torch.tensor([g["length"]-1]))


def batches(net, g):
    if BATCH % 8 or len(g["tokens"]) % 8:
        raise ValueError("batches must keep all masks together")
    for start in range(0, len(g["tokens"]), BATCH):
        yield ordinary(net, g, g["tokens"][start:start+BATCH])


def mix(w, x, bank, l, mask=None):
    """x has shape [recipients, variants, 1024]. Give each query its own self."""
    q, self_k, self_v = projections(w, x, bank.pos)
    k, v = bank.kv[l]
    score = q @ k.transpose(-2, -1)
    if mask is not None:
        dk, dv = k[bank.donor], v[bank.donor]
        score = torch.where(mask[0], q @ dk.transpose(-2, -1), score)
    self_score = (q*self_k).sum(-1, keepdim=True)
    pattern = (torch.cat([score, self_score], dim=-1)/8).softmax(-1)
    earlier = pattern[..., :-1]
    if mask is None:
        prefix = earlier @ v
    else:
        prefix = earlier.masked_fill(mask[1], 0.) @ v + earlier.masked_fill(~mask[1], 0.) @ dv
    return (prefix + pattern[..., -1:]*self_v).transpose(1, 2).reshape_as(x)


def update(w, x, z):
    return (dense(w, "attention.dense", z) + mlp(w, x)) + x


def adjoints(net, bank):
    """Differentiate the live final-token computation, with prefix edges fixed."""
    x = bank.x[0][:, None].detach().requires_grad_()
    zs = []
    for l, w in enumerate(net.layers):
        z = mix(w, x, bank, l)
        zs.append(z)
        x = update(w, x, z)
    c = net.contrast(x[:, 0])
    error = checked(c.detach().numpy(), bank.c.numpy(), "ordinary differentiable replay")
    dz = torch.autograd.grad(c.sum(), zs)
    return torch.stack([u[:, 0].double().sum(0) for u in dz]).reshape(L, H, K), error


def final_grad(net, bank):
    x = bank.x[-1].detach().requires_grad_()
    return torch.autograd.grad(net.contrast(x).sum(), x)[0]


@torch.no_grad()
def run_edits(net, g, bank, edits):
    x = bank.x[0][:, None].expand(-1, len(edits), -1)
    for l, w in enumerate(net.layers):
        mask = torch.from_numpy(layer_mask(g, edits, l))
        z = mix(w, x, bank, l, mask)
        x = update(w, x, z)
    return net.contrast(x).numpy()


@torch.no_grad()
def isolated(net, bank, l, local):
    """Intervene on one head once. Start at its first possible effect.

    Before l, the recipient trace is exact. At l the parallel MLP is the
    ordinary one, and replacing that head's input has an additive effect
    on x[l+1]. All subsequent blocks use live self and ordinary prefix.
    """
    w = net.layers[l]
    delta = (local - bank.z[l]).reshape(-1, H, K)
    weight = w["attention.dense.weight"].reshape(N, H, K)
    change = torch.einsum("bhk,dhk->bhd", delta, weight)
    x = bank.x[l+1][:, None] + change
    for j in range(l+1, L):
        layer = net.layers[j]
        x = update(layer, x, mix(layer, x, bank, j))
    return net.contrast(x)


def features(net, g, bank, directions, *, singles):
    """Local responses. No edited residual state enters the forecast."""
    logit = final_grad(net, bank)
    return _features(net, g, bank, directions, logit, singles)


@torch.no_grad()
def _features(net, g, bank, directions, logit, singles):
    atoms = torch.from_numpy(layer_mask(g, LOCAL, 0))
    earlier = torch.tensor(source_bits(g) > 0)
    out = {k: [] for k in ("transport", "direct", "mass")}
    if singles:
        out.update(single=[], movement=[], attention=[])
    for l, w in enumerate(net.layers):
        x = bank.x[l][:, None].expand(-1, len(LOCAL), -1)
        z = mix(w, x, bank, l, atoms)
        oriented = bank.sign[:, None, None]*(bank.z[l][:, None]-z)
        oriented = oriented.reshape(len(x), len(LOCAL), H, K)
        proj = (logit @ w["attention.dense.weight"]).reshape(-1, 1, H, K)
        out["transport"].append((oriented*directions[l]).sum(-1))
        out["direct"].append((oriented*proj).sum(-1))
        # Mean fractional mass across K and V. Only earlier tokens from S on
        # can vary in a pair. The denominator is summed over all layer-heads.
        mass = (bank.attention[l][:, :, None]*atoms.float().mean(0)).sum(-1)
        out["mass"].append(mass.transpose(1, 2))
        if singles:
            out["movement"].append(oriented[:, -1].norm(dim=-1))
            out["attention"].append(bank.attention[l][:, :, g["positions"][g["controller"]]])
            out["single"].append(isolated(net, bank, l, z[:, -1]))
    values = {k: torch.cat(v, dim=-1).numpy() for k, v in out.items()}
    if not earlier.any() or (values["mass"][:, -1].sum(-1) <= 0).any():
        raise ValueError("no earlier attention")
    return values
