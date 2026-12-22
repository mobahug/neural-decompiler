"""Generate the subject and successor value changes from a single ordinary bank.

The candidate computation is determined by one embedding displacement, the
recipient routing coefficients and the two local block updates. No replacement
token, token table, donor forward or fitted successor state is needed by it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from study import PY
from prefix import H, L, K, N, advance, local, positions, routing, sources, start_query

GRID = (0., .5, .75, 1., 1.25, 1.5, 2., 3.)
TUNED = ("frozen", "only_s", "static", "hybrid", "live", "static_j")
BASIC = ("zero", "only_s", "static", "hybrid")
MODES = ("frozen", "live", "only_s", "static", "hybrid", "zero", "isolate_j", "static_j",
         "drop_j", "mean_edge", "no_mlp", "random", "live_values", "frozen_kv")
CACHE = ("frozen", "live")


@dataclass(frozen=True)
class Arm:
    mode: str
    gain: float

    @property
    def path(self):
        if self.mode in ("zero", "static", "static_j"):
            return None
        if self.mode in ("mean_edge", "no_mlp", "random"):
            return self.mode, self.gain
        return ("live" if self.mode in ("live", "live_values") else "frozen"), self.gain


def confirm(gain):
    return [Arm(k, gain.get(k, gain["live"] if k == "live_values" else gain["frozen"])) for k in MODES]


def calibrate():
    return [Arm("zero", 0.)]+[Arm(k, g) for g in GRID[1:] for k in TUNED]


def coefficients(params, m):
    return {k: torch.from_numpy(params[m+"_"+k]) for k in ("axis", "orthogonal", "mean_attention", "mean_value")}


def rotary(x, p):
    """Apply NeoX's partial rotary map with per-row absolute source positions."""
    angle = p[:, None, None, :, None].float()*(10000**(-torch.arange(8).float()/8))
    u, v = x[..., :8], x[..., 8:16]
    return torch.cat((u*angle.cos()-v*angle.sin(), v*angle.cos()+u*angle.sin(), x[..., 16:]), -1)


def projections(net, l, x, p):
    b, v = x.shape[:2]
    q, k, val = [a.reshape(b, H, v, 2, K) for a in net.qkv(l, x.reshape(b, 2*v, N), torch.zeros(2*v))]
    if net.m == PY:
        q, k = rotary(q, p), rotary(k, p)
    return q, k, val


def dynamic(state, l, p, q, dk, dv):
    """Rescore only S and J, leaving other prefixes outside this local computation."""
    b, _, count, _, _ = q.shape
    scores = (q.flatten(2, 3)@state.k[l].transpose(-1, -2)).reshape(b, H, count, 2, -1)
    ix = p[:, None, None, None].expand(-1, H, count, 2, -1)
    scores.scatter_add_(-1, ix, q@dk.transpose(-1, -2))
    mask = torch.arange(state.size) > p[:, None, None, :, None]
    a = (scores/8).masked_fill(mask, -torch.inf).softmax(-1)
    z = (a.flatten(2, 3)@state.v[l]).reshape(b, H, count, 2, K)+a.gather(-1, ix)@dv
    return z.permute(0, 2, 3, 1, 4).reshape(b, count, 2, N)


def layer(net, state, l, p, delta, paths, params):
    """Incoming V perturbations propagate through A_SS, A_JS and A_JJ."""
    base_x = local(state.x[l], p)[:, None]
    base_z = local(state.z[l], p)[:, None]
    x = base_x+delta
    q, k, val = projections(net, l, x, p)
    dk = k-sources(state.k[l], p).transpose(1, 2)[:, :, None]
    dv = val-sources(state.v[l], p).transpose(1, 2)[:, :, None]
    route = routing(state, l, p)[:, :, None].expand(-1, -1, len(paths), -1, -1).clone()
    live = []
    for j, (kind, _) in enumerate(paths):
        if kind == "live":
            live.append(j)
        if kind == "mean_edge":
            route[:, :, j, 1, 0] = params["mean_attention"][l]
    dz = (route@dv).permute(0, 2, 3, 1, 4).reshape_as(x)
    z = base_z+dz
    if live:
        z[:, live] = dynamic(state, l, p, q[:, :, live], dk[:, :, live], dv[:, :, live])
    if l < L-1:
        next_base = local(state.x[l+1], p)[:, None]
        delta = net.finish(l, x, z)-next_base
        for j, (kind, _) in enumerate(paths):
            if kind == "no_mlp":
                delta[:, j] = x[:, j]-base_x[:, 0]+F.linear(dz[:, j], net.out_matrix(l))
    return delta, dv.permute(0, 2, 3, 1, 4), dk.permute(0, 2, 3, 1, 4)


def emissions(l, signs, paths, arms, dv, dk, params):
    """Choose independently scored updates. Nothing is added to the output logits."""
    const = signs[:, None, None, None]*params["mean_value"][l]
    zero = torch.zeros_like(const)
    value, key = [], []
    for arm in arms:
        method = arm.mode
        if arm.path is None:
            v, k = (zero if method == "zero" else const*arm.gain), zero
        else:
            j = paths.index(arm.path)
            v = dv[:, j]
            k = dk[:, j] if method in ("live", "frozen_kv") else zero
        if method in ("only_s", "drop_j"):
            v = torch.stack((v[:, 0], zero[:, 1]), 1)
        elif method in ("isolate_j", "static_j"):
            v = torch.stack((zero[:, 0], v[:, 1]), 1)
        elif method == "hybrid":
            v = torch.stack((v[:, 0], arm.gain*const[:, 1]), 1)
        key.append(k)
        value.append(v)
    return torch.stack(value, 1), torch.stack(key, 1)


@torch.no_grad()
def intervene(net, state, subject, sign, params, arms, keep=()):
    """Return edited contrast per variant, and optionally the generated vectors."""
    p = positions(subject, state.size)
    signs = torch.as_tensor(sign, dtype=torch.float32)
    paths = list(dict.fromkeys(arm.path for arm in arms if arm.path is not None))
    if not paths or any(a.mode not in MODES for a in arms):
        raise ValueError("unrecognized intervention")
    initial = torch.stack([gain*params["orthogonal" if code == "random" else "axis"] for code, gain in paths])
    delta = torch.zeros(len(p), len(paths), 2, N)
    delta[:, :, 0] = signs[:, None, None]*initial
    x = start_query(state, len(arms))
    save = [next(i for i, a in enumerate(arms) if a.mode == k) for k in keep]
    cache = []
    for l in range(L):
        delta, dv, dk = layer(net, state, l, p, delta, paths, params)
        changes, keys = emissions(l, signs, paths, arms, dv, dk, params)
        x = advance(net, state, l, x, p, changes, keys)
        if save:
            cache.append(changes[:, save])
    return net.contrast(x).numpy(), torch.stack(cache, 2) if save else None
