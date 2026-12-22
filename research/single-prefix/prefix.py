"""Ordinary one-prefix state and sparse changes to the final read.

No scoring inputs, paired indices or alternate token IDs enter this module.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from study import PY, GPT, LOCAL, TOKEN, pinned
from engine import H, L, K, N, Model, attention, later  # noqa: F401

MICRO = 32


@dataclass
class State:
    x: list
    k: list
    v: list
    a: list
    z: list
    c: torch.Tensor
    size: int
    sensitivity: torch.Tensor | None


def batches(ids, cap=MICRO, tokens=480):
    groups = defaultdict(list)
    for i, row in enumerate(ids):
        groups[len(row)].append(i)
    for length, indices in sorted(groups.items()):
        width = max(1, min(cap, tokens//length))
        for i in range(0, len(indices), width):
            ix = np.array(indices[i:i+width])
            yield ix, torch.tensor([ids[j] for j in ix])


def dictionary(m):
    from tokenizers import Tokenizer
    table = Tokenizer.from_file(str(pinned(LOCAL, TOKEN[m])))
    return {i: table.decode([i]).strip().casefold() for i in table.get_vocab().values()}


def plain(net, tokens, direction=None):
    """Unpadded ordinary states. The optional gradient never changes an input."""
    with torch.set_grad_enabled(direction is not None):
        x0 = net.inputs(tokens)
        x0.requires_grad_(direction is not None)
        t = tokens.shape[1]
        ar = torch.arange(t)
        mask = ar[None] > ar[:, None]
        state = State([], [], [], [], [], None, t, None)
        x = x0
        for l in range(L):
            q, k, v = net.qkv(l, x, ar)
            z, a = attention(q, k, v, mask)
            for block, val in zip((state.x, state.k, state.v, state.a, state.z),
                                  (x, k, v, a, z), strict=True):
                block.append(val.detach())
            x = net.finish(l, x, z)
        contrast = net.contrast(x[:, -1])
        state.c = contrast.detach()
        if direction is not None:
            grad, = torch.autograd.grad(contrast.sum(), x0)
            state.sensitivity = -(grad*direction).sum(-1).detach()
        return state


def positions(subject, size):
    p = torch.as_tensor(subject).long()[:, None]+torch.arange(2)
    if (p[:, 0] < 0).any() or (p[:, 1] >= size-1).any():
        raise ValueError("two earlier tokens required")
    return p


def local(tensor, p):
    """Gather [row, source, ...] from a tensor with time on axis one."""
    return tensor[torch.arange(len(p))[:, None], p]


def sources(tensor, p):
    return local(tensor.transpose(1, 2), p)


def routing(state, layer, p):
    """Ordinary attention at each of the two sources, restricted to both of them."""
    a = sources(state.a[layer], p).transpose(1, 2)
    return a.gather(-1, p[:, None, None].expand(-1, H, 2, -1))


def base_read(state, l, p):
    return state.a[l][:, :, -1].gather(-1, p[:, None].expand(-1, H, -1)).transpose(1, 2)


def start_query(state, variants):
    return state.x[0][:, -1:, :].expand(-1, variants, -1)


def advance(net, state, l, x, p, dv, dk=None):
    """Each batch member has its own indices. Only two incoming edges can change.

    x has shape B x variants x 1024. The shifts are B x variants x 2 x 16 x 64.
    Neither source affects the earlier state bank of any other token.
    """
    t = state.size
    q, self_k, self_v = net.qkv(l, x, torch.tensor([t-1]))
    scores = q@state.k[l][:, :, :-1].transpose(-1, -2)
    ix = p[:, None, None].expand(-1, H, x.shape[1], -1)
    if dk is not None:
        change = (q[..., None, :]*dk.permute(0, 3, 1, 2, 4)).sum(-1)
        scores.scatter_add_(-1, ix, change)
    own = (q*self_k).sum(-1, keepdim=True)
    pattern = (torch.cat([scores, own], dim=-1)/8).softmax(-1)
    z = pattern[..., :-1]@state.v[l][:, :, :-1]+pattern[..., -1:]*self_v
    z = z+(pattern.gather(-1, ix)[..., None]*dv.permute(0, 3, 1, 2, 4)).sum(-2)
    return net.finish(l, x, z.transpose(1, 2).reshape_as(x))
