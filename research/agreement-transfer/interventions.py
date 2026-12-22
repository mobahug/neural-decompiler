"""Interventions at the last prefix token. A selected donor is always unmodified."""
from __future__ import annotations

import numpy as np
import torch

from network import H, K, L, N, block, dense, exchange, mlp, projections


def key(arm):
    if len(set(arm)) != len(arm):
        raise ValueError("duplicate site")
    return "+".join(sorted(arm))


def sites(arm):
    plan = {}
    for label in arm:
        layer, head = int(label[1:3]), int(label[5:])
        if label != f"L{layer:02d}.H{head:02d}" or not (0 <= layer < L and 0 <= head < H):
            raise ValueError(label)
        plan.setdefault(layer, []).append(head)
    return plan


def subset(cache, ix):
    ix = torch.as_tensor(ix, dtype=torch.long)
    if ix.numel() % 2 or not torch.equal(exchange(ix), ix ^ 1):
        raise ValueError("donor pairing")
    return {k: v.index_select(0, ix) for k, v in cache.items()}


def subject_swap(model, cache, layer):
    x = cache[f"x{layer}"].clone()
    x[:, 1] = exchange(x[:, 1])
    for w in model.layers[layer:]:
        x = block(w, x)[0]
    return model.contrast(x[:, -1])


def target_z(w, x, cache, l):
    """Prefix positions before the edited token have no causal path from it."""
    pos = torch.tensor([cache["tokens"].shape[1]-1])
    q, k, v = projections(w, x.unsqueeze(-2), pos)
    previous = q @ cache[f"k{l}"][:, :, :-1].transpose(-1, -2)
    last = (q*k).sum(-1, keepdim=True)
    attention = (torch.cat((previous, last), -1)/8).softmax(-1)
    z = attention[..., :-1] @ cache[f"v{l}"][:, :, :-1] + attention[..., -1:]*v
    return z.squeeze(-2)


def edited(model, cache, arms):
    """[variant, recipient] edited contrasts. Supports a null edit as an explicit control."""
    if not arms:
        raise ValueError("no variants")
    v, b = len(arms), len(cache["c"])
    plans = [sites(arm) for arm in arms]
    start = min(min(plan, default=0) for plan in plans)
    x = cache[f"x{start}"][:, -1].expand(v, b, N)
    for l in range(start, L):
        w = model.layers[l]
        z = target_z(w, x, cache, l)
        donor = exchange(cache[f"z{l}"]).reshape(b, H, K)
        for i, plan in enumerate(plans):
            for h in plan.get(l, ()):
                z[i, :, h] = donor[:, h]
        x = (dense(w, "attention.dense", z.reshape(v, b, N)) + mlp(w, x)) + x
    c = model.contrast(x)
    if not torch.isfinite(c).all():
        raise ValueError("nonfinite edited run")
    return c


def measure(model, cache, arms, chunk=12):
    """Group similar start layers for speed. Each requested arm is evaluated once."""
    order = sorted(set(tuple(sorted(a)) for a in arms), key=lambda a: (a[0], a))
    if len(order) != len(arms):
        raise ValueError("duplicate arm")
    output = {}
    for i in range(0, len(order), chunk):
        batch = order[i:i+chunk]
        scores = edited(model, cache, batch)
        for arm, c in zip(batch, scores, strict=True):
            output[key(arm)] = c.tolist()
    return output


def dense_check(model, cache, arm):
    """Reference torch replay from token embeddings, recomputing the full sequence."""
    x = model.emb[cache["tokens"]].float()
    plan = sites(arm)
    for l, w in enumerate(model.layers):
        y, _, _, _, z = block(w, x)
        if l in plan:
            z = z.clone()
            for h in plan[l]:
                s = slice(h*K, (h+1)*K)
                z[:, -1, s] = exchange(cache[f"z{l}"])[:, s]
            y = (dense(w, "attention.dense", z) + mlp(w, x)) + x
        x = y
    return model.contrast(x[:, -1])


def data_check(model, cache, trio):
    small = subset(cache, list(range(8)))
    arms = [(), trio[:1], trio[:2], trio]
    result = {}
    for arm, c in zip(arms, edited(model, small, arms), strict=True):
        reference = dense_check(model, small, arm)
        error = float((c-reference).abs().max())
        if not arm:
            error = max(error, float((c-small["c"]).abs().max()))
        result[key(arm) or "null"] = {"max_abs_error_nat": error, "target": c.tolist(),
                                      "dense": reference.tolist()}
        if not np.isfinite(error) or error > .005:
            raise ValueError("target replay disagreement")
    return result
