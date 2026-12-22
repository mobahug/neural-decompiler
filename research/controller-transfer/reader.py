"""Forward measurement. Ordinary features never require the final block or logits."""
import numpy as np
import torch

from protocol import HEADS
from network import H, K, L, N, Network, block, dense, mlp, projections  # earlier pinned reader

BATCH = 96
START = HEADS[0][0]


def info():
    return {"torch": torch.__version__, "threads": torch.get_num_threads(),
            "device": "cpu", "dtype": "float32", "batch": BATCH}


def direct(model):
    gamma = model.final["ln.weight"].double()
    u = gamma * (model.read[0].double()-model.read[1].double())
    u -= u.mean()
    return torch.stack([u @ model.layers[l]["attention.dense.weight"][:, h*K:(h+1)*K].double()
                        for l, h in HEADS]).numpy()


def ordinary(model, tokens, pos, *, targets):
    """Attention rows, selected value vectors and head outputs. No labels."""
    x = model.emb[tokens].float()
    a, v, z, cache = [], [], [], {}
    for l, w in enumerate(model.layers):
        if targets and l == START:
            cache["x"] = x[:, -1].contiguous()
        x, keys, values, pattern, out = block(w, x)
        if targets and l >= START:
            cache[l] = (keys.contiguous(), values.contiguous())
        for layer, h in HEADS:
            if l == layer:
                a.append(pattern[:, h, -1, pos])
                v.append(values[:, h, pos])
                z.append(out[:, -1, h*K:(h+1)*K])
        if not targets and l == HEADS[-1][0]:
            break
    observed = {"a": torch.stack(a, dim=2).numpy(), "v": torch.stack(v, dim=2).numpy(),
                "z": torch.stack(z, dim=1).numpy()}
    if targets:
        cache["c"] = model.contrast(x[:, -1])
    return observed, cache


def batches(model, group, targets=False):
    tokens = torch.tensor(group["tokens"])
    pos = group["positions"]
    if len(tokens) % BATCH or BATCH % (2**len(pos)):
        raise ValueError("unbalanced batches")
    for t in tokens.split(BATCH):
        yield ordinary(model, t, pos, targets=targets)


def stack(chunks):
    return {k: np.concatenate([r[k] for r in chunks]) for k in ("a", "v", "z")}


def delta_at_target(model, cache, pos, plans):
    """Run from layer 13 on the final token, updating the attention at every step.

    Each plan is (noun slot, tuple of head indices to edit). Early prefix keys
    and values have no path from the intervention. The target's own key and
    value must be recomputed. Only a selected attention edge changes its value.
    """
    b = len(cache["c"])
    x = cache["x"].expand(len(plans), b, N)
    for l in range(START, L):
        w = model.layers[l]
        keys, values = cache[l]
        q, k, v = projections(w, x.unsqueeze(-2), torch.tensor([keys.shape[2]-1]))
        left = q @ keys[:, :, :-1].transpose(-1, -2)
        last = (q*k).sum(-1, keepdim=True)
        a = (torch.cat((left, last), -1)/8.).softmax(-1)
        z = (a[..., :-1] @ values[:, :, :-1]+a[..., -1:]*v).squeeze(-2)
        for t, (layer, h) in enumerate(HEADS):
            if l != layer:
                continue
            for i, (slot, sites) in enumerate(plans):
                if t in sites:
                    p = pos[slot]
                    old = values[:, h, p]
                    new = old[torch.arange(b) ^ (1 << slot)]
                    z[i, :, h] += a[i, :, h, 0, p, None]*(new-old)
        x = (dense(w, "attention.dense", z.reshape(len(plans), b, N))+mlp(w, x))+x
    out = model.contrast(x).T.contiguous()
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite edited run")
    return out


def dense_singleton(model, tokens, pos, slot, site):
    """Full sequence reference for one development intervention. No reused cache."""
    x = model.emb[tokens].float()
    for l, w in enumerate(model.layers):
        post, _, v, a, z = block(w, x)
        if l == HEADS[site][0]:
            h, p = HEADS[site][1], pos[slot]
            source = v[:, h].clone()
            source[:, p] = v[torch.arange(len(x)) ^ (1 << slot), h, p]
            replacement = (a[:, h, -1, None] @ source).squeeze(1)
            z[:, -1, h*K:(h+1)*K] = replacement
            post = (dense(w, "attention.dense", z)+mlp(w, x))+x
        x = post
    return model.contrast(x[:, -1])
