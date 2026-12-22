"""Prespecified secondary controls available from the one ordinary prefix."""
import numpy as np
import torch

from prefix import L, attention
from roles import WIDTH

EXTRA = ("one", "window", "tiny", "small", "prep")
PREP = frozenset("of in on at for from to by with between among as through about over under".split())


def small_features(f, heads):
    one, pair = map(int, heads)
    return np.stack((f[..., -2], f[..., -1], f[..., one],
                     np.hypot(f[..., pair], f[..., pair+WIDTH])), -1)


def other_picks(tokens, words, valid, f, heads, tiny, small):
    x = small_features(f, heads)
    preps = np.array([[words[int(v)] in PREP for v in row[1:-1]] for row in tokens])
    def pick(values):
        return np.where(valid, values, -np.inf).argmax(1)
    return np.column_stack((pick(x[..., 2]), pick(x[..., 3]), pick(x[..., :2]@tiny),
                            pick(x@small), pick(preps)))


def quadratic(c, sign, gap, derivative):
    x = np.column_stack((c*sign, np.log(gap), derivative))
    return np.column_stack([np.ones(len(c)), x]+[x[:, i]*x[:, j] for i in range(3) for j in range(i+1)])


@torch.no_grad()
def whole(net, original, pos, signs, axis, gains):
    """Propagate a continuous shift through all tokens without looking up any ID."""
    b, t, n = original.shape
    x = original[:, None].expand(-1, len(gains), -1, -1).clone()
    vector = torch.as_tensor(gains, dtype=original.dtype)[:, None]*axis
    x[torch.arange(b), :, torch.as_tensor(pos).long()] += torch.as_tensor(signs).float()[:, None, None]*vector
    x = x.view(-1, t, n)
    ar = torch.arange(t)
    mask = ar[None] > ar[:, None]
    for l in range(L):
        q, k, v = net.qkv(l, x, ar)
        z, _ = attention(q, k, v, mask)
        x = net.finish(l, x, z)
    return net.contrast(x[:, -1]).view(b, -1).numpy()
