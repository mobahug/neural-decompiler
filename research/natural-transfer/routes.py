"""Exchange selected prior K/V at all heads and layers. Recompute the final token."""
import time

import numpy as np
import torch

from common import MODELS, arrays, finish, start, verify
from corpus import cache
from engine import Model, ordinary, batches, L, FILES
from proposals import details
from route_defs import FIXED, SETS, PAIR, choices, index, path, validate
from twins import dataset as attested

FROZEN = ["route-plan.md", "route_defs.py", "proposals.py", "calibration.py", "twins.py",
          "index.json", "twins-index.json", "results.json",
          *[path(tag, name+ext) for tag in SETS for name in ("forecast", "measured") for ext in (".json", ".npz")]]


def masks(s, t):
    """Output axes are batch, singleton head, variant, earlier token."""
    subject = torch.as_tensor(s)[:, None]
    p = torch.arange(t-1)[None]
    noun, nxt = p == subject, p == subject+1
    none = torch.zeros_like(noun)
    pair = noun | nxt
    if not (pair.sum(1) == 2).all():
        raise ValueError("two earlier tokens required")
    both = [none, ~none, noun, nxt, ~pair, ~nxt]
    partners = [noun | (p == subject+j) for j in range(1, t-1-int(min(s)))]
    k = torch.stack([*both, pair, none, *partners], 1)
    v = torch.stack([*both, none, pair, *partners], 1)
    return k[:, None], v[:, None]


def run(net, bank, key_mask, value_mask):
    b, _, variants, _ = key_mask.shape
    x = bank.x[0][:b, None].expand(-1, variants, -1)
    for l in range(L):
        q, self_k, self_v = net.qkv(l, x, torch.tensor([bank.size-1]))
        left_k, right_k = bank.k[l][:, :, :-1].chunk(2)
        left_v, right_v = bank.v[l][:, :, :-1].chunk(2)
        left, right = q@left_k.transpose(-1, -2), q@right_k.transpose(-1, -2)
        scores = torch.where(key_mask, right, left)
        own = (q*self_k).sum(-1, keepdim=True)
        a = (torch.cat([scores, own], dim=-1)/8).softmax(-1)
        z = (a[..., :-1].masked_fill(value_mask, 0.)@left_v +
             a[..., :-1].masked_fill(~value_mask, 0.)@right_v + a[..., -1:]*self_v)
        x = net.finish(l, x, z.transpose(1, 2).reshape_as(x))
    return net.contrast(x).numpy()


@torch.no_grad()
def collect(net, tag, ds, prior, t0):
    m = net.m
    rows = index(tag)
    picks = choices(rows, m, prior)
    ix, _ = details(rows)
    reverse = np.full(len(rows), -1)
    reverse[ix] = np.arange(len(ix))
    scored = np.zeros((len(ix), PAIR+int(picks[:, 0].max())))
    done = np.zeros(len(ix), int)
    for j, (idx, x, s, flag) in enumerate(batches(ds, m, True)):
        r = reverse[idx]
        if not flag or (r < 0).any():
            raise ValueError("unmatched")
        bank = ordinary(net, x)
        kp, vp = masks(s, bank.size)
        contrasts = run(net, bank, kp, vp)
        np.testing.assert_array_equal(picks[r, 0], bank.size-s-2)
        for k, item in enumerate(r):
            n = PAIR+picks[item, 0]
            scored[item, :n] = contrasts[k, :n]
        done[r] += 1
        if j % 20 == 0:
            print(m, tag, int(done.sum()), round(time.monotonic()-t0, 1))
    np.testing.assert_array_equal(done, 1)
    prefix = tag+"_"+m
    return {prefix+"_sections": scored, prefix+"_choices": picks}


def main():
    info, t = start("routes", [*FILES, *FROZEN, "routes.py"])
    data, checks, priors = {}, {}, {}
    samples = dict(main=cache(), twins=attested())
    for tag in SETS:
        verify(path(tag, "forecast"))
        verify(path(tag, "measured"))
        priors[tag] = arrays(path(tag, "forecast.npz"))
    for m in MODELS:
        net = Model(m)
        for tag in SETS:
            data.update(collect(net, tag, samples[tag], priors[tag], t))
        del net
    for tag in SETS:
        raw = arrays(path(tag, "measured.npz"))
        checks.update(validate(tag, index(tag), priors[tag], raw, data))
    finish("routes", info, t, data, checks=checks, fixed=FIXED, choices=["n", "highest", "last_noun"])
    print(checks)


if __name__ == "__main__":
    main()
