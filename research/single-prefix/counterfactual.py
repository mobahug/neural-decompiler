"""For training and scoring only. This module is never imported by the predictor."""
from __future__ import annotations

import torch

from prefix import advance, base_read, later, L, plain, positions, sources, start_query

TRUTH = ("empty", "subject", "successor", "pair", "values", "subject_v", "successor_v", "keys")


def alternate(tokens, subject, replacements):
    x = tokens.clone()
    x[torch.arange(len(x)), torch.as_tensor(subject).long()] = torch.as_tensor(replacements).long()
    if not ((tokens != x).sum(1) == 1).all() or not torch.equal(tokens[:, -1], x[:, -1]):
        raise ValueError("the donor must change only the one earlier noun")
    return x


@torch.no_grad()
def actual(net, state, tokens, subject, replacement):
    """Donor K/V swaps into only the last position. Retain all original attention."""
    p = positions(subject, state.size)
    donor = plain(net, alternate(tokens, subject, replacement))
    key_mask = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1], [0, 0], [0, 0], [0, 0], [1, 1]])
    val_mask = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1], [0, 0]])
    x = start_query(state, len(TRUTH))
    all_prefix = start_query(state, 1)
    raw, attention = [], []
    for l in range(L):
        dk = sources(donor.k[l], p)-sources(state.k[l], p)
        dv = sources(donor.v[l], p)-sources(state.v[l], p)
        raw.append(dv)
        attention.append(base_read(state, l, p))
        x = advance(net, state, l, x, p, dv[:, None]*val_mask[None, :, :, None, None],
                    dk[:, None]*key_mask[None, :, :, None, None])
        all_prefix = later(net, donor, l, all_prefix)
    return dict(c=state.c.numpy(), donor=donor.c.numpy(), reference=net.contrast(x).numpy(),
                all_prefix=net.contrast(all_prefix).numpy().ravel()), torch.stack(raw, 1), torch.stack(attention, 1)
