"""Synthetic tests. No checkpoint is opened here."""
from types import SimpleNamespace

import numpy as np
import torch

from contracts import (ARMS, DEV, H, K, L, LOCAL, TEST, Edit, check_edits, checked,
                       groups, layer_mask, pair, plans, source_bits)
from rules import condense, rank, rule_fraction
from transport import N, adjoints, features, ordinary, run_edits


def test_masks():
    for name in DEV + TEST:
        g = groups()[name]
        donor, sign = pair(g)
        assert np.all(donor[donor] == np.arange(len(donor)))
        assert np.all(sign[donor] == -sign)
        bits = source_bits(g)
        assert np.sum(bits == 1) == np.sum(bits == 4) == 1
        assert np.sum(bits == 8) == name.endswith("l")
        assert np.all(bits[:g["positions"][g["controller"]]] == 0)
        masks = layer_mask(g, plans(), 0)
        assert np.array_equal(masks[:, :, :16] ^ masks[:, :, 15::-1], np.broadcast_to(bits != 0, masks[:, :, :16].shape))
        assert not masks[1, :, 16].any() and not masks[0, :, 17].any()


def test_baselines():
    assert len(ARMS) == 16 and len(LOCAL) == 9
    assert rank(np.ones(384)) == list(range(12))
    assert np.allclose(rule_fraction(), [1, 0, 0, 0, 1, 1, .5, .5]+[.25]*4+[.75]*4)
    a = condense(np.ones((8, 9, 384)), heads=[0, 95, 96, 383])
    assert np.all(a == [4]*8+[2, 1, 0, 1, 2, 3, 4, 3])


def synthetic():
    # Reuse a single random small-MLP block to exercise the production graph.
    gen = torch.Generator().manual_seed(991)

    def r(a, b):
        return torch.randn(a, b, generator=gen)*.002

    w = {}
    for key in ["input_layernorm", "post_attention_layernorm"]:
        w[key+".weight"], w[key+".bias"] = torch.ones(N), torch.zeros(N)
    for name, a, b in [("attention.query_key_value", 3*N, N), ("attention.dense", N, N),
                       ("mlp.dense_h_to_4h", 13, N), ("mlp.dense_4h_to_h", N, 13)]:
        w[name+".weight"], w[name+".bias"] = r(a, b), torch.zeros(a)
    out = r(1, N)[0]*30
    return SimpleNamespace(emb=r(20, N)*300, layers=[w]*L,
                           contrast=lambda x: (x@out).double())


def test_live_graph():
    net = synthetic()
    g = dict(length=7, positions=[1, 3, 4], controller=0)
    ids = [[9, 1+(i & 1), 2, 4+(i >> 1 & 1), 7+(i >> 2 & 1), 10, 11] for i in range(8)]
    bank = ordinary(net, g, ids)
    assert np.max(np.abs(bank.c.numpy()-bank.c.numpy()[bank.donor.numpy()])) > .01
    u, err = adjoints(net, bank)
    assert err < .0001 and u.shape == (L, H, K)
    f = features(net, g, bank, (u/8).float(), singles=True)
    sites = [0, 2, 17, 100, 260, 382, 383]
    patch = run_edits(net, g, bank, [Edit("one", heads=(h,)) for h in sites])
    assert checked(f["single"][:, sites], patch, "isolated head shortcut") < .0001
    assert f["mass"].shape == (8, 9, L*H)
    y = run_edits(net, g, bank, plans())
    errors = check_edits(g, bank.c.numpy(), y, plans())
    assert max(errors.values()) < .0001
    assert np.abs(y[:, 1]-y[:, 0]).mean() > 0
