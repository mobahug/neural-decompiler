import numpy as np
import torch

from route_defs import FIXED, PAIR, choices
from routes import masks


def test_masks_exclude_query_and_keep_every_partner():
    key, value = masks(np.array([1, 3]), 6)
    assert key.shape == (2, 1, PAIR+3, 5)
    assert torch.equal(key[:, :, :6], value[:, :, :6])
    assert torch.equal(key[:, :, PAIR:], value[:, :, PAIR:])
    for batch, s in enumerate((1, 3)):
        for j in range(1, 6-1-s):
            chosen = key[batch, 0, PAIR+j-1].nonzero().flatten().tolist()
            assert chosen == [s, s+j]
        pair = key[batch, 0, PAIR]
        assert torch.equal(~pair, key[batch, 0, FIXED.index("rest")])
        assert torch.equal(pair, value[batch, 0, FIXED.index("values")])
        assert not key[batch, 0, FIXED.index("values")].any()
        assert torch.equal(pair, key[batch, 0, FIXED.index("keys")])
        assert not value[batch, 0, FIXED.index("keys")].any()


def test_highest_partner_ties_and_last_noun():
    r = dict(subject=0, labels=[0, 1, 0], paired=True, pythia=dict(ends=[0, 2, 4], n=5, width=1))
    att = np.array([[.4, .1, .2, .2, .1]])
    assert choices([r], "pythia", {"pythia_average": att}).tolist() == [[3, 2, 2]]
