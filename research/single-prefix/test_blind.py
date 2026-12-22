"""Independence of the two model-based choices and the two reader choices."""
import numpy as np
import pytest

from blind_verify import select, split
from blind_forecast import Rule, plain, search
from study import MODELS, TOL
import torch


def test_independent_comparators():
    # Index 4 is invalid. The largest raw change at index 2 has the wrong sign.
    d = {k: np.array([v]) for k, v in dict(
        valid=[True, True, True, True, False], sign=[1, 1, -1, 1, 1], c=0.,
        prior=[2., 1., 0., -3., 9.], pair=[-1., -2., -9., -3., -15.],
        full=[-2., -3., 4., -1., -10.]).items()}
    assert select(d, 0) == dict(all=3, unrestricted=2, reader=0, strongest=1)
    d["prior"][0] *= -1
    assert select(d, 0) == dict(all=3, unrestricted=2, reader=3, strongest=3)


def test_separated_contexts():
    assert len(split(False)) == 320


@pytest.mark.parametrize("model", MODELS)
def test_all_token_batch_without_reader(model):
    p = Rule(model)
    p.reader[:] = np.nan
    texts = ["the pilot near the cars", "the pilots near the car"]
    seq = [p.tok.encode(x, add_special_tokens=False).ids for x in texts]
    for text, values in zip(texts, seq, strict=True):
        ids = torch.tensor([values])
        state = plain(p.net, ids)
        assert state.sensitivity is None
        d, a, b = search(p, ids, state)
        result = p.predict(text, method="all")
        assert a[0] == result["index"]
        for k, v in (("pair", "two_positions"), ("full", "whole")):
            assert abs(result["log_odds"][v]-d[k][0, a[0]]) < TOL
        assert d["valid"][0, b[0]]
