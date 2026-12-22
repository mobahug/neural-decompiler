"""Cross-check the small three-row calculation on development examples."""
import numpy as np
import pytest
import torch

from study import MODELS, TOL, arrays, private
from rule import Rule, three_positions, unrestricted
from prefix import batches, plain
from recurrence import Arm, coefficients, intervene
from extras import whole
from search_logic import choose, STRATEGIES


def test_search_does_not_consult_role_scores_for_all_token_choice():
    r = dict(valid=np.array([[True, True, True, True]]), prior=np.array([[4., 3., 1., -8.]]),
             c=np.array([1.]), forward=np.array([[.9, -.1, 0., -3.]]), reverse=np.ones((1, 4))*1.5,
             sensitivity=np.array([[1., 2., 3., 4.]]), sign=np.ones((1, 4)))
    pos = dict(zip(STRATEGIES, choose(r)["position"][0], strict=True))
    assert pos["strongest"] == 1 and pos["reader"] == 0
    assert pos["all"] == 3 and pos["all_symmetric"] == 3
    r["prior"] *= -1
    assert choose(r)["position"][0, STRATEGIES.index("all")] == 3


@pytest.mark.parametrize("m", MODELS)
def test_independent_minimal_rule(m):
    p = Rule(m)
    params = coefficients(arrays("lock.npz"), m)
    seq = [r["models"][m]["ids"] for r in private("tune")]
    ids = next(q[:3] for _, q in batches(seq) if len(q) >= 3)
    state = plain(p.net, ids, p.axis)
    valid, sign, prior = p.candidates(ids, state)
    pos = prior.argmax(1)
    s = sign[np.arange(len(ids)), pos]
    expected, _ = intervene(p.net, state, pos, s, params, [Arm("live", p.gain), Arm("live", -p.gain)])
    delta = torch.from_numpy(s).float()[:, None]*p.gain*p.axis
    edited = three_positions(p.net, state, torch.arange(len(ids)).repeat(2),
                             torch.from_numpy(pos).repeat(2), torch.cat((delta, -delta)))
    np.testing.assert_allclose(edited.reshape(2, -1).T, expected, rtol=0., atol=TOL)
    ordinary = plain(p.net, ids[:1])
    y = unrestricted(p.net, ordinary, int(pos[0]), delta[0])
    want = whole(p.net, state.x[0], pos, s, p.axis, [p.gain])
    assert abs(y-want[0, 0]) < TOL
    with pytest.raises(ValueError):
        p.predict("too short")
    with pytest.raises(ValueError):
        p.predict("the pilot near the cars", position=99)
    independent = p.predict("the pilot near the cars", method="all")
    p.reader[:] = np.nan
    assert p.predict("the pilot near the cars", method="all") == independent
