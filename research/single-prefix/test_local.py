"""Lightweight tests of exact edge arithmetic, role invariance and gain selection."""
from types import SimpleNamespace

import numpy as np
import torch

from prefix import positions, routing, sources, H, K
from recurrence import dynamic, rotary, Arm, confirm, emissions
from selection import lock
import roles


def test_local_source_rows_are_causal():
    torch.manual_seed(505)
    n, t, count = 3, 7, 2
    state = SimpleNamespace(size=t)
    state.k, state.v = ([torch.randn(n, H, t, K)] for _ in range(2))
    state.a = [torch.randn(n, H, t, t).tril().softmax(-1)]
    p = positions([0, 3, 1], t)
    for i, pos in enumerate(p):
        for j, point in enumerate(pos):
            torch.testing.assert_close(routing(state, 0, p)[i, :, j], state.a[0][i, :, point, pos])
    q, dk, dv = [torch.randn(n, H, count, 2, K) for _ in range(3)]
    result = dynamic(state, 0, p, q, dk, dv).view(n, count, 2, H, K)
    for i, pos in enumerate(p):
        for j in range(count):
            for h in (0, 5, 15):
                k, v = state.k[0][i, h].clone(), state.v[0][i, h].clone()
                k[pos] += dk[i, h, j]
                v[pos] += dv[i, h, j]
                for a, end in enumerate(pos+1):
                    pattern = (k[:end]@q[i, h, j, a]/8).softmax(0)
                    torch.testing.assert_close(result[i, j, a, h], pattern@v[:end])


def test_row_specific_rotary_positions():
    from network import rope
    x = torch.randn(4, H, 3, 2, K)
    p = positions([1, 0, 3, 2], 7)
    for i in range(len(x)):
        torch.testing.assert_close(rotary(x, p)[i], rope(x[i], p[i]))


def test_primary_has_no_fitted_successor_or_key_dependency():
    x = torch.randn(3, 1, 2, H, K)
    p = torch.tensor([1, 1, -1])
    arms = [Arm(k, 1.) for k in ("frozen", "drop_j", "isolate_j")]
    v, k = emissions(0, p, [("frozen", 1.)], arms, x, torch.randn_like(x),
                     {"mean_value": torch.full((1, 2, H, K), 100.)})
    assert not k.any()
    torch.testing.assert_close(v[:, 0], x[:, 0])
    torch.testing.assert_close(v[:, 0], v[:, 1]+v[:, 2])
    assert not v[:, 1, 1].any() and not v[:, 2, 0].any()


def test_selector_mask_and_batch_independence():
    f = np.zeros((2, 4, roles.INPUT))
    valid = np.array([[True, False, True, True], [False, True, True, False]])
    f[:, :, -2] = [[0, 5, 1, 2], [30, .1, .2, .1]]
    f[0, 2, -1] = 1.
    w = np.zeros(roles.INPUT)
    w[-2] = 1.
    all_picks = roles.choose("pythia", valid, f, w)
    assert all_picks[:, 0].tolist() == [3, 2]
    assert all_picks[:, roles.PICKS.index("first_the")].tolist() == [2, 1]
    for i in range(len(f)):
        np.testing.assert_array_equal(all_picks[[i]], roles.choose("pythia", valid[[i]], f[[i]], w))


def test_grid_ties_use_smaller_gain_and_independent_j():
    data = {"x_c": np.zeros(2), "x_reference": np.array([[1., 2.], [1., 2.]]),
            "x_sweep": np.array([[0., 1., 1., 1., 2.]]*2),
            "x_position": np.ones(2), "x_choices": np.ones((2, 1))}
    picked = lock(data, "x", (0., .5, 1.), ("frozen", "static_j"), ("pair", "successor"), ("p",))
    assert picked["gain"] == {"frozen": .5, "static_j": 1.}
