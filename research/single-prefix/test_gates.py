"""Directional gating, local causality and differentiability."""
from types import SimpleNamespace

import numpy as np
import torch

from prefix import positions
from gates import BUDGETS, MASKS, masks, mix


def test_rank_masks_and_complements():
    order = np.stack([np.random.default_rng(s).permutation(384) for s in range(3)])
    d = masks(order)
    for k in BUDGETS:
        keep, remove = [d[MASKS.index(a+str(k))] for a in ("keep_", "remove_")]
        assert keep.sum() == 2*k
        assert np.all(keep+remove == 1.)
    for j in range(MASKS.index("attention"), len(d)):
        assert d[j].sum() == 32
    assert (d[2]+d[3] == d[1]).all()


def test_gate_changes_only_the_allowed_connection_and_gradients():
    torch.manual_seed(900)
    b, t, h, count, k = 2, 8, 3, 5, 6
    state = SimpleNamespace(size=t, k=[torch.randn(b, h, t, k, dtype=torch.float64)],
                            v=[torch.randn(b, h, t, k, dtype=torch.float64)])
    p = positions([0, 3], t)
    q, dk, dv = [torch.randn(b, h, count, 2, k, dtype=torch.float64) for _ in range(3)]
    def f(a, v):
        return mix(state, 0, p, q, dk, dv, a, v).view(b, count, 2, h, k)
    g, v = [torch.rand(b, count, h, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    result = f(g, v)
    approx = f(torch.zeros_like(g), torch.ones_like(v))
    torch.testing.assert_close(result[:, :, 0], approx[:, :, 0])
    for i, pos in enumerate(p):
        for j in range(count):
            for head in range(h):
                a, z = (x[0][i, head].clone() for x in (state.k, state.v))
                a[pos[0]] += g[i, j, head]*dk[i, head, j, 0]
                z[pos[0]] += v[i, j, head]*dv[i, head, j, 0]
                a[pos[1]] += dk[i, head, j, 1]
                z[pos[1]] += dv[i, head, j, 1]
                end = pos[1]+1
                prob = (a[:end]@q[i, head, j, 1]/k**.5).softmax(0)
                torch.testing.assert_close(result[i, j, 1, head], prob@z[:end])
    assert torch.autograd.gradcheck(f, (g, v), fast_mode=True)
