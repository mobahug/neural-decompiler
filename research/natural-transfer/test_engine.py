"""Lightweight tests with artificial Q/K/V. No checkpoint is opened."""
import torch

from engine import Bank, H, K, local_all
from measure import source_masks, swap
from proposals import LOCAL_KV, ACROSS


def test_individual_swaps():
    torch.manual_seed(44)
    n, t = 3, 5
    k, v = [torch.randn(2*n, H, t, K) for _ in range(2)]
    q = torch.randn(2*n, H, K)
    bank = Bank([], [q], [k], [v], [], [torch.zeros(2*n, H*K)], None, t)
    s = [0, 1, 2]
    masks = source_masks(s, t)
    assert masks[:, ACROSS.index("all")].all()
    assert not masks[:, ACROSS.index("none")].any()
    z = swap(bank, (0, 3), masks)
    all_kv = local_all(bank, 0, torch.arange(n)+n, n)
    torch.testing.assert_close(z[:, LOCAL_KV.index("whole")], all_kv[:, 3])
    for i, p in enumerate(s):
        for j, positions in enumerate((list(range(t-1)), [p], [p+1], [p, p+1])):
            rows = [i+n if u in positions else i for u in range(t)]
            score = k[rows, 3, torch.arange(t)]@q[i, 3]/8
            expected = score.softmax(0)@v[rows, 3, torch.arange(t)]
            torch.testing.assert_close(z[i, j], expected)
