"""Array-only invariants for the analysis and bootstrap."""
import numpy as np

from resample import Bootstrap, delta
from score import recovery, vector_results


def test_clusters_are_kept_together():
    names = ["a", "b", "b", "c", "a"]
    loss = np.array([4., 1., 12., 3., 6.])
    bs = Bootstrap(names, n=81, seed=888)
    rng = np.random.default_rng(888)
    groups = [np.flatnonzero(np.asarray(names) == k) for k in sorted(set(names))]
    expected = [np.mean(loss[np.concatenate([groups[j] for j in rng.integers(0, 3, 3)])]) for _ in range(81)]
    np.testing.assert_allclose(bs.means(loss), expected)


def test_control_is_reselected_for_every_draw_and_number():
    bs = Bootstrap(["A", "B"], n=64, seed=777)
    v = dict(x=np.array([.3, .3]), a=np.array([.1, 1.]), b=np.array([1.2, .15]))
    d = delta(bs, v, "x", ["a", "b"], np.array([1, -1]))
    assert d["best"] == "a"
    assert d["reduction"] > .1 and d["difference"] > 0
    assert d["ci"][0] < 0 and not d["passed"]
    assert d["by_number"]["plural"]["best"] == "b"


def test_recovery_keeps_errors_and_ties():
    signs = np.array([1., -1., 1., -1.])
    c = np.array([2., -2., -1., 1.])
    target = np.array([-1., 1., 1., 0.])
    pred = np.array([1., 1., 1., -1.])
    a = recovery(signs, c, target, pred)
    assert a["agreement"] == .5 and a["mae"] == .75
    assert a["switches"] == dict(observed=3, predicted=3, hit=2, false=1, missed=1,
                                 either_tied=1, correct_to_opposite=1)
    assert not a["passed"]


def test_vector_direction_does_not_determine_reconstruction():
    meta = dict(vectors=["m"], weighting=["w"])
    a = np.broadcast_to(np.array([1., 9., 3., 4.]), (2, 1, 1, 3, 2, 4))
    r = vector_results(a, meta, Bootstrap(["a", "b"], n=8))["m"]["w"]["J"]
    assert r["relative"] == 2. and r["cosine"] == 1. and r["projection"] == 1.
    assert not r["passed"]
