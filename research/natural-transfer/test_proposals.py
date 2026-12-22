import numpy as np

from common import PY, compact
from calibration import original, top
from proposals import PROPOSE, make, scalar, paired, location, surface


def test_ties_and_bounds():
    a = np.array([.5, 0., .5])
    assert location(a, a, [0, 2]) == (0, 0, 1, 0, 0, 0, 0)
    assert location(np.array([.4, .2, .4]), a, [0, 2])[5] == 1
    assert location(np.array([1.]), np.array([1.]), [0]) == (0,)*7
    assert top(np.zeros((24, 16))) == (0, 0)


def test_single_paired():
    lock, _ = original()
    a = np.array([[.2, .4], [.2, .4]])
    out = scalar(a, np.array([1, -1]), lock)
    np.testing.assert_allclose(out["sum"][0], compact.flip_delta(.2, .4, plural=False))
    np.testing.assert_allclose(out["sum"][1], -out["sum"][0])
    q = np.random.default_rng(128).normal(size=(2, 64))
    p = paired(q, lock)
    np.testing.assert_allclose(p["projection"]+p["other63"], q)
    np.testing.assert_allclose(p["other63"]@compact.DIRECTION, 0., atol=1e-12)


def test_last_token_abstention():
    lock, _ = original()
    row = dict(labels=[0, 1], subject=0, paired=True, pythia=dict(ends=[0, 63], n=64))
    att = np.zeros((1, 64))
    att[0, [0, 63]] = .25, .75
    data = dict(pythia_att=att, pythia_average=att, pythia_q=np.ones((1, 64)),
                pythia_strict=np.array([[-1, -1]]))
    d = make([row], data, PY, lock)
    for label in ("assisted", "strict", "zero"):
        assert not d["pythia_delta"][0, PROPOSE.index(label)].any()
    assert d["pythia_delta"][0, 0].any()


def test_original_parser_with_and_without_articles():
    words = "The boy near the town in the cars almost always".split()
    ids = list(range(len(words)))
    subset = {"decoded": {PY: {str(i): w for i, w in enumerate(words)}},
              "rows": [{"models": {PY: {"ids": s}}} for s in (ids, ids[1:])]}
    att = np.zeros((2, len(ids)))
    att[0, 1], att[1, 0] = 1., 1.
    np.testing.assert_array_equal(surface(subset, PY, att), [[1, 0], [-1, -1]])
