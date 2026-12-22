import numpy as np

from inference import Bootstrap, behavior, contest, interventions, locate_table, SEED
from proposals import EDIT, LOCATORS
from calibration import BASE


def test_weights_resample_groups_and_keep_all_their_rows():
    y = np.array([4., 1., 9., 7.])
    ids = np.array([0, 0, 1, 2])
    sample = Bootstrap(ids, n=25)
    rng = np.random.Generator(np.random.PCG64(SEED))
    expected = [np.concatenate([y[ids == j] for j in draw]).mean() for draw in rng.integers(3, size=(25, 3))]
    np.testing.assert_allclose(sample.means(y), expected)
    np.testing.assert_allclose(sample.means(np.ones_like(y)), 1.)


def test_reselection_and_number_veto():
    err = np.ones((4, len(EDIT)))
    err[:, EDIT.index("sum")] = [.1, .1, .25, .25]
    err[:, EDIT.index("constant")] = [1., 1., 0., 0.]
    err[:, EDIT.index("noun")] = [0., 0., 1., 1.]
    sampled = err[[0, 1, 2, 3]]
    report = contest(err, sampled, np.array([1, 1, -1, -1]), "sum", BASE)
    assert report["improvement"] > .1
    assert report["advantage_ci"][1] < 0
    assert report["numbers"]["plural"]["advantage"] < 0
    assert not report["passes"]


def test_weak_head_cannot_pass():
    sign = np.array([1., -1.])
    for h, passes in ((0.1, False), (-3., False), (1., True)):
        edited = np.zeros((2, len(EDIT)))
        edited[:, [EDIT.index("whole"), EDIT.index("sum")]] = -h*sign[:, None]
        out = interventions(np.zeros(2), sign, edited, dict(full=3., passes=True),
                            {}, Bootstrap([0, 1], 10))
        assert out["tests"]["sum"]["both"] == passes
        if not passes:
            assert out["arms"]["sum"]["recovery"] is None


def test_majority_and_ambiguous_decisions():
    report = behavior(np.array([1., 1., 0., 1.]), np.array([1, 1, 1, -1]))
    assert report["accuracy"] == .5 and report["majority"] == .75
    assert report["balanced"] == 1/3 and report["ties"] == 1
    y = np.ones((8, len(LOCATORS)), dtype=bool)
    test = locate_table(y, y, np.ones(8, bool), Bootstrap(np.arange(8), 50))
    assert not test["passes"] and test["advantage"] == 0.
