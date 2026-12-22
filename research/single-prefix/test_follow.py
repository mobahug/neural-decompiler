"""NumPy-level tests of the shortlist and exploratory projection decisions."""
import numpy as np

from projection_score import analyze
from resample import Bootstrap
from shortlist import PICKS, choose, short


def test_repeated_last_candidate_is_the_best_valid_token():
    valid = np.array([[True, False], [False, True], [True, True]])
    s = np.array([[1., 3.], [1., 3.], [5., 5.]])
    np.testing.assert_array_equal(short(valid, s), [[0, 0, 0], [1, 1, 1], [0, 1, 0]])


def test_signed_influence_and_symmetric_alternative():
    p = dict(reader=np.array([[3., 1., 0.]]), c=np.array([-2.]), sign=np.array([[1., -1., -1.]]),
             pair=np.array([[-2., 2., -2.]]), reverse=np.array([[-1., -2., -10.]]),
             gradient=np.array([[0., 0., 2.]]), whole=np.array([[-2., -2., 4.]]))
    result = dict(zip(PICKS, choose(p)[0], strict=True))
    assert result["reader"] == 0 and result["causal"] == 1
    assert result["sym_only"] == 2 and result["whole_sum"] == 2
    assert result["margin"] == 1 and result["gradient_sum"] == 0


def test_projection_and_remainder_are_separate_interventions():
    sign = np.array([1., -1., 1., -1.])
    c = 2*sign
    target = -2*sign
    live = np.stack((target+.1*sign, c), 1)
    static = np.stack((target+.5*sign, target), 1)
    result = analyze(sign, c, target, np.stack((live, static), 1), dict(methods=["live", "static"]),
                     Bootstrap(["a", "a", "b", "b"], n=50))
    assert result["methods"]["live"]["passed"]
    assert not result["methods"]["static"]["passed"]
    assert result["live_vs_static"]["passed"]
