"""Check both parts of the minimal executable rule against the recorded runs."""
import unittest

import numpy as np

import compact
from contracts import TEST, groups, load_npz, pair
from matched import MATCH
from scalar import groups as matched_groups
from solo_fit import SINGLE, frames
from solo_inputs import SOLO


class Compact(unittest.TestCase):
    def test_positions(self):
        for grps, names, filename in ((groups(), TEST, "window-forecast.npz"),
                                      (matched_groups(), MATCH, "matched-forecast.npz")):
            data = load_npz(filename)
            for name in names:
                pos = grps[name]["positions"]
                expected = np.asarray(pos)[data[name+"_choice"][:, 0]]
                actual = [compact.locate(row, pos) for row in data[name+"_one"]]
                np.testing.assert_array_equal(actual, expected)

    def test_proposals(self):
        data = load_npz("solo-forecast.npz")
        self.assertAlmostEqual(np.linalg.norm(compact.DIRECTION), 1.)
        for name, g in frames().items():
            s = pair(g)[1]
            y = np.stack([compact.flip_delta(a, b, plural=plural)
                          for (a, b), plural in zip(data[name+"_attention"], s < 0, strict=True)])
            expected = data[name+"_proposal"][:, [SINGLE.index("sum")]]*compact.DIRECTION
            np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            compact.flip_delta(.7, .8, plural=True)
        with self.assertRaises(ValueError):
            compact.locate([.7, .3], [1])
        with self.assertRaises(ValueError):
            compact.locate([.5, .3, .1], [1])

    def test_from_prefix(self):
        x = "The teacher heard that the pilots from the club probably still".split()
        a = np.zeros(len(x))
        a[[1, 2, 5, 6, 8, 9]] = [.15, .12, .17, .4, .10, .06]
        index, plural, delta = compact.from_prefix(x, a)
        self.assertEqual(index, 5)
        self.assertTrue(plural)
        np.testing.assert_allclose(delta, .57*compact.GAIN*compact.DIRECTION)
        with self.assertRaises(ValueError):
            compact.from_prefix(x[:-1], a)
        with self.assertRaises(ValueError):
            compact.from_prefix(x[1:], a[1:])
        with self.assertRaises(ValueError):
            compact.from_prefix(x[:-1], [0.]*8+[.8, .2])


if __name__ == "__main__":
    unittest.main()
