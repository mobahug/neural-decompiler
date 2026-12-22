"""Small model-free tests of signs, interactions and comparator decisions."""
import unittest

import numpy as np

from contracts import (DEV, TEST, Edit, effects, groups, layer_mask, pair, plans)
from reference import substitute
from score import contest, draws, shapley


class Algebra(unittest.TestCase):
    def test_dummy_and_interaction(self):
        # Three nats from S, two from I, four gained only in their joint presence.
        y = np.array([[3*(m & 1)+2*bool(m & 2)+4*((m & 3) == 3) for m in range(16)]])
        np.testing.assert_allclose(shapley(y), [[5., 4., 0., 0.]])

    def test_direction(self):
        g = groups()["W2l"]
        d, s = pair(g, 8)
        c = s*3
        f, y = effects(g, c, np.column_stack([c, c[d], c*0., c+4*s]))
        np.testing.assert_allclose(f, 6.)
        np.testing.assert_allclose(y, np.tile([0., 6., 3., -4.], (8, 1)))

    def test_reselected_comparator(self):
        x = np.array([[1., 0., 3., .2], [1., 3., 0., .2]])
        result = contest(x, ["p", "a", "b", "extra"], 2, draws(2))
        self.assertAlmostEqual(result["improvement"], 1-1/1.5)
        self.assertEqual(result["advantage_ci"], [-1., .5])

    def test_independent_masks(self):
        data = groups()
        for name in DEV+TEST:
            g = data[name]
            edits = plans()+[Edit("some", heads=(0, 3, 174, 231, 380))]
            for layer in (0, 5, 6, 10, 14, 17, 18, 23):
                mask = layer_mask(g, edits, layer)
                for i, e in enumerate(edits):
                    m = substitute(g, e, layer)
                    self.assertFalse(m[..., -1, :].any())
                    for j, k in enumerate("kv"):
                        want = m[0, :, :-1, 0] if k in e.kind else False
                        self.assertTrue(np.all(mask[j, :, i] == want))


if __name__ == "__main__":
    unittest.main()
