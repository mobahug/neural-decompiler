"""Run with python -m unittest -v test_relay from this directory. No network or weights."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from inputs import SETS, nouns, population
from model import attention_weights, gelu, rotate
from patches import edit, shares, source, swap


class Tests(unittest.TestCase):
    def test_population(self):
        self.assertEqual(len(set(nouns())), 79)
        for group, n in zip(SETS, (36, 36, 19), strict=True):
            ids, seqs, _ = population(group)
            self.assertEqual(len(ids), n)
            self.assertEqual(len(seqs), 2*n)
            for a, b in zip(seqs[::2], seqs[1::2], strict=True):
                self.assertEqual([(i, j) for i, j in zip(a, b, strict=True) if i != j], [(581, 767)])

    def test_swap_and_signed_shares(self):
        c = np.array([4, -2, 1, 3])
        self.assertEqual(swap(c).tolist(), [-2, 4, 3, 1])
        np.testing.assert_array_equal(swap(swap(c)), c)
        s = shares(c, np.array([1, 4, 4, 3]))
        np.testing.assert_array_equal(s["ins"], [0.5, 1.5])
        np.testing.assert_array_equal(s["blk"], [1, 0])
        np.testing.assert_array_equal(s["rec"], [0.75, 0.75])
        with self.assertRaises(ValueError):
            swap(c[:3])

    def test_source_patches(self):
        # The last weight and the last value both change in this pair.
        a = np.array([[0.1, 0.3, 0.4, 0.2], [0.2, 0.1, 0.2, 0.5]])
        v = np.array([[1., 2., 4., 8.], [1., -2., 3., 12.]])[:, :, None]
        z = (a[..., None] * v).sum(axis=1)
        st = SimpleNamespace(attention=a[:, None], values=v[:, None], z=z[:, None])
        def change(part):
            return (edit(st, 0, part, 2) - z).ravel()
        np.testing.assert_allclose(change("self"), [4.4, -4.4])
        np.testing.assert_allclose(change("selfV"), [0.8, -2.0])
        np.testing.assert_allclose(change("selfW"), [2.4, -3.6])
        np.testing.assert_allclose(change("prefixV"), 0)
        np.testing.assert_allclose(change("whole"), sum(change(k) for k in ("cue", "mid", "self", "prefix")))
        np.testing.assert_allclose(change("all"), change("whole"))
        np.testing.assert_allclose(source(a, v, "cue", 1).ravel(), [1.6, 0.6])
        with self.assertRaises(KeyError):
            source(a, v, "mid", 1)

    def test_numerics(self):
        x = np.arange(64, dtype=np.float32)[None, None]
        y = rotate(x, np.array([1]))
        self.assertAlmostEqual(float(y[0, 0, 0]), -8 * math.sin(1), places=5)
        np.testing.assert_array_equal(y[..., 16:], x[..., 16:])
        np.testing.assert_allclose(np.linalg.norm(x), np.linalg.norm(y), rtol=1e-6)
        np.testing.assert_allclose(gelu(np.array([-1., 0, 1.], dtype=np.float32)),
                                   [-0.158655254, 0, 0.841344746], rtol=1e-6)
        w = attention_weights(np.array([2., 2., 100.]), np.array([True, True, False]))
        np.testing.assert_allclose(w, [0.5, 0.5, 0])


if __name__ == "__main__":
    unittest.main()
