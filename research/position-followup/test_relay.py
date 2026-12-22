"""Run with python -m unittest -v test_relay from this directory. No network or weights."""
import math
import json
import unittest
from types import SimpleNamespace

import numpy as np

from inputs import HERE, SETS, nouns, population
from measure import FILES, SENDER, gate, incoming
from replay import stamp
from summarize import comparisons, decide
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

    def test_gate_requires_complete_agreement(self):
        data = json.loads((HERE / "replay.json").read_bytes())
        meta = stamp(FILES)
        gate(data, meta)
        data["sets"]["C6-d2"]["checks"]["shares"]["n"] -= 1
        with self.assertRaises(ValueError):
            gate(data, meta)

    def test_hybrid_direction_and_no_direct_path(self):
        # Two plain self terms .2*10, .3*20. Mixed terms .1*30 and .4*40.
        n = len(SENDER)
        z = np.full((2, 5, 1), 19.)
        a = np.zeros((2, 5, 3))
        a[:, 4, -1] = [0.2, 0.3]
        v = np.zeros((2, 5, 3, 1))
        v[:, 4, -1, 0] = [10., 20.]
        ha = np.tile(a, (n, 1, 1, 1))
        ha[:, :, 4, -1] = [0.1, 0.4]
        hv = np.zeros((n, 2, 5, 1))
        hv[:, :, 4, 0] = [30., 40.]
        hz = np.full((n, 2, 5, 1), -1000.)
        batch = SimpleNamespace(states={17: SimpleNamespace(attention=a, values=v, z=z)},
                                attention=lambda x, i: (hz, ha, hv))
        out = incoming(batch, None, 2)
        np.testing.assert_allclose(out["via.H02"].ravel(), [20., 29.])
        np.testing.assert_allclose(out["rest.H02"].ravel(), [33., 16.])
        np.testing.assert_allclose(out["viaV.H02"].ravel(), [23., 25.])
        np.testing.assert_allclose(out["viaWhole.H02"].ravel(), [-1000., -1000.])
        np.testing.assert_allclose(out["viaCue.H02"].ravel(), [19., 19.])

    def test_no_single_screen_can_force_decision(self):
        d = {f"H02_minus_H{i:02d}": {"median": 0.1} for i in range(16) if i != 2}
        d.update({k: {"median": 0.1} for k in ("C_minus_A", "C_minus_B", "value_half_margin",
                  "value_minus_weight", "via_half_margin", "removed_half_margin")})
        a = {k: {"rec": {"median": m, "positive": 27}} for k, m in
             (("self.C", 0.1), ("self.AB", 0.0), ("via.H02", 0.06))}
        self.assertTrue(decide({"paired": d, "arms": a})["all_pass"])
        for k in d:
            d[k]["median"] = -0.01
            self.assertFalse(decide({"paired": d, "arms": a})["all_pass"])
            d[k]["median"] = 0.1


if __name__ == "__main__":
    unittest.main()
