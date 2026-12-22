"""Known-answer and boundary checks. No checkpoint, no test artifacts required."""
import unittest

import numpy as np

from analysis import BOTH, COUNTS, DRAWS, carry, competition, prediction_pass, sign_acc
from forecast import METHODS, fit, names, observed, panel_outcomes, predict, ridge_fit, slope
from stimuli import load


class Scores(unittest.TestCase):
    def test_sign_and_direction(self):
        y = observed([5, -2, 1, -3], {"a": [3, 0, 3, -4]})
        np.testing.assert_array_equal(y["a"], [2, 2, -2, -1])
        self.assertEqual(sign_acc(np.array([.099, -.1, 0., 1.]), np.array([-.1, 0., 1., 1.])),
                         {"count": 2, "correct": 1, "accuracy": .5})

    def test_carry(self):
        c = np.tile([5., -5.], (120, 1))
        e = np.tile([-1., 1.], (120, 1))
        self.assertTrue(carry(c, e)["carries_numerically"])
        self.assertAlmostEqual(carry(c, e)["recovery"], .6)
        self.assertAlmostEqual(carry(c, e)["mae_to_donor"], 4.)
        e[:30] = c[:30]
        self.assertTrue(carry(c, e)["carries_numerically"])
        e[30] = c[30]
        self.assertFalse(carry(c, e)["carries_numerically"])
        e[:] = [-5., -1.]
        self.assertFalse(carry(c, e)["carries_numerically"])  # one direction below .50
        e[:] = c[:, ::-1].copy()
        c[:21] = [0., 0.]
        self.assertFalse(carry(c, e)["carries_numerically"])
        c[20] = [.5, -.5]
        self.assertTrue(carry(c, e)["carries_numerically"])

    def test_family_weighting_and_reselection(self):
        # Opposite halves favor different baselines. Draws must reselect the best.
        v = np.ones((60, 2, 4, 15))
        v[:30] = 0.
        v[:, 1, 1] += .2
        loss = {"p": np.full_like(v, .3), "alpha": v, "beta": 1.-v+.05}
        score = competition(loss, "p", ["alpha", "beta"])
        means = np.mean(v, axis=(1, 2, 3))
        draws = np.mean(means[DRAWS], axis=1)
        ref = np.minimum(draws, 1.05-draws)-.3
        np.testing.assert_allclose(score["all"]["ci_saved"], np.percentile(ref, [2.5, 97.5]))
        self.assertAlmostEqual(score["conflict"]["mae"]["alpha"], .55)
        np.testing.assert_allclose(COUNTS @ means, draws)
        tied = competition({"p": v, "z": v}, "p", ["z"])
        self.assertEqual(tied["all"]["ci_saved"], [0., 0.])

    def test_gates(self):
        examples = {"P": {"mean_abs_y": .5}, "R": {"mean_abs_y": .5},
                    BOTH: {"all": {"relative_reduction": .2, "ci_saved": [.1, .2]},
                           "interaction": {"mae": {"product": .099, "zero": .10}},
                           "conflict": {"saved": .001}}}
        ok = {g: {"measures": {"passes": True}} for g in "PR"}
        self.assertTrue(prediction_pass(examples, ok)["win"])
        for d, key, value in [(examples["P"], "mean_abs_y", .499),
                              (examples[BOTH]["all"], "relative_reduction", .1999),
                              (examples[BOTH]["all"], "ci_saved", [0., 1.]),
                              (examples[BOTH]["interaction"]["mae"], "zero", .0999),
                              (examples[BOTH]["interaction"]["mae"], "product", .1),
                              (examples[BOTH]["conflict"], "saved", 0.),
                              (ok["R"]["measures"], "passes", False)]:
            old = d[key]
            d[key] = value
            self.assertFalse(prediction_pass(examples, ok)["win"])
            d[key] = old

    def test_fitting(self):
        x = np.arange(10.)
        self.assertEqual(slope(x, 2*x), 2)
        self.assertEqual(slope(x*0, x), 0)
        self.assertEqual(ridge_fit(np.ones((10, 2)), x)["slope"], [0., 0.])
        c = np.tile([4., -4., 1., -6.], 36)
        u = np.linspace(.4, 1.6, 72).repeat(2)
        v = np.linspace(1.7, .3, 72).repeat(2)
        y = {"A": 2*u, "B": -.5*v, "A+B": 2*u-.5*v+3*u*v}
        edited = {h: (c+w*np.tile([-1., 1.], 72)).tolist() for h, w in y.items()}
        features = {"c": c.tolist(), "head": {
            h: {"axis": [1], "x": z, "attention": z*0, "dla": z} for h, z in [("A", u), ("B", v)]}}
        d = {"panel_heads": ["B", "A"], "inputs": features,
             "ledger": [{"rows": list(range(144)), "c": edited}]}
        p = fit(d)
        predictions = predict(features, p)
        for label in y:
            np.testing.assert_allclose(predictions[label]["product"], y[label])
        self.assertAlmostEqual(p["cells"]["A+B"][2]["g"], 3)
        np.testing.assert_allclose(predictions["A+B"]["add_signals"], 2*u-.5*v)
        features["head"]["A"]["x"] = u*0
        np.testing.assert_allclose(predict(features, p)["A+B"]["product"], y["B"])

    def test_development_ledger(self):
        d = load("discovery.json")
        y = panel_outcomes(d)
        self.assertEqual(len(y), 21)
        self.assertEqual(sorted(y), sorted(names(d["panel_heads"])))
        self.assertEqual(len(METHODS), 9)
        self.assertEqual(sum(r["edits"] for r in d["ledger"]), d["costs"]["distinct_head_edits"])
        self.assertLessEqual(d["costs"]["union_before_numpy"], 25000)
        d["ledger"].append(d["ledger"][0])
        with self.assertRaises(ValueError):
            panel_outcomes(d)


if __name__ == "__main__":
    unittest.main()
