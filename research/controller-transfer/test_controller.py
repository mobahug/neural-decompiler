"""Known-answer cases, splits, numerical fits and scoring boundaries. No weights."""
from copy import deepcopy
import unittest

import numpy as np

from evaluate import BOOT, DRAW, comparison, score
from protocol import CLAUSE, FRONT, SHIFT, TEST, TRAIN, prior
from records import arrays, manifest, numbers, partners, task
from rule import CAUSAL, PLAIN, ROLE, axes, choices, collect, fit, predict, ridge


def example():
    predictions, measurements = {}, {}
    for g in TEST:
        n, j = numbers(864, 3), int(g[1])-1
        c = 3*n[:, j]
        edits = (-3*n)*np.eye(3)[j]
        measurements[g+"_c"] = c
        measurements[g+"_patched"] = c[:, None]+edits
        role = np.zeros((864, 3, len(ROLE)))
        role[:, j, -1] = 1.
        predictions[g+"_choice"] = role
        predictions[g+"_plain"] = np.column_stack([np.zeros((864, len(PLAIN)-1)), c])
        effect = np.zeros((864, 3, len(CAUSAL)))
        effect[:, :, -1] = edits
        predictions[g+"_edit"] = effect
    return predictions, measurements


class Contracts(unittest.TestCase):
    def test_inventory(self):
        m = manifest()
        new = {w for triple in m["held_out"] for w in triple}
        self.assertEqual(len(new), 108)
        self.assertFalse(new.intersection(prior.PEOPLE+prior.OBJECTS))
        self.assertEqual(sum(len(g["tokens"]) for g in m["groups"].values()), 8544)
        for group in m["groups"].values():
            pos, ids = group["positions"], np.asarray(group["tokens"])
            flip = partners(len(ids), len(pos))
            for j, p in enumerate(pos):
                diff = ids != ids[flip[:, j]]
                self.assertTrue(diff[:, p].all())
                self.assertEqual(int(diff.sum()), len(ids))

    def test_delimiter(self):
        m = manifest()["groups"]
        for codes, answers in [(TRAIN, [0, 1]), (CLAUSE, [0, 1, 2]),
                               (SHIFT, [1, 0, 0]), (FRONT, [0, 1, 2])]:
            for code, expected in zip(codes, answers, strict=True):
                x = m[code]
                self.assertTrue((choices(np.asarray(x["tokens"]), x["positions"])[:, 3] == expected).all())

    def test_numbers(self):
        n = numbers(8, 3)
        f = partners(8, 3)
        self.assertEqual(f[5].tolist(), [4, 7, 1])
        np.testing.assert_array_equal(n[5], [-1, 1, -1])
        for i in range(3):
            np.testing.assert_array_equal(n[f[:, i], i], -n[:, i])
            self.assertTrue(task(CLAUSE[i], n[:, i])["pass"])
            self.assertEqual(task(CLAUSE[i], n[:, i])["hard"], 2)
            self.assertFalse(task(CLAUSE[i], np.zeros(8))["pass"])

    def test_projection(self):
        n = numbers(4, 2)
        v = (n[..., None, None]*2+5)*np.ones((4, 2, 3, 64))
        v[:, :, 2] = 1
        w, shift = axes(v, n)
        z = (v*w).sum(-1)-shift
        np.testing.assert_allclose(z[:, :, 0], n)
        np.testing.assert_array_equal(z[:, :, 2], 0.)

    def test_ridge(self):
        rng = np.random.default_rng(42)
        X, y = rng.normal(size=(120, 6)), rng.normal(size=120)
        out = ridge(X, y)
        Z = (X-X.mean(0))/X.std(0)
        ref = np.linalg.lstsq(np.vstack([Z, np.eye(6)*np.sqrt(10)]),
                              np.r_[y-y.mean(), np.zeros(6)], rcond=None)[0]
        np.testing.assert_allclose(out["b"], ref, atol=1e-12)

    def test_stripped_inputs(self):
        source, groups = arrays("train.npz"), manifest()["groups"]
        params = fit(source, groups)
        use = {k: v for k, v in source.items() if k.endswith(("_a", "_v", "_z"))}
        stripped = {g: {k: groups[g][k] for k in ("positions", "tokens")} for g in TRAIN}
        x = collect(use, stripped, TRAIN)
        self.assertEqual(set(x), {"choice", "number", "v", "a", "z"})
        y = predict(x, params)
        self.assertEqual(y["plain"].shape, (768, len(PLAIN)))
        changed = deepcopy(x)
        changed["number"] *= -1
        reverse = predict(changed, params)
        for key in y:
            # The proposed rule uses number labels when learning its axes only.
            np.testing.assert_array_equal(y[key][..., -1], reverse[key][..., -1])

    def test_signed_addition(self):
        d, groups = arrays("train.npz"), manifest()["groups"]
        p = fit(d, groups)
        x = collect(d, groups, TRAIN)
        forecasts = predict(x, p)
        for row in (0, 5, 517):
            for slot in (0, 1):
                delta = 0.
                for h in range(3):
                    a = x["a"][row, slot, h]
                    v = x["v"][row ^ (1 << slot), slot, h]-x["v"][row, slot, h]
                    delta += p["edit"]["rule"][h]*a*sum(a1*b1 for a1, b1 in zip(v, p["axis"][h]))
                self.assertAlmostEqual(forecasts["edit"][row, slot, -1], delta, 11)

    def test_decisions(self):
        pred, truth = example()
        res = score(pred, truth)["panels"]["primary"]
        self.assertTrue(res["beats"]["simple"])
        self.assertAlmostEqual(res["slots"]["3"]["fraction"], .5)
        self.assertAlmostEqual(res["edit"]["all"]["simple"]["baseline"], 1.)
        self.assertAlmostEqual(res["all_three"]["rule"], 1.)
        for g in ("C2", "X2"):
            pred[g+"_choice"][:, :, -1] = 0
        res = score(pred, truth)["panels"]["primary"]
        self.assertFalse(res["transfers"])
        self.assertEqual(res["slots"]["2"]["choice"]["rule"], 0.)
        self.assertEqual(res["all_three"]["rule"], 0.)
        self.assertEqual(res["edit"]["other"]["mae"]["rule"], 0.)

    def test_cluster_and_ties(self):
        x = np.zeros((36, 3, 24, 3))
        x[:18, :, :, 0] = 1.
        x[18:, :, :, 1] = 1.
        x[:, :, :, 2] = .25
        out = comparison(x, ["a", "b", "rule"], {"hard": np.ones((1, 3, 24), dtype=bool)})
        a = (DRAW < 18).mean(1)
        ref = np.quantile(np.minimum(a, 1-a)-.25, [.025, .975])
        np.testing.assert_allclose(out["all"]["simple"]["ci"], ref)
        np.testing.assert_allclose(BOOT.sum(1), 1.)
        x.fill(.1)
        self.assertFalse(comparison(x, ["a", "b", "rule"], {"hard": None})["simple_gates"]["win"])


if __name__ == "__main__":
    unittest.main()
