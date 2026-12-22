import json
import unittest

import numpy as np

from extra_sets import PANEL, paired_rows, panel
from inputs import HERE
from interaction import CODE, HEAD_IDS, PAIRS, check_replay, terms
from interaction_summary import allocate, criteria, frame_metrics
from replay import stamp


class TestPair(unittest.TestCase):
    def test_panel(self):
        check_replay(json.loads((HERE / "extra-replay.json").read_bytes()), stamp(CODE))
        left, right = paired_rows()
        self.assertEqual(len(left), 35)
        self.assertEqual(len(right), 35)
        self.assertEqual([len(panel(n)[0]) for n in PANEL], [36, 36])

    def test_terms(self):
        a = np.array([0.1, 0.2, 0.3, 0.5])
        v = np.array([2.0, 3.0, 7.0, 11.0])
        x = terms(a, v)
        self.assertAlmostEqual(x[0], 0.6 + 2.1 - 0.2)
        self.assertAlmostEqual(x[1] - x[0], 0.1 * (11-3-7+2))
        self.assertAlmostEqual(x[2] - x[0], 2 * (0.5-0.2-0.3+0.1))
        self.assertAlmostEqual(x[7], 5.5)
        for f in (lambda z: z, lambda z: z**3):
            values = {f"mix.{k}": f(j) for k, j in enumerate(x)}
            self.assertAlmostEqual(sum(allocate(values).values()), f(5.5)-f(x[0]))

    def test_synthetic_decision(self):
        names = HEAD_IDS + PAIRS + ["self", "direct.A", "direct.B", "direct.AB"] + [f"mix.{i}" for i in range(8)]
        r = dict.fromkeys(names, 0.)
        r.update({"self": 0.1, "H02": 0.04, "H10": 0.001, "pair.H10": 0.06, "mix.0": 0.057, "mix.7": 0.06})
        for h in PAIRS:
            if h != "pair.H10":
                r[h] = 0.04
        def compute():
            data = {"ids": panel("C4")[0], "plain": [3., 1.] * 36,
                    "c": {k: [3-2*x, 1+2*x]*36 for k, x in r.items()}}
            rec = frame_metrics("C4", data)["rec"]
            return criteria({k: {"median": float(np.median(v)), "positive": int(sum(v > 0))} for k, v in rec.items()})
        self.assertTrue(all(compute().values()))
        r["pair.H05"] = 0.061
        self.assertFalse(compute()["specificity"])
        r["mix.0"] = 0.041
        self.assertFalse(compute()["downstream_larger"])


if __name__ == "__main__":
    unittest.main()
