import json
from types import SimpleNamespace
import unittest

import numpy as np

from clamp_summary import measures
from clamps import CLAMPS, CODE, TRACE, gate, restore
from inputs import HERE
from replay import stamp


class TestClamp(unittest.TestCase):
    def test_gate_requires_each_arm(self):
        record = json.loads((HERE / "c3-replay.json").read_bytes())
        meta = stamp(CODE)
        gate(record, meta)
        del record["max_abs"]["T"]
        with self.assertRaises(ValueError):
            gate(record, meta)

    def test_restore_uses_recipient(self):
        a = np.zeros((2, 16, 3))
        v = np.ones((2, 16, 3, 1))
        v[:, 4, -1, 0] = [2, 10]
        a[:, 4, -1] = [0.2, 0.3]
        a[:, 4, 0] = [0.4, 0.6]
        z = np.zeros((2, 16, 1))
        z[:, 4, 0] = [0.8, 3.6]
        base = SimpleNamespace(z=z, attention=a, values=v)
        batch = SimpleNamespace(states={17: base}, project=lambda x, l, h: x)
        wa = np.zeros_like(a)
        wa[:, 4, -1] = [0.4, 0.1]
        wa[:, 4, 0] = [0.2, 0.8]
        wv = v[:, :, -1].copy()
        wv[:, 4, 0] = [5, 5]
        wz = z.copy()
        wz[:, 4, 0] = [2.2, 1.3]
        d = restore(batch, (wz[None], wa[None], wv[None]), 2)
        np.testing.assert_allclose(d["self"].ravel(), [-1.6, 2.5])
        np.testing.assert_allclose(d["cue"].ravel(), [0.2, -0.2])
        np.testing.assert_allclose(d["H04"].ravel(), [-1.4, 2.3])
        np.testing.assert_allclose(d["all"], d["H04"])

    def test_interaction_identity(self):
        v = {"A": np.ones(3)*0.2, "B": np.ones(3)*0.01, "AB": np.ones(3)*0.31}
        for name in CLAMPS:
            for arm in ("A", "B", "AB"):
                v[name + "." + arm] = 0.6 * v[arm]
        for l in TRACE:
            v[f"D{l}"] = v["AB"] - (l-8) * 0.005
        s = measures(v)
        np.testing.assert_allclose(s["J"], 0.1)
        np.testing.assert_allclose(s["H04.J"], 0.06)
        np.testing.assert_allclose(s["half_margin"], 0.01)
        np.testing.assert_allclose(s["step12"], 0.005)
        v["D8"] = v["AB"] - 0.005
        with self.assertRaises(ValueError):
            measures(v)


if __name__ == "__main__":
    unittest.main()
