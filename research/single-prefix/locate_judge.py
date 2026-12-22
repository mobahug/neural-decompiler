"""Measure true edits on the additional difficult contexts after the choices are committed."""
import time

import numpy as np

from study import MODELS, arrays, check, finish, rows, start, verify
from difficult import cache
from prefix import Model, batches, plain
from counterfactual import TRUTH, actual
from locate import FILES

PINS = [*FILES, "difficult-index.json", "located.json", "located.npz", "counterfactual.py", "locate_judge.py"]


def run(m, seq, pos, opposite, pred, t):
    net = Model(m)
    out = {}
    for j, (ix, ids) in enumerate(batches(seq, cap=24)):
        state = plain(net, ids)
        result, _, _ = actual(net, state, ids, pos[ix], opposite[ix])
        for k, v in result.items():
            if k not in out:
                out[k] = np.full((len(seq), *v.shape[1:]), np.nan)
            out[k][ix] = v
        if j % 15 == 0:
            print(m, "difficult", j, round(time.monotonic()-t, 1))
    checks = dict(ordinary=check(out["c"], pred[m+"_c"], "ordinary"),
                  empty=check(out["c"], out["reference"][:, 0], "empty swap"),
                  all_prefix=check(out["all_prefix"], out["donor"], "donor replay"))
    return {m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("located-judge", PINS)
    verify("located")
    index = rows("difficult-index")
    seq, pos, opposite = (cache(k) for k in ("recipient", "address", "scoring"))
    prior = arrays("located.npz")
    data, checks = {}, {}
    for m in MODELS:
        np.testing.assert_array_equal(pos[m], [r[m]["pos"] for r in index])
        vals, checks[m] = run(m, seq[m], np.asarray(pos[m]), np.asarray(opposite[m]), prior, t)
        data.update(vals)
        print(m, checks[m])
    finish("located-judge", info, t, data, checks=checks, truth=TRUTH)
