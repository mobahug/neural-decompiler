"""Choose six scalar gains independently on the tuning set."""
import time

import numpy as np
import torch

from study import MODELS, arrays, check, finish, private, start, verify
from prefix import Model, batches, dictionary, plain
from counterfactual import TRUTH, actual
from recurrence import coefficients, calibrate, GRID, TUNED, Arm, intervene
from fit import training_rows, FILES
from selection import lock
import roles


@torch.no_grad()
def ceiling(net, ids, pos, replacement, params):
    """Implementation identity only, on one development pair per checkpoint.

    Exact input displacement passed to the live-attention implementation must
    give the same K/V and causal score as the independently formed natural pair.
    This diagnostic cannot enter a forecast.
    """
    s = int(pos[0])
    x = ids[:1]
    bank = plain(net, x)
    ans, dv, _ = actual(net, bank, x, pos[:1], replacement[:1])
    target = net.emb[int(replacement[0])].float()-net.emb[int(x[0, s])].float()
    scores, predicted = intervene(net, bank, pos[:1], [1.], dict(params, axis=target),
                                  [Arm("live", 1.), Arm("frozen", 0.)], ("live",))
    return dict(value=check(predicted[:, 0].numpy(), dv.numpy(), "identity V"),
                score=check(scores[:, 0], ans["reference"][:, TRUTH.index("pair")], "identity score"),
                no_shift=check(scores[:, 1], ans["c"], "zero shift"))


def run(rows, m, fitted, t):
    net = Model(m)
    params = coefficients(fitted, m)
    pieces = dictionary(m)
    tokens, pos, replacement, sign = training_rows(rows, m)
    out = dict(position=pos, sign=sign)
    for count, (ix, ids) in enumerate(batches(tokens, cap=20, tokens=380)):
        if count == 0:
            checks = ceiling(net, ids, pos[ix], replacement[ix], params)
            print(m, "live replay using true training delta", checks)
        state = plain(net, ids, params["axis"])
        f = roles.features(ids, pieces, state)
        selected = roles.choose(m, *f, fitted[m+"_reader"])
        s = roles.sign(ids, pos[ix], pieces)
        np.testing.assert_array_equal(s, sign[ix])
        scores, _ = intervene(net, state, pos[ix], s, params, calibrate())
        actuals, _, _ = actual(net, state, ids, pos[ix], replacement[ix])
        for k, v in dict(actuals, choices=selected, sweep=scores).items():
            if k not in out:
                out[k] = np.full((len(rows), *v.shape[1:]), np.nan)
            out[k][ix] = v
        if count % 10 == 0:
            print(m, count, round(time.monotonic()-t, 1))
    checks["empty"] = check(out["reference"][:, 0], out["c"], "empty K/V")
    checks["zero"] = check(out["sweep"][:, 0], out["c"], "empty forecast")
    checks["all"] = check(out["all_prefix"], out["donor"], "donor replay")
    return {m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("tuned", [*FILES, "fitted.json", "fitted.npz", "tune-index.json", "tune.py",
                               "recurrence.py", "selection.py"])
    verify("fitted")
    fitted, rows = arrays("fitted.npz"), private("tune")
    data, checks, result = {}, {}, {}
    for m in MODELS:
        vals, checks[m] = run(rows, m, fitted, t)
        data.update(vals)
        result[m] = lock(data, m, GRID, TUNED, TRUTH, roles.PICKS)
        r = result[m]
        print(m, r["gain"], {k: round(v["minimum"], 3) for k, v in r["table"].items()}, r["role"])
    finish("tuned", info, t, data, checks=checks, summary=result, grid=GRID,
           methods=TUNED, picks=roles.PICKS, truth=TRUTH)
