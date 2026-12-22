"""Only after both new-contrast forecasts, open alternative subject IDs."""
import time

import numpy as np
import torch

from study import MODELS, arrays, check, finish, rows, start, verify
from verbs import PAIRS, inputs
from verb_forecast import FILES, CUTS, grid, readout
from prefix import Model, batches, plain
from counterfactual import TRUTH, actual
from gates import evaluate

PINS = [*FILES, "counterfactual.py", "verb_judge.py", "verbs-index.json",
        *(k+e for k in ("verbs-raw", "verbs-given") for e in (".json", ".npz"))]


def run(net, family, tokens, pos, opposite, prior, t):
    plan = grid(net.m)
    net.read = readout(net.m, family)
    out = {}
    for j, (ix, ids) in enumerate(batches(tokens, cap=24)):
        state = plain(net, ids)
        result, _, _ = actual(net, state, ids, pos[ix], opposite[ix])
        original = ids[torch.arange(len(ix)), pos[ix]]
        shift = net.emb[opposite[ix]].float()-net.emb[original].float()
        result["gated"] = evaluate(net, state, pos[ix], shift, plan)
        for k, v in result.items():
            if k not in out:
                out[k] = np.full((len(tokens), *v.shape[1:]), np.nan)
            out[k][ix] = v
        if j % 15 == 0:
            print(net.m, family, "judging", j, round(time.monotonic()-t, 1))
    key = family+"_"+net.m
    checks = dict(ordinary=check(prior[key+"_c"], out["c"], "ordinary"),
                  empty=check(out["reference"][:, 0], out["c"], "empty"),
                  full=check(out["all_prefix"], out["donor"], "all prefix"),
                  closed=check(out["gated"][:, 0], out["reference"][:, :2], "closed"),
                  opened=check(out["gated"][:, 1], out["reference"][:, 2:4], "open"))
    return {key+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("verbs-judge", PINS)
    verify("verbs-raw")
    verify("verbs-given")
    index = rows("verbs-index")
    tokens, pos, repl = (inputs(k) for k in ("recipient", "address", "scoring"))
    prior = arrays("verbs-given.npz")
    raw = arrays("verbs-raw.npz")
    data, checks = {}, {}
    for m in MODELS:
        net = Model(m)
        for family in PAIRS:
            key = family+"_"+m
            subset = [r for r in index if r["split"] == family]
            np.testing.assert_array_equal(pos[family][m], [r[m]["pos"] for r in subset])
            np.testing.assert_array_equal(prior[key+"_sign"], [1-2*r["labels"][r["subject"]] for r in subset])
            np.testing.assert_array_equal(prior[key+"_choices"], raw[key+"_choices"])
            check(prior[key+"_c"], raw[key+"_c"], "same contrast")
            vals, checks[key] = run(net, family, tokens[family][m], np.asarray(pos[family][m]),
                                    np.asarray(repl[family][m]), prior, t)
            data.update(vals)
            print(key, checks[key])
        del net
    finish("verbs-judge", info, t, data, checks=checks, masks=CUTS, truth=TRUTH)
