"""Causal verification with the exact input change, after forecasting."""
import time

import numpy as np
import torch

from study import MODELS, arrays, check, finish, rows, start, verify
from prefix import Model, batches, plain
from gates import MASKS, READ, evaluate
from reserve import cache
from counterfactual import TRUTH, actual
from edge_predict import FILES

PINS = [*FILES, "edge_judge.py", "counterfactual.py", "masked.json", "masked.npz", "reserve-index.json"]


def run(m, tokens, pos, repl, data, t):
    net = Model(m)
    grid = torch.from_numpy(arrays("ranked.npz")[m+"_gates"])
    out = {}
    for j, (ix, ids) in enumerate(batches(tokens, cap=20)):
        state = plain(net, ids)
        result, _, _ = actual(net, state, ids, pos[ix], repl[ix])
        original = ids[torch.arange(len(ix)), pos[ix]]
        shift = net.emb[repl[ix]].float()-net.emb[original].float()
        result["causal"] = evaluate(net, state, pos[ix], shift, grid)
        for k, v in result.items():
            if k not in out:
                out[k] = np.full((len(tokens), *v.shape[1:]), np.nan)
            out[k][ix] = v
        if j % 10 == 0:
            print(m, "true gates", j, round(time.monotonic()-t, 1))
    ref = out["reference"]
    checks = dict(ordinary=check(data[m+"_c"], out["c"], "ordinary"),
                  empty=check(ref[:, 0], out["c"], "empty"),
                  all_prefix=check(out["donor"], out["all_prefix"], "full donor"),
                  closed_j=check(out["causal"][:, 0, 0], out["c"], "closed J"),
                  closed_pair=check(out["causal"][:, 0, 1], ref[:, TRUTH.index("subject")], "closed pair"),
                  open_j=check(out["causal"][:, 1, 0], ref[:, TRUTH.index("successor")], "open J"),
                  open_pair=check(out["causal"][:, 1, 1], ref[:, TRUTH.index("pair")], "open pair"))
    return {m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("ablation", PINS)
    verify("masked")
    pred = arrays("masked.npz")
    tokens, pos, repl = (cache(k) for k in ("recipient", "address", "scoring"))
    index = rows("reserve-index")
    data, checks = {}, {}
    for m in MODELS:
        np.testing.assert_array_equal(pos[m], [r[m]["pos"] for r in index])
        np.testing.assert_array_equal(pred[m+"_sign"], [1-2*r["labels"][r["subject"]] for r in index])
        vals, checks[m] = run(m, tokens[m], np.asarray(pos[m]), np.asarray(repl[m]), pred, t)
        data.update(vals)
        print(m, checks[m])
    finish("ablation", info, t, data, checks=checks, truth=TRUTH, masks=MASKS, read=READ)
