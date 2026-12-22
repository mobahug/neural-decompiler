"""Evaluate the sealed blind trial against controlled noun changes."""
import time

import numpy as np
import torch

from blind_data import cache
from counterfactual import TRUTH, actual
from prefix import Model, batches, plain
from gates import MASKS, READ, evaluate
from study import BACKEND, MODELS, arrays, check, finish, load, rows, start, verify

FILES = [*BACKEND, "blind-plan.md", "blind-data.json", "blind-index.json", "blind_data.py", "blind_judge.py",
         "blind-predictions.json", "blind-predictions.npz", "counterfactual.py", "prefix.py", "recurrence.py",
         "gates.py", "ranked.npz", "ranked.json", "lock.json", "lock.npz", "reserve.py", "verbs.py",
         "inputs.py", "difficult.py"]


def run(m, seqs, pos, repl, sign, pred, t):
    net = Model(m)
    axis = torch.from_numpy(arrays("lock.npz")[m+"_axis"])
    gain = load("lock.json")["summary"][m]["gain"]["live"]
    grid = torch.from_numpy(arrays("ranked.npz")[m+"_gates"])
    out = {}
    seen = np.zeros(len(seqs), int)
    for count, (ix, ids) in enumerate(batches(seqs, cap=20)):
        base = plain(net, ids)
        result, _, _ = actual(net, base, ids, pos[ix], repl[ix])
        original = ids[torch.arange(len(ix)), pos[ix]]
        shift = net.emb[repl[ix]].float()-net.emb[original].float()
        proposed = torch.from_numpy(sign[ix]).float()[:, None]*gain*axis
        result["causal"] = evaluate(net, base, pos[ix], shift, grid)
        result["assisted"] = evaluate(net, base, pos[ix], proposed, grid)
        for k, v in result.items():
            if k not in out:
                out[k] = np.full((len(seqs), *v.shape[1:]), np.nan)
            out[k][ix] = v
        seen[ix] += 1
        if count % 8 == 0:
            print(m, "judge", count, seen.sum(), round(time.monotonic()-t, 1))
    np.testing.assert_array_equal(seen, 1)
    ref = out["reference"]
    good = pred[m+"_choices"][:, 0] == pos
    checks = dict(ordinary=check(pred[m+"_c"], out["c"], "ordinary"),
                  empty=check(ref[:, 0], out["c"], "empty"),
                  all_prefix=check(out["donor"], out["all_prefix"], "full donor"),
                  closed_j=check(out["causal"][:, 0, 0], out["c"], "closed J"),
                  closed_pair=check(out["causal"][:, 0, 1], ref[:, TRUTH.index("subject")], "closed pair"),
                  open_j=check(out["causal"][:, 1, 0], ref[:, TRUTH.index("successor")], "open J"),
                  open_pair=check(out["causal"][:, 1, 1], ref[:, TRUTH.index("pair")], "open pair"),
                  locations=check(out["assisted"][good], pred[m+"_gated"][good], "same source"),
                  assisted=check(out["assisted"][:, 1, 1], pred[m+"_pair"][np.arange(len(pos)), pos],
                                 "exhaustive search at the annotated location"))
    return {m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("blind-judge", FILES)
    verify("blind-predictions")
    pred = arrays("blind-predictions.npz")
    tokens, pos, repl = (cache(k) for k in ("recipient", "address", "scoring"))
    index = rows("blind-index")
    sign = np.array([1-2*r["labels"][r["subject"]] for r in index])
    data, checks = {}, {}
    for m in MODELS:
        np.testing.assert_array_equal(pos[m], [r[m]["pos"] for r in index])
        np.testing.assert_array_equal(pred[m+"_sign"][np.arange(len(index)), pos[m]], sign)
        vals, checks[m] = run(m, tokens[m], np.asarray(pos[m]), np.asarray(repl[m]), sign, pred, t)
        data.update(vals)
        print(m, checks[m])
    finish("blind-judge", info, t, data, checks=checks, truth=TRUTH, masks=MASKS, read=READ)
