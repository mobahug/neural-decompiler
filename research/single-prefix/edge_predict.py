"""One-prefix predictions on the lexical reserve with the directed masks fixed."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gates import MASKS, READ, evaluate
from prefix import Model, batches, dictionary, plain
from recurrence import Arm, coefficients, intervene
from reserve import cache
from roles import sign
from study import BACKEND, MODELS, WORK, arrays, check, finish, load, start, verify

FILES = [*BACKEND, "gates.py", "prefix.py", "roles.py", "recurrence.py", "route-plan.md", "lock.json",
         "lock.npz", "reserve.json", "reserve.py", "ranked.json", "ranked.npz", "edge_predict.py"]


def guard():
    def audit(event, args):
        if event == "open" and isinstance(args[0], str):
            if Path(args[0]).name in ("scoring.json", "reserve-scoring.json", "test-index.json", "reserve-index.json"):
                raise PermissionError(args[0])
    sys.addaudithook(audit)


def run(m, rows, pos, t):
    net = Model(m)
    params = coefficients(arrays("lock.npz"), m)
    gain = load("lock.json")["summary"][m]["gain"]["live"]
    words = dictionary(m)
    grid = torch.from_numpy(arrays("ranked.npz")[m+"_gates"])
    n = len(rows)
    out = dict(c=np.full(n, np.nan), sign=np.full(n, np.nan), unmasked=np.full(n, np.nan),
               pred=np.full((n, len(MASKS), len(READ)), np.nan))
    for j, (ix, ids) in enumerate(batches(rows, cap=20)):
        state = plain(net, ids)
        s = sign(ids, pos[ix], words)
        shift = gain*torch.from_numpy(s)[:, None]*params["axis"]
        raw = evaluate(net, state, pos[ix], shift, grid)
        live, _ = intervene(net, state, pos[ix], s, params, [Arm("live", gain)])
        out["c"][ix] = state.c.numpy()
        out["sign"][ix] = s
        out["pred"][ix] = raw
        out["unmasked"][ix] = live[:, 0]
        if j % 10 == 0:
            print(m, "masked forecasts", j, round(time.monotonic()-t, 1))
    checks = dict(closed=check(out["pred"][:, 0, 0], out["c"], "all edges closed"),
                  unmasked=check(out["pred"][:, 1, 1], out["unmasked"], "all edges live"),
                  last=check(out["pred"][:, MASKS.index("last_layer"), 0], out["c"], "last layer"))
    return {m+"_"+k: val for k, val in out.items()}, checks


if __name__ == "__main__":
    info, t = start("masked", FILES)
    verify("ranked")
    guard()
    tokens, pos = cache("recipient"), cache("address")
    data, checks = {}, {}
    for m in MODELS:
        vals, checks[m] = run(m, tokens[m], np.asarray(pos[m]), t)
        data.update(vals)
        print(m, checks[m])
    finish("masked", info, t, data, checks=checks, masks=MASKS, read=READ)
