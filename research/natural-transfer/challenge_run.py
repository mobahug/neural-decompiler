"""Ordinary attention choices first. Measure all alternatives in a later run."""
import sys

import numpy as np
import torch

from common import MODELS, arrays, check, finish, read, start, verify
from challenge import dataset
from engine import Model, ordinary, batches, FILES
from routes import masks, run
from route_defs import PAIR, FIXED, choices

FROZEN = ["challenge.py", "challenge-index.json", "challenge-plan.md", "twins.py",
          "challenge_run.py", "routes.py", "route_defs.py", "proposals.py", "calibration.py", *FILES]


@torch.no_grad()
def collect(m, ds, rows, prior):
    net = Model(m)
    n = len(rows)
    out = {}
    seen = np.zeros(n, int)
    key = "challenge_"+m
    if prior is None:
        out[m+"_c"] = np.full(n, np.nan)
        out[m+"_donor"] = np.full(n, np.nan)
        out[m+"_average"] = np.zeros((n, 64), dtype="f4")
    else:
        pick = prior[key+"_choices"]
        out[key+"_sections"] = np.zeros((n, PAIR+int(pick[:, 0].max())))
    for idx, x, s, flag in batches(ds, m):
        if not flag:
            raise ValueError("unmatched")
        b = len(idx)
        bank = ordinary(net, x)
        seen[idx] += 1
        if prior is None:
            out[m+"_c"][idx] = bank.c[:b].numpy()
            out[m+"_donor"][idx] = bank.c[b:].numpy()
            out[m+"_average"][idx, :bank.size] = torch.stack(bank.att).double().mean((0, 2))[:b].numpy()
        else:
            check(bank.c[:b].numpy(), prior[m+"_c"][idx], "recipient")
            check(bank.c[b:].numpy(), prior[m+"_donor"][idx], "donor")
            scores = run(net, bank, *masks(s, bank.size))
            for k, i in enumerate(idx):
                end = PAIR+pick[i, 0]
                out[key+"_sections"][i, :end] = scores[k, :end]
    np.testing.assert_array_equal(seen, 1)
    if prior is None:
        p = out[key+"_choices"] = choices(rows, m, out)
        q = out[key+"_prep"] = np.array([r["offset"][m] for r in rows])
        if not np.all((q >= 1) & (q <= p[:, 0]) & (p[:, 0] >= 2)):
            raise ValueError("missing partner")
    return out


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage not in ("forecast", "measured"):
        raise ValueError(stage)
    job = "challenge-"+stage
    files = FROZEN+(["challenge-forecast.json", "challenge-forecast.npz"] if stage == "measured" else [])
    meta, t = start(job, files)
    data, replay = {}, {}
    prior = None
    if stage == "measured":
        verify("challenge-forecast")
        prior = arrays("challenge-forecast.npz")
    ds, rows = dataset(), read("challenge-index.json")["rows"]
    for m in MODELS:
        data.update(collect(m, ds, rows, prior))
        if prior is not None:
            y = data["challenge_"+m+"_sections"]
            replay[m] = dict(none=check(y[:, 0], prior[m+"_c"], "empty"),
                             all=check(y[:, 1], prior[m+"_donor"], "all"))
        print(m, "completed", len(rows), replay.get(m, {}))
    finish(job, meta, t, data, checks=replay, fixed=FIXED)
