"""Run the frozen primary procedures on naturally occurring matched prefixes."""
import sys

import numpy as np
import torch

from common import MODELS, arrays, check, finish, read, settings, start, verify
from engine import Model, ordinary, batches, observed, FILES
from measure import execute, checks
from proposals import PROPOSE, EDIT, ACROSS, LOCATORS, surface, make
from twins import dataset

FROZEN = ["development.json", "index.json", "twins-index.json", "sensitivity-plan.md",
          "twins.py", "twins_run.py", "calibration.py", "proposals.py", "measure.py", *FILES]


@torch.no_grad()
def forecast(ds, m, lock):
    net = Model(m)
    rows = read("twins-index.json")["rows"]
    n = len(rows)
    out = {m+"_c": np.full(n, np.nan), m+"_donor": np.full(n, np.nan),
           m+"_average": np.zeros((n, 64), dtype="f4")}
    for name in settings(m):
        out[name+"_att"] = np.zeros((n, 64), dtype="f4")
        out[name+"_q"] = np.full((n, 64), np.nan)
    for ix, x, s, flag in batches(ds, m):
        if not flag:
            raise ValueError("unmatched")
        b = len(ix)
        bank = ordinary(net, x)
        out[m+"_c"][ix] = bank.c[:b].numpy()
        out[m+"_donor"][ix] = bank.c[b:].numpy()
        out[m+"_average"][ix, :bank.size] = torch.stack(bank.att).double().mean((0, 2))[:b].numpy()
        for name in settings(m):
            l, h = site = lock[name]["site"]
            out[name+"_att"][ix, :bank.size] = bank.att[l][:b, h].numpy()
            _, parts, _ = observed(bank, site, s, torch.arange(b)+b)
            out[name+"_q"][ix] = parts.astype(float).sum(1)
    for name in settings(m):
        out[name+"_strict"] = surface(ds, m, out[name+"_att"])
        out.update(make(rows, out, name, lock[name]))
    return out, check(out[m+"_donor"], out[m+"_c"][np.arange(n) ^ 1], "reversal")


def main(stage):
    if stage not in ("forecast", "measured"):
        raise ValueError(stage)
    job = "twins-"+stage
    files = FROZEN+(["twins-forecast.json", "twins-forecast.npz"] if stage == "measured" else [])
    meta, t = start(job, files)
    data, replay = {}, {}
    lock, ds = verify("development")["lock"], dataset()
    if stage == "forecast":
        for m in MODELS:
            pred, replay[m] = forecast(ds, m, lock)
            data.update(pred)
            print(m, "reversal", replay[m])
        finish(job, meta, t, data, reversal=replay, edits=PROPOSE, locators=LOCATORS)
        return
    verify("twins-forecast")
    prior = arrays("twins-forecast.npz")
    for m in MODELS:
        data.update(execute(ds, m, prior, lock, t))
    replay = checks(data, prior, ds["rows"])
    finish(job, meta, t, data, checks=replay, labels=EDIT, across=ACROSS)
    print(replay)


if __name__ == "__main__":
    main(sys.argv[1])
