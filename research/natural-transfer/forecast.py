"""Ordinary predictions, role choices and proposed changes only. No live edits."""
import time

import numpy as np
import torch

from common import MODELS, read, settings, start, finish, verify
from corpus import cache
from engine import Model, ordinary, batches, observed, FILES
from proposals import PROPOSE, LOCATORS, surface, make, details

FROZEN = ["development.json", "development.npz", "index.json", "calibration.py", "proposals.py"]


@torch.no_grad()
def collect(dataset, model, lock, start_time):
    net = Model(model)
    rows = dataset["rows"]
    ix, _ = details(rows)
    order = np.full(len(rows), -1)
    order[ix] = np.arange(len(ix))
    names = settings(model)
    out = {model+"_c": np.full(len(rows), np.nan), model+"_donor": np.full(len(ix), np.nan),
           model+"_average": np.zeros((len(rows), 64), dtype="f4")}
    for name in names:
        out[name+"_att"] = np.zeros((len(rows), 64), dtype="f4")
        out[name+"_q"] = np.full((len(ix), 64), np.nan)
    seen = np.zeros(len(rows), int)
    for count, (idx, x, s, paired) in enumerate(batches(dataset, model)):
        bank = ordinary(net, x)
        seen[idx] += 1
        n = len(idx)
        out[model+"_c"][idx] = bank.c[:n].numpy()
        avg = torch.stack(bank.att).double().mean((0, 2)).numpy()
        out[model+"_average"][idx, :bank.size] = avg[:n]
        for name in names:
            l, h = site = lock[name]["site"]
            att = out[name+"_att"]
            att[idx, :bank.size] = bank.att[l][:n, h].numpy()
            if paired:
                mass, parts, _ = observed(bank, site, s, torch.arange(n)+n)
                np.testing.assert_array_equal(mass, att[idx[:, None], s[:, None]+np.arange(2)])
                out[name+"_q"][order[idx]] = parts.astype(float).sum(1)
        if paired:
            out[model+"_donor"][order[idx]] = bank.c[n:].numpy()
        if count % 25 == 0:
            print(model, int(seen.sum()), "rows", round(time.monotonic()-start_time, 1))
    np.testing.assert_array_equal(seen, 1)
    for name in names:
        att = out[name+"_att"]
        np.testing.assert_allclose(att.sum(1), 1., atol=1e-5, rtol=0.)
        out[name+"_strict"] = surface(dataset, model, att)
        out.update(make(read("index.json")["rows"], out, name, lock[name]))
    return out


def main():
    info, t = start("forecast", [*FILES, *FROZEN, "forecast.py"])
    lock = verify("development")["lock"]
    dataset = cache()
    data = {}
    for model in MODELS:
        data.update(collect(dataset, model, lock, t))
        print(model, "complete", round(time.monotonic()-t, 1))
    finish("forecast", info, t, data, locators=LOCATORS, edits=PROPOSE)


if __name__ == "__main__":
    main()
