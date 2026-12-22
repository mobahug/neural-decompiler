"""Ordinary paired score and local-only forecasts. No live edited block."""
import sys
import time

import numpy as np
import torch

from contracts import (ARMS, FORECASTS, TEST, finish, groups, load_npz, start,
                       validate, write_npz)
from rules import predict, summaries
from transport import BATCH, Network, batches, features

FILES = ["model.json", "development.npz", "forecast.py", "rules.py", "transport.py",
         "../agreement-transfer/network.py"]


def main(path):
    info, t = start(["forecast.npz", "forecast.json"], FILES)
    lock = validate("model.json")
    dev = load_npz("development.npz")
    dirs = torch.from_numpy(dev["directions"])
    grps, net, data = groups(), Network(path), {}
    for g in TEST:
        buf = {}
        for bank in batches(net, grps[g]):
            local = features(net, grps[g], bank, dirs, singles=False)
            raw = summaries(local, lock["heads"])
            c = bank.c.numpy()
            raw["predictions"] = predict(grps[g], c, raw, lock["coefficients"])
            raw["c"] = c
            for key, arr in raw.items():
                buf.setdefault(g+"_"+key, []).append(arr)
        data.update({k: np.concatenate(v) for k, v in buf.items()})
        print(g, data[g+"_predictions"].shape, round(time.monotonic()-t, 1))
    write_npz("forecast.npz", data)
    finish(info, t, "forecast.json", ["forecast.npz"], batch=BATCH, methods=FORECASTS,
           scored=[e.name for e in ARMS], order="row, arm, method")


if __name__ == "__main__":
    main(sys.argv[1])
