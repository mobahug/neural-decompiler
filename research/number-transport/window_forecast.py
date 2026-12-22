"""Fit on C1/C2 first, then seal all ordinary score and role predictions."""
import sys
import time

import numpy as np

from contracts import (DEV, PRIMARY, TEST, checked, finish, groups, load_npz, start,
                       validate, write_npz)
from transport import Network, batches
from window_rule import LOCATORS, METHODS, compressed, extract, predict, train

FILES = ["window-plan.md", "window_forecast.py", "window_rule.py", "transport.py",
         "model.json", "forecast.json", "../agreement-transfer/network.py", "individual.json"]


def main(path):
    info, t = start(["window-forecast.npz", "window-forecast.json"], FILES)
    validate("individual.json")
    validate("forecast.json")
    lock = validate("model.json")
    grps, net = groups(), Network(path)
    dev = load_npz("development.npz")
    test = load_npz("forecast.npz")
    rows, feats, errors = {}, {}, {}
    for g in DEV + TEST:
        buf = [compressed(net, b, lock["heads"][PRIMARY]) for b in batches(net, grps[g])]
        raw = {k: np.concatenate([d[k] for d in buf]) for k in buf[0]}
        feats[g] = extract(grps[g], raw)
        if g == DEV[-1]:
            params = train(grps, feats)
        errors[g] = checked(raw["c"], (dev if g in DEV else test)[g+"_c"], "ordinary")
        rows.update({g+"_"+k: v for k, v in raw.items()})
        print(g, len(raw["c"]), round(time.monotonic()-t, 1))
    for g in DEV + TEST:
        rows[g+"_output"], rows[g+"_choice"] = predict(grps[g], feats[g], params)
    write_npz("window-forecast.npz", rows)
    finish(info, t, "window-forecast.json", ["window-forecast.npz"], replay=errors,
           roles=LOCATORS, methods=METHODS, fit=params)


if __name__ == "__main__":
    main(sys.argv[1])
