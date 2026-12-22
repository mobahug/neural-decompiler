"""Only after a committed forecast. Keep every edited row, including errors."""
import sys
import time

import numpy as np

from contracts import (TEST, check_edits, checked, finish, groups, load_npz, plans,
                       start, validate, write_npz)
from transport import BATCH, Network, batches, run_edits

FILES = ["model.json", "forecast.json", "forecast.npz", "measure.py", "transport.py",
         "../agreement-transfer/network.py", "score.py"]


def main(path):
    info, t = start(["measured.npz", "measured.json"], FILES)
    lock = validate("model.json")
    validate("forecast.json")
    ordinary = load_npz("forecast.npz")
    edits = plans(lock["heads"])
    grps, net, data, checks = groups(), Network(path), {}, {}
    for g in TEST:
        cs, ys = [], []
        for bank in batches(net, grps[g]):
            cs.append(bank.c.numpy())
            ys.append(run_edits(net, grps[g], bank, edits))
        c = data[g+"_c"] = np.concatenate(cs)
        y = data[g+"_edits"] = np.concatenate(ys)
        checks[g] = check_edits(grps[g], c, y, edits)
        checks[g]["forecast"] = checked(c, ordinary[g+"_c"], "ordinary replay")
        print(g, y.shape, max(checks[g].values()), round(time.monotonic()-t, 1))
    write_npz("measured.npz", data)
    finish(info, t, "measured.json", ["measured.npz"], batch=BATCH, checks=checks,
           measured=[e.name for e in edits])


if __name__ == "__main__":
    main(sys.argv[1])
