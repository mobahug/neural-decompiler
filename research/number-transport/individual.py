"""Token-level diagnostics limited here to development sentences."""
import sys
import time

import numpy as np
import torch

from contracts import (DEV, H, L, checked, effects, finish, groups, load_npz, pair, start,
                       validate, write_npz)
from transport import Network, batches, mix, update

FILES = ["individual.py", "position-plan.md", "model.json", "development.npz",
         "transport.py", "../agreement-transfer/network.py"]


@torch.no_grad()
def by_word(net, bank):
    length = int(bank.pos.item())
    mask = torch.eye(length, dtype=torch.bool)
    both = torch.cat((mask, ~mask))[None, None].expand(2, H, -1, -1)
    x = bank.x[0][:, None].expand(-1, 2*length, -1)
    for l, w in enumerate(net.layers):
        x = update(w, x, mix(w, x, bank, l, both))
    return net.contrast(x).numpy()


def stats(g, c, y):
    donor = pair(g)[0]
    f, d = effects(g, c, y)
    n = g["length"]-1
    unchanged = g["positions"][g["controller"]]
    return dict(single=(d[:, :n].mean(0)/f.mean()).tolist(),
                without=(d[:, n:].mean(0)/f.mean()).tolist(),
                symmetry=checked(y[:, :n], y[donor, n:], "token complements"),
                pre=checked(c[None], y[:, :unchanged].T, "before subject"))


def main(path):
    info, t = start(["individual.npz", "individual.json"], FILES)
    validate("model.json")
    dev = load_npz("development.npz")
    net, grps, results, metrics = Network(path), groups(), {}, {}
    for g in DEV:
        results[g] = np.concatenate([by_word(net, b) for b in batches(net, grps[g])])
        metrics[g] = stats(grps[g], dev[g+"_c"], results[g])
        print(g, np.round(metrics[g]["single"], 3), round(time.monotonic()-t, 1))
    write_npz("individual.npz", results)
    finish(info, t, "individual.json", ["individual.npz"], metrics=metrics)


if __name__ == "__main__":
    main(sys.argv[1])
