"""Measure the secondary pair, controls and intersection with a single head."""
import sys
import time

import numpy as np
import torch

from contracts import DEV, TEST, checked, finish, groups, load_npz, start, validate, write_npz
from transport import Network, batches, mix, update
from window_defs import ARMS, checks, masks

FILES = ["window-plan.md", "window-forecast.json", "window-forecast.npz", "window_measure.py",
         "window_defs.py", "window_rule.py", "window_score.py", "transport.py", "score.py",
         "../agreement-transfer/network.py", "individual.npz"]


@torch.no_grad()
def intervene(net, g, bank, choices):
    x = bank.x[0][:, None].expand(-1, len(ARMS), -1)
    for l, w in enumerate(net.layers):
        selected = torch.from_numpy(masks(g, choices, l))
        z = mix(w, x, bank, l, (selected, selected))
        x = update(w, x, z)
    return net.contrast(x).numpy()


def main(path):
    info, t = start(["window-edits.npz", "window-edits.json"], FILES)
    validate("window-forecast.json")
    validate("model.json")
    validate("individual.json")
    grps, net = groups(), Network(path)
    dev = load_npz("development.npz")
    early = load_npz("individual.npz")
    sealed = load_npz("window-forecast.npz")
    errors, results = {}, {}
    for g in DEV + TEST:
        choices = sealed[g+"_choice"][:, 0]
        ys, cs, offset = [], [], 0
        for bank in batches(net, grps[g]):
            n = len(bank.c)
            ys.append(intervene(net, grps[g], bank, choices[offset:offset+n]))
            cs.append(bank.c.numpy())
            offset += n
        y = results[g] = np.concatenate(ys)
        c = np.concatenate(cs)
        errors[g] = checks(grps[g], choices, c, y, dev.get(g+"_single"), early.get(g))
        errors[g]["ordinary"] = checked(c, sealed[g+"_c"], "ordinary")
        print(g, y.shape, max(errors[g].values()), round(time.monotonic()-t, 1))
    write_npz("window-edits.npz", results)
    finish(info, t, "window-edits.json", ["window-edits.npz"], checks=errors, arms=ARMS)


if __name__ == "__main__":
    main(sys.argv[1])
