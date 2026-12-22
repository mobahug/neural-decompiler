"""Spend development only. Fit once before scoring new ordinary prompts."""
import sys
import time

import numpy as np
import torch

from contracts import (ARMS, DEV, H, HERE, K, L, LOCAL, PRIMARY, check_edits, checked,
                       finish, groups, load_npz, plans, start, write_npz)
from rules import fit, select
from transport import BATCH, Network, adjoints, batches, features, run_edits

FILES = ["develop.py", "transport.py", "rules.py", "../agreement-transfer/network.py",
         "../controller-transfer/outcomes.npz", "design.md"]


def main(path):
    info, t = start(["development.npz", "model.json"], FILES)
    grps, net = groups(), Network(path)
    old = load_npz("../controller-transfer/outcomes.npz")
    total = torch.zeros((L, H, K), dtype=torch.float64)
    size, errors, data = 0, {}, {}
    for g in DEV:
        scores, replay = [], []
        for bank in batches(net, grps[g]):
            dz, err = adjoints(net, bank)
            total += dz
            size += len(bank.c)
            scores.append(bank.c.numpy())
            replay.append(err)
        c = data[g+"_c"] = np.concatenate(scores)
        errors[g] = dict(differentiable=max(replay),
                         previous=checked(c, old[g+"_c"].reshape(-1, 24)[:, :8].ravel(), g))
        print(g, len(c), errors[g], round(time.monotonic()-t, 1))
    u = (total/size).float()
    data["directions"] = u.numpy()
    for g in DEV:
        history = {}
        for i, bank in enumerate(batches(net, grps[g])):
            out = features(net, grps[g], bank, u, singles=True)
            out["edits"] = run_edits(net, grps[g], bank, plans())
            for key, arr in out.items():
                history.setdefault(g+"_"+key, []).append(arr)
            print(g, i, "single-head and route interventions", round(time.monotonic()-t, 1))
        data.update({k: np.concatenate(v) for k, v in history.items()})
        errors[g].update(check_edits(grps[g], data[g+"_c"], data[g+"_edits"], plans()))
    lists, scores = select(grps, data)
    coeff = fit(grps, data, lists)
    data.update({"rank_"+k: v for k, v in scores.items()})
    data["selected_directions"] = u.reshape(-1, K)[lists[PRIMARY]].numpy()
    write_npz("development.npz", data)
    finish(info, t, "model.json", ["development.npz"], checks=errors, batch=BATCH, heads=lists,
           sites={k: [list(divmod(a, H)) for a in v] for k, v in lists.items()},
           local=[e.name for e in LOCAL], scored=[e.name for e in ARMS],
           measured=[e.name for e in plans()], coefficients=coeff)
    print(lists, coeff["gain"], round(time.monotonic()-t, 1))


if __name__ == "__main__":
    main(sys.argv[1])
