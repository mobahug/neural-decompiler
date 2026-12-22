"""Only after both prediction archives are sealed, compute the true edits."""
import time

import numpy as np
import torch

from study import (BACKEND, MODELS, PREV, WORK, arrays, check, finish, load, private,
                   rows, sha, start, verify)
from prefix import Model, batches, plain
from counterfactual import TRUTH, actual

VECTORS = ("frozen", "live", "static")
WEIGHTS = ("raw", "weighted")
STATS = ("target_energy", "predicted_energy", "dot", "error_energy")
OLD = ("../natural-transfer/index.json", "../natural-transfer/measured.npz",
       "../natural-transfer/forecast.npz")
FILES = [*BACKEND, *OLD, "judge.py", "prefix.py", "counterfactual.py", "test-index.json", "extensions.md",
         *(k+e for k in ("lock", "raw", "given") for e in (".json", ".npz"))]


def energy(pred, truth, a):
    """Sufficient statistics per row x calculation x weight x layer x position."""
    ref = truth[:, None].double()
    estimate = pred.double()
    def summarize(x, y):
        return torch.stack((x.square().sum((-1, -2)).expand(*y.shape[:-2]), y.square().sum((-1, -2)),
                            (x*y).sum((-1, -2)), (x-y).square().sum((-1, -2))), -1)
    w = a[:, None, ..., None].double()
    return torch.stack((summarize(ref, estimate), summarize(ref*w, estimate*w)), 2).numpy()


def signals(m):
    path = WORK/(m+"-signals.npy")
    if sha(path) != verify("given")["checks"][m]["signals"]:
        raise ValueError("unsealed predictions")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def prior(m, index, out):
    """Re-identify the 163 previously exposed UD cases and compare old endpoints."""
    old = load(PREV/"index.json")["rows"]
    seq = [r for r in old if r["paired"]]
    where = {r["prefix"]: i for i, r in enumerate(seq)}
    new = np.array([i for i, r in enumerate(index) if r["split"] == "ud"])
    ix = np.array([where[index[i]["prefix"]] for i in new])
    if len(new) != 163 or len(set(ix)) != len(ix):
        raise ValueError("unexpected UD overlap")
    old_c = arrays(PREV/"forecast.npz")
    old_p = arrays(PREV/"measured.npz")
    a = old_c[m+"_c"][[r["paired"] for r in old]][ix]
    old_across = old_p[m+"_across"][ix]
    return dict(c=check(out["c"][new], a, "previous contrast"),
                donor=check(out["donor"][new], old_c[m+"_donor"][ix], "previous donor"),
                pair=check(out["reference"][new, :4], old_across[:, :4], "previous swaps"))


def run(m, index, recipient, address, scoring, t):
    for k in ("raw", "given"):
        verify(k)
    net = Model(m)
    bank = signals(m)
    w = arrays("lock.npz")
    template = torch.from_numpy(w[m+"_mean_value"])*load("lock.json")["summary"][m]["gain"]["static"]
    sign = np.array([1-2*r["labels"][r["subject"]] for r in index])
    pos = np.asarray(address)
    np.testing.assert_array_equal(pos, [r[m]["pos"] for r in index])
    raw = arrays("raw.npz")
    given = arrays("given.npz")
    np.testing.assert_array_equal(sign, given[m+"_sign"])
    np.testing.assert_array_equal(pos, given[m+"_position"])
    np.testing.assert_array_equal(raw[m+"_choices"], given[m+"_choices"])
    same = raw[m+"_position"] == pos
    checks = {k: check(raw[m+"_"+k][same], given[m+"_"+k][same], "identical input")
              for k in ("edited", "direct", "derivative")}
    out = {}
    for j, (ix, ids) in enumerate(batches(recipient)):
        state = plain(net, ids)
        result, values, attention = actual(net, state, ids, pos[ix], np.asarray(scoring)[ix])
        base = torch.as_tensor(sign[ix]).float()[:, None, None, None, None]*template
        pred = torch.cat((torch.from_numpy(bank[ix]), base[:, None]), 1)
        result["energy"] = energy(pred, values, attention)
        for k, x in result.items():
            if k not in out:
                out[k] = np.full((len(index), *x.shape[1:]), np.nan)
            out[k][ix] = x
        if j % 20 == 0:
            print(m, "judging", j, round(time.monotonic()-t, 1))
    checks["prior"] = prior(m, index, out)
    checks.update(replay=check(out["c"], given[m+"_c"], "ordinary given"),
                  raw=check(out["c"], raw[m+"_c"], "ordinary raw"),
                  empty=check(out["c"], out["reference"][:, 0], "no change"),
                  all_prefix=check(out["donor"], out["all_prefix"], "full replacement"))
    return {m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    info, t = start("judge", FILES)
    verify("raw")
    verify("given")
    index = rows("test-index")
    recipient, address, scoring = (private(k) for k in ("recipient", "address", "scoring"))
    data, checks = {}, {}
    for m in MODELS:
        vals, checks[m] = run(m, index, recipient[m], address[m], scoring[m], t)
        data.update(vals)
        print(m, checks[m])
    finish("judge", info, t, data, checks=checks, truth=TRUTH, vectors=VECTORS,
           weighting=WEIGHTS, statistics=STATS)
