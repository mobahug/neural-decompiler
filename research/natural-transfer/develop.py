"""Calibrate on the synthetic development data. Never consult a natural input."""
from collections import defaultdict
import time

import numpy as np
import torch

from common import PY, GPT, MODELS, ORIGINAL, LOCAL, start, finish, check
from corpus import codecs, old_controls
from engine import Model, ordinary, observed, local_all, L, K, H, FILES
from calibration import GROUPS, OLD_SHA, scores, top, fit

CHUNK = 24


def chunks(cases, model):
    for g in GROUPS:
        frame = cases[g][model]
        data = np.asarray(frame["ids"])
        j = frame["j"]
        for i in range(0, len(data), CHUNK):
            x = data[i:i+CHUNK]
            if len(x) % 8:
                raise ValueError("incomplete development masks")
            bit = 1 << j
            sign = np.where(np.arange(len(x)) & bit, -1., 1.)
            yield x, torch.arange(len(x)) ^ bit, sign, np.full(len(x), frame["pos"][j])


def select(net, cases, data):
    m = net.m
    grad = torch.zeros(L, H, K, dtype=torch.float64)
    signed = torch.zeros_like(grad)
    signs, contrasts = [], []
    for x, donors, sign, _ in chunks(cases, m):
        bank, dz = ordinary(net, x, derivatives=True)
        grad += dz
        for l in range(L):
            diff = bank.z[l].reshape(len(x), H, K)-local_all(bank, l, donors, len(x))
            signed[l] += (torch.from_numpy(sign)[:, None, None]*diff).sum(0)
        signs.extend(sign)
        contrasts.extend(bank.c.numpy())
    data[m+"_s"] = np.asarray(signs)
    data[m+"_c"] = np.asarray(contrasts)
    data[m+"_deriv"] = (grad/len(signs)).numpy()
    data[m+"_signed_change"] = (signed/len(signs)).numpy()
    rank = data[m+"_rank"] = scores(data, m)
    return top(rank)


@torch.no_grad()
def refit(net, cases, data, sites):
    series = defaultdict(list)
    plain = []
    for x, donors, _, pos in chunks(cases, net.m):
        bank = ordinary(net, x)
        plain.extend(bank.c.numpy())
        for name, site in sites.items():
            mass, parts, z = observed(bank, site, pos, donors)
            for k, v in (("mass", mass), ("q", parts.astype(float).sum(1)), ("z", z)):
                series[name+"_"+k].append(v)
    data.update({k: np.concatenate(v) for k, v in series.items()})
    for name, site in sites.items():
        data[name+"_read"] = net.logit_axis(site)
    return check(plain, data[net.m+"_c"], "ordinary replay")


def main():
    info, t = start("development", [*FILES, "calibration.py", "develop.py"])
    cases, data, replay = old_controls(codecs(LOCAL)), {}, {}
    for model in MODELS:
        net = Model(model)
        winner = select(net, cases, data)
        print(model, winner, data[model+"_rank"][winner], round(time.monotonic()-t, 1))
        sites = {PY: ORIGINAL} if model == PY else {"gpt2_refit": ORIGINAL, "gpt2_local": winner}
        replay[model] = refit(net, cases, data, sites)
        del net
    lock, checks = fit(data)
    finish("development", info, t, data, lock=lock, checks=checks, replay=replay,
           previous_rank_archive=OLD_SHA, chunk=CHUNK,
           included={g: {m: cases[g][m]["used"] for m in MODELS} for g in GROUPS})
    for arm, p in lock.items():
        print(arm, p["site"], p["params"]["sum"])
    print("Pythia vs prior", checks)


if __name__ == "__main__":
    main()
