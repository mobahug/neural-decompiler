"""Run one prospective matched-challenge phase per clean Git checkpoint."""
import sys
import time

import numpy as np

from contracts import (DEV, PRIMARY, checked, finish, groups, load_npz, start, validate, write_npz)
from matched import MATCH
import scalar
import scalar_live as live
from transport import Network, batches
from window_rule import LOCATORS, READER, compressed, numbers

FILES = ["matched-plan.md", "matched.py", "matched.json", "scalar.py", "scalar_live.py",
         "scalar_run.py", "transport.py", "window_rule.py", "model.json", "window-forecast.json",
         "../agreement-transfer/network.py"]
NAMES = {"fit": "axes", "forecast": "matched-forecast", "measure": "matched-edits"}


def directions(raw, grps, dev, logit):
    mean = np.concatenate([raw[g]["z"]*numbers(len(raw[g]["c"]))[:, [grps[g]["controller"]]]
                           for g in DEV]).mean(0)
    return np.stack([scalar.unit(d) for d in (dev["directions"].reshape(-1, 64)[READER], logit, mean)])


def features(net, g, heads):
    stack = []
    for b in batches(net, g):
        stack.append(dict(**compressed(net, b, heads), **live.local(g, b)))
    return {k: np.concatenate([a[k] for a in stack]) for k in stack[0]}


def edited(net, g, dirs):
    all_y, all_c = [], []
    for b in batches(net, g):
        all_y.append(live.measure(net, g, b, dirs))
        all_c.append(b.c.numpy())
    return np.concatenate(all_y), np.concatenate(all_c)


def main(phase, path):
    name = NAMES[phase]
    extra = [] if phase == "fit" else ["axes.npz", "axes.json"]
    if phase == "measure":
        extra += ["matched-forecast.json", "matched-forecast.npz", "matched_score.py"]
    info, t = start([name+".json", name+".npz"], FILES+extra)
    heads = validate("model.json")["heads"][PRIMARY]
    params = validate("window-forecast.json")["fit"]
    net, rows, errors, meta = Network(path), {}, {}, {}
    if phase == "fit":
        grps = groups()
        dev = load_npz("development.npz")
        raw = {g: features(net, grps[g], heads) for g in DEV}
        rows["logit"] = logit = live.direct(net)
        rows["directions"] = dirs = directions(raw, grps, dev, logit)
        gain = scalar.calibrate(raw, grps, dev, dirs)
        meta.update(gain=gain, order=scalar.DIRECTIONS, arms=scalar.ARMS)
        for g in DEV:
            rows.update({g+"_"+k: v for k, v in raw[g].items()})
            edited_y, c = edited(net, grps[g], dirs)
            rows[g+"_edited"] = edited_y
            j = grps[g]["controller"]
            errors[g] = dict(ordinary=checked(c, dev[g+"_c"], "ordinary"),
                             zero=checked(edited_y[:, :, -1], c[:, None], "zero"),
                             single=checked(edited_y[:, j, 0], dev[g+"_single"][:, READER], "single"))
            print(g, errors[g])
        print("gains", gain)
    else:
        grps = scalar.groups()
        gain = validate("axes.json")["gain"]
        dirs = load_npz("axes.npz")["directions"]
        if phase == "forecast":
            meta.update(observational=scalar.OBS, roles=LOCATORS+("syntax",), forecasts=scalar.FORECAST)
            for g in MATCH:
                raw = features(net, grps[g], heads)
                raw["output"], raw["choice"] = scalar.observe(grps[g], raw, params)
                raw["causal"] = scalar.forecast(raw, dirs, gain)
                rows.update({g+"_"+k: v for k, v in raw.items()})
                print(g, len(raw["c"]), round(time.monotonic()-t, 1))
        else:
            validate("matched-forecast.json")
            prior = load_npz("matched-forecast.npz")
            meta.update(arms=scalar.ARMS)
            for g in MATCH:
                y, c = edited(net, grps[g], dirs)
                rows[g] = y
                errors[g] = dict(ordinary=checked(c, prior[g+"_c"], "ordinary"),
                                 zero=checked(y[:, :, -1], c[:, None], "zero"))
                print(g, errors[g], round(time.monotonic()-t, 1))
    write_npz(name+".npz", rows)
    finish(info, t, name+".json", [name+".npz"], checks=errors, **meta)


if __name__ == "__main__":
    main(*sys.argv[1:])
