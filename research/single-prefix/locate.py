"""Predict from the top three ordinary candidates without opening the test labels."""
from pathlib import Path
import sys
import time

import numpy as np

from study import MODELS, check, finish, start
from difficult import cache
from prefix import batches, plain
from recurrence import Arm, intervene
from one import Predictor, SELECTORS
from forecast import FILES as FORECAST
from extras import other_picks, whole
from shortlist import PICKS, choose, short
import roles

FILES = [*FORECAST, "locate-plan.md", "difficult.py", "difficult.json", "shortlist.py", "locate.py",
         "reserve.py", "verbs.py"]


def guard():
    def audit(event, args):
        if event == "open" and isinstance(args[0], str):
            name = Path(args[0]).name
            if name.endswith(("-index.json", "address.json", "scoring.json")) or name in ("fit.json", "tune.json"):
                raise PermissionError(args[0])
    sys.addaudithook(audit)


def forecast(p, ids):
    state = plain(p.net, ids, p.params["axis"])
    w = p.weights
    valid, f = roles.features(ids, p.words, state)
    scores = f@w["reader"]
    choice = short(valid, scores)
    base = roles.choose(p.m, valid, f, w["reader"])
    alt = other_picks(ids.numpy(), p.words, valid, f, w["heads"], w["tiny"], w["small"])
    np.testing.assert_array_equal(choice[:, 0], base[:, 0])
    data = dict(c=state.c.numpy(), options=choice, ordinary_choices=np.column_stack((base, alt)),
                reader=np.take_along_axis(scores, choice, axis=1),
                gradient=np.take_along_axis(f[:, :, -2], choice, axis=1).astype(float))
    for k in ("pair", "reverse", "whole", "sign"):
        data[k] = np.full((len(ids), 3), np.nan)
    gain = p.design["gain"]["live"]
    arms = [Arm("live", gain), Arm("live", -gain), Arm("zero", 0.)]
    drift = 0.
    for j in range(3):
        pos = choice[:, j]
        sign = roles.sign(ids, pos, p.words)
        score, _ = intervene(p.net, state, pos, sign, p.params, arms)
        data["sign"][:, j] = sign
        data["pair"][:, j], data["reverse"][:, j] = score[:, 0], score[:, 1]
        drift = max(drift, check(score[:, 2], data["c"], "ordinary"))
        total = whole(p.net, state.x[0], pos, sign, p.params["axis"], [p.design["whole_gain"][1]])
        data["whole"][:, j] = total[:, 0]
    data["rank"] = choose(data)
    data["position"] = np.take_along_axis(choice, data["rank"], axis=1)
    return data, drift


def run(m, seq, t):
    p = Predictor(m)
    out = {}
    drift = 0.
    for j, (ix, ids) in enumerate(batches(seq, cap=24)):
        result, err = forecast(p, ids)
        drift = max(drift, err)
        for k, v in result.items():
            if k not in out:
                out[k] = np.full((len(seq), *v.shape[1:]), -1 if v.dtype.kind in "iu" else np.nan,
                                 dtype=int if v.dtype.kind in "iu" else float)
            out[k][ix] = v
        if j % 15 == 0:
            print(m, "shortlist", j, round(time.monotonic()-t, 1))
    return {m+"_"+k: v for k, v in out.items()}, drift


if __name__ == "__main__":
    info, t = start("located", FILES)
    guard()
    seq = cache("recipient")
    data, checks = {}, {}
    for m in MODELS:
        vals, checks[m] = run(m, seq[m], t)
        data.update(vals)
        print(m, checks[m])
    finish("located", info, t, data, checks=checks, methods=PICKS, selectors=SELECTORS)
