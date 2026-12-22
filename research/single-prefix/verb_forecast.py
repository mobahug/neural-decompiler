"""Change only the output pair. All learned parameters come from is / are."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from safetensors import safe_open
import torch

from study import LOCAL, MODELS, PY, WEIGHT, arrays, check, finish, load, pinned, start, verify
from verbs import PAIRS, inputs
from forecast import FILES as FORECAST
from one import Predictor, OUTPUTS, SELECTORS, READOUTS
from prefix import batches, plain
from recurrence import Arm, intervene
from extras import whole
from gates import MASKS, evaluate
import roles

CUTS = ("closed", "open", "values", "keys", "keep_16", "remove_16", "attention", "value_norm")
LITERAL = ("frozen", "live", "whole_f")
FILES = [*FORECAST, "verbs-plan.md", "verbs.py", "verbs.json", "verb_forecast.py", "reserve.py",
         "gates.py", "ranked.json", "ranked.npz"]


def guard(kind):
    denied = {"verbs-scoring.json", "verbs-index.json", "scoring.json", "reserve-scoring.json",
              "test-index.json", "reserve-index.json", "fit.json", "tune.json"}
    if kind == "raw":
        denied.add("verbs-address.json")
    def audit(event, args):
        if event == "open" and isinstance(args[0], str) and Path(args[0]).name in denied:
            raise PermissionError(args[0])
    sys.addaudithook(audit)


def readout(m, family):
    ids = load("verbs.json")["targets"][family][m]
    with safe_open(pinned(LOCAL, WEIGHT[m]), framework="pt", device="cpu") as f:
        name = "embed_out.weight" if m == PY else "wte.weight"
        return f.get_tensor(name)[ids].float()


def grid(m):
    q = arrays("ranked.npz")[m+"_gates"]
    return torch.from_numpy(q[[MASKS.index(k) for k in CUTS]])


def original_choice(p, state, ids):
    v, f = roles.features(ids, p.words, state)
    return roles.choose(p.m, v, f, p.weights["reader"])[:, 0]


def unchanged(p, state, ids):
    """Use even the original choice of source, without knowledge of the target family."""
    pos = original_choice(p, state, ids)
    sign = roles.sign(ids, pos, p.words)
    arms = [Arm(k, p.design["gain"][k]) for k in LITERAL[:2]]
    scores, _ = intervene(p.net, state, pos, sign, p.params, arms)
    total = whole(p.net, state.x[0], pos, sign, p.params["axis"], [p.design["whole_gain"][1]])
    return dict(literal_position=pos, literal_sign=sign, literal=np.column_stack((scores, total)))


def run(p, family, original, seq, addr, t):
    plan = grid(p.m)
    target = readout(p.m, family)
    out = {}
    for j, (ix, ids) in enumerate(batches(seq, cap=24)):
        if addr is None:
            p.net.read = original
            state = plain(p.net, ids, p.params["axis"])
        else:
            state = plain(p.net, ids)
        p.net.read = target
        result, _ = p.predict_ids(ids, None if addr is None else addr[ix])
        if addr is None:
            result.update(unchanged(p, state, ids))
        else:
            axis = p.params["axis"]
            shift = torch.from_numpy(result["sign"])[:, None]*axis*p.design["gain"]["live"]
            result["gated"] = evaluate(p.net, state, addr[ix], shift, plan)
        for k, v in result.items():
            if k not in out:
                out[k] = np.full((len(seq), *v.shape[1:]), -1 if v.dtype.kind in "iu" else np.nan,
                                 dtype=int if v.dtype.kind in "iu" else float)
            out[k][ix] = v
        if j % 15 == 0:
            print(family, p.m, j, round(time.monotonic()-t, 1))
    checks = dict(zero=check(out["edited"][:, OUTPUTS.index("zero")], out["c"], "ordinary"))
    if addr is None:
        same = out["literal_position"] == out["position"]
        expected = out["edited"][:, [OUTPUTS.index(k) for k in LITERAL]]
        checks["unchanged"] = check(out["literal"][same], expected[same], "same source")
    else:
        checks["closed"] = check(out["gated"][:, 0, 0], out["c"], "closed")
        checks["open"] = check(out["gated"][:, 1, 1], out["edited"][:, OUTPUTS.index("live")], "open")
    return {family+"_"+p.m+"_"+k: v for k, v in out.items()}, checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("raw", "given"))
    kind = parser.parse_args().kind
    name = "verbs-"+kind
    info, t = start(name, FILES+(["verbs-raw.json"] if kind == "given" else []))
    verify("ranked")
    guard(kind)
    tokens = inputs("recipient")
    pos = inputs("address") if kind == "given" else None
    data, checks = {}, {}
    for m in MODELS:
        p = Predictor(m)
        original = p.net.read
        for family in PAIRS:
            key = family+"_"+m
            given = np.array(pos[family][m]) if pos else None
            vals, checks[key] = run(p, family, original, tokens[family][m], given, t)
            data.update(vals)
            print(key, checks[key])
        del p
    finish(name, info, t, data, checks=checks, outputs=OUTPUTS, picks=SELECTORS, direct=READOUTS,
           masks=CUTS, literal=LITERAL)
