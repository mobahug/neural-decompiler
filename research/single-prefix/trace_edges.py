"""Show what the token after a subject contributes through the ranked connections.

The reported contrasts are forecasts from one prefix. No alternative noun,
test annotations or paired measurements enter this demonstration.
"""
import argparse
import csv
import json

import numpy as np
import torch

from gates import BUDGETS, MASKS, evaluate, masks
from prefix import L, H, plain
from rule import Rule
from study import HERE, MODELS, check, sha

RANKING = "627a057b9a28cdcd7c8b337f30d78990d5dc09c444c4eb8c8d9b544b57ab9925"


def ranks(model):
    path = HERE/"connections.csv"
    if sha(path) != RANKING:
        raise ValueError("the saved connection ranking differs")
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == model]
    order = []
    for field in ("rank", "attention_rank", "value_rank"):
        ranked = sorted(rows, key=lambda a: int(a[field]))
        if [int(a[field]) for a in ranked] != list(range(1, L*H+1)):
            raise ValueError("invalid ranking")
        indices = [int(a["layer"])*H+int(a["head"]) for a in ranked]
        if sorted(indices) != list(range(L*H)):
            raise ValueError("invalid head indices")
        order.append(indices)
    return np.array(order)


def trace(program, prefix, method="strongest", position=None, budget=16):
    guess = program.predict(prefix, method, position)
    subject = guess["index"]
    sign = 1 if guess["assumed_number"] == "singular" else -1
    ids = torch.tensor([program.tok.encode(prefix, add_special_tokens=False).ids])
    base = plain(program.net, ids)
    shift = sign*program.gain*program.axis[None]
    order = ranks(program.model)
    names = ["closed", "open", "keep_"+str(budget), "remove_"+str(budget), "values", "keys"]
    grid = torch.from_numpy(masks(order)[[MASKS.index(k) for k in names]])
    scores = evaluate(program.net, base, [subject], shift, grid)[0]
    c = guess["log_odds"]["ordinary"]
    check(scores[0, 0], c, "closed successor")
    check(scores[1, 1], guess["log_odds"]["two_positions"], "open pair")
    changes = {name: sign*(c-float(y)) for name, y in zip(names, scores[:, 0], strict=True)}
    return dict(prediction=guess, successor_only_signed_nats=changes,
                selected_layer_head=[list(divmod(int(k), H)) for k in order[0, :budget]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--verb", choices=("be", "have", "include"), default="be")
    p.add_argument("--position", type=int)
    p.add_argument("--method", choices=("reader", "combined", "strongest", "all"), default="strongest")
    p.add_argument("--budget", type=int, choices=BUDGETS, default=16)
    args = p.parse_args()
    print(json.dumps(trace(Rule(args.model, args.verb), args.prefix, args.method, args.position, args.budget),
                     indent=2))
