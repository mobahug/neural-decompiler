"""Audit the candidate search, export its decisions and optionally rerun all edits."""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from study import HERE, MODELS, arrays, load, sha, verify
from verify import history, same
from export import description, write
from search_logic import SAMPLES, STRATEGIES
from search_score import compute, part, reference


def decide(d, i, size):
    """Single-row reference implementation using ordinary Python ranking."""
    allowed = np.flatnonzero(d["valid"][i]).tolist()
    assert allowed and min(allowed) >= 0 and max(allowed) < size-2
    assert all(abs(d["sign"][i, j]) == 1 for j in allowed)

    def prior(j):
        return d["prior"][i, j]

    def impact(j):
        return d["sign"][i, j]*(d["c"][i]-d["forward"][i, j])

    def both(j):
        return d["sign"][i, j]*(d["reverse"][i, j]-d["forward"][i, j])/2

    top = sorted(allowed, key=prior, reverse=True)[:3]
    grad = sorted(allowed, key=lambda j: d["sensitivity"][i, j], reverse=True)[:3]
    assert list(d["top"][i]) == top+[top[0]]*(3-len(top))
    return dict(reader=top[0], combined=max(top, key=lambda j: prior(j)+impact(j)),
                strongest=max(top, key=impact), all=max(allowed, key=impact),
                all_symmetric=max(allowed, key=both), gradient_three=max(grad, key=impact), gradient=grad[0])


def ledger(data, counts):
    out = []
    for sample in SAMPLES:
        index, _, truth = reference(sample)
        for model in MODELS:
            key = sample+"_"+model
            a = part(data, key)
            assert int(a["valid"].sum()) == counts[key]
            for i, r in enumerate(index):
                row = description(i, r, model)
                chosen = decide(a, i, r[model]["n"])
                s = 1-2*r["labels"][r["subject"]]
                c = a["c"][i]
                row.update(c=c, pair=s*(c-truth[model][i]), eligible=int(a["valid"][i].sum()))
                assert set(chosen) == set(STRATEGIES)
                for j, k in enumerate(STRATEGIES):
                    pos = chosen[k]
                    assert a["position"][i, j] == pos and a["edited"][i, j] == a["forward"][i, pos]
                    row["pick_"+k] = pos
                    row["pair_"+k] = s*(c-a["forward"][i, pos])
                out.append(row)
    assert len(out) == 3380 and len({r["prefix"] for r in out}) == 1690
    return out


def recompute(saved):
    """Use only the original prefix IDs for all model calls. Compare after each sample."""
    from search import Rule, guard, run, seq
    sys.addaudithook(guard)
    started = time.monotonic()
    keys = set()
    for model in MODELS:
        for sample in SAMPLES:
            p = Rule(model, sample if sample in ("have", "include") else "be")
            out, _ = run(p, sample, seq(sample, model), started)
            for k, v in out.items():
                np.testing.assert_array_equal(v, saved[k], strict=True, err_msg=k)
                keys.add(k)
            del p
            print("Recomputed", sample, model)
    assert keys == set(saved)
    print("All", sum(x.size for x in saved.values()), "array entries matched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--recompute", action="store_true", help="use PyTorch and local checkpoints")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    for name in ("searched", "search-results"):
        entry = verify(name)
        if args.history:
            history(name, entry["run"])
        print("verified", name, entry["run"]["commit"][:8])
    assert sha(HERE/"small.npz") == load("small.json")["weights"]
    sealed = load("searched.json")
    assert tuple(sealed["methods"]) == STRATEGIES and tuple(sealed["sample"]) == SAMPLES
    data = arrays("searched.npz")
    same(compute(False), load("search-results.json")["results"])
    write("search.csv", ledger(data, sealed["candidates"]))
    print("Verified", sum(sealed["candidates"].values()), "candidate positions in both directions.")
    if args.recompute:
        recompute(data)


if __name__ == "__main__":
    main()
