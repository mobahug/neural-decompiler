"""Dense residual-space check of every two-sender contrast; no target K,V cache."""
import argparse
import datetime
import json
import statistics
import time
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file

from extra_sets import PANEL, panel
from inputs import HERE, SETS, WEIGHTS, digest
from torch_check import F, add, components, directional, ends, other, run


def torch_arms(w, seqs):
    t = F.embedding(torch.tensor(seqs), w["gpt_neox.embed_in.weight"])
    post7, senders = components(w, 7, run(w, 0, 7, t))
    post17, receiver = components(w, 17, run(w, 8, 17, post7))
    base, a0, v0 = [x[:, -1] for x in receiver[4]]
    out = {"plain": ends(w, post17)}
    edits = {"self": add(post17, other(base)-base)}
    states = {}
    for pair in [(h,) for h in range(16)] + [(2, h) for h in range(16) if h != 2]:
        selected = sum(senders[h][0].sum(dim=1) for h in pair)
        alt, results = components(w, 17, run(w, 8, 17, add(post7, other(selected)-selected)))
        z, a, v = [x[:, -1] for x in results[4]]
        key = ("pair." if len(pair) == 2 else "") + f"H{pair[-1]:02d}"
        edits[key] = add(post17, z - base)
        if pair in ((2,), (10,), (2, 10)):
            states[pair] = z, a, v
            edits["direct." + {(2,): "A", (10,): "B", (2, 10): "AB"}[pair]] = alt
    (z1, a1, v1), (z2, a2, v2), (z12, a12, v12) = [states[p] for p in [(2,), (10,), (2, 10)]]
    additive = (z1 - base) + (z2 - base)
    parts = [a0 * (v12 + v0 - v1 - v2), (a12 + a0 - a1 - a2) * v0]
    parts.append(z12 - base - additive - parts[0] - parts[1])
    for n in range(8):
        d = additive.clone()
        for bit, val in enumerate(parts):
            if n & (1 << bit):
                d += val
        edits[f"mix.{n}"] = add(post17, d)
    for start in range(0, len(edits), 4):
        keys = list(edits)[start:start+4]
        c = ends(w, torch.cat([edits[k] for k in keys]))
        out.update(zip(keys, c.chunk(len(keys)), strict=True))
    return out


def evaluate(r):
    med = lambda x: statistics.median(x.tolist())
    a, b, j = r["H02"], r["H10"], r["pair.H10"]
    gain, interaction = j - a, j - a - b
    downstream = r["mix.0"] - a - b
    diff = downstream - (j - r["mix.0"])
    margins = [med(j - r[f"pair.H{h:02d}"]) for h in range(16) if h not in (2, 10)]
    return {
        "gain": med(gain) >= 0.005 and int((gain > 0).sum()) >= 27,
        "interaction": med(interaction) >= 0.003 and int((interaction > 0).sum()) >= 27,
        "specificity": min(margins) >= 0.003, "pair_gt_half": med(j - r["self"]/2) > 0,
        "downstream_larger": med(diff) > 0,
    }


def compare(name, expected, actual, summary):
    c = {"plain": expected["plain"], **expected["c"]}
    if set(c) != set(actual) or len(c) != 44:
        raise ValueError("coverage")
    raw, errors, rec = {}, {}, {}
    for k in c:
        raw[k] = max(abs(a-b) for a, b in zip(c[k], actual[k], strict=True))
        if k != "plain":
            r = directional(actual["plain"], actual[k])
            if not torch.isfinite(r).all():
                raise ValueError(k)
            errors[k] = float((r - directional(c["plain"], c[k])).abs().max())
            rec[k] = r.mean(1)
    result = {"n_contrasts": len(c)*len(c["plain"]), "n_directions": len(rec)*len(c["plain"]),
              "worst_nat": max(raw.values()), "worst_nat_arm": max(raw, key=raw.get),
              "worst_share": max(errors.values()), "worst_share_arm": max(errors, key=errors.get),
              "medians": {k: statistics.median(v.tolist()) for k, v in rec.items()}}
    result["passed"] = result["worst_nat"] <= 0.005 and result["worst_share"] <= 0.002
    if name in PANEL:
        result["criteria"] = evaluate(rec)
        result["passed"] &= result["criteria"] == summary["sets"][name]["criteria"]
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or digest(args.weights) != WEIGHTS:
        raise ValueError("existing file or wrong snapshot")
    torch.set_num_threads(4)
    t = time.perf_counter()
    src = HERE / "interactions.json"
    archived = json.loads(src.read_bytes())
    summary = json.loads((HERE / "interaction-summary.json").read_bytes())
    if summary["raw_sha256"] != digest(src):
        raise ValueError("wrong summary")
    w = {k: x.float() for k, x in load_file(args.weights).items() if x.is_floating_point()}
    out = {"torch": torch.__version__, "safetensors": safetensors.__version__, "threads": 4,
           "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "code": {k: digest(HERE/k) for k in ("torch_check.py", "torch_interaction.py", "inputs.py", "extra_sets.py")},
           "source": digest(src), "weights": WEIGHTS, "sets": {}}
    for name in (*PANEL, *SETS):
        ids, seqs, _ = panel(name)
        if ids != archived["sets"][name]["ids"]:
            raise ValueError("row order")
        got = {}
        for length in sorted(set(map(len, seqs))):
            ix = [i for i, seq in enumerate(seqs) if len(seq) == length]
            values = torch_arms(w, [seqs[i] for i in ix])
            for k, a in values.items():
                target = got.setdefault(k, [None] * len(seqs))
                for i, x in zip(ix, a.tolist(), strict=True):
                    target[i] = x
        record = compare(name, archived["sets"][name], got, summary)
        out["sets"][name] = record
        print(name, round(time.perf_counter()-t, 1), record["passed"], record["worst_nat"],
              record["worst_share"], flush=True)
    out["passed"] = all(v["passed"] for v in out["sets"].values())
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if not out["passed"]:
        raise SystemExit("cross-check failed")


if __name__ == "__main__":
    main()
