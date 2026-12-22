"""Cross-check the clamp study, without sharing the target cache or clamp implementation."""
import argparse
import datetime
import json
import statistics
import time
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file

from c3 import population
from inputs import HERE, SETS, WEIGHTS, digest
from torch_check import F, NOUN_PAIRS, add, components, dense, directional, ends, norm, other, run


def all_outputs(w, x):
    """The first cross-check materializes just H04 at block 17. Here we need all heads."""
    p = "gpt_neox.layers.17."
    qkv = dense(w, p + "attention.query_key_value", norm(w, p + "input_layernorm", x))
    b, t = x.shape[:2]
    q, k, v = qkv.reshape(b, t, 16, 3, 64).permute(3, 0, 2, 1, 4)
    theta = torch.outer(torch.arange(t).float(), 10000 ** (-torch.arange(8).float()/8))
    def rot(y):
        x1, x2 = y[..., :8], y[..., 8:16]
        return torch.cat([x1*theta.cos()-x2*theta.sin(), x2*theta.cos()+x1*theta.sin(), y[..., 16:]], -1)
    weights = rot(q)[:, :, -1:]
    a = (weights @ rot(k).transpose(2, 3) / 8).softmax(-1)
    z = (a @ v).squeeze(2)
    weight = w[p + "attention.dense.weight"]
    return [F.linear(z[:, h].double(), weight[:, h*64:(h+1)*64].double()) for h in range(16)]


def contrast(w, x):
    y = norm(w, "gpt_neox.final_layer_norm", x[:, -1])
    p = F.linear(y, w["embed_out.weight"]).double().log_softmax(-1)
    pairs = torch.tensor(NOUN_PAIRS)
    return (p[:, pairs[:, 0]] - p[:, pairs[:, 1]]).mean(1)


def independent(w, sequences, gap):
    x = F.embedding(torch.tensor(sequences), w["gpt_neox.embed_in.weight"])
    post, earlier = components(w, 7, run(w, 0, 7, x))
    a, b = [earlier[h][0].sum(1) for h in (2, 10)]
    # Always propagate all positions. Reference and three edits occupy four equal blocks.
    states = torch.cat([post, *(add(post, other(z) - z) for z in [a, b, a+b])])
    curves = {}
    out = {}
    for i in range(8, 25):
        plain, a, b, joint = states.chunk(4)
        curves[i] = plain.clone()
        curves[i][:, -1] = (a[:, -1].double() + b[:, -1].double() - plain[:, -1].double()).float()
        if i == 24:
            break
        if i == 17:
            heads = all_outputs(w, states)
        states, parts = components(w, i, states)
        if i == 17:
            def cancel(z):
                ref, *swapped = z.chunk(4)
                return torch.cat([ref - v for v in swapped])

            torch.testing.assert_close(heads[4], parts[4][0].sum(1), atol=1e-4, rtol=1e-4)
            delta = {f"H{h:02d}": cancel(heads[h]) for h in range(16)}
            delta["all"] = sum(delta.values())
            delta["self"] = cancel(parts[4][0][:, -1])
            delta["cue"] = cancel(parts[4][0][:, -1-gap])
            for key, d in delta.items():
                changed = add(torch.cat(states.chunk(4)[1:]), d)
                for swap, value in zip(("A", "B", "AB"), ends(w, changed).chunk(3), strict=True):
                    out[f"{key}.{swap}"] = value
    out.update(zip(("plain", "A", "B", "AB"), contrast(w, states).chunk(4), strict=True))
    for i, current in curves.items():
        out[f"D{i}"] = contrast(w, run(w, i, 24, current))
    return out


def evaluate(r):
    med = lambda v: statistics.median(v.tolist())
    interaction = lambda p: r[p+"AB"] - r[p+"A"] - r[p+"B"]
    j = interaction("")
    return {"positive_interaction": med(j) >= 0.05 and int((j > 0).sum()) >= 27,
            "retains_half": med(interaction("H04.") - j/2) > 0,
            "small_self_change": med(abs(j - interaction("self."))) < 0.02,
            "positive_AB_clamped": med(r["H04.AB"]) >= 0.15 and int((r["H04.AB"] > 0).sum()) >= 27,
            "small_final_interaction": med(abs(r["D24"]-r["A"]-r["B"])) < 0.02}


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
    src = HERE / "clamp-contrasts.json"
    archived = json.loads(src.read_bytes())
    summary = json.loads((HERE / "clamp-summary.json").read_bytes())
    if summary["raw_sha256"] != digest(src):
        raise ValueError("wrong summary")
    w = {k: x.float() for k, x in load_file(args.weights).items() if x.is_floating_point()}
    out = {"torch": torch.__version__, "safetensors": safetensors.__version__, "threads": 4,
           "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "code": {k: digest(HERE/k) for k in ("torch_check.py", "torch_clamp.py", "inputs.py", "extra_sets.py", "c3.py")},
           "source": digest(src), "weights": WEIGHTS, "sets": {}}
    for name in ("C3", "C4", "C2", *SETS):
        ids, seqs, gap = population(name)
        ref = archived["sets"][name]
        if ids != ref["ids"]:
            raise ValueError("row order")
        got = {}
        for length in sorted(set(map(len, seqs))):
            ix = [i for i, seq in enumerate(seqs) if len(seq) == length]
            values = independent(w, [seqs[i] for i in ix], gap)
            for k, a in values.items():
                target = got.setdefault(k, [None] * len(seqs))
                for i, x in zip(ix, a.tolist(), strict=True):
                    target[i] = x
        c = dict(ref["c"], plain=ref["plain"])
        if set(c) != set(got) or len(c) != 78:
            raise ValueError("coverage")
        nat = {k: max(abs(x-y) for x, y in zip(got[k], c[k], strict=True)) for k in c}
        observed = {k: directional(got["plain"], got[k]) for k in ref["c"]}
        errors = {k: float(abs(v-directional(c["plain"], c[k])).max()) for k, v in observed.items()}
        rec = {k: v.mean(1) for k, v in observed.items()}
        record = {"n_contrasts": len(c)*len(seqs), "n_directions": len(rec)*len(seqs),
                  "worst_nat": max(nat.values()), "worst_nat_arm": max(nat, key=nat.get),
                  "worst_share": max(errors.values()), "worst_share_arm": max(errors, key=errors.get),
                  "medians": {k: statistics.median(v.tolist()) for k, v in rec.items()}}
        record["passed"] = record["worst_nat"] <= 0.005 and record["worst_share"] <= 0.002
        if name == "C3":
            record["criteria"] = evaluate(rec)
            record["passed"] &= record["criteria"] == summary["criteria_C3"]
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
