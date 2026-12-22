"""Second implementation. Dense, unpadded forwards and residual-space edits on CPU."""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import time
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from inputs import HERE, SETS, WEIGHTS, digest, nouns, population

SITES = {7: (2, 10), 17: (4,)}
HALF = 8


def other(x):
    return x.reshape(-1, 2, *x.shape[1:]).flip(1).reshape_as(x)


def norm(w, name, x):
    return F.layer_norm(x, (1024,), w[name + ".weight"], w[name + ".bias"], 1e-5)


def dense(w, name, x):
    return F.linear(x, w[name + ".weight"], w[name + ".bias"])


def components(w, i, x):
    """Attention output and parallel MLP. Return per-source terms for the designated head sites."""
    name = f"gpt_neox.layers.{i}."
    qkv = dense(w, name + "attention.query_key_value", norm(w, name + "input_layernorm", x))
    b, t = x.shape[:2]
    q, k, v = qkv.view(b, t, 16, 192).transpose(1, 2).split(64, dim=-1)
    freq = 10000 ** (-torch.arange(HALF, dtype=torch.float32) / HALF)
    angle = torch.outer(torch.arange(t).float(), freq).repeat(1, 2)

    def rope(a):
        u, y, z = a.split((HALF, HALF, 48), dim=-1)
        return torch.cat([a[..., :16] * angle.cos() + torch.cat([-y, u], -1) * angle.sin(), z], -1)

    logits = rope(q) @ rope(k).transpose(2, 3) / 8
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
    a = logits.masked_fill(mask, -torch.inf).softmax(-1)
    attn = dense(w, name + "attention.dense", (a @ v).transpose(1, 2).reshape(b, t, 1024))
    mlp = dense(w, name + "mlp.dense_h_to_4h", norm(w, name + "post_attention_layernorm", x))
    y = x + (attn + dense(w, name + "mlp.dense_4h_to_h", F.gelu(mlp)))
    out = {}
    if i in SITES:
        wo = w[name + "attention.dense.weight"]
        for h in (range(16) if i == 7 else (4,)):
            # Use explicit projection with no shared output bias for each source.
            value = F.linear(v[:, h].double(), wo[:, 64*h:64*(h+1)].double())
            weight = a[:, h, -1].double().unsqueeze(-1)
            out[h] = (weight * value, weight, value)
    return y, out


def run(w, first, stop, x):
    for i in range(first, stop):
        x, _ = components(w, i, x)
    return x


def add(x, delta):
    y = x.clone()
    y[:, -1] += delta.float()
    return y


def ends(w, x):
    y = norm(w, "gpt_neox.final_layer_norm", run(w, 18, 24, x)[:, -1])
    logits = F.linear(y, w["embed_out.weight"]).double().log_softmax(-1)
    forms = torch.tensor(NOUN_PAIRS)
    return (logits[:, forms[:, 0]] - logits[:, forms[:, 1]]).mean(-1)


NOUN_PAIRS = nouns()


def series(w, tokens, gap):
    cue = -gap - 1
    x = F.embedding(torch.tensor(tokens), w["gpt_neox.embed_in.weight"])
    post7, e = components(w, 7, run(w, 0, 7, x))
    pre17 = run(w, 8, 17, post7)
    post17, receiver = components(w, 17, pre17)
    sources, weight, value = receiver[4]
    self_term = sources[:, -1]
    result = {"plain": ends(w, post17)}

    # For self subsets with the late head patched as well, override its entire
    # projected contribution, including the sources left in their plain state.
    def self_swap(a):
        return other(a[:, -1]) - a[:, -1]

    a, b = self_swap(e[2][0]), self_swap(e[10][0])
    edited = {"self.C": add(post17, self_swap(sources))}
    for key, delta in (("A", a), ("B", b), ("AB", a+b)):
        temp, active = components(w, 17, run(w, 8, 17, add(post7, delta)))
        edited["self." + key] = temp
        edited["self." + key + "C"] = add(temp, sources.sum(1) - active[4][0].sum(1) + self_swap(sources))
    edited["selfV.C"] = add(post17, weight[:, -1] * (other(value[:, -1]) - value[:, -1]))
    edited["selfW.C"] = add(post17, (other(weight[:, -1]) - weight[:, -1]) * value[:, -1])
    edited["prefixV.C"] = add(post17, (weight[:, :cue] * (other(value[:, :cue]) - value[:, :cue])).sum(1))

    for name in [f"H{j:02d}" for j in range(16)] + ["pair", "H02.cue", "H02.other", "H02.direct"]:
        def changed(head):
            p = e[head][0]
            return other(p) - p

        if name == "pair":
            delta = (changed(2) + changed(10)).sum(1)
        elif name == "H02.cue":
            delta = changed(2)[:, cue]
        elif name == "H02.other":
            delta = changed(2).clone()
            delta[:, cue] = 0
            delta = delta.sum(1)
        else:
            delta = changed(int(name[1:3])).sum(1)
        hybrid = add(pre17, delta) if name.endswith(".direct") else run(w, 8, 17, add(post7, delta))
        _, late = components(w, 17, hybrid)
        joint, _, hv = late[4]
        edited["via." + name] = add(post17, joint[:, -1] - self_term)
        edited["rest." + name] = add(post17, other(joint[:, -1]) - self_term)
        if name == "H02":
            edited["viaV.H02"] = add(post17, weight[:, -1] * (hv[:, -1] - value[:, -1]))
            edited["viaWhole.H02"] = add(post17, (joint - sources).sum(1))
            edited["viaCue.H02"] = add(post17, joint[:, cue] - sources[:, cue])
    # Recompute every downstream position, including all earlier tokens.
    for start in range(0, len(edited), 4):
        keys = list(edited)[start:start + 4]
        c = ends(w, torch.cat([edited[k] for k in keys]))
        result.update(zip(keys, c.chunk(len(keys)), strict=True))
    return result

def directional(plain, vector):
    base = torch.tensor(plain, dtype=torch.float64).view(-1, 2)
    val = torch.tensor(vector, dtype=torch.float64).view(-1, 2)
    return (val - base) / (base.flip(-1) - base)


def screens(r):
    med = lambda x: statistics.median(x.tolist())
    c = r["self.C"]
    s = r["via.H02"]
    via = med(s - c/2)
    removed = med(c/2 - r["rest.H02"])
    return {
        "half_retained_margin": via, "half_removed_margin": removed,
        "screens": {
            "receiver": med(c) >= 0.05 and med(c-r["self.A"]) >= 0.03 and med(c-r["self.B"]) >= 0.03
                        and abs(med(r["self.AB"])) < 0.03 and int((c > 0).sum()) >= 27,
            "value": med(r["selfV.C"] - c/2) >= 0 and med(r["selfV.C"] - r["selfW.C"]) > 0,
            "sender": via >= 0 and removed >= 0 and int((s > 0).sum()) >= 27
                      and all(med(s-r[f"via.H{i:02d}"]) >= 0.01 for i in range(16) if i != 2),
        },
    }


def compare(name, expected, actual):
    if set(expected["c"]) | {"plain"} != set(actual):
        raise ValueError("arm mismatch")
    c = {"plain": expected["plain"], **expected["c"]}
    values, losses, r = {}, {}, {}
    for key in c:
        x = torch.tensor(actual[key], dtype=torch.float64)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite")
        values[key] = float((torch.tensor(c[key], dtype=torch.float64) - x).abs().max())
        if key != "plain":
            a = directional(c["plain"], c[key])
            b = directional(actual["plain"], actual[key])
            losses[key] = float((a - b).abs().max())
            r[key] = b.mean(1)
    result = {"n_contrasts": len(c)*len(c["plain"]), "n_directions": len(r)*len(c["plain"]),
              "worst_nat": max(values.values()), "worst_nat_arm": max(values, key=values.get),
              "worst_share": max(losses.values()), "worst_share_arm": max(losses, key=losses.get),
              "medians": {k: statistics.median(v.tolist()) for k, v in r.items()}}
    result["passed"] = result["worst_nat"] <= 0.005 and result["worst_share"] <= 0.002
    if name == "C6-d2":
        result.update(screens(r))
        result["passed"] &= (result["screens"] == {"receiver": True, "value": True, "sender": False}
                             and result["half_retained_margin"] < 0 < result["half_removed_margin"])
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
    src = HERE / "contrasts.json"
    archived = json.loads(src.read_bytes())
    w = {k: x.float() for k, x in load_file(args.weights).items() if x.is_floating_point()}
    out = {"torch": torch.__version__, "safetensors": safetensors.__version__, "threads": 4,
           "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "script": digest(__file__),
           "inputs_py": digest(HERE / "inputs.py"), "source": digest(src), "weights": WEIGHTS, "sets": {}}
    for name in SETS:
        ids, seqs, _ = population(name)
        if ids != archived["sets"][name]["ids"]:
            raise ValueError("row order")
        got = {}
        for length in sorted(set(map(len, seqs))):
            ix = [i for i, seq in enumerate(seqs) if len(seq) == length]
            values = series(w, [seqs[i] for i in ix], int(name[-1]))
            for k, a in values.items():
                target = got.setdefault(k, [None] * len(seqs))
                for i, x in zip(ix, a.tolist(), strict=True):
                    target[i] = x
            print(name, length, len(ix), "prompts", round(time.perf_counter() - t, 1), "s", flush=True)
        record = compare(name, archived["sets"][name], got)
        out["sets"][name] = record
        print(name, record["passed"], record["worst_nat"], record["worst_share"], flush=True)
    out["passed"] = all(v["passed"] for v in out["sets"].values())
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if not out["passed"]:
        raise SystemExit("cross-check failed")


if __name__ == "__main__":
    main()
