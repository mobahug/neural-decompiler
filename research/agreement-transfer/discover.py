"""Run the frozen search once on D. Keep every search score including unsuccessful paths."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np
import torch

from features import attention, dla, inputs, panel
from interventions import data_check, key, measure, subject_swap, subset
from network import H, L, Network, cached, exchange, rows, run_info
from stimuli import ROOT, load, save

sys.path.insert(0, str(ROOT / "src"))
from neural_decompiler import read_discovery as md1, read_chain as md2  # noqa: E402

OLD = ("L07.H02", "L07.H10", "L17.H04")
ALL = md1.all_heads(L, H)
FILES = ("design.md", "competition.md", "development.json", "stimuli.py", "network.py",
         "interventions.py", "features.py", "discover.py", "../../src/neural_decompiler/read_discovery.py",
         "../../src/neural_decompiler/read_chain.py")


def ids():
    families = rows("D")
    a, b = md1.split_d([f["id"] for f in families])
    result = []
    for half, group in enumerate([a, b], 1):
        ids = []
        for j, name in enumerate(group):
            i, f = next((i, f) for i, f in enumerate(families) if f["id"] == name)
            if f["half"] != half or f["anchor"] != j % 2:
                raise ValueError("split error")
            base = 4*i+2*f["anchor"]
            ids.extend([base, base+1])
        result.append(ids)
    return result


def recovery(plain, patched):
    """MD-1/2 convention. Values of the two edits are absolute c, not shifts."""
    pairs = np.asarray(plain).reshape(-1, 2)
    edits = np.asarray(patched).reshape(-1, 2)
    eligible = [(p, e) for p, e in zip(pairs, edits, strict=True) if not md1.weak(p[1]-p[0])]
    rec = [md1.recovery(e[0]-p[0], e[1]-p[0], p[1]-p[0]) for p, e in eligible]
    return float(np.median(rec)) if rec else None


class Ledger:
    def __init__(self, model, cache):
        self.model, self.cache = model, cache
        self.raw, self.index = [], {}
        self.count = 0

    def request(self, tag, arms, ix, chunk=12):
        """Allocate only previously unmeasured (site set, recipient) rows."""
        todo = {}
        for arm in sorted(set(arms)):
            known = self.index.setdefault(key(arm), {})
            needed = tuple(i for i in ix if i not in known)
            if needed:
                todo.setdefault(needed, []).append(arm)
        for indices, batch in todo.items():
            n = len(indices)*len(batch)
            if self.count+n+24*72+64 > 25000:
                raise ValueError("cost cap")
            scores = measure(self.model, subset(self.cache, indices), batch, chunk)
            self.raw.append({"reason": tag, "rows": list(indices), "edits": n, "c": scores})
            self.count += n
            for label, values in scores.items():
                self.index[label].update(zip(indices, values, strict=True))
        plain = self.cache["c"][ix].tolist()
        return {arm: recovery(plain, [self.index[key(arm)][i] for i in ix]) for arm in arms}


def search(model, cache, dev):
    a, b = ids()
    anchor = subset(cache, a+b)
    first = subset(cache, a)
    checks = data_check(model, cache, OLD)
    behavior = md1.behavior(dev["anchors"], list(dev["anchors"]))
    if not behavior["passes"] or not dev["measures"]["passes"]:
        raise ValueError("failed gate")
    rc, profiles = {}, {}
    for l in range(L):
        c = subject_swap(model, anchor, l)
        if not torch.isfinite(c).all():
            raise ValueError("subject swap")
        if l == 0:
            checks["subject_l0_max_error"] = float((c-exchange(anchor["c"])).abs().max())
            if checks["subject_l0_max_error"] > .005:
                raise ValueError("subject swap at embedding layer")
        profiles[l] = c.tolist()
        rc[l] = recovery(anchor["c"].tolist(), profiles[l])
    print("D: dense and target-only agree. Profile complete.", flush=True)
    full = first["c"][1::2].numpy()-first["c"][::2].numpy()
    strong = full <= -1
    att = attention(first).reshape(-1, 2, L*H).mean(1)
    direct = dla(model, first)[::2][strong]/full[strong, None]
    att = dict(zip(ALL, np.median(att[strong], axis=0).tolist(), strict=True))
    direct = dict(zip(ALL, np.median(direct, axis=0).tolist(), strict=True))
    ledger = Ledger(model, cache)
    singles = ledger.request("D1 singles", [(h,) for h in ALL], a, chunk=16)
    scores = {h: singles[(h,)] for h in ALL}
    rank = md1.rank_candidates(ALL, scores)
    print("D: 384 singletons complete.", flush=True)
    base, filled = [md2.stage_records(rc, L, att, scores, H, fill=f) for f in (False, True)]
    paths = sorted(set(md2.greedy_sets(base)+md2.greedy_sets(filled)))
    joint_a = ledger.request("MD-2 D1", paths, a)
    joint_b = ledger.request("MD-2 D2", paths, b)
    chain = md2.decide(behavior_record=behavior, r_c=rc, n_layers=L, records=base,
                       joint_d1=joint_a, joint_d2=joint_b, filled=filled)
    k = len(chain.read_set) if chain.found else 3
    chosen = {"top": md2.top_k(scores, k), "attention": md2.top_k(att, k),
              "dla": md2.top_k(direct, k), "old_three": OLD}
    if chain.found:
        chosen["md2"] = chain.read_set
    print("D: MD-2 decision", chain.to_json(), flush=True)
    greedy = [(rank[0],)]
    greedy_scores = {}
    for size in range(2, 9):
        if size == 2:
            candidates = list(combinations(sorted(rank[:8]), 2))
        else:
            candidates = [tuple(sorted(greedy[-1]+(h,))) for h in rank[:10] if h not in greedy[-1]]
        choices = ledger.request(f"greedy {size}", candidates, a)
        best = min(choices, key=lambda x: (-choices[x], x))
        greedy.append(best)
        greedy_scores.update({key(arm): rec for arm, rec in choices.items()})
    chosen["greedy"] = greedy[k-1]
    curves = {"top": [tuple(sorted(rank[:i])) for i in range(1, 9)], "greedy": greedy}
    heads = list(rank[:6])
    ledger.request("forecast panel", panel(heads), list(range(144)), chunk=6)
    costs = {"ordinary": 144, "cue_profile": L*72, "singles_D1": len(ALL)*36,
             "numerical_checks_including_null": 64, "distinct_head_edits": ledger.count,
             "MD-2_standalone": L*72+len(ALL)*36+sum(36 if len(arm)==1 else 72 for arm in paths),
             "greedy_standalone": len(ALL)*36+len(greedy_scores)*36, "top_standalone": len(ALL)*36,
             "union_before_numpy": L*72+64+ledger.count}
    if costs["union_before_numpy"] > 25000 or max(costs["MD-2_standalone"], costs["greedy_standalone"]) > 17000:
        raise ValueError(costs)
    print("D: chosen", chosen, "panel", heads, "costs", costs, flush=True)
    return {"checks": checks, "anchor_rows": {"D1": a, "D2": b}, "profile_c": profiles, "r_c": rc,
            "behavior": behavior, "subject_attention": att, "dla": direct, "singleton_d1": scores,
            "stages": base, "filled": filled, "paths": {key(h): [joint_a[h], joint_b[h]] for h in paths},
            "decision": chain.to_json(), "greedy_d1": greedy_scores, "k": k, "sets": chosen,
            "curves": curves, "panel_heads": heads, "inputs": inputs(model, cache, heads),
            "costs": costs, "ledger": ledger.raw}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("cache")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    info = run_info(FILES)
    start = time.monotonic()
    dev = load("development.json")
    cache = cached(args.cache, "D", dev["cache_sha256"])
    if cache["c"].tolist() != np.ravel(dev["c"]).tolist():
        raise ValueError("plain mismatch")
    result = search(Network(args.weights), cache, dev)
    info["seconds"] = time.monotonic()-start
    save(args.out, {"run": info, **result})


if __name__ == "__main__":
    main()
