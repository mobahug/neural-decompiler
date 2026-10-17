#!/usr/bin/env python3
"""Read-only AI integrity review of Experiment 102's 160M discovery record (discovery-160m.json, uncommitted).

Guards (guards.py, imported first): an audit hook refuses every write inside the repository; TransformerBridge.boot_transformers
and torch.nn.Module.__call__ raise. No runner phase, write_state, write_file, write_ledger, record_incident, load_state or
_recover_interrupted is called; the results state is read as JSON. Only inputs(), discovery_digests(), confirmation_frames()
and durable_records() are called on a Runner()."""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guards  # noqa: E402  (installs the guards before anything else)
import torch  # noqa: E402

from neural_decompiler import cue_rotation as cr  # noqa: E402
from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402

ROOT = guards.ROOT
EXP = ROOT / "experiments/102-blind-read-discovery-transfer"
OUT = ROOT / "outputs/experiment-102"
SCRATCH = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location("run", EXP / "run.py")
run = importlib.util.module_from_spec(_spec)
sys.modules["run"] = run
_spec.loader.exec_module(run)

RESULTS: dict = {}


def check(name: str, ok, evidence) -> bool:
    RESULTS[name] = {"ok": bool(ok), "evidence": evidence}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  ::  {json.dumps(evidence, default=str)[:1200]}", flush=True)
    return bool(ok)


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True)


def git_blob_sha256(commit: str, relative: str) -> str:
    result = git("show", f"{commit}:{relative}")
    return hashlib.sha256(result.stdout).hexdigest() if result.returncode == 0 else f"<missing: {result.stderr.decode()[:80]}>"


def canon(value) -> str:
    return pm.canonical_json(run.normalized(value))


def my_median(values):
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        return None
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def my_digest(payload) -> str:
    text = json.dumps({k: v for k, v in payload.items() if k != "content_sha256"}, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- files
REC_P, MD1_P, CON_P, STATE_P = EXP / "discovery-160m.json", EXP / "md1-record.json", EXP / "contract-v1.json", OUT / "results.json"
MEAS_P, CONF_P = OUT / "measurements/discover-p160.pt", EXP / "confirmation-v1.json"
DDIR, VDIR = EXP / "evidence/discover-2026-10-17", EXP / "evidence/verify-2026-10-17"
RUNREC_D, RUNREC_V = DDIR / "run-discover-2026-10-17T071445.097325Z.json", VDIR / "run-verify-2026-10-17T073009.512370Z.json"
SENTINEL = DDIR / "discover-2e270d79eeb5.sentinel"
LOG_D, LOG_V = DDIR / "production.log", VDIR / "production-discovery.log"
LAUNCH_HEAD = "2e270d79eeb5fb452cad7ebf5ca82e5f567c14fd"
P160_ID, P160_REV = "EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
EXP_REL = "experiments/102-blind-read-discovery-transfer"

files = {str(p.relative_to(ROOT)): sha(p) for p in (REC_P, MD1_P, CON_P, STATE_P, MEAS_P, CONF_P, RUNREC_D, RUNREC_V, SENTINEL, LOG_D, LOG_V,
                                                    ROOT / "src/neural_decompiler/read_discovery.py", ROOT / "src/neural_decompiler/read_transfer.py",
                                                    EXP / "run.py", EXP / "evidence/launch_102.py")}
RESULTS["_files"] = files
record = json.loads(REC_P.read_text(encoding="utf-8"))
md1_record = json.loads(MD1_P.read_text(encoding="utf-8"))
contract = json.loads(CON_P.read_text(encoding="utf-8"))
state = json.loads(STATE_P.read_text(encoding="utf-8"))
runrec_d = json.loads(RUNREC_D.read_text(encoding="utf-8"))
runrec_v = json.loads(RUNREC_V.read_text(encoding="utf-8"))
md = record["md1"]
HEAD = git("rev-parse", "HEAD").stdout.decode().strip()
PC = record["protocol_commit"]
RESULTS["_head"] = HEAD

# ================================================================ 1. record integrity
print("\n== 1. record integrity")
digests = {"record (rc)": record.get("content_sha256") == rc.content_digest(record), "record (own json)": record.get("content_sha256") == my_digest(record),
           "md1-record": md1_record.get("content_sha256") == rc.content_digest(md1_record),
           "contract": contract.get("content_sha256") == rc.content_digest(contract),
           "state": state.get("state_sha256") == pm.sha256_text(pm.canonical_json({k: v for k, v in state.items() if k != "state_sha256"}))}
check("1.content_digests", all(digests.values()), {**digests, "record content_sha256": record.get("content_sha256")})

sentinel_text = SENTINEL.read_text(encoding="utf-8")
since_launch = git("rev-list", f"{LAUNCH_HEAD}..HEAD").stdout.decode().split()
commits = {"record.protocol_commit": PC, "launch run record head": runrec_d["head"], "verify run record head": runrec_v["head"],
           "state.phases.discover.commit": state["phases"]["discover"]["commit"], "sentinel": sentinel_text.strip().rsplit(" ", 1)[-1],
           "verify block commit": state["phases"]["verify"]["discovery"]["commit"], "HEAD": HEAD}
check("1.protocol_commit", len(set(commits.values())) == 1 and PC == LAUNCH_HEAD and since_launch == [],
      {**commits, "commits since launch HEAD": since_launch})

pcs = {"md1-record": md1_record["protocol_commit"], "contract": contract["protocol_commit"]}
diffs = {}
for name, commit in pcs.items():
    for target in (LAUNCH_HEAD, "HEAD"):
        changed = sorted(set(git("diff", "--no-renames", "--name-only", commit, target).stdout.decode().split()))
        diffs[f"{name} {commit[:7]}..{target[:7]}"] = {"n_changed": len(changed), "scientific": run.scientific_changes(changed),
                                                        "ancestor": git("merge-base", "--is-ancestor", commit, target).returncode == 0}
working = sorted(set(git("diff", "--no-renames", "--name-only", "HEAD").stdout.decode().split()))
uncommitted = run._git_uncommitted()
check("1.no_scientific_path_changed", all(not d["scientific"] and d["ancestor"] for d in diffs.values()) and not run.scientific_changes(working)
      and not run.scientific_changes(uncommitted),
      {**diffs, "working vs HEAD": working, "uncommitted": uncommitted, "uncommitted scientific": run.scientific_changes(uncommitted)})

blobs = {"run.py": (git_blob_sha256(LAUNCH_HEAD, f"{EXP_REL}/run.py"), runrec_d["run_py_sha256"], runrec_v["run_py_sha256"], sha(EXP / "run.py"),
                    git_blob_sha256(md1_record["protocol_commit"], f"{EXP_REL}/run.py"), git_blob_sha256(contract["protocol_commit"], f"{EXP_REL}/run.py")),
         "read_transfer.py": (git_blob_sha256(LAUNCH_HEAD, "src/neural_decompiler/read_transfer.py"), runrec_d["read_transfer_sha256"],
                              runrec_v["read_transfer_sha256"], sha(ROOT / "src/neural_decompiler/read_transfer.py")),
         "read_discovery.py": (git_blob_sha256(LAUNCH_HEAD, "src/neural_decompiler/read_discovery.py"), record["discovery_path"]["md1"],
                               md1_record["md1_source_sha256"], sha(md1.__file__), sha(ROOT / "src/neural_decompiler/read_discovery.py")),
         "launch_102.py": (git_blob_sha256(LAUNCH_HEAD, f"{EXP_REL}/evidence/launch_102.py"), runrec_d["launcher_sha256"], runrec_v["launcher_sha256"],
                           sha(EXP / "evidence/launch_102.py"))}
check("1.code_at_launch_HEAD_equals_run_and_files", all(len(set(v)) == 1 for v in blobs.values())
      and Path(md1.__file__).resolve() == (ROOT / "src/neural_decompiler/read_discovery.py").resolve(), {k: v[0][:12] for k, v in blobs.items()})

cross = {"md1_record_sha256": (record["md1_record_sha256"], sha(MD1_P), git_blob_sha256("HEAD", f"{EXP_REL}/md1-record.json"),
                               state["phases"]["verify"]["md1"]["sha256"]),
         "contract_sha256": (record["contract_sha256"], sha(CON_P), git_blob_sha256("HEAD", f"{EXP_REL}/contract-v1.json"))}
tracked = {name: git("ls-files", "--error-unmatch", f"{EXP_REL}/{name}").returncode == 0 for name in ("md1-record.json", "contract-v1.json")}
check("1.cross_digests", all(len(set(v)) == 1 for v in cross.values()) and all(tracked.values()), {**{k: v[0] for k, v in cross.items()}, "tracked": tracked})
attempts = state["phases"]["retrodict"]["attempts"]
pre = {"md1 attempt = last passed attempt": md1_record["retrodiction"]["attempt"] == attempts[-1]["attempt"] and attempts[-1]["outcome"] == "passed",
       "md1 record passes": md1_record["retrodiction"]["verdict"]["passes"] is True,
       "contract held, no stops": state["phases"]["contract"]["attempts"][-1]["outcome"] == "held" and contract["record"]["stops"] == [],
       "verify md1 reproduced": state["phases"]["verify"]["md1"]["status"] == "reproduced"}
check("1.discover_preconditions", all(pre.values()), pre)

runner = run.Runner()
digests_now = runner.discovery_digests()
differ = sorted(k for k in set(digests_now) | set(record["discovery_path"]) if digests_now.get(k) != record["discovery_path"].get(k))
check("1.discovery_path", record["discovery_path"] == md1_record["discovery_path"] == digests_now and len(digests_now) == 92,
      {"n_record": len(record["discovery_path"]), "n_md1_record": len(md1_record["discovery_path"]), "n_HEAD": len(digests_now), "differ": differ})

inputs = runner.inputs()
check("1.inputs_sha256", record["inputs_sha256"] == md1_record["inputs_sha256"] == run.inputs_digest(inputs),
      {"record": record["inputs_sha256"], "recomputed": run.inputs_digest(inputs)})

conf_values = {"record": record["confirmation_sha256"], "file": sha(CONF_P), "HEAD blob": git_blob_sha256("HEAD", f"{EXP_REL}/confirmation-v1.json"),
               "state": state.get("confirmation_sha256"), "md1-record": md1_record.get("confirmation_sha256"), "contract": contract.get("confirmation_sha256")}
check("1.confirmation_sha256", len(set(conf_values.values())) == 1, conf_values)

run_id = record.get("run")
state_text = STATE_P.read_text(encoding="utf-8")
where = {"state": run_id in state_text, "launch run record": run_id in RUNREC_D.read_text(encoding="utf-8"),
         "verify run record": run_id in RUNREC_V.read_text(encoding="utf-8"), "production.log": run_id in LOG_D.read_text(encoding="utf-8"),
         "measurements file": None}
others = {"md1-record.run": md1_record.get("run"), "contract.run": contract.get("run")}
check("1.run_id", bool(run_id) and len(run_id) == 32 and run_id not in others.values() and not any(where[k] for k in where if where[k] is not None)
      and "running" not in state["phases"]["discover"],
      {"record.run": run_id, "found elsewhere": where, "other runs' ids": others,
       "note": "by design the id lives in the transient running mark (removed by _end) and the record only"})

consistent = run.Runner._discovery_consistent(record)
status = {"record.status": record["status"], "record.stop": record["stop"], "md1.found": md["found"], "md1.stop": md["stop"],
          "md1.discovery.stop": md["discovery"]["stop"], "state.status": state["phases"]["discover"]["status"], "state.stop": state["phases"]["discover"]["stop"]}
check("1.status_stop_consistent", consistent and record["status"] == "stop" and md["found"] is False
      and record["stop"] == md["stop"] == md["discovery"]["stop"] == state["phases"]["discover"]["stop"] == md1.STOP_NOT_CONCENTRATED
      and state["phases"]["discover"]["status"] == "stop" and "read" not in md, {**status, "_discovery_consistent": consistent, "read section": "read" in md})

thr160 = dict(run.PRODUCTION.thresholds_for("p160"))
prov = {"configuration": canon(record["configuration"]) == canon(runner.configuration_record()) == canon(state["configuration"]),
        "md1_thresholds_160m is None": record["configuration"]["md1_thresholds_160m"] is None and run.PRODUCTION.md1_thresholds_160m is None,
        "design": record["design"] == dict(rt.DESIGN), "plan": record["plan"] == dict(rt.PLAN), "model": canon(md["model"]) == canon(rt.P160.to_json()),
        "model id/revision": (md["model"]["model_id"], md["model"]["revision"]) == (P160_ID, P160_REV) == (rt.P160.spec.model_id, rt.P160.spec.revision),
        "version": md["version"] == md1.VERSION == md1_record["version"], "thresholds": canon(md["thresholds"]) == canon(md1.THRESHOLDS) == canon(md1_record["thresholds"]),
        "configuration_thresholds = thresholds_for(p160)": canon(md["configuration_thresholds"]) == canon(thr160) == canon(run.PRODUCTION.md1_thresholds),
        "versions = md1-record's": record["versions"] == md1_record["versions"], "experiment/kind": (record["experiment"], record["kind"]) == (
            "102", "the 160M discovery record (the user commits it after the integrity review)")}
check("1.provenance_fields", all(prov.values()), {**prov, "thresholds_for(p160)": thr160, "versions": record["versions"]})

# ================================================================ 2. MD-1's decision, recomputed from the saved file
print("\n== 2. MD-1 recomputed from the saved measurements")
saved = torch.load(MEAS_P, weights_only=False)
ids = list(record["configuration"]["d_ids"])
check("2.D_ids", ids == [f.frame_id for f in inputs.d_frames] == list(run.PRODUCTION.d_ids) and len(ids) == 36 == len(set(ids)) == len(saved["plain"]),
      {"n": len(ids), "first": ids[:2]})
frame_of = {f.frame_id: f for f in inputs.d_frames}
NL, NH = rt.P160.n_layers, rt.P160.n_heads
assert (NL, NH) == (12, 12)

d1, d2 = md1.split_d(ids, run.PRODUCTION.d_split)
mine_sorted = sorted(ids, key=lambda x: hashlib.sha256(("102|split|" + x).encode("utf-8")).hexdigest())
check("2.split_18_18", run.PRODUCTION.d_split == 18 and list(d1) == md["d1"] == mine_sorted[:18] and list(d2) == md["d2"] == mine_sorted[18:]
      and md["d1"] == md1_record["retrodiction"]["md1"]["d1"] and not set(d1) & set(d2) and set(d1) | set(d2) == set(ids),
      {"d1[:3]": md["d1"][:3], "d2[:3]": md["d2"][:3], "same as 70M's split": md["d1"] == md1_record["retrodiction"]["md1"]["d1"]})

REF_TAG = md1.tag("R0", "PLAIN", "ref", "-")
c = {f: {t: float(v.mean()) for t, v in saved["contrasts"][f].items()} for f in ids}
shift = {f: {t: v - c[f][REF_TAG] for t, v in c[f].items()} for f in ids}
full = {f: md1.full_shift(shift, f) for f in ids}
c_ref = {f: c[f][REF_TAG] for f in ids}
check("2.full_shift_bitwise", all(full[f] == md["full_shift"][f] for f in ids) and set(md["full_shift"]) == set(ids),
      {"weakest Δc_full": max(full.values()), "strongest": min(full.values())})

behavior = md1.behavior(full, ids, run.PRODUCTION.behavior_min)
count_mine = sum(1 for f in ids if full[f] <= -1.0)
check("2.behavior", behavior == md["behavior"] and count_mine == md["behavior"]["count"] == 36 and md["behavior"]["passes"],
      {"count (Δc_full ≤ −1)": count_mine, "of": len(ids), "threshold": 30, "record": md["behavior"]})
kept = [f for f in ids if full[f] <= -1.0]


def rec_mine(f, kind, detail, rnd="R1"):
    F = full[f]
    ins, blk = shift[f][f"MD1|{rnd}|{kind}|{detail}|INS"], shift[f][f"MD1|{rnd}|{kind}|{detail}|BLK"]
    return 0.5 * (ins / F + 1.0 - blk / F)


profiles = md1.profiles(shift, ids, NL)
profile = md1.layer_profile(profiles["r_c"], NL, delta=thr160["concentration_delta"], level=thr160["concentration_level"])
r_c_mine = [my_median([rec_mine(f, "PROFc", f"L{L:02d}") for f in kept]) for L in range(NL)]
r_t_mine = [my_median([rec_mine(f, "PROFt", f"L{L:02d}") for f in kept]) for L in range(NL)]
padded = r_c_mine + [0.0]
deltas_mine = [padded[L] - padded[L + 1] for L in range(NL)]
lstar_mine = max(range(NL), key=lambda L: (deltas_mine[L], -L))
conc_mine = deltas_mine[lstar_mine] >= 0.5 and r_c_mine[lstar_mine] >= 0.7
second = sorted(range(NL), key=lambda L: -deltas_mine[L])[1]
check("2.profile_Lstar_concentration", canon(profile) == canon(md["profile"]) == canon(md["discovery"]["detail"]["profile"])
      and canon(profiles["r_t"]) == canon(md["r_t"]) and r_c_mine == md["profile"]["r_c"] and deltas_mine == md["profile"]["deltas"]
      and r_t_mine == [md["r_t"][str(L)] for L in range(NL)] and lstar_mine == md["profile"]["layer"] == md["layer"] == md["discovery"]["layer"] == 3
      and conc_mine is False and md["profile"]["concentrated"] is False and md["profile"]["undefined"] is False,
      {"R_c": [round(v, 4) for v in r_c_mine], "Δ": [round(v, 4) for v in deltas_mine], "L*": lstar_mine, "Δ_L*": deltas_mine[lstar_mine],
       "R_c(L*)": r_c_mine[lstar_mine], "Δ ≥ 0.5": deltas_mine[lstar_mine] >= 0.5, "R_c ≥ 0.7": r_c_mine[lstar_mine] >= 0.7, "CONCENTRATED": conc_mine,
       "runner-up": [second, deltas_mine[second]], "R_c(0)": r_c_mine[0], "R_t": [round(v, 4) for v in r_t_mine]})

attention_by_frame = {}
for f in ids:
    fr = frame_of[f]
    attention_by_frame[f] = {}
    for L in range(NL):
        rows = [saved["plain"][f][cue]["slices"][f"ATTN_PATTERN.L{L}@{fr.p_t}"].double().squeeze(0).squeeze(1) for cue in ("ref", "two")]
        for h in range(NH):
            attention_by_frame[f][md1.head_label(L, h)] = 0.5 * float(rows[0][h, fr.p_c] + rows[1][h, fr.p_c])
attention_all = md1.head_medians(attention_by_frame, full, d1)
heads = md1.all_heads(NL, NH)
kept_d1 = [f for f in d1 if full[f] <= -1.0]
kept_d2 = [f for f in d2 if full[f] <= -1.0]
attention_mine = {h: my_median([attention_by_frame[f][h] for f in kept_d1]) for h in heads}
L3 = md1.heads_of_layer(3, NH)
check("2.attention_all_heads", canon(attention_all) == canon(md["attention"]) and attention_mine == md["attention"] and len(md["attention"]) == 144,
      {"layer-3 attention (median over D1)": {h: round(attention_mine[h], 4) for h in L3}})

s_d1 = md1.head_recoveries(shift, d1, heads)
s_d2 = md1.head_recoveries(shift, d2, heads)
s_d1_mine = {h: my_median([rec_mine(f, "HEAD", h) for f in kept_d1]) for h in heads}
s_d2_mine = {h: my_median([rec_mine(f, "HEAD", h) for f in kept_d2]) for h in heads}
top3 = sorted(heads, key=lambda h: -s_d1_mine[h])[:3]
check("2.singletons_D1_D2", canon(s_d1) == canon(md["singleton_d1"]) and canon(s_d2) == canon(md["singleton_d2"]) and s_d1_mine == md["singleton_d1"]
      and s_d2_mine == md["singleton_d2"], {"top-3 s_h on D1 (any layer)": {h: round(s_d1_mine[h], 4) for h in top3},
                                            "layer-3 s_h D1": {h: round(s_d1_mine[h], 4) for h in L3}})

levels = tuple(sorted(set(md1.ROBUSTNESS_ATTENTION) | {float(thr160["attention_min"])}))
needed = md1.required_prefixes(attention_all, s_d1, 3, NH, thresholds=levels)
needed_mine, per_level = [], {}
for t in (0.0, 0.1, 0.2):
    cands_t = [h for h in L3 if attention_mine[h] >= t]
    ranked_t = sorted(cands_t, key=lambda h: (-s_d1_mine[h], md1.label_parts(h)))
    per_level[t] = {"candidates": cands_t, "ranking[:3]": ranked_t[:3]}
    for k in range(1, min(3, len(ranked_t)) + 1):
        if tuple(ranked_t[:k]) not in needed_mine:
            needed_mine.append(tuple(ranked_t[:k]))
check("2.required_prefixes", list(needed) == needed_mine and ["+".join(p) for p in needed] == md["required_prefixes"], {"needed": md["required_prefixes"],
                                                                                                                        "per attention level": per_level})

j1 = md1.joint_recoveries(shift, d1, needed)
j2 = md1.joint_recoveries(shift, d2, needed)


def joint_mine(prefix, frames):
    if len(prefix) == 1:
        return my_median([rec_mine(f, "HEAD", prefix[0]) for f in frames])
    return my_median([rec_mine(f, "JOINT", "+".join(prefix), "R2") for f in frames])


j1_mine = {"+".join(p): joint_mine(p, kept_d1) for p in needed}
j2_mine = {"+".join(p): joint_mine(p, kept_d2) for p in needed}
check("2.joint_recoveries_D1_D2", canon({"+".join(p): v for p, v in j1.items()}) == canon(md["joint_d1"]) and j1_mine == md["joint_d1"]
      and canon({"+".join(p): v for p, v in j2.items()}) == canon(md["joint_d2"]) and j2_mine == md["joint_d2"],
      {"D1": {k: round(v, 4) for k, v in j1_mine.items()}, "D2": {k: round(v, 4) for k, v in j2_mine.items()}})

discovery = md1.decide(behavior_record=behavior, profile=profile, attention=attention_all, singleton_d1=s_d1, joint_d1=j1, joint_d2=j2, n_heads=NH,
                       attention_min=thr160["attention_min"], joint_threshold_d1=thr160["joint_d1"], joint_threshold_d2=thr160["joint_d2"])
# my own rule chain (design §4): (a) passes; (c) fails -> stop; (d)/(d') are never evaluated after a (c) stop
mine_stop = None if count_mine < 30 else (md1.STOP_NOT_CONCENTRATED if not conc_mine else "would continue to (d)")
# descriptive only: had (c) passed, (d) at attention 0.1 would give (shortest prefix with joint D1 >= 0.70)
ranked_01 = per_level[0.1]["ranking[:3]"]
hyp = next((ranked_01[:k] for k in range(1, min(3, len(ranked_01)) + 1) if j1_mine["+".join(ranked_01[:k])] >= 0.70), None)
check("2.decision_stop_label", canon(discovery.to_json()) == canon(md["discovery"]) and discovery.stop == md1.STOP_NOT_CONCENTRATED == mine_stop
      and discovery.layer == 3 and discovery.read_set is None and md["read_set"] is None and md["found"] is False and set(discovery.detail) == {"profile"},
      {"stop": discovery.stop, "layer": discovery.layer, "read_set": discovery.read_set, "detail keys": sorted(discovery.detail),
       "my rule chain": mine_stop, "descriptive: T had (c) passed": hyp, "max joint D1": max(j1_mine.values()), "max joint D2": max(j2_mine.values())})

rmap = md1.robustness_map(behavior_record=behavior, r_c=profiles["r_c"], n_layers=NL, attention=attention_all, singleton_d1=s_d1, joint_d1=j1,
                          joint_d2=j2, n_heads=NH)
check("2.robustness_map", canon(rmap) == canon(md["robustness_map"]) and all(cell["computable"] for cell in rmap),
      {"cells": [(c_["threshold"], c_["value"], c_.get("layer"), c_.get("read_set"), c_.get("stop")) for c_ in rmap]})

naive = {"ATTN": md1.argmax_label(attention_all), "DLA": md1.argmax_label(md["dla"]), "TOP": md1.argmax_label(s_d1)}
check("2.naive_selections", naive == md["naive"] and len(md["dla"]) == 144,
      {"recomputed": naive, "note": "DLA's argmax over the record's DLA table (DLA values need the weights; covered by verify)"})

attribution, gaps = {}, {}
for f, entry in saved["gradients"].items():
    fr = frame_of[f]
    gaps[f] = abs(entry["c_bar"] - c_ref[f])
    attribution[f] = {}
    for label in heads:
        change = (saved["plain"][f]["two"]["slices"][f"{label}@{fr.p_t}"].double() - saved["plain"][f]["ref"]["slices"][f"{label}@{fr.p_t}"].double()).reshape(-1)
        attribution[f][label] = md1.signed_by_shift(float(change @ entry["gradients"][label].double()), full[f])
attribution_med = md1.head_medians(attribution, full, d1)
g3_values = list(saved["g3"].values())
gates = {"G3_max": max((v for v in g3_values if v is not None), default=0.0), "GG_gaps_max": max(gaps.values(), default=0.0), "GG_note": "recorded only"}
check("2.attribution_and_gates", canon(attribution_med) == canon(md["attribution"]) and canon(gates) == canon(md["gates"]) and set(saved["gradients"]) == set(d1)
      and all(len(e["gradients"]) == 144 for e in saved["gradients"].values()), {"gates": gates, "n gradient frames": len(saved["gradients"])})
check("2.accounting_in_file", canon(saved["accounting"]) == canon(md["accounting"]), md["accounting"])

# ================================================================ 3. measurements and verify
print("\n== 3. measurements and verify")
check("3.measurement_file", md["measurements"] == {"file": "outputs/experiment-102/measurements/discover-p160.pt", "sha256": sha(MEAS_P)}, {"sha256": sha(MEAS_P)})
vblock = state["phases"].get("verify", {}).get("discovery", {})
check("3.state_verify_block", vblock.get("status") == "reproduced" and vblock.get("sha256") == sha(REC_P) and vblock.get("commit") == HEAD == LAUNCH_HEAD
      and runrec_v["started"] < vblock["at"].replace("+00:00", "Z") < runrec_v["finished"], vblock)
v_writes = [path for _, paths in runrec_v["allowed_writes"] for path in paths]
log_v = LOG_V.read_text(encoding="utf-8")
check("3.verify_run_record", runrec_v["exit_code"] == 0 and runrec_v["phase"] == "verify" and runrec_v["argv"] == ["verify", "--record", "discovery"]
      and runrec_v["model_loads"] == [[P160_ID, P160_REV]] and runrec_v["allowed_models"] == {P160_ID: P160_REV} and runrec_v["refused"] == []
      and runrec_v["torch_num_threads"] == 4 and all(p.startswith(str(OUT) + "/") for p in v_writes)
      and "discovery-160m.json: every MD-1 number recomputes from outputs/experiment-102/measurements/discover-p160.pt bit for bit" in log_v
      and log_v.rstrip().endswith("exit 0"),
      {"exit": runrec_v["exit_code"], "loads": runrec_v["model_loads"], "refused": runrec_v["refused"], "writes": v_writes,
       "started": runrec_v["started"], "finished": runrec_v["finished"]})

# ================================================================ 4. ledgers and isolation
print("\n== 4. ledgers and isolation")
ledgers = state["ledgers"]
prefix = "discover|p160|"
disc = {name: keys for name, keys in ledgers.items() if name.startswith("discover|")}
prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in inputs.d_frames}
d_keys = {p.key for group in prompts.values() for p in group.values()}
specs = {"R0": md1.round0_specs(ids), "R1": md1.round1_specs(ids, d1, NL, NH), "R2": md1.round2_specs(ids, needed)}
planned = {r: [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in sp] for r, sp in specs.items()}
check("4.ledgers_equal_planned_specs", set(disc) == {prefix + r for r in ("R0", "R1", "R2")} and all(disc[prefix + r] == planned[r] for r in planned),
      {"sizes": {n: len(k) for n, k in disc.items()}, "planned": {r: len(v) for r, v in planned.items()},
       "R1 = 36×12×2×2 + 36×144×2 + 18": 36 * 48 + 36 * 288 + 18, "R2 = 36 × 2 joints × 2": 36 * 2 * 2})

frames_by_id = dict(inputs.frames_by_id)
frames_by_id.update({fid: run._frame_from_entry(entry) for fid, entry in state.get("raw_frames", {}).items()})
d_sequences = set(rt.prompt_sequences(inputs.d_frames))
disc_untagged = {cr.untagged(k) for keys in disc.values() for k in keys}
disc_sequences = set().union(*(rt.executed_sequences(keys, frames_by_id, what=n) for n, keys in disc.items()))
key_to_prompt = {p.key: p for group in prompts.values() for p in group.values()}
own_sequences = {tuple(int(t) for t in key_to_prompt[cr.untagged(k)].token_ids) for keys in disc.values() for k in keys if cr.untagged(k) in key_to_prompt}
check("4.every_key_is_D_prompt", disc_untagged <= d_keys and disc_sequences <= d_sequences and own_sequences == disc_sequences,
      {"distinct untagged": len(disc_untagged), "D prompt keys": len(d_keys), "distinct sequences": len(disc_sequences), "D sequences": len(d_sequences),
       "cues used": sorted({k.split('|')[1] for k in disc_untagged})})

payload = json.loads(CONF_P.read_text(encoding="utf-8"))
frames_c, reserve = runner.confirmation_frames(payload)
forbidden = {**rt.prompt_sequences(reserve), **rt.prompt_sequences(frames_c)}
guarded_ids = {f.frame_id for f in frames_c} | {f.frame_id for f in reserve}
overlap, id_overlap = {}, {}
for name, keys in ledgers.items():
    sequences = rt.executed_sequences(keys, frames_by_id, what=name)
    overlap[name] = sorted(forbidden[s] for s in sequences & set(forbidden))
    id_overlap[name] = sorted({k.split("|")[0] for k in keys} & guarded_ids)
earlier_hits = {}
for name, keys in inputs.executed.items():
    try:
        sequences = rt.executed_sequences(keys, dict(inputs.frames_by_id), what=name)
        earlier_hits[name] = len(sequences & set(forbidden))
    except Exception as error:  # noqa: BLE001 - recorded, fails the check
        earlier_hits[name] = f"error: {error}"
check("4.no_C_or_reserve_in_any_ledger", all(not v for v in overlap.values()) and all(not v for v in id_overlap.values())
      and not (d_sequences & set(forbidden)) and all(v == 0 for v in earlier_hits.values()),
      {"C frames": len(frames_c), "reserve frames": len(reserve), "guarded sequences": len(forbidden), "102 ledger hits (sequence)": overlap,
       "by frame id": id_overlap, "earlier experiments' ledgers hits": sum(earlier_hits.values()), "n earlier ledgers": len(earlier_hits)})

p160_other = {name: keys for name, keys in ledgers.items() if "|p160|" in name and not name.startswith("discover|")}
raw_seqs = {fid: tuple(frames_by_id[fid].prompt_ids(int(k.split("|")[2]))) for keys in p160_other.values() for k in keys for fid in [k.split("|")[0]]}
contract_raw = {tuple(v) for v in contract["raw_prompts"].values()}
retro_sha_ok = all(pm.sha256_text(pm.canonical_json(sorted(ledgers[f"retrodict|p70|a1|{r}"]))) == md1_record["retrodiction"]["md1"]["accounting"][r]["sha256"]
                   for r in ("R0", "R1", "R2")) and pm.sha256_text(pm.canonical_json(sorted(ledgers["retrodict|p70|a1|RC"]))) == \
    md1_record["retrodiction"]["read_check"]["accounting"]["sha256"]
check("4.no_160M_D_before_discover", set(p160_other) == {"contract|p160|a1"} and len(p160_other["contract|p160|a1"]) == 6
      and all(k.split("|")[0].startswith("102-raw-") for k in p160_other["contract|p160|a1"])
      and not ({cr.untagged(k) for k in p160_other["contract|p160|a1"]} & d_keys) and not (set(raw_seqs.values()) & d_sequences)
      and set(raw_seqs.values()) <= contract_raw and retro_sha_ok and all("|p70|" in n for n in ledgers if n.startswith("retrodict|")),
      {"other p160 ledgers": {n: k for n, k in p160_other.items()}, "raw ∩ D sequences": len(set(raw_seqs.values()) & d_sequences),
       "retrodict ledgers unchanged (digests = md1-record's)": retro_sha_ok})

acc_ok = {}
for r in ("R0", "R1", "R2"):
    keys = disc[prefix + r]
    acc_ok[r] = md["accounting"][r] == {"planned": len(keys), "executed": len(keys), "void": [], "sha256": pm.sha256_text(pm.canonical_json(sorted(keys)))}
check("4.accounting_exact_once", all(acc_ok.values()), {**acc_ok, "sizes": {r: len(disc[prefix + r]) for r in ("R0", "R1", "R2")}})

non_grad = [k for keys in disc.values() for k in keys if "|GRAD|" not in k]
prof_keys = {k for k in disc[prefix + "R1"] if "|PROFc|" in k or "|PROFt|" in k}
grad_keys = [k for k in disc[prefix + "R1"] if "|GRAD|" in k]
by_frame_ok = all(set(saved["contrasts"][f]) == {"|".join(k.split("|")[3:]) for k in non_grad if k.split("|")[0] == f} for f in ids)
contrast_shapes = all(v.shape == (79,) and v.dtype == torch.float64 and bool(torch.isfinite(v).all()) for f in ids for v in saved["contrasts"][f].values())
slices_ok = all(set(saved["plain"][f][cue]["slices"]) == {f"{k}@{p}" for k, p in run.round0_sites(frame_of[f], NL, NH)}
                for f in ids for cue in ("ref", "two", "three", "many"))
plain_digest_ok = all(rc.tensor_digest(saved["plain"][f][cue]["logits"].double()) == saved["logits_digests"][prompts[f][cue].key + "|" + md1.tag("R0", "PLAIN", cue, "-")]
                      for f in ids for cue in ("ref", "two", "three", "many"))
# the plain runs' contrasts recomputed from their saved logits and the exposed nouns' token ids alone (no weights needed)
scorable_idx = [i for i, n in enumerate(inputs.nouns) if n.single_token]


def contrasts_from_logits(logits):
    lp = logits.double().log_softmax(dim=-1)
    return torch.tensor([float(lp[inputs.nouns[i].sg_ids[0]] - lp[inputs.nouns[i].pl_ids[0]]) for i in scorable_idx], dtype=torch.float64)


plain_contrasts_ok = all(torch.equal(contrasts_from_logits(saved["plain"][f][cue]["logits"]), saved["contrasts"][f][md1.tag("R0", "PLAIN", cue, "-")])
                         for f in ids for cue in ("ref", "two", "three", "many"))
check("4.saved_file_complete", set(saved["logits_digests"]) == set(non_grad) and len(non_grad) == 12384 and set(saved["g3"]) == prof_keys
      and len(prof_keys) == 1728 and by_frame_ok and contrast_shapes and slices_ok and plain_digest_ok and plain_contrasts_ok
      and len(grad_keys) == 18 and {k.split("|")[0] for k in grad_keys} == set(saved["gradients"]),
      {"logits_digests": len(saved["logits_digests"]), "g3": len(saved["g3"]), "contrast tags/frame": sorted({len(saved["contrasts"][f]) for f in ids}),
       "79 finite float64 contrasts": contrast_shapes, "plain slices = round0_sites": slices_ok, "plain logits digests": plain_digest_ok,
       "plain contrasts from logits (bitwise)": plain_contrasts_ok, "n scorable": len(scorable_idx)})

# descriptive: how many patched runs reproduce their own unpatched prompt bit for bit (a patch with no effect at all)
plain_digest = {(f, cue): saved["logits_digests"][prompts[f][cue].key + "|" + md1.tag("R0", "PLAIN", cue, "-")] for f in ids for cue in ("ref", "two")}
unchanged = {"HEAD": 0, "PROF": 0, "JOINT": 0}
totals = {"HEAD": 0, "PROF": 0, "JOINT": 0}
for key, digest in saved["logits_digests"].items():
    parts = key.split("|")
    if parts[4] == "R0":
        continue
    kind = "PROF" if parts[5].startswith("PROF") else parts[5]
    own = "ref" if parts[7] == "INS" else "two"
    totals[kind] += 1
    unchanged[kind] += digest == plain_digest[(parts[0], own)]
RESULTS["_descriptive_unchanged_runs"] = {"unchanged": unchanged, "totals": totals}
print("descriptive: patched runs bit-identical to their own plain prompt", unchanged, "of", totals)

# ================================================================ 5. the launcher record
print("\n== 5. the launcher record")
d_writes = runrec_d["allowed_writes"]
paths = [path for _, ps in d_writes for path in ps]


def write_ok(path):
    p = Path(path)
    if str(p).startswith(str(OUT) + "/"):
        return True
    name = p.name[1:].rsplit(".", 2)[0] if p.name.startswith(".") and p.name.endswith(".part") else p.name
    return p.parent == EXP and name == "discovery-160m.json"


def short(event_paths):
    event, ps = event_paths
    name = Path(ps[-1]).name
    if name.endswith(".part") and event == "open":
        name = name[1:].rsplit(".", 2)[0] + ".part"
    return f"{event}:{name}"


sequence = [short(w) for w in d_writes]
expected_seq = ["open:.run.lock", "open:results.json.part", "os.rename:results.json", "open:results.json.part", "os.rename:results.json",
                "open:discover-p160.pt.part", "os.rename:discover-p160.pt", "open:results.json.part", "os.rename:results.json",
                "open:discover-p160.pt.part", "os.rename:discover-p160.pt", "open:results.json.part", "os.rename:results.json",
                "open:discover-p160.pt.part", "os.rename:discover-p160.pt", "open:discovery-160m.json.part", "os.rename:discovery-160m.json",
                "open:results.json.part", "os.rename:results.json"]
check("5.discover_run_record", runrec_d["exit_code"] == 0 and runrec_d["phase"] == "discover" and runrec_d["argv"] == ["discover"]
      and runrec_d["model_loads"] == [[P160_ID, P160_REV]] and runrec_d["allowed_models"] == {P160_ID: P160_REV} and runrec_d["refused"] == []
      and runrec_d["torch_num_threads"] == 4 and state["phases"]["discover"]["runtime"]["torch_num_threads"] == 4 and runrec_d["head"] == PC
      and runrec_d["python"] == record["versions"]["python"] and runrec_d["torch"] == record["versions"]["torch"],
      {"exit": runrec_d["exit_code"], "loads": runrec_d["model_loads"], "refused": runrec_d["refused"], "threads": runrec_d["torch_num_threads"],
       "runtime": state["phases"]["discover"]["runtime"]})
check("5.writes_allow_listed_and_ordered", all(write_ok(p) for p in paths) and sequence == expected_seq,
      {"n events": len(d_writes), "outside allow-list": [p for p in paths if not write_ok(p)], "sequence": sequence,
       "reading": "lock; begin mark; R0 ledger; R0 .pt; R1 ledger; R1 .pt; R2 ledger; final .pt; record; end state"})
check("5.sentinel", sentinel_text == f"discover launched at {runrec_d['started']} on {PC}\n" and SENTINEL.name == f"discover-{PC[:12]}.sentinel",
      sentinel_text.strip())
log_d = LOG_D.read_text(encoding="utf-8")
check("5.log", "the 160M discovery: stop (CONSUMPTION_NOT_CONCENTRATED); wrote discovery-160m.json" in log_d and log_d.rstrip().endswith("exit 0")
      and "INCIDENT" not in log_d and "Traceback" not in log_d, log_d.strip().splitlines()[-2:])
commit_time = git("show", "-s", "--format=%cI", LAUNCH_HEAD).stdout.decode().strip()
commit_utc = datetime.datetime.fromisoformat(commit_time).astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
rec_at = record["at"].replace("+00:00", "Z")
check("5.timeline", commit_utc < runrec_d["started"] < rec_at <= state["phases"]["discover"]["started"].replace("+00:00", "Z") < runrec_d["finished"]
      < runrec_v["started"] < runrec_v["finished"],
      {"2e270d7 committed": commit_time, "discover": [runrec_d["started"], runrec_d["finished"]], "record.at (provenance, start)": record["at"],
       "state started": state["phases"]["discover"]["started"], "verify": [runrec_v["started"], runrec_v["finished"]]})
durable = runner.durable_records()
leftover = sorted(str(p.relative_to(ROOT)) for d in (EXP, OUT, OUT / "measurements") for p in d.glob(".*.part"))
incident_files = sorted(p.name for p in EXP.glob("incident-*.json"))
check("5.durable_records_no_incident", durable == ["contract-v1.json", "discovery-160m.json", "md1-record.json", "retrodiction-a1.json"]
      and not incident_files and not leftover and not any(blk.get("incidents") for blk in state["phases"].values())
      and not any("running" in blk for blk in state["phases"].values() if isinstance(blk, dict)),
      {"durable": durable, "incident files": incident_files, "leftover .part": leftover,
       "phases": {ph: blk.get("status") for ph, blk in state["phases"].items()}})

# ================================================================ 6. gates
print("\n== 6. gates")
tol = contract["record"]["tolerances"]
g3_none = sum(1 for v in g3_values if v is None)
check("6.G3_within_160M_tolerance", tol["G3"] == 1e-4 and g3_none == 0 and max(g3_values) <= tol["G3"] and max(g3_values) == md["gates"]["G3_max"],
      {"G3 tolerance (contract)": tol["G3"], "G3_max": max(g3_values), "n G3 values": len(g3_values), "None": g3_none,
       "70M's G3": rt.TOLERANCES_70M["G3"]})
g0 = []
for f in ids:
    for direction, source in (("INS", "two"), ("BLK", "ref")):
        own = "ref" if direction == "INS" else "two"
        key = prompts[f][own].key + "|" + md1.tag("R1", "PROFc", "L00", direction)
        g0.append(saved["logits_digests"][key] == plain_digest[(f, source)]
                  and torch.equal(saved["contrasts"][f][md1.tag("R1", "PROFc", "L00", direction)], saved["contrasts"][f][md1.tag("R0", "PLAIN", source, "-")]))
check("6.G0_L0_identity_and_landing", all(g0) and len(g0) == 72 and all(acc_ok.values()),
      {"L0 patch at p_c reproduces the other prompt (digest and contrasts), both directions": f"{sum(g0)}/{len(g0)}",
       "landing": "pm.run_patched raises IncidentError on any inexact replacement or outside change; Executor.patch does not catch it; "
                  "discover records an incident for any exception after a ledger: none recorded, exit 0, executed = planned"})
n_passes = sum(len(v) for v in disc.values())
t0 = datetime.datetime.fromisoformat(runrec_d["started"].replace("Z", "+00:00"))
t1 = datetime.datetime.fromisoformat(runrec_d["finished"].replace("Z", "+00:00"))
RESULTS["_rate"] = {"passes": n_passes, "seconds": (t1 - t0).total_seconds(), "s_per_pass": (t1 - t0).total_seconds() / n_passes,
                    "contract forward_median (all sites captured)": contract["record"]["timing"]["forward_median"]}
print("rate", RESULTS["_rate"])

RESULTS["_refused_writes_by_review_guard"] = guards.REFUSED
RESULTS["_model_load_or_forward_attempts"] = guards.LOAD_ATTEMPTS
(SCRATCH / "review_results.json").write_text(json.dumps(RESULTS, indent=1, default=str) + "\n", encoding="utf-8")
failed = [name for name, value in RESULTS.items() if not name.startswith("_") and not value["ok"]]
print(f"\n{sum(1 for n in RESULTS if not n.startswith('_'))} checks; failed: {failed}; review-guard refusals: {guards.REFUSED}; "
      f"load/forward attempts: {guards.LOAD_ATTEMPTS}")
