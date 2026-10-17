#!/usr/bin/env python3
"""Read-only AI integrity review of Experiment 102's 70M retrodiction MD-1 record (uncommitted).

Guards: an audit hook refuses every write inside the repository; TransformerBridge.boot_transformers and
torch.nn.Module.__call__ raise (no model load, no forward pass). No runner phase, write_state, write_file, write_ledger,
record_incident, load_state or _recover_interrupted is called; the results state is read as JSON."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path("/Users/gaborhorvath-ulenius/myprojects/neural-decompiler")
EXP = ROOT / "experiments/102-blind-read-discovery-transfer"
OUT = ROOT / "outputs/experiment-102"
SCRATCH = Path(__file__).resolve().parent

assert os.environ.get("HF_HUB_OFFLINE") == "1", "HF_HUB_OFFLINE=1 required"
assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1", "PYTHONDONTWRITEBYTECODE=1 required"
assert not os.environ.get("NEURAL_DECOMPILER_RUN_160M_CONTRACT"), "the 160M contract switch must be unset"

# ---------------------------------------------------------------- guard 1: no write inside the repository
_REPO = os.path.realpath(str(ROOT)) + "/"
REFUSED: list = []
_WRITE_EVENTS = {"os.remove": (0,), "os.unlink": (0,), "os.rmdir": (0,), "shutil.rmtree": (0,), "os.mkdir": (0,), "os.chmod": (0,),
                 "os.symlink": (1,), "os.rename": (0, 1), "os.replace": (0, 1), "os.link": (0, 1), "os.truncate": (0,),
                 "shutil.move": (0, 1), "shutil.copyfile": (1,), "os.chown": (0,), "os.utime": (0,)}


def _resolve(arg) -> str:
    raw = os.fsdecode(arg)
    if not os.path.isabs(raw):
        raw = os.path.join(os.getcwd(), raw)
    return os.path.realpath(raw)


def _hook(event, args):
    texts = []
    if event == "open":
        if not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)))
        if not writing:
            return
        texts = [_resolve(args[0])]
    elif event in _WRITE_EVENTS:
        for index in _WRITE_EVENTS[event]:
            if index < len(args) and isinstance(args[index], (str, bytes, os.PathLike)):
                texts.append(_resolve(args[index]))
    else:
        return
    inside = [text for text in texts if text.startswith(_REPO)]
    if inside:
        REFUSED.append([event, inside])
        raise PermissionError(f"REVIEW GUARD: write refused: {event} {inside}")


sys.addaudithook(_hook)

# ---------------------------------------------------------------- guard 2: no model load, no forward pass
import torch  # noqa: E402

torch.set_num_threads(4)  # the run's thread count (only reductions' order could depend on it)
from transformer_lens.model_bridge import TransformerBridge  # noqa: E402


def _refuse(*args, **kwargs):
    raise RuntimeError("REVIEW GUARD: a model load or a forward pass was attempted")


TransformerBridge.boot_transformers = staticmethod(_refuse)
torch.nn.Module.__call__ = _refuse

from neural_decompiler import cue_rotation as cr  # noqa: E402
from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_intervention as ri  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402

_spec = importlib.util.spec_from_file_location("run", EXP / "run.py")
run = importlib.util.module_from_spec(_spec)
sys.modules["run"] = run
_spec.loader.exec_module(run)

# ---------------------------------------------------------------- helpers
RESULTS: dict = {}


def check(name: str, ok, evidence) -> bool:
    RESULTS[name] = {"ok": bool(ok), "evidence": evidence}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  ::  {json.dumps(evidence, default=str)[:900]}", flush=True)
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


# ---------------------------------------------------------------- files
REC_P, ATT_P, STATE_P = EXP / "md1-record.json", EXP / "retrodiction-a1.json", OUT / "results.json"
MEAS_P, RC_P = OUT / "measurements/retrodict-p70-a1.pt", OUT / "measurements/retrodict-p70-a1-RC.pt"
CONF_P = EXP / "confirmation-v1.json"
RDIR, VDIR = EXP / "evidence/retrodict-2026-10-17", EXP / "evidence/verify-2026-10-17"
RUNREC_R, RUNREC_V = RDIR / "run-retrodict-2026-10-17T065401.173843Z.json", VDIR / "run-verify-2026-10-17T065802.219572Z.json"
SENTINEL = RDIR / "retrodict-5a319b50eee0.sentinel"
P70_ID, P70_REV = "EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"

files = {str(p.relative_to(ROOT)): sha(p) for p in (REC_P, ATT_P, STATE_P, MEAS_P, RC_P, CONF_P, RUNREC_R, RUNREC_V, SENTINEL,
                                                    RDIR / "production.log", VDIR / "production-md1.log",
                                                    ROOT / "src/neural_decompiler/read_discovery.py",
                                                    ROOT / "src/neural_decompiler/read_transfer.py", EXP / "run.py",
                                                    EXP / "evidence/launch_102.py")}
RESULTS["_files"] = files
record = json.loads(REC_P.read_text(encoding="utf-8"))
attempt = json.loads(ATT_P.read_text(encoding="utf-8"))
state = json.loads(STATE_P.read_text(encoding="utf-8"))
runrec_r = json.loads(RUNREC_R.read_text(encoding="utf-8"))
runrec_v = json.loads(RUNREC_V.read_text(encoding="utf-8"))
md = record["retrodiction"]["md1"]
HEAD = git("rev-parse", "HEAD").stdout.decode().strip()
PC = record["protocol_commit"]
RESULTS["_head"] = HEAD

# ================================================================ 1. record integrity
print("\n== 1. record integrity")
check("1.content_digest.record", record.get("content_sha256") == rc.content_digest(record), record.get("content_sha256"))
check("1.content_digest.attempt", attempt.get("content_sha256") == rc.content_digest(attempt), attempt.get("content_sha256"))
check("1.state_digest", state.get("state_sha256") == pm.sha256_text(pm.canonical_json({k: v for k, v in state.items() if k != "state_sha256"})),
      state.get("state_sha256"))

is_ancestor = git("merge-base", "--is-ancestor", PC, "HEAD").returncode == 0
commits = {"record.protocol_commit": PC, "runrec.head": runrec_r["head"], "attempt.protocol_commit": attempt.get("protocol_commit"),
           "attempt.commit": attempt.get("commit"), "record.attempts[0].commit": record["attempts"][0]["commit"],
           "state.attempts[0].commit": state["phases"]["retrodict"]["attempts"][0]["commit"]}
check("1.protocol_commit", len(set(commits.values())) == 1 and is_ancestor, {**commits, "ancestor_of_HEAD": is_ancestor, "HEAD": HEAD})

committed = sorted(set(git("diff", "--no-renames", "--name-only", PC, "HEAD").stdout.decode().split()))
working = sorted(set(git("diff", "--no-renames", "--name-only", "HEAD").stdout.decode().split()))
uncommitted = run._git_uncommitted()
check("1.no_scientific_path_changed", run.scientific_changes(committed) == [] and run.scientific_changes(working) == []
      and run.scientific_changes(uncommitted) == [],
      {"diff PC..HEAD": committed, "working vs HEAD": working, "uncommitted": uncommitted,
       "scientific": run.scientific_changes(committed + working + uncommitted)})

# the code that ran is the code at the protocol commit (and at HEAD)
blobs = {"run.py": (git_blob_sha256(PC, "experiments/102-blind-read-discovery-transfer/run.py"), runrec_r["run_py_sha256"], sha(EXP / "run.py")),
         "read_transfer.py": (git_blob_sha256(PC, "src/neural_decompiler/read_transfer.py"), runrec_r["read_transfer_sha256"],
                              sha(ROOT / "src/neural_decompiler/read_transfer.py")),
         "read_discovery.py": (git_blob_sha256(PC, "src/neural_decompiler/read_discovery.py"), record["md1_source_sha256"],
                               sha(ROOT / "src/neural_decompiler/read_discovery.py")),
         "launch_102.py@PC": (git_blob_sha256(PC, "experiments/102-blind-read-discovery-transfer/evidence/launch_102.py"),
                              runrec_r["launcher_sha256"], runrec_r["launcher_sha256"]),
         "launch_102.py@HEAD (verify)": (git_blob_sha256("HEAD", "experiments/102-blind-read-discovery-transfer/evidence/launch_102.py"),
                                         runrec_v["launcher_sha256"], sha(EXP / "evidence/launch_102.py"))}
check("1.code_blobs_at_PC_equal_run_and_HEAD", all(len(set(v)) == 1 for v in blobs.values()), {k: v[0][:12] for k, v in blobs.items()})

state_attempts = state["phases"]["retrodict"]["attempts"]
attempt_entry = {**{k: attempt[k] for k in run.Runner.ATTEMPT_KEYS if k in attempt}, "outcome": attempt["outcome"]}
check("1.run_id.record_eq_attempt", record.get("run") == attempt.get("run") and bool(record.get("run")),
      {"record.run": record.get("run"), "attempt.run": attempt.get("run")})
check("1.state_attempts_eq_record_and_attempt_file", canon(state_attempts) == canon(record["attempts"]) and len(state_attempts) == 1
      and canon(state_attempts[0]) == canon(attempt_entry),
      {"n_state_attempts": len(state_attempts), "state_attempt_has_run_field": any("run" in a for a in state_attempts),
       "run_id_anywhere_in_state": record.get("run") in json.dumps(state), "running_mark_left": "running" in state["phases"]["retrodict"],
       "incidents": {ph: blk.get("incidents") for ph, blk in state["phases"].items() if blk.get("incidents")}})

versions = {"record": (record["version"], canon(record["thresholds"])), "md1 section": (md["version"], canon(md["thresholds"])),
            "record.attempts[0]": (record["attempts"][0]["version"], canon(record["attempts"][0]["thresholds"])),
            "attempt file": (attempt["version"], canon(attempt["thresholds"]))}
check("1.version_thresholds", all(v == (md1.VERSION, canon(md1.THRESHOLDS)) for v in versions.values())
      and canon(md["configuration_thresholds"]) == canon(run.PRODUCTION.md1_thresholds),
      {"md1.VERSION": md1.VERSION, "all_equal": {k: v == (md1.VERSION, canon(md1.THRESHOLDS)) for k, v in versions.items()},
       "configuration_thresholds": md["configuration_thresholds"]})

check("1.md1_source_sha256", record["md1_source_sha256"] == sha(md1.__file__) == record["discovery_path"]["md1"]
      and Path(md1.__file__).resolve() == (ROOT / "src/neural_decompiler/read_discovery.py").resolve(),
      {"record": record["md1_source_sha256"], "file": sha(md1.__file__), "md1.__file__": md1.__file__})

runner = run.Runner()
digests = runner.discovery_digests()
differ = sorted(k for k in set(digests) | set(record["discovery_path"]) if digests.get(k) != record["discovery_path"].get(k))
check("1.discovery_path", digests == record["discovery_path"] and len(digests) == 92,
      {"n_HEAD": len(digests), "n_record": len(record["discovery_path"]), "differ": differ})

inputs = runner.inputs()
check("1.inputs_sha256", run.inputs_digest(inputs) == record["inputs_sha256"], {"recomputed": run.inputs_digest(inputs), "record": record["inputs_sha256"]})

conf_committed = git_blob_sha256("HEAD", "experiments/102-blind-read-discovery-transfer/confirmation-v1.json")
conf_values = {"record": record["confirmation_sha256"], "file": sha(CONF_P), "HEAD blob": conf_committed, "state": state.get("confirmation_sha256"),
               "attempt": attempt.get("confirmation_sha256")}
check("1.confirmation_sha256", len(set(conf_values.values())) == 1, conf_values)

others = {"configuration": canon(record["configuration"]) == canon(runner.configuration_record()) == canon(state["configuration"]),
          "design": record["design"] == dict(rt.DESIGN), "plan": record["plan"] == dict(rt.PLAN),
          "model": canon(md["model"]) == canon(rt.P70.to_json()), "experiment": record["experiment"] == "102",
          "retrodiction.attempt/kind": (record["retrodiction"]["attempt"], record["retrodiction"]["kind"]) == (1, "first")}
check("1.provenance_fields", all(others.values()), others)

# ================================================================ 2. MD-1's decision, recomputed from the saved file
print("\n== 2. MD-1 recomputed from the saved measurements")
saved = torch.load(MEAS_P, weights_only=False)
ids = list(record["configuration"]["d_ids"])
check("2.D_ids", ids == [f.frame_id for f in inputs.d_frames] == list(run.PRODUCTION.d_ids) and len(ids) == 36 == len(set(ids)),
      {"n": len(ids), "first": ids[:2]})
frame_of = {f.frame_id: f for f in inputs.d_frames}
N_LAYERS, N_HEADS, LSTAR_EXPECTED = 6, 8, 3

d1, d2 = md1.split_d(ids, 18)
mine_sorted = sorted(ids, key=lambda x: hashlib.sha256(("102|split|" + x).encode("utf-8")).hexdigest())
check("2.split_18_18", list(d1) == md["d1"] == mine_sorted[:18] and list(d2) == md["d2"] == mine_sorted[18:] and not set(d1) & set(d2)
      and set(d1) | set(d2) == set(ids) and len(d1) == len(d2) == 18, {"d1[:3]": md["d1"][:3], "d2[:3]": md["d2"][:3]})

REF_TAG, TWO_TAG = md1.tag("R0", "PLAIN", "ref", "-"), md1.tag("R0", "PLAIN", "two", "-")
c = {f: {t: float(v.mean()) for t, v in saved["contrasts"][f].items()} for f in ids}
shift = {f: {t: v - c[f][REF_TAG] for t, v in c[f].items()} for f in ids}
full = {f: md1.full_shift(shift, f) for f in ids}
c_ref = {f: c[f][REF_TAG] for f in ids}
check("2.full_shift_bitwise", all(full[f] == md["full_shift"][f] for f in ids) and set(md["full_shift"]) == set(ids),
      {"max (weakest) Δc_full": max(full.values()), "min": min(full.values())})

behavior = md1.behavior(full, ids, md1.BEHAVIOR_MIN)
count_mine = sum(1 for f in ids if full[f] <= -1.0)
check("2.behavior", behavior == md["behavior"] and count_mine == md["behavior"]["count"] and count_mine >= 30 and md["behavior"]["passes"],
      {"count (Δc_full ≤ −1)": count_mine, "of": len(ids), "threshold": 30, "record": md["behavior"]})

kept = [f for f in ids if full[f] <= -1.0]


def rec_mine(f, kind, detail, rnd="R1"):
    F = full[f]
    ins, blk = shift[f][f"MD1|{rnd}|{kind}|{detail}|INS"], shift[f][f"MD1|{rnd}|{kind}|{detail}|BLK"]
    return 0.5 * (ins / F + 1.0 - blk / F)


profiles = md1.profiles(shift, ids, N_LAYERS)
profile = md1.layer_profile(profiles["r_c"], N_LAYERS, delta=md1.CONCENTRATION_DELTA, level=md1.CONCENTRATION_LEVEL)
r_c_mine = [my_median([rec_mine(f, "PROFc", f"L{L:02d}") for f in kept]) for L in range(N_LAYERS)]
r_t_mine = [my_median([rec_mine(f, "PROFt", f"L{L:02d}") for f in kept]) for L in range(N_LAYERS)]
padded = r_c_mine + [0.0]
deltas_mine = [padded[L] - padded[L + 1] for L in range(N_LAYERS)]
lstar_mine = max(range(N_LAYERS), key=lambda L: (deltas_mine[L], -L))
conc_mine = deltas_mine[lstar_mine] >= 0.5 and r_c_mine[lstar_mine] >= 0.7
check("2.profile_and_Lstar", canon(profile) == canon(md["profile"]) and canon(profiles["r_t"]) == canon(md["r_t"])
      and r_c_mine == md["profile"]["r_c"] and r_t_mine == [md["r_t"][str(L)] for L in range(N_LAYERS)]
      and lstar_mine == md["profile"]["layer"] == md["layer"] == LSTAR_EXPECTED and conc_mine and md["profile"]["concentrated"],
      {"R_c": [round(v, 4) for v in r_c_mine], "Δ": [round(v, 4) for v in deltas_mine], "L*": lstar_mine,
       "Δ_L*": deltas_mine[lstar_mine], "R_c(L*)": r_c_mine[lstar_mine], "concentrated": conc_mine})

attention_by_frame = {}
for f in ids:
    fr = frame_of[f]
    attention_by_frame[f] = {}
    for L in range(N_LAYERS):
        rows = [saved["plain"][f][cue]["slices"][f"ATTN_PATTERN.L{L}@{fr.p_t}"].double().squeeze(0).squeeze(1) for cue in ("ref", "two")]
        for h in range(N_HEADS):
            attention_by_frame[f][md1.head_label(L, h)] = 0.5 * float(rows[0][h, fr.p_c] + rows[1][h, fr.p_c])
attention_all = md1.head_medians(attention_by_frame, full, d1)
heads = md1.all_heads(N_LAYERS, N_HEADS)
kept_d1 = [f for f in d1 if full[f] <= -1.0]
attention_mine = {h: my_median([attention_by_frame[f][h] for f in kept_d1]) for h in heads}
cands = md1.candidates(attention_all, LSTAR_EXPECTED, N_HEADS, md1.ATTENTION_MIN)
cands_mine = [h for h in md1.heads_of_layer(LSTAR_EXPECTED, N_HEADS) if attention_mine[h] >= 0.1]
check("2.attention_candidates", canon(attention_all) == canon(md["attention"]) and attention_mine == md["attention"]
      and list(cands) == cands_mine == md["discovery"]["detail"]["candidates"],
      {"candidates(≥0.1) at L3": cands_mine, "layer-3 attention": {h: round(attention_mine[h], 4) for h in md1.heads_of_layer(3, 8)}})

s_d1 = md1.head_recoveries(shift, d1, heads)
s_d2 = md1.head_recoveries(shift, d2, heads)
s_d1_mine = {h: my_median([rec_mine(f, "HEAD", h) for f in kept_d1]) for h in heads}
ranked = md1.rank_candidates(cands, s_d1)
ranked_mine = sorted(cands_mine, key=lambda h: (-s_d1_mine[h], md1.label_parts(h)))
check("2.singletons_and_ranking", canon(s_d1) == canon(md["singleton_d1"]) and canon(s_d2) == canon(md["singleton_d2"]) and s_d1_mine == md["singleton_d1"]
      and list(ranked) == ranked_mine == md["discovery"]["detail"]["ranking"],
      {"ranking": ranked_mine, "s_h(D1)": {h: round(s_d1_mine[h], 4) for h in ranked_mine}})

levels = tuple(sorted(set(md1.ROBUSTNESS_ATTENTION) | {float(md1.ATTENTION_MIN)}))
needed = md1.required_prefixes(attention_all, s_d1, LSTAR_EXPECTED, N_HEADS, thresholds=levels)
check("2.required_prefixes", ["+".join(p) for p in needed] == md["required_prefixes"], {"needed": ["+".join(p) for p in needed]})

j1 = md1.joint_recoveries(shift, d1, needed)
j2 = md1.joint_recoveries(shift, d2, needed)
kept_d2 = [f for f in d2 if full[f] <= -1.0]


def joint_mine(prefix, frames):
    if len(prefix) == 1:
        return my_median([rec_mine(f, "HEAD", prefix[0]) for f in frames])
    return my_median([rec_mine(f, "JOINT", "+".join(prefix), "R2") for f in frames])


j1_mine = {"+".join(p): joint_mine(p, kept_d1) for p in needed}
j2_mine = {"+".join(p): joint_mine(p, kept_d2) for p in needed}
check("2.joint_recoveries", canon({"+".join(p): v for p, v in j1.items()}) == canon(md["joint_d1"]) and j1_mine == md["joint_d1"]
      and canon({"+".join(p): v for p, v in j2.items()}) == canon(md["joint_d2"]) and j2_mine == md["joint_d2"],
      {"D1": {k: round(v, 4) for k, v in j1_mine.items()}, "D2": {k: round(v, 4) for k, v in j2_mine.items()}})

T_mine, k_mine = None, None
for k in range(1, min(3, len(ranked_mine)) + 1):
    if j1_mine["+".join(ranked_mine[:k])] >= 0.70:
        T_mine, k_mine = ranked_mine[:k], k
        break
d2_ok = T_mine is not None and j2_mine["+".join(T_mine)] >= 0.60
discovery = md1.decide(behavior_record=behavior, profile=profile, attention=attention_all, singleton_d1=s_d1, joint_d1=j1, joint_d2=j2,
                       n_heads=N_HEADS, attention_min=md1.ATTENTION_MIN, joint_threshold_d1=md1.JOINT_D1, joint_threshold_d2=md1.JOINT_D2)
check("2.decision_T_smallest_k", canon(discovery.to_json()) == canon(md["discovery"]) and discovery.stop is None and md["stop"] is None
      and md["found"] is True and discovery.layer == md["layer"] == 3 and sorted(discovery.read_set) == md["read_set"] == T_mine == ["L03.H04"]
      and k_mine == 1 and d2_ok and md["read"]["k"] == 1,
      {"T": T_mine, "k": k_mine, "joint_D1(T)": j1_mine["+".join(T_mine)], "joint_D2(T)": j2_mine["+".join(T_mine)], "stop": discovery.stop})

rmap = md1.robustness_map(behavior_record=behavior, r_c=profiles["r_c"], n_layers=N_LAYERS, attention=attention_all, singleton_d1=s_d1,
                          joint_d1=j1, joint_d2=j2, n_heads=N_HEADS)
check("2.robustness_map", canon(rmap) == canon(md["robustness_map"]),
      {"cells": [(c_["threshold"], c_["value"], c_.get("layer"), c_.get("read_set"), c_.get("stop"), c_["computable"]) for c_ in rmap]})

naive = {"ATTN": md1.argmax_label(attention_all), "DLA": md1.argmax_label(md["dla"]), "TOP": md1.argmax_label(s_d1)}
check("2.naive_selections", naive == md["naive"], {"recomputed": naive, "note": "DLA's argmax taken over the record's DLA table (DLA needs the weights)"})

attribution, gaps = {}, {}
for f, entry in saved["gradients"].items():
    fr = frame_of[f]
    gaps[f] = abs(entry["c_bar"] - c_ref[f])
    attribution[f] = {}
    for label in heads:
        change = (saved["plain"][f]["two"]["slices"][f"{label}@{fr.p_t}"].double() - saved["plain"][f]["ref"]["slices"][f"{label}@{fr.p_t}"].double()).reshape(-1)
        attribution[f][label] = md1.signed_by_shift(float(change @ entry["gradients"][label].double()), full[f])
attribution_med = md1.head_medians(attribution, full, d1)
gates = {"G3_max": max((v for v in saved["g3"].values() if v is not None), default=0.0), "GG_gaps_max": max(gaps.values(), default=0.0),
         "GG_note": "recorded only"}
check("2.attribution_and_gates", canon(attribution_med) == canon(md["attribution"]) and canon(gates) == canon(md["gates"])
      and set(saved["gradients"]) == set(d1) and gates["G3_max"] <= rt.TOLERANCES_70M["G3"],
      {"gates": gates, "G3 tolerance": rt.TOLERANCES_70M["G3"]})

check("2.accounting_in_file", canon(saved["accounting"]) == canon(md["accounting"]), md["accounting"])

# step (e) without the weights: the output axes only (covectors need W_V, W_O, γ)
read = md["read"]


def sl(f, cue, key):
    return saved["plain"][f][cue]["slices"][f"{key}@{frame_of[f].p_t}"].double()


axis_ok, held_ok = [], []
for i, label in enumerate(read["read_set"]):
    axis = md1.output_axis([(sl(f, "two", label) - sl(f, "ref", label)).reshape(-1) for f in ids])
    held = md1.output_axis([(sl(f, cue, label) - sl(f, "ref", label)).reshape(-1) for f in ids for cue in ("three", "many")])
    axis_ok.append(rc.tensor_digest(axis) == read["space"]["write_axis_digests"][i])
    held_ok.append(rc.tensor_digest(held) == read["held_out"]["write_axis_digests"][i])
space = rt.space_from_json(read["space"])  # also verifies the record's covector and basis digests
held_space = rt.space_from_json(read["held_out"])
w_011 = rt.space_from_lock_011(inputs.lock_011).w_c
cos = float(space.w_c @ w_011) / float(torch.linalg.vector_norm(space.w_c) * torch.linalg.vector_norm(w_011))
check("2.read_axes_without_weights", all(axis_ok) and all(held_ok) and read["layer"] == 3 and read["read_set"] == ["L03.H04"]
      and cos == record["retrodiction"]["verdict"]["cos_w_c_md1_011"],
      {"write_axis digest": axis_ok, "held-out axis digest": held_ok, "cos(w_c^MD1, w_c^011)": cos,
       "p1": read["p1"], "g1 passes": [read["g1"]["primary"].get("passes"), read["g1"]["held_out"].get("passes")],
       "not recomputed here (needs weights)": ["covectors w_c", "G1", "P1 R²", "position geometry", "value-path share", "DLA"]})

# ================================================================ 3. the retrodiction verdict
print("\n== 3. retrodiction verdict")
expected = md1.RETRODICTION_EXPECTED
structural = (discovery.found and discovery.layer == expected["layer"]
              and tuple(sorted(discovery.read_set, key=md1.label_parts)) == tuple(sorted(expected["read_set"], key=md1.label_parts)))
stored_rc = record["retrodiction"]["read_check"]
fr_rec = stored_rc["fractions"]


def n_s(fractions):
    n_values = [-math.inf if full[f] > -1.0 else fractions[f]["NEC-BOFF"] - fractions[f]["NEC-BREAD"] for f in ids]
    s_values = [-math.inf if full[f] > -1.0 else fractions[f]["SUF-BREAD"] - fractions[f]["SUF-BOFF"] for f in ids]
    return n_values, s_values


n_rec, s_rec = n_s(fr_rec)
check_rec = md1.read_check(n_rec, s_rec, md1.READ_CHECK_COUNT, md1.READ_CHECK_MEDIAN)
rcfile = torch.load(RC_P, weights_only=False)
measured = rcfile["read_check"]
fr_file = {f: {name: ri.ratio(float(e["contrasts"].mean()) - c_ref[f], full[f]) for name, e in measured[f].items()} for f in ids}
n_file, s_file = n_s(fr_file)
check_file = md1.read_check(n_file, s_file, md1.READ_CHECK_COUNT, md1.READ_CHECK_MEDIAN)
g2_max = max((max((e["g2"].get(k, 0.0) for k in run.G2_KEYS), default=0.0) for f in ids for e in measured[f].values()), default=0.0)
g3_rc = max((e["g3"] for f in ids for e in measured[f].values() if e["g3"] is not None), default=0.0)
mine_counts = {"N>0": sum(v > 0 for v in n_file), "S>0": sum(v > 0 for v in s_file), "median N": my_median(n_file), "median S": my_median(s_file),
               "min N": min(n_file), "min S": min(s_file)}
check("3.read_check", canon(fr_file) == canon(fr_rec) and canon(check_file) == canon(check_rec)
      and canon({k: stored_rc[k] for k in ("N", "S", "passes")}) == canon({k: check_file[k] for k in ("N", "S", "passes")})
      and g2_max == stored_rc["G2_max"] and mine_counts["N>0"] >= 30 and mine_counts["S>0"] >= 30 and mine_counts["median N"] >= 0.5
      and mine_counts["median S"] >= 0.5 and check_file["passes"] and g2_max <= rt.TOLERANCES_70M["G2"] and g3_rc <= rt.TOLERANCES_70M["G3"],
      {**mine_counts, "G2_max": g2_max, "RC G3_max": g3_rc, "fractions bitwise (file vs record)": canon(fr_file) == canon(fr_rec)})
verdict = md1.retrodiction_passes(discovery, read_check_record=check_file)
stored_verdict = record["retrodiction"]["verdict"]
check("3.verdict", structural and verdict == {k: stored_verdict[k] for k in ("structural", "read_check", "passes")} and verdict["passes"]
      and canon(attempt["summary"]["verdict"]) == canon(stored_verdict) and attempt["outcome"] == "passed"
      and canon(state["phases"]["retrodict"]["record"]["retrodiction"]) == canon(stored_verdict)
      and canon(state["phases"]["retrodict"]["record"]["md1"]) == canon(md) and canon(state["phases"]["retrodict"]["record"]["read_check"]) == canon(stored_rc)
      and state["phases"]["retrodict"]["status"] == "passed",
      {"recomputed": verdict, "record": stored_verdict, "state record == file sections": True})

# ================================================================ 4. measurements and verify
print("\n== 4. measurements and verify")
check("4.measurement_files", md["measurements"] == {"file": "outputs/experiment-102/measurements/retrodict-p70-a1.pt", "sha256": sha(MEAS_P)}
      and stored_rc["measurements"] == {"file": "outputs/experiment-102/measurements/retrodict-p70-a1-RC.pt", "sha256": sha(RC_P)},
      {"main": sha(MEAS_P), "RC": sha(RC_P)})
verify_block = state["phases"].get("verify", {}).get("md1", {})
check("4.state_verify_block", verify_block.get("status") == "reproduced" and verify_block.get("sha256") == sha(REC_P) and verify_block.get("commit") == HEAD,
      verify_block)
v_writes = [path for _, paths in runrec_v["allowed_writes"] for path in paths]
check("4.verify_run_record", runrec_v["exit_code"] == 0 and runrec_v["argv"] == ["verify", "--record", "md1"] and runrec_v["head"] == HEAD
      and runrec_v["model_loads"] == [[P70_ID, P70_REV]] and runrec_v["allowed_models"] == {P70_ID: P70_REV} and runrec_v["refused"] == []
      and runrec_v["torch_num_threads"] == 4 and all(p.startswith(str(OUT) + "/") for p in v_writes)
      and runrec_v["run_py_sha256"] == sha(EXP / "run.py") and runrec_v["read_transfer_sha256"] == sha(ROOT / "src/neural_decompiler/read_transfer.py"),
      {"exit": runrec_v["exit_code"], "loads": runrec_v["model_loads"], "refused": runrec_v["refused"], "writes": v_writes,
       "started": runrec_v["started"], "finished": runrec_v["finished"]})

# ================================================================ 5. ledgers and isolation
print("\n== 5. ledgers and isolation")
ledgers = state["ledgers"]
prefix = "retrodict|p70|a1|"
retro = {name: keys for name, keys in ledgers.items() if name.startswith("retrodict|")}
prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in inputs.d_frames}
d_keys = {p.key for group in prompts.values() for p in group.values()}
spent = inputs.spent_70m()
retro_untagged = {cr.untagged(k) for keys in retro.values() for k in keys}
check("5.retro_keys_are_spent_70M_D_keys", set(retro) == {prefix + r for r in ("R0", "R1", "R2", "RC")} and retro_untagged <= spent
      and retro_untagged <= d_keys and d_keys <= spent,
      {"ledgers": {n: len(k) for n, k in retro.items()}, "distinct untagged": len(retro_untagged), "D prompt keys": len(d_keys),
       "not spent": sorted(retro_untagged - spent)[:3], "not D": sorted(retro_untagged - d_keys)[:3], "all ledgers": {n: len(k) for n, k in ledgers.items()}})

# the ledgers are exactly MD-1's planned specs (order included)
specs = {"R0": md1.round0_specs(ids), "R1": md1.round1_specs(ids, d1, N_LAYERS, N_HEADS), "R2": md1.round2_specs(ids, needed)}
planned = {r: [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in sp] for r, sp in specs.items()}
arms = [rt.Arm(name, "two", rt.definition_of(name)) for name in ("NEC-BREAD", "SUF-BREAD", "NEC-BOFF", "SUF-BOFF")]
planned["RC"] = [cr.tagged_key(prompts[f]["ref" if arm.prompt == "ref" else "two"], arm.tag) for f in ids for arm in arms]
check("5.ledgers_equal_planned_specs", all(retro[prefix + r] == planned[r] for r in planned), {r: len(v) for r, v in planned.items()})

non_grad = set(retro[prefix + "R0"]) | {k for k in retro[prefix + "R1"] if "|GRAD|" not in k} | set(retro[prefix + "R2"])
prof_keys = {k for k in retro[prefix + "R1"] if "|PROFc|" in k or "|PROFt|" in k}
by_frame_ok = all(set(saved["contrasts"][f]) == {"|".join(k.split("|")[3:]) for k in non_grad if k.split("|")[0] == f} for f in ids)
check("5.saved_file_matches_ledgers", set(saved["logits_digests"]) == non_grad and set(saved["g3"]) == prof_keys and by_frame_ok
      and set(rcfile["read_check"]) == set(ids), {"logits_digests": len(saved["logits_digests"]), "g3": len(saved["g3"]), "contrasts by frame": by_frame_ok})

payload = json.loads(CONF_P.read_text(encoding="utf-8"))
frames_c, reserve = runner.confirmation_frames(payload)
forbidden = {**rt.prompt_sequences(reserve), **rt.prompt_sequences(frames_c)}
frames_by_id = dict(inputs.frames_by_id)
frames_by_id.update({fid: run._frame_from_entry(entry) for fid, entry in state.get("raw_frames", {}).items()})
guarded_ids = {f.frame_id for f in frames_c} | {f.frame_id for f in reserve}
overlap, id_overlap = {}, {}
for name, keys in ledgers.items():
    sequences = rt.executed_sequences(keys, frames_by_id, what=name)
    overlap[name] = sorted(forbidden[s] for s in sequences & set(forbidden))
    id_overlap[name] = sorted({k.split("|")[0] for k in keys} & guarded_ids)
d_sequences = set(rt.prompt_sequences(inputs.d_frames))
p160 = {name: keys for name, keys in ledgers.items() if "|p160|" in name}
p160_d = {name: sorted({cr.untagged(k) for k in keys} & d_keys) for name, keys in p160.items()}
p160_dseq = {name: len(rt.executed_sequences(keys, frames_by_id, what=name) & d_sequences) for name, keys in p160.items()}
check("5.no_C_reserve_or_160M_D", all(not v for v in overlap.values()) and all(not v for v in id_overlap.values())
      and all(not v for v in p160_d.values()) and all(v == 0 for v in p160_dseq.values()) and not (d_sequences & set(forbidden))
      and all("|p70|" in n for n in retro),
      {"C frames": len(frames_c), "reserve frames": len(reserve), "guarded sequences": len(forbidden), "C/reserve hits by sequence": overlap,
       "by frame id": id_overlap, "p160 ledgers": {n: len(k) for n, k in p160.items()}, "p160 ∩ D keys": p160_d, "p160 ∩ D sequences": p160_dseq})

acc_ok = {}
for r in ("R0", "R1", "R2"):
    keys = retro[prefix + r]
    a = md["accounting"][r]
    acc_ok[r] = a == {"planned": len(keys), "executed": len(keys), "void": [], "sha256": pm.sha256_text(pm.canonical_json(sorted(keys)))}
keys = retro[prefix + "RC"]
acc_ok["RC"] = (stored_rc["accounting"] == {"planned": len(keys), "executed": len(keys), "void": [], "sha256": pm.sha256_text(pm.canonical_json(sorted(keys)))}
                and canon(rcfile["accounting"]) == canon(stored_rc["accounting"]))
check("5.accounting_exact_once", all(acc_ok.values()), {**acc_ok, "sizes": {r: len(retro[prefix + r]) for r in ("R0", "R1", "R2", "RC")}})

# ================================================================ 6. launcher records
print("\n== 6. launcher records")
r_writes = [path for _, paths in runrec_r["allowed_writes"] for path in paths]
allowed_record_names = ("retrodiction-a1.json", "md1-record.json")


def write_ok(path):
    p = Path(path)
    if str(p).startswith(str(OUT) + "/"):
        return True
    name = p.name[1:].rsplit(".", 2)[0] if p.name.startswith(".") and p.name.endswith(".part") else p.name
    return p.parent == EXP and name in allowed_record_names


check("6.retrodict_run_record", runrec_r["exit_code"] == 0 and runrec_r["phase"] == "retrodict" and runrec_r["argv"] == ["retrodict"]
      and runrec_r["model_loads"] == [[P70_ID, P70_REV]] and runrec_r["allowed_models"] == {P70_ID: P70_REV} and runrec_r["refused"] == []
      and runrec_r["torch_num_threads"] == 4 and (rt.P70.spec.model_id, rt.P70.spec.revision) == (P70_ID, P70_REV)
      and runrec_r["head"] == PC and all(write_ok(p) for p in r_writes) and record["attempts"][0]["runtime"]["torch_num_threads"] == 4,
      {"exit": runrec_r["exit_code"], "loads": runrec_r["model_loads"], "refused": runrec_r["refused"], "threads": runrec_r["torch_num_threads"],
       "n_writes": len(r_writes), "writes outside allow-list": [p for p in r_writes if not write_ok(p)],
       "started": runrec_r["started"], "finished": runrec_r["finished"]})
sentinel_text = SENTINEL.read_text(encoding="utf-8")
check("6.sentinel", sentinel_text == f"retrodict launched at {runrec_r['started']} on {PC}\n" and SENTINEL.name == f"retrodict-{PC[:12]}.sentinel",
      sentinel_text.strip())
log_r = (RDIR / "production.log").read_text(encoding="utf-8")
log_v = (VDIR / "production-md1.log").read_text(encoding="utf-8")
check("6.logs", "the retrodiction passed (L*=3, T=['L03.H04'])" in log_r and log_r.rstrip().endswith("exit 0")
      and "every MD-1 number recomputes" in log_v and log_v.rstrip().endswith("exit 0"), {"retrodict": log_r.splitlines()[-2:], "verify": log_v.splitlines()[-2:]})
import datetime  # noqa: E402

commit_time = git("show", "-s", "--format=%cI", "HEAD").stdout.decode().strip()
commit_utc = datetime.datetime.fromisoformat(commit_time).astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
check("6.timeline", runrec_r["finished"] < commit_utc < runrec_v["started"] and runrec_r["started"] < record["at"].replace("+00:00", "Z") < runrec_r["finished"],
      {"retrodict": [runrec_r["started"], runrec_r["finished"]], "f96d969 committed": commit_time, "verify": [runrec_v["started"], runrec_v["finished"]],
       "record at": record["at"]})
durable = runner.durable_records()
check("6.durable_records_no_incident", durable == ["contract-v1.json", "md1-record.json", "retrodiction-a1.json"]
      and not any(blk.get("incidents") for blk in state["phases"].values()) and not any("running" in blk for blk in state["phases"].values()),
      {"durable": durable, "phases": {ph: blk.get("status") for ph, blk in state["phases"].items()}})

RESULTS["_refused_writes_by_review_guard"] = REFUSED
(SCRATCH / "review_results.json").write_text(json.dumps(RESULTS, indent=1, default=str) + "\n", encoding="utf-8")
failed = [name for name, value in RESULTS.items() if not name.startswith("_") and not value["ok"]]
print(f"\n{len(RESULTS) - 3} checks; failed: {failed}; review-guard refusals: {REFUSED}")
