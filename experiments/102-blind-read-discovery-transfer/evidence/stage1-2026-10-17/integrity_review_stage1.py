"""Read-only integrity verification of Experiment 102's uncommitted stage-1 table (an AI review, not human validation).
Writes only to this scratch folder. No model is loaded and no forward pass runs (guarded)."""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys

SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRATCH)
import guard  # noqa: E402

guard.install()
GUARD_SELF_TEST = guard.self_test(SCRATCH)
assert all(GUARD_SELF_TEST.values()), GUARD_SELF_TEST

REPO = guard.REPO
EXP_REL = "experiments/102-blind-read-discovery-transfer"
EXP = f"{REPO}/{EXP_REL}"
OUT = f"{REPO}/outputs/experiment-102"
LOCK_COMMIT = "2c79faf3e7961b7468a9036358569e95c737b2fa"

import torch  # noqa: E402

torch.set_num_threads(4)
from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_intervention as ri  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402

spec = importlib.util.spec_from_file_location("run", f"{EXP}/run.py")
run = importlib.util.module_from_spec(spec)
sys.modules["run"] = run
spec.loader.exec_module(run)  # type: ignore[union-attr]

RESULTS: dict[str, list] = {}
INFO: dict[str, object] = {}


def check(section: str, name: str, ok: bool, evidence: object = None) -> None:
    RESULTS.setdefault(section, []).append({"check": name, "ok": bool(ok), "evidence": evidence})
    print(f"[{'PASS' if ok else 'FAIL'}] {section}: {name}" + (f" -- {evidence}" if evidence is not None else ""), flush=True)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: str) -> str:
    with open(path, "rb") as handle:
        return sha_bytes(handle.read())


def blob_sha(commit: str, rel: str) -> str | None:
    out = git("cat-file", "blob", f"{commit}:{rel}")
    return sha_bytes(out.stdout) if out.returncode == 0 else None


def tracked(rel: str) -> bool:
    return git("ls-files", "--error-unmatch", rel).returncode == 0


def clean(rel: str) -> bool:
    return git("diff", "--quiet", "HEAD", "--", rel).returncode == 0


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def canon(value: object) -> str:  # independent of pm.canonical_json (the same documented format)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


HEAD = git("rev-parse", "HEAD").stdout.decode().strip()
TABLE_PATH = f"{EXP}/stage1-table.json"
LOCK_PATH = f"{EXP}/preregistration-lock.json"
STATE_PATH = f"{OUT}/results.json"
CAPTURE_PATH = f"{OUT}/stage1/p70.pt"
EVID = f"{EXP}/evidence/stage1-2026-10-17"
RUN_RECORD_PATH = f"{EVID}/run-stage1-2026-10-17T081034.276639Z.json"

with open(TABLE_PATH, encoding="utf-8") as handle:
    TABLE_TEXT = handle.read()
table = json.loads(TABLE_TEXT)
lock = load(LOCK_PATH)
state = load(STATE_PATH)
run_record = load(RUN_RECORD_PATH)
cal = load(f"{EXP}/calibration-p70.json")
payload = load(f"{EXP}/confirmation-v1.json")
md1r = load(f"{EXP}/md1-record.json")
disc = load(f"{EXP}/discovery-160m.json")
contract = load(f"{EXP}/contract-v1.json")
m = lock["models"]["p70"]
t = table["models"]["p70"]
SHAS = {"table": sha_file(TABLE_PATH), "state": sha_file(STATE_PATH), "lock": sha_file(LOCK_PATH), "capture": sha_file(CAPTURE_PATH),
        "run_record": sha_file(RUN_RECORD_PATH), "production_log": sha_file(f"{EVID}/production.log"),
        "sentinel": sha_file(f"{EVID}/stage1-fb2d02ef1b6a.sentinel")}
INFO["shas"] = SHAS
INFO["head"] = HEAD
print("guard self-test:", GUARD_SELF_TEST)
print("sha256:", SHAS, flush=True)

# ============================================================================================================== 1
S = "1 bindings"
check(S, "table file is canonical JSON of its payload + newline", TABLE_TEXT == pm.canonical_json(table) + "\n" == canon(table) + "\n")
independent_digest = sha_bytes(canon({k: v for k, v in table.items() if k != "content_sha256"}).encode("utf-8"))
check(S, "table content digest verifies (rc.content_digest and an independent sha256 of the canonical payload)",
      rc.content_digest(table) == table["content_sha256"] == independent_digest, table["content_sha256"])
check(S, "table sha256 is the brief's fb62ab99...", SHAS["table"].startswith("fb62ab99"), SHAS["table"])
sentinel_text = open(f"{EVID}/stage1-fb2d02ef1b6a.sentinel", encoding="utf-8").read()
check(S, "protocol_commit == HEAD == launch head (run record and sentinel)",
      table["protocol_commit"] == HEAD == run_record["head"] and HEAD in sentinel_text and HEAD.startswith("fb2d02e"), HEAD)
lock_blob_commit = blob_sha(LOCK_COMMIT, f"{EXP_REL}/preregistration-lock.json")
lock_blob_head = blob_sha("HEAD", f"{EXP_REL}/preregistration-lock.json")
check(S, "lock_sha256 == sha256(committed lock at 2c79faf) == HEAD blob == working file; tracked and clean",
      table["lock_sha256"] == lock_blob_commit == lock_blob_head == SHAS["lock"] and tracked(f"{EXP_REL}/preregistration-lock.json")
      and clean(f"{EXP_REL}/preregistration-lock.json") and SHAS["lock"].startswith("f5c3d4a1"), SHAS["lock"])
check(S, "lock content digest verifies", rc.content_digest(lock) == lock["content_sha256"], lock["content_sha256"])
prereg_rel = f"{EXP_REL}/preregistration.md"
check(S, "preregistration.md tracked, clean, sha256 as reviewed at the lock (0b28b771...)",
      tracked(prereg_rel) and clean(prereg_rel) and sha_file(f"{REPO}/{prereg_rel}").startswith("0b28b771"), sha_file(f"{REPO}/{prereg_rel}"))
# _check_lock's bindings, re-implemented: each bound file's sha256, the calibration record's
bound = {name: f"{EXP_REL}/{run.FILES[name]}" for name in lock["files"]}
ok_files = all(sha_file(f"{REPO}/{rel}") == lock["files"][name] == blob_sha("HEAD", rel) and tracked(rel) and clean(rel) for name, rel in bound.items())
cal_rel = f"{EXP_REL}/{m['calibration_file']}"
ok_cal = sha_file(f"{REPO}/{cal_rel}") == m["calibration_sha256"] == blob_sha("HEAD", cal_rel) and tracked(cal_rel) and clean(cal_rel)
check(S, "every lock-bound file (confirmation, contract, md1, discovery, calibration-p70) still has its locked sha256, tracked and clean",
      ok_files and ok_cal, {**{k: v[:12] for k, v in lock["files"].items()}, "calibration": m["calibration_sha256"][:12]})
for since in (LOCK_COMMIT, lock["protocol_commit"]):
    committed = git("diff", "--no-renames", "--name-only", since, "HEAD").stdout.decode().split()
    working = git("diff", "--no-renames", "--name-only", "HEAD").stdout.decode().split()
    untracked = [line[3:] for line in git("status", "--porcelain", "--untracked-files=all").stdout.decode().splitlines()]
    changed = sorted(set(committed) | set(working) | set(untracked))
    scientific = run.scientific_changes(changed)
    own = sorted(p for p in changed if p.startswith("src/") or p == f"{EXP_REL}/run.py")
    check(S, f"no scientific path (src/, run.py) changed since {since[:7]} (committed, working tree, untracked)",
          scientific == [] and own == [], {"changed": changed})
code = {"run_py": f"{EXP_REL}/run.py", "read_transfer": "src/neural_decompiler/read_transfer.py", "launcher": f"{EXP_REL}/evidence/launch_102.py"}
code_sha = {k: (sha_file(f"{REPO}/{v}"), blob_sha("HEAD", v), blob_sha(LOCK_COMMIT, v)) for k, v in code.items()}
check(S, "run.py, read_transfer.py, launch_102.py: working == HEAD blob == lock-commit blob == run record's digests",
      all(a == b == c for a, b, c in code_sha.values()) and run_record["run_py_sha256"] == code_sha["run_py"][0]
      and run_record["read_transfer_sha256"] == code_sha["read_transfer"][0] and run_record["launcher_sha256"] == code_sha["launcher"][0],
      {k: v[0][:12] for k, v in code_sha.items()})
conf_actual = sha_file(f"{EXP}/confirmation-v1.json")
conf_named = {"file": conf_actual, "HEAD blob": blob_sha("HEAD", f"{EXP_REL}/confirmation-v1.json"), "table": table["confirmation_sha256"],
              "lock": lock["confirmation_sha256"], "lock.files": lock["files"]["confirmation"], "state": state["confirmation_sha256"],
              "calibration": cal["confirmation_sha256"], "md1": md1r.get("confirmation_sha256"), "discovery": disc.get("confirmation_sha256"),
              "contract": contract.get("confirmation_sha256")}
check(S, "confirmation sha256 identical in the file, HEAD, table, lock, state, calibration, MD-1, discovery, contract",
      len(set(conf_named.values())) == 1, conf_actual)
check(S, "table's provenance: design/plan pins = rt's; versions = lock's; configuration = lock's = state's = Runner's",
      table["design"] == rt.DESIGN == lock["design"] and table["plan"] == rt.PLAN == lock["plan"] and table["versions"] == lock["versions"]
      and canon(table["configuration"]) == canon(lock["configuration"]) == canon(state["configuration"])
      and table["experiment"] == "102" and sorted(table["models"]) == sorted(lock["models"]) == ["p70"])

# ============================================================================================================== 2
S = "2 what ran"
runner = run.Runner()
inputs = runner.inputs()
frames_c, reserve = runner.confirmation_frames(payload)
ids = [frame.frame_id for frame in frames_c]
prompts = {frame.frame_id: runner.c_prompts(frame) for frame in frames_c}
INFO["frames"] = {"first": ids[0], "last": ids[-1], "n": len(ids), "reserve": len(reserve)}
s1 = list(m["manifests"]["S1"])
s2 = list(m["manifests"]["S2"])
ledger_names = sorted(state["ledgers"])
stage1_names = [n for n in ledger_names if n.startswith("stage1|")]
check(S, "the only stage-1 ledger is stage1|p70", stage1_names == ["stage1|p70"], stage1_names)
ledger = list(state["ledgers"]["stage1|p70"])
check(S, "stage1|p70 has 144 distinct keys and sorted == the lock's S1 manifest", len(ledger) == len(set(ledger)) == 144 and sorted(ledger) == s1,
      len(ledger))
expected_order = [f"{f}|{label}|{tok}|S1:{tag}" for f in ids
                  for label, tok, tag in (("ref", 581, "REF@two"), ("two", 767, "PL@two"), ("three", 1264, "PL@three"), ("many", 1142, "PL@many"))]
check(S, "ledger == an independent string construction (36 C frames x REF@two, PL@two, PL@three, PL@many), in order", ledger == expected_order)
schedule = rt.arm_schedule(model="p70", k=1, layer=3, n_layers=6, n_heads=8, read_set=("L03.H04",), naive=m["naive"])
check(S, "schedule (rt.arm_schedule, lock naive) == the lock's schedule", [(a.tag, a.cls) for a in schedule] == [(e["tag"], e["class"]) for e in m["schedule"]],
      len(schedule))
plain_keys = runner._plain_keys(frames_c, prompts, schedule, "S1:")
s2_keys = runner._plain_keys(frames_c, prompts, schedule, "S2:") + runner._arm_keys(frames_c, prompts, schedule, "S2:")
check(S, "Runner._plain_keys(C, S1:) == ledger (order) and sorted S2 keys == the lock's S2 manifest",
      plain_keys == ledger and sorted(s2_keys) == s2, {"S2": len(s2)})
acc = t["accounting"]
s1_digest = pm.sha256_text(pm.canonical_json(sorted(ledger)))
check(S, "accounting: planned = executed = 144, void = [], sha256 == manifest S1 == sha256(sorted ledger)",
      acc["planned"] == acc["executed"] == 144 and acc["void"] == [] and acc["sha256"] == m["manifest_sha256"]["S1"] == s1_digest
      and s1_digest.startswith("d6e3e69b"), acc["sha256"])
check(S, "lock manifest_sha256 S1/S2 reproduce from the manifests",
      m["manifest_sha256"]["S1"] == pm.sha256_text(pm.canonical_json(sorted(s1))) and m["manifest_sha256"]["S2"] == pm.sha256_text(pm.canonical_json(sorted(s2))))
all_keys = {key for keys in state["ledgers"].values() for key in keys}
earlier_keys = {key for keys in inputs.executed.values() for key in keys}
tags = sorted({key.rsplit("|", 1)[1] for key in ledger})
check(S, "stage1|p70 holds only plain tags (no edited arm)", tags == ["S1:PL@many", "S1:PL@three", "S1:PL@two", "S1:REF@two"], tags)
check(S, "no S2 key (and no 'S2:'-tagged key) in any ledger (102's state ledgers and the earlier experiments' ledgers)",
      not (all_keys | earlier_keys) & set(s2) and not any("|S2:" in key for key in all_keys | earlier_keys))
check(S, "no confirm| ledger, no confirm phase, no confirm-result.json, no outputs/experiment-102/confirm/",
      not any(n.startswith("confirm|") for n in ledger_names) and "confirm" not in state["phases"]
      and not os.path.exists(f"{EXP}/confirm-result.json") and not os.path.exists(f"{OUT}/confirm"))
reserve_ids = {frame.frame_id for frame in reserve}
reserve_seq = set(rt.prompt_sequences(reserve))
c_seq = set(rt.prompt_sequences(frames_c))
executed_except_s1 = runner.g7_sequences(inputs, state, exclude=("stage1|",))
frames_plus_c = {**dict(inputs.frames_by_id), **{f.frame_id: f for f in frames_c}}
stage1_seq = rt.executed_sequences(ledger, frames_plus_c, what="stage1|p70")
try:
    executed_all = runner.g7_sequences(inputs, state)
    g7_all = "g7_sequences(inputs, state) ran"
except Exception as error:  # C's frames are in no frame source: g7 fails closed on the stage-1 ledger by design
    executed_all = executed_except_s1 | stage1_seq
    g7_all = f"g7_sequences(inputs, state) fails closed ({type(error).__name__}: {str(error)[:90]}); union computed instead"
INFO["g7_all"] = g7_all
check(S, "no reserve prompt in any ledger (token sequences over every earlier and 102 ledger; reserve frame ids by string)",
      not reserve_seq & executed_all and not any(key.split("|", 1)[0] in reserve_ids for key in all_keys | earlier_keys),
      {"reserve_sequences": len(reserve_seq), "executed_sequences": len(executed_all), "note": g7_all[:60]})
check(S, "C's prompts were executed only in stage1|p70, and stage1|p70 is exactly C's 144 sequences",
      not c_seq & executed_except_s1 and stage1_seq == c_seq and len(c_seq) == 144,
      {"executed_except_stage1": len(executed_except_s1)})
check(S, "logits_digests cover exactly the S1 keys (144 sha256 strings)",
      set(t["logits_digests"]) == set(s1) and len(t["logits_digests"]) == 144
      and all(isinstance(v, str) and len(v) == 64 for v in t["logits_digests"].values()))
# the earlier 11 ledgers are unchanged: each equals its committed record's accounting digest (void-free rounds)
expect = {f"retrodict|p70|a1|{r}": md1r["retrodiction"]["md1"]["accounting"][r] for r in ("R0", "R1", "R2")}
expect["retrodict|p70|a1|RC"] = md1r["retrodiction"]["read_check"]["accounting"]
expect.update({f"discover|p160|{r}": disc["md1"]["accounting"][r] for r in ("R0", "R1", "R2")})
expect.update({f"calibrate|p70|r1|{r}": cal["accounting"][r] for r in ("plain", "grad", "arms")})
ok_prev = all(pm.sha256_text(pm.canonical_json(sorted(state["ledgers"][n]))) == a["sha256"] and a["void"] == [] and len(state["ledgers"][n]) == a["planned"]
              for n, a in expect.items())
contract_keys = state["ledgers"].get("contract|p160|a1", [])
check(S, "the 11 earlier ledgers are unchanged: 10 equal their committed records' accounting digests; the contract's holds its 6 raw keys",
      ok_prev and len(contract_keys) == 6 and all("|raw|" in k and k.endswith("|CONTRACT") for k in contract_keys)
      and sorted(ledger_names) == sorted([*expect, "contract|p160|a1", "stage1|p70"]), ledger_names)
# the state before stage 1 (sha256 e1509b38... at the lock review) is the current state minus stage 1's additions
prev = json.loads(json.dumps(state))
prev.pop("state_sha256")
del prev["ledgers"]["stage1|p70"]
del prev["phases"]["stage1"]
prev_text = canon({**prev, "state_sha256": sha_bytes(canon(prev).encode("utf-8"))}) + "\n"
check(S, "state minus {ledger stage1|p70, phases.stage1} reproduces the lock-time state byte for byte (sha256 e1509b38...)",
      sha_bytes(prev_text.encode("utf-8")).startswith("e1509b38cbc5be8c"), sha_bytes(prev_text.encode("utf-8")))

# ============================================================================================================== 3
S = "3 precondition"
shifts = t["shifts"]
check(S, "shifts cover exactly C's 36 frames, each with c for ref, two, three, many",
      list(shifts) == ids and all(sorted(shifts[f]["c"]) == ["many", "ref", "three", "two"] for f in ids))
check(S, "full_<cue> == c[cue] - c[ref] exactly, every frame and cue",
      all(shifts[f][f"full_{cue}"] == shifts[f]["c"][cue] - shifts[f]["c"]["ref"] for f in ids for cue in ("two", "three", "many")))
count = sum(1 for f in ids if shifts[f]["full_two"] <= -1.0)
count_md1 = sum(1 for f in ids if not md1.weak(shifts[f]["full_two"]))
full_two = [shifts[f]["full_two"] for f in ids]
INFO["full_two"] = {"min": min(full_two), "max": max(full_two), "median": ri.median(full_two)}
weak_strata = {cue: sum(1 for f in ids if md1.weak(shifts[f][f"full_{cue}"])) for cue in ("two", "three", "many")}
INFO["weak_by_cue"] = weak_strata
check(S, "recomputed count (full_two <= -1 nat; = not md1.weak) == table count; threshold == lock 30 == rt.PRECONDITION; met",
      count == count_md1 == t["precondition"]["count"] == 36 and t["precondition"]["threshold"] == lock["precondition"] == rt.PRECONDITION == 30
      and t["precondition"]["met"] is True and (count >= 30),
      {"count": count, "full_two_max": max(full_two), "full_two_min": min(full_two)})

# ============================================================================================================== 4
S = "4 PT"
captures = torch.load(CAPTURE_PATH, weights_only=True)
check(S, "capture file: C's 36 frames in order, each with ref/two/three/many",
      list(captures) == ids and all(sorted(captures[f]) == ["many", "ref", "three", "two"] for f in ids))
sites_ok = all(set(captures[frame.frame_id][label]) == {f"{k}@{p}" for k, p in rt.plain_capture_sites(frame, n_layers=6, n_heads=8, layer=3)}
               for frame in frames_c for label in ("ref", "two", "three", "many"))
check(S, "every capture is exactly a plain run's capture set (rt.plain_capture_sites at L*=3), float32, finite",
      sites_ok and all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for f in ids for lab in captures[f] for v in captures[f][lab].values()))
emb = {lab: [captures[f.frame_id][lab][f"RESID_PRE.L0@{f.p_c}"] for f in frames_c] for lab in ("ref", "two", "three", "many")}
same_cue = all(torch.equal(v, emb[lab][0]) for lab in emb for v in emb[lab])
distinct = len({emb[lab][0].numpy().tobytes() for lab in emb}) == 4
pre_identical = all(torch.equal(captures[f.frame_id][lab][f"RESID_PRE.L3@{k}"], captures[f.frame_id]["ref"][f"RESID_PRE.L3@{k}"])
                    for f in frames_c for lab in ("two", "three", "many") for k in range(f.p_c))
pt_identical = all(torch.equal(captures[f.frame_id][lab][f"RESID_PRE.L0@{f.p_t}"], captures[f.frame_id]["ref"][f"RESID_PRE.L0@{f.p_t}"])
                   for f in frames_c for lab in ("two", "three", "many"))
check(S, "captures are the four cue prompts of each frame: the cue embedding (L0@p_c) is one vector per label across 36 frames, "
         "4 distinct labels; L0@p_t and L3 before p_c identical across a frame's prompts", same_cue and distinct and pre_identical and pt_identical)
# frozen quantities from the lock (and the calibration record the runner read)
check(S, "lock's reads/calibration/pooled == calibration record's (the runner reads the record)",
      canon(m["reads"]) == canon(cal["reads"]) and canon(m["calibration"]) == canon(cal["calibration"]) and canon(m["pooled"]) == canon(cal["pooled"]))
primary = m["reads"]["primary"]
w_c = torch.tensor(primary["covectors"][0], dtype=torch.float64)
d_t = torch.tensor(primary["write_axes"][0], dtype=torch.float64)
check(S, "primary read = C004's variable: w_c and d_T at 101's digests; layer 3; T = [L03.H04]; k = 1",
      rc.tensor_digest(w_c) == primary["covector_digests"][0] == rt.W_C_101_SHA256 and rc.tensor_digest(d_t) == rt.D_T_101_SHA256
      and m["reads"]["layer"] == 3 and m["reads"]["read_set"] == ["L03.H04"] and m["reads"]["k"] == 1)
dirs = {}
for name in ("MD", "GRAD"):
    entry = cal["directions"][name]
    vec = torch.tensor(entry["vector"], dtype=torch.float64)
    dirs[name] = vec
    check(S, f"{name} direction reproduces its digest == lock direction_digests[{name}]",
          rc.tensor_digest(vec) == entry["sha256"] == m["direction_digests"][name], entry["sha256"][:12])
calj = m["calibration"]
rem_ladders = [[(float(a), float(b)) for a, b in pts] for pts in calj["removal_ladders"]]
ins_ladders = [[(float(a), float(b)) for a, b in pts] for pts in calj["install_ladders"]]
off_rem, off_ins = float(calj["off_median_rem"]), float(calj["off_median_ins"])
RUNGS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0)
check(S, "D ladders: 36 per side (no weak D frame), rungs -1,-0.5,0,0.25,0.5,0.75,1 with F(0) = 1 (removal) / 0 (installation)",
      len(rem_ladders) == len(ins_ladders) == 36 and calj["weak_frames"] == []
      and all(tuple(r for r, _ in pts) == RUNGS for pts in rem_ladders + ins_ladders)
      and all(dict(pts)[0.0] == 1.0 for pts in rem_ladders) and all(dict(pts)[0.0] == 0.0 for pts in ins_ladders))


def my_median(values):
    v = sorted(float(x) for x in values)
    n = len(v)
    if n == 0:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def my_pooled(ladders):
    return [(r, my_median([dict(pts)[r] for pts in ladders])) for r in RUNGS]


def my_interp(points, rho):
    if not math.isfinite(rho):
        return math.nan
    lo, hi = points[0][0], points[-1][0]
    if lo - 1e-9 <= rho < lo:
        rho = lo
    elif hi < rho <= hi + 1e-9:
        rho = hi
    if rho < lo or rho > hi:
        return math.nan
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= rho <= x1:
            return y0 + (y1 - y0) * (rho - x0) / (x1 - x0)
    return math.nan


def my_tau(ladders, rho):
    errors = []
    for i, pts in enumerate(ladders):
        others = [o for j, o in enumerate(ladders) if j != i]
        errors.append(abs(my_interp(pts, rho) - my_interp(my_pooled(others), rho)))
    kept = sorted(e for e in errors if math.isfinite(e))
    rank = math.ceil(0.9 * len(kept))  # nearest rank: 33 of 36
    return max(0.02, kept[rank - 1])


pooled_rem, pooled_ins = my_pooled(rem_ladders), my_pooled(ins_ladders)
check(S, "pooled curves recompute (independent per-rung medians of D's ladders) == lock's pooled, exactly",
      [list(p) for p in pooled_rem] == m["pooled"]["removal"] and [list(p) for p in pooled_ins] == m["pooled"]["installation"])
# D's OFF medians, recomputed from the calibration measurement file (extra; the lock binds the values)
try:
    calib_pt = torch.load(f"{OUT}/calibrate/calibrate-p70-r1.pt", weights_only=True)
    fr = calib_pt["fractions"]
    d_ids = [f.frame_id for f in inputs.d_frames]
    off_rem_re = my_median([fr[f]["NEC-OFF@two"] - 1.0 for f in d_ids])
    off_ins_re = my_median([fr[f]["SUF-OFF@two"] for f in d_ids])
    rem_re = [[(r, 1.0 if n is None else float(fr[f][f"{n}@two"])) for n, r in rt.REMOVAL_RUNGS] for f in d_ids]
    ins_re = [[(r, 0.0 if n is None else float(fr[f][f"{n}@two"])) for n, r in rt.INSTALL_RUNGS] for f in d_ids]
    check(S, "extra: D's OFF medians and ladders recompute from calibrate-p70-r1.pt's fractions == lock's",
          abs(off_rem_re - off_rem) < 1e-15 and abs(off_ins_re - off_ins) < 1e-15 and rem_re == rem_ladders and ins_re == ins_ladders,
          {"off_rem": off_rem, "off_ins": off_ins})
except Exception as error:  # noqa: BLE001
    INFO["calib_pt_error"] = f"{type(error).__name__}: {error}"
    print("calibrate .pt not readable with weights_only:", INFO["calib_pt_error"])

# ---- the per-frame recomputation, independent of rt's geometry
pt = t["pt"]
check(S, "PT table has exactly the 8 predicted arms (NEC/SUF x READ, DX, MD, GRAD), 36 rows each in C order, no None/non-finite",
      sorted(pt) == sorted(rt.PT_ARMS) and all([row["frame"] for row in pt[a]] == ids for a in pt)
      and all(isinstance(row[k], (int, float)) and not isinstance(row[k], bool) and math.isfinite(row[k]) for a in pt for row in pt[a]
              for k in ("rho", "lambda", "prediction", "tau"))
      and all(set(row) == {"frame", "rho", "lambda", "prediction", "tau", "informative"} for a in pt for row in pt[a]))
mine: dict[str, list[dict]] = {a: [] for a in rt.PT_ARMS}
geom = {}
for frame in frames_c:
    f = frame.frame_id
    x_ref = captures[f]["ref"][f"RESID_PRE.L3@{frame.p_c}"].double().reshape(-1)
    x_two = captures[f]["two"][f"RESID_PRE.L3@{frame.p_c}"].double().reshape(-1)
    dx = x_two - x_ref
    cdx = dx - dx.mean()
    w = w_c
    R = (float(cdx @ w) / float(w @ w)) * w
    s = float(torch.linalg.vector_norm(R))
    off = cdx - R
    u_off = off / float(torch.linalg.vector_norm(off))
    dr = float(dx @ w)
    dx_hat = cdx / float(torch.linalg.vector_norm(cdx))
    geom[f] = {"dr": dr, "s": s}
    for name in rt.PT_ARMS:
        removal = name.startswith("NEC-")
        if name.endswith("READ"):
            rho, lam = 1.0, 0.0
        else:
            u = dx_hat if name.endswith("DX") else dirs[name.split("-", 1)[1]]
            e = (-1.0 if removal else 1.0) * s * u
            moved = float(e @ w)
            rho = (-moved if removal else moved) / dr
            lam = float(u @ u_off)
        pooled = pooled_rem if removal else pooled_ins
        pred = my_interp(pooled, rho) + lam * (off_rem if removal else off_ins)
        tau = my_tau(rem_ladders if removal else ins_ladders, rho)
        mine[name].append({"frame": f, "rho": rho, "lambda": lam, "prediction": pred, "tau": tau})
INFO["dr_min"] = min(g["dr"] for g in geom.values())
diffs = {}
for name in rt.PT_ARMS:
    diffs[name] = {k: max(abs(a[k] - b[k]) for a, b in zip(mine[name], pt[name])) for k in ("rho", "lambda", "prediction", "tau")}
worst = max(v for d in diffs.values() for v in d.values())
INFO["independent_max_abs_diff"] = diffs
check(S, "independent recomputation (own geometry, interpolation, medians, nearest rank) of rho, lambda, prediction, tau: max |diff| <= 1e-12",
      worst <= 1e-12, f"max |diff| = {worst:.3e}")
# prediction from the table's own stored rho and lambda, and tau from the stored rho (no geometry at all)
d2 = 0.0
for name in rt.PT_ARMS:
    removal = name.startswith("NEC-")
    for row in pt[name]:
        p = my_interp(pooled_rem if removal else pooled_ins, row["rho"]) + row["lambda"] * (off_rem if removal else off_ins)
        d2 = max(d2, abs(p - row["prediction"]), abs(my_tau(rem_ladders if removal else ins_ladders, row["rho"]) - row["tau"]))
check(S, "prediction and tau from the table's own stored rho/lambda and the lock's frozen quantities: max |diff| <= 1e-15", d2 <= 1e-15, f"{d2:.3e}")
# ---- the same code path as _pt_table (rt), bit for bit
cal_obj = rt.Calibration(tuple(tuple((float(a), float(b)) for a, b in pts) for pts in cal["calibration"]["removal_ladders"]),
                         tuple(tuple((float(a), float(b)) for a, b in pts) for pts in cal["calibration"]["install_ladders"]),
                         cal["calibration"]["margins"], float(cal["calibration"]["off_median_rem"]), float(cal["calibration"]["off_median_ins"]),
                         tuple(cal["calibration"]["weak_frames"]))
reads = rt.ModelReads("p70", 3, ("L03.H04",), rt.space_from_json(m["reads"]["primary"]), rt.space_from_json(m["reads"]["held_out"]),
                      rt.space_from_json(m["reads"]["positive_control"]), m["reads"]["primary_source"])
fd = rt.FrozenDirections({n: torch.tensor(e["vector"], dtype=torch.float64) for n, e in cal["directions"].items()},
                         {n: torch.tensor(e["vector"], dtype=torch.float64) for n, e in cal["covectors"].items()},
                         {n: (int(e["layer"]), torch.tensor(e["vector"], dtype=torch.float64)) for n, e in cal["naive_reads"].items()})
same: dict[str, list[dict]] = {a: [] for a in rt.PT_ARMS}
for frame in frames_c:
    stp = rt.PlainState(frame, captures[frame.frame_id])
    pair = rt.pair_geometry(stp.vector("ref", "RESID_PRE.L3", "p_c"), stp.vector("two", "RESID_PRE.L3", "p_c"), reads.primary)
    for name in rt.PT_ARMS:
        if name.endswith("READ"):
            same[name].append({"frame": frame.frame_id, **rt.pt_prediction(cal_obj, arm=name, rho=1.0, lam=0.0)})
            continue
        plan = rt.arm_edit(rt.Arm(name, "two", rt.definition_of(name)), stp, reads, fd, model_tag="p70")
        rho = rt.realized_rho(plan.edit, pair.dr, removal=name.startswith("NEC-"), w_c=reads.primary.w_c)
        lam = rt.off_read_coefficient(plan.direction, pair)
        same[name].append({"frame": frame.frame_id, **rt.pt_prediction(cal_obj, arm=name, rho=rho, lam=lam)})
for name in ("NEC-DX", "SUF-DX"):
    med = run._median([row["tau"] for row in same[name]])
    for row in same[name]:
        row["informative"] = (med or math.inf) <= rt.TAU_CAP
check(S, "the runner's own code path (rt.pair_geometry/arm_edit/realized_rho/off_read_coefficient/pt_prediction + DX override) "
         "on the saved captures reproduces the table bit for bit", canon(run.normalized(same)) == canon(pt))
# ---- READ's rho, informativeness
check(S, "READ rows: rho exactly 1.0 (float) and lambda exactly 0.0 in all 72 rows",
      all(type(row["rho"]) is float and row["rho"] == 1.0 and row["lambda"] == 0.0 for a in ("NEC-READ", "SUF-READ") for row in pt[a]))
read_pred = {a: sorted({row["prediction"] for row in pt[a]}) for a in ("NEC-READ", "SUF-READ")}
read_gap = {"NEC-READ": read_pred["NEC-READ"][0] - m["pooled"]["removal"][-1][1], "SUF-READ": read_pred["SUF-READ"][0] - m["pooled"]["installation"][-1][1]}
INFO["read_prediction_minus_pooled_endpoint"] = read_gap
check(S, "READ's prediction is one number per side, the pooled curve at rho = 1 (within 1e-15: the interpolation formula's rounding)",
      all(len(v) == 1 for v in read_pred.values()) and all(abs(v) <= 1e-15 for v in read_gap.values()), read_gap)
summary = {}
ok_inf = True
for name in rt.PT_ARMS:
    taus = [row["tau"] for row in pt[name]]
    med_tau = my_median(taus)
    arm_inf = med_tau <= 0.20
    flags = {row["informative"] for row in pt[name]}
    rhos = [row["rho"] for row in pt[name]]
    summary[name] = {"median_tau": med_tau, "tau_range": [min(taus), max(taus)], "rho_range": [min(rhos), max(rhos)], "informative": sorted(flags),
                     "lambda_range": [min(r["lambda"] for r in pt[name]), max(r["lambda"] for r in pt[name])]}
    ok_inf = ok_inf and flags == {arm_inf} and (name.endswith("DX") or all((tau <= 0.20) == arm_inf for tau in taus))
INFO["pt_summary"] = summary
check(S, "informative from tau alone: every row's flag == (median over C of tau(rho_f) <= 0.20) for its arm; per-frame tau agrees for non-DX arms",
      ok_inf, {k: (round(v["median_tau"], 4), v["informative"]) for k, v in summary.items()})
const = {name: max(r["rho"] for r in pt[name]) - min(r["rho"] for r in pt[name]) for name in ("NEC-MD", "SUF-MD", "NEC-GRAD", "SUF-GRAD")}
check(S, "MD and GRAD: rho constant across C (frame-specific through lambda only, design 8.4); dr > 0 in every C frame",
      all(v <= 1e-12 for v in const.values()) and INFO["dr_min"] > 0, {"rho_spread": const, "dr_min": INFO["dr_min"]})
dxl = max(abs(r["lambda"] - math.sqrt(1.0 - r["rho"] ** 2)) for a in ("NEC-DX", "SUF-DX") for r in pt[a])
check(S, "DX: lambda == sqrt(1 - rho^2) (design 5) within 1e-12; NEC and SUF share rho and lambda per frame",
      dxl <= 1e-12 and all(a["rho"] == b["rho"] and a["lambda"] == b["lambda"] for a, b in zip(pt["NEC-DX"], pt["SUF-DX"])), f"{dxl:.2e}")

# ============================================================================================================== 5
S = "5 the run"
check(S, "run record: phase stage1, argv [stage1], exit 0, refused [], started/finished 08:10:34-08:11:17Z",
      run_record["phase"] == "stage1" and run_record["argv"] == ["stage1"] and run_record["exit_code"] == 0 and run_record["refused"] == []
      and run_record["started"].startswith("2026-10-17T08:10:34") and run_record["finished"].startswith("2026-10-17T08:11:17"))
check(S, "model_loads == only EleutherAI/pythia-70m-deduped @ e93a9faa... (= rt.P70's pin)",
      run_record["model_loads"] == [["EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"]]
      and rt.P70.spec.model_id == "EleutherAI/pythia-70m-deduped" and rt.P70.spec.revision == "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
      run_record["model_loads"])
writes = [p for _, paths in run_record["allowed_writes"] for p in paths]
allowed = all(p.startswith(OUT + "/") or p == TABLE_PATH or (os.path.dirname(p) == EXP and os.path.basename(p).startswith(".stage1-table.json.")
                                                              and p.endswith(".part")) for p in writes)
events = sorted({e for e, _ in run_record["allowed_writes"]})
check(S, "allowed_writes: only outputs/experiment-102/ (.run.lock, results.json x3, stage1/p70.pt) and stage1-table.json via its .part",
      allowed and events == ["open", "os.rename"] and sum(1 for p in writes if p == TABLE_PATH) == 1, {"entries": len(run_record["allowed_writes"])})
leftover = glob.glob(f"{OUT}/**/.*.part", recursive=True) + glob.glob(f"{EXP}/.*.part") + glob.glob(f"{EXP}/incident-*.json")
check(S, "no leftover .part file and no incident file", leftover == [], leftover)
log = open(f"{EVID}/production.log", encoding="utf-8").read().splitlines()
check(S, "production.log ends with the completion line and exit 0", log[-2:] == ["stage 1 complete; wrote stage1-table.json; THE USER COMMITS IT before confirm", "exit 0"])
porcelain = git("status", "--porcelain", "--ignored", "--untracked-files=all").stdout.decode().splitlines()
untracked = sorted(line[3:] for line in porcelain if line.startswith("?? "))
other = sorted(line for line in porcelain if not line.startswith(("?? ", "!! ")))
check(S, "git: no tracked change; untracked = the table and the 3 evidence files only",
      other == [] and untracked == sorted([f"{EXP_REL}/stage1-table.json", f"{EXP_REL}/evidence/stage1-2026-10-17/production.log",
                                           f"{EXP_REL}/evidence/stage1-2026-10-17/run-stage1-2026-10-17T081034.276639Z.json",
                                           f"{EXP_REL}/evidence/stage1-2026-10-17/stage1-fb2d02ef1b6a.sentinel"]), untracked)
ignored = sorted(line[3:] for line in porcelain if line.startswith("!! ") and (line[3:].startswith("outputs/experiment-102") or line[3:].startswith(EXP_REL)))
prior_ignored = sorted(line[3:].strip() for line in open(f"{SCRATCH}/../exp102-integrity-lock/snapshot_before.txt", encoding="utf-8")
                       if line.startswith("!! ") and (line[3:].startswith("outputs/experiment-102") or line[3:].startswith(EXP_REL)))
check(S, "ignored files under outputs/experiment-102 and the experiment folder: the lock review's set plus stage1/p70.pt only",
      sorted(set(ignored) - set(prior_ignored)) == ["outputs/experiment-102/stage1/p70.pt"] and set(prior_ignored) <= set(ignored),
      sorted(set(ignored) - set(prior_ignored)))
st = state["phases"]["stage1"]
state_digest_ok = state["state_sha256"] == sha_bytes(canon({k: v for k, v in state.items() if k != "state_sha256"}).encode("utf-8"))
check(S, "state: digest verifies; stage1 block == {status complete, commit == table's protocol_commit}; no running mark or incident",
      state_digest_ok and st == {"status": "complete", "commit": table["protocol_commit"]}
      and not any("running" in block for block in state["phases"].values() if isinstance(block, dict)), st)
mt = {p: os.stat(p).st_mtime for p in (CAPTURE_PATH, STATE_PATH, TABLE_PATH)}
INFO["mtimes"] = mt
check(S, "table 'at' (08:10:55Z) and the capture/state/table mtimes lie in the run window",
      "2026-10-17T08:10:34" <= table["at"] <= "2026-10-17T08:11:17+00:00" and all(1792224634 <= v <= 1792224678 for v in mt.values()),
      {"at": table["at"], "run": table["run"]})
check(S, "table runtime == calibration's runtime == 020's reference (minus seeds); 4 threads",
      t["runtime"] == cal["runtime"] and t["runtime"] == {k: v for k, v in inputs.runtime_reference["runtime"].items() if k not in ("seed", "control_seed")}
      and t["runtime"]["torch_num_threads"] == 4, t["runtime"])
snap = rt.snapshot_directory(rt.P70)
snap_ok = {name: sha_file(str(snap / name)) == digest for name, digest in rt.SNAPSHOT_SHA256["p70"].items()}
check(S, "the 70M snapshot's files re-hash to their pins (read only; no load)", all(snap_ok.values()) and str(snap).endswith(rt.P70.spec.revision), snap_ok)

# ============================================================================================================== out
print("guard audit:", guard.AUDIT)
total = sum(len(v) for v in RESULTS.values())
failed = [(s, c["check"]) for s, checks in RESULTS.items() for c in checks if not c["ok"]]
print(f"\nTOTAL {total} checks, {len(failed)} failed: {failed}")
with open(os.path.join(SCRATCH, "verify_results.json"), "w", encoding="utf-8") as handle:
    json.dump({"results": RESULTS, "info": INFO, "guard": {"self_test": GUARD_SELF_TEST, "audit": guard.AUDIT}}, handle, indent=1, default=str)
