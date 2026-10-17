"""Read-only integrity verification of Experiment 102's uncommitted preregistration lock (an AI review, not human
validation). Writes only to this scratch folder."""
from __future__ import annotations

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

REPO = guard.REPO
EXP_REL = "experiments/102-blind-read-discovery-transfer"
EXP = f"{REPO}/{EXP_REL}"

import torch  # noqa: E402

from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_intervention as ri  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402
from neural_decompiler import readout_decompilation as rd  # noqa: E402

spec = importlib.util.spec_from_file_location("run", f"{EXP}/run.py")
run = importlib.util.module_from_spec(spec)
sys.modules["run"] = run
spec.loader.exec_module(run)  # type: ignore[union-attr]

RESULTS: dict[str, list] = {}


def check(section: str, name: str, ok: bool, evidence: object = None) -> None:
    RESULTS.setdefault(section, []).append({"check": name, "ok": bool(ok), "evidence": evidence})
    print(f"[{'PASS' if ok else 'FAIL'}] {section}: {name}" + (f" -- {evidence}" if evidence is not None else ""))


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: str) -> str:
    with open(path, "rb") as handle:
        return sha_bytes(handle.read())


def head_blob_sha(rel: str) -> str | None:
    out = git("cat-file", "blob", f"HEAD:{rel}")
    return sha_bytes(out.stdout) if out.returncode == 0 else None


def tracked(rel: str) -> bool:
    return git("ls-files", "--error-unmatch", rel).returncode == 0


def clean(rel: str) -> bool:
    return git("diff", "--quiet", "HEAD", "--", rel).returncode == 0


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def canon(value: object) -> str:
    return pm.canonical_json(value)


HEAD = git("rev-parse", "HEAD").stdout.decode().strip()
LOCK_PATH = f"{EXP}/preregistration-lock.json"
PREREG_PATH = f"{EXP}/preregistration.md"
STATE_PATH = f"{REPO}/outputs/experiment-102/results.json"
RUN_RECORD_PATH = f"{EXP}/evidence/lock-2026-10-17/run-lock-2026-10-17T075303.973372Z.json"

with open(LOCK_PATH, encoding="utf-8") as handle:
    LOCK_TEXT = handle.read()
lock = json.loads(LOCK_TEXT)
state = load(STATE_PATH)
run_record = load(RUN_RECORD_PATH)
FILES = {name: f"{EXP_REL}/{run.FILES[name]}" for name in ("confirmation", "contract", "md1", "discovery")}
cal_rel = f"{EXP_REL}/calibration-p70.json"
cal = load(f"{REPO}/{cal_rel}")
md1r = load(f"{REPO}/{FILES['md1']}")
disc = load(f"{REPO}/{FILES['discovery']}")
contract = load(f"{REPO}/{FILES['contract']}")
payload = load(f"{REPO}/{FILES['confirmation']}")
m = lock["models"]["p70"]
print("guard self-test:", GUARD_SELF_TEST)
SHAS = {"lock": sha_file(LOCK_PATH), "preregistration": sha_file(PREREG_PATH), "state": sha_file(STATE_PATH)}
print("uncommitted sha256:", SHAS)

# ---------------------------------------------------------------------------------------------------------------- 1
S = "1 bindings"
check(S, "lock file is canonical JSON of its payload + newline", LOCK_TEXT == pm.canonical_json(lock) + "\n")
check(S, "lock content digest verifies", rc.content_digest(lock) == lock["content_sha256"], lock["content_sha256"])
check(S, "protocol_commit == HEAD == launch head", lock["protocol_commit"] == HEAD == run_record["head"], HEAD)
untracked_lock = not tracked(f"{EXP_REL}/preregistration-lock.json") and not tracked(f"{EXP_REL}/preregistration.md")
check(S, "lock and preregistration are uncommitted (untracked) candidates", untracked_lock)
committed_shas = {}
for name, rel in {**FILES, "calibration": cal_rel}.items():
    work, blob = sha_file(f"{REPO}/{rel}"), head_blob_sha(rel)
    committed_shas[name] = blob
    bound = lock["files"].get(name) if name != "calibration" else m["calibration_sha256"]
    check(S, f"{name}: bound sha256 == working file == HEAD blob; tracked; clean",
          bound == work == blob and tracked(rel) and clean(rel), f"{rel} {blob}")
check(S, "lock binds exactly the four phase files", sorted(lock["files"]) == ["confirmation", "contract", "discovery", "md1"], sorted(lock["files"]))
check(S, "calibration_file names the committed latest record", m["calibration_file"] == "calibration-p70.json"
      == state["phases"]["calibrate"]["models"]["p70"]["file"] and not os.path.exists(f"{EXP}/calibration-p70-r2.json"))
for name, record in (("calibration", cal), ("md1", md1r), ("discovery", disc), ("contract", contract), ("confirmation", payload)):
    check(S, f"{name}: content digest verifies", rc.content_digest(record) == record["content_sha256"])
conf_sha = committed_shas["confirmation"]
check(S, "confirmation sha256 agrees everywhere (lock, state, calibration, md1, discovery, contract)",
      lock["confirmation_sha256"] == state["confirmation_sha256"] == cal["confirmation_sha256"] == md1r["confirmation_sha256"]
      == disc["confirmation_sha256"] == contract["confirmation_sha256"] == conf_sha, conf_sha)
check(S, "cross-digests: calibration -> md1, discovery; discovery -> md1, contract",
      cal["md1_record_sha256"] == committed_shas["md1"] == disc["md1_record_sha256"] and cal["discovery_sha256"] == committed_shas["discovery"]
      and disc["contract_sha256"] == committed_shas["contract"])
cal_commit = cal["protocol_commit"]
ancestor = git("merge-base", "--is-ancestor", cal_commit, "HEAD").returncode == 0
since = sorted({line for line in git("diff", "--no-renames", "--name-only", cal_commit, "HEAD").stdout.decode().splitlines() if line}
               | {line for line in git("diff", "--no-renames", "--name-only", "HEAD").stdout.decode().splitlines() if line})
porcelain = [entry[3:] for entry in git("status", "--porcelain", "-z", "--untracked-files=all").stdout.decode().split("\0") if len(entry) > 3]
scientific = run.scientific_changes(since + porcelain)
check(S, "no scientific path changed since the calibration's commit (committed, working or untracked)", ancestor and scientific == [],
      {"calibration_commit": cal_commit, "changed_since": since, "uncommitted": porcelain, "scientific": scientific})
runner_changed = run._git_changed_paths(cal_commit)
check(S, "the runner's own scientific-path view agrees (run.scientific_changes of _git_uncommitted and _git_changed_paths)",
      run.scientific_changes(run._git_uncommitted()) == [] and runner_changed is not None and run.scientific_changes(runner_changed) == [],
      runner_changed)
check(S, "stopped is empty", lock["stopped"] == {}, lock["stopped"])
check(S, "discovery block = committed record's status and stop; record consistent",
      lock["discovery"] == {"status": disc["status"], "stop": disc.get("stop")} == {"status": "stop", "stop": "CONSUMPTION_NOT_CONCENTRATED"}
      and run.Runner._discovery_consistent(disc) and disc["md1"]["found"] is False, lock["discovery"])
check(S, "models == ['p70'] only (160M absent, O3)", list(lock["models"]) == ["p70"] and list(state["phases"]["calibrate"]["models"]) == ["p70"])
R = run.Runner()
durable = R.durable_records()
check(S, "durable records: one calibration, no stage-1/confirm/incident record", durable == sorted(
    ["calibration-p70.json", "contract-v1.json", "discovery-160m.json", "md1-record.json", "preregistration-lock.json", "retrodiction-a1.json"]), durable)
check(S, "lock design/plan pins equal rt.DESIGN/rt.PLAN; configuration is production",
      lock["design"] == rt.DESIGN and lock["plan"] == rt.PLAN and canon(lock["configuration"]) == canon(R.configuration_record()))

# ---------------------------------------------------------------------------------------------------------------- 2
S = "2 model block"
inputs = R.inputs()
print("inputs loaded; ledgers authenticated:", inputs.digests)
lock011_path = f"{REPO}/{rd.EXPERIMENT_011_LOCK_PATH}"
lock011_file = load(lock011_path)
check(S, "011's lock is the pinned one (its content digest == LOCK_011_SHA256 == rc.LOCK_DIGESTS['lock_011']); committed",
      inputs.lock_011["content_sha256"] == rc.content_digest(lock011_file) == lock011_file["content_sha256"] == rt.LOCK_011_SHA256
      == rc.LOCK_DIGESTS["lock_011"] and tracked(rd.EXPERIMENT_011_LOCK_PATH) and clean(rd.EXPERIMENT_011_LOCK_PATH),
      {"path": rd.EXPERIMENT_011_LOCK_PATH, "content_sha256": lock011_file["content_sha256"], "file_sha256": sha_file(lock011_path)})
primary_011 = rt.space_from_lock_011(inputs.lock_011)
reads = m["reads"]
retro_read = md1r["retrodiction"]["md1"]["read"]
check(S, "reads: layer 3, T = ['L03.H04'], k = 1, primary_source lock_011",
      reads["layer"] == 3 and reads["read_set"] == ["L03.H04"] and reads["k"] == 1 and reads["primary_source"] == "lock_011"
      and retro_read["layer"] == 3 and retro_read["read_set"] == ["L03.H04"] and md1r["retrodiction"]["md1"]["layer"] == 3)
check(S, "primary read == 011's locked read (space_to_json(space_from_lock_011)), w_c and d_T at 101's digests",
      canon(reads["primary"]) == canon(rt.space_to_json(primary_011)) and reads["primary"]["covector_digests"] == [rt.W_C_101_SHA256]
      and reads["primary"]["write_axis_digests"] == [rt.D_T_101_SHA256], reads["primary"]["basis_digest"])
check(S, "held-out read == MD-1 record's held_out (digests too)", canon(reads["held_out"]) == canon(retro_read["held_out"]),
      reads["held_out"]["basis_digest"])
check(S, "positive control == MD-1 record's 70M read (space)", canon(reads["positive_control"]) == canon(retro_read["space"]),
      reads["positive_control"]["basis_digest"])
spaces = {name: rt.space_from_json(reads[name]) for name in ("primary", "held_out", "positive_control")}
check(S, "every read space reproduces its digests", True, {name: reads[name]["basis_digest"][:12] for name in spaces})
check(S, "MD-1 retrodiction passed (record verdict)", bool(md1r["retrodiction"]["verdict"]["passes"]))
check(S, "reads == calibration's reads", canon(reads) == canon(cal["reads"]))
check(S, "naive == calibration's == MD-1 record's naive", canon(m["naive"]) == canon(cal["naive"]) == canon(md1r["retrodiction"]["md1"]["naive"]), m["naive"])
expected_dirs = {name: entry["sha256"] for name, entry in cal["directions"].items()}
check(S, "direction_digests == calibration's direction digests", m["direction_digests"] == expected_dirs, sorted(m["direction_digests"]))
recomputed_ok = all(rc.tensor_digest(torch.tensor(entry["vector"], dtype=torch.float64)) == entry["sha256"]
                    for group in ("directions", "covectors", "naive_reads") for entry in cal[group].values())
check(S, "every calibration direction, covector and naive read reproduces its digest", recomputed_ok,
      {"directions": len(cal["directions"]), "covectors": sorted(cal["covectors"]), "naive_reads": sorted(cal["naive_reads"])})
check(S, "direction_digests omit covectors (WS-*) and naive reads (bound via calibration_sha256 only)",
      not (set(cal["covectors"]) | set(cal["naive_reads"])) & set(m["direction_digests"]), "informational")
margins = cal["calibration"]["margins"]
eps_rem, eps_ins = max(0.05, margins["e90_rem"] / 4), max(0.05, margins["e90_ins"] / 4)
check(S, "margins == max(0.05, e90/4) from the calibration's e90 values",
      eps_rem == margins["epsilon_rem"] and eps_ins == margins["epsilon_ins"]
      and margins["informative_rem"] == (margins["e90_rem"] / 4 <= 0.10) and margins["informative_ins"] == (margins["e90_ins"] / 4 <= 0.10),
      {"e90_rem": margins["e90_rem"], "eps_rem": eps_rem, "e90_ins": margins["e90_ins"], "eps_ins": eps_ins})
rem_ladders = tuple(tuple((float(a), float(b)) for a, b in pts) for pts in cal["calibration"]["removal_ladders"])
ins_ladders = tuple(tuple((float(a), float(b)) for a, b in pts) for pts in cal["calibration"]["install_ladders"])


def e90(ladders: tuple) -> float:
    errors = sorted(abs(dict(p)[0.5] - 0.5 * (dict(p)[0.25] + dict(p)[0.75])) for p in ladders)
    return errors[math.ceil(0.9 * len(errors)) - 1]


check(S, "e90 recomputed from the stored D ladders (nearest rank 33 of 36) and rt.ps_margins agree",
      e90(rem_ladders) == margins["e90_rem"] and e90(ins_ladders) == margins["e90_ins"]
      and canon(rt.ps_margins(rem_ladders, ins_ladders)) == canon(margins),
      {"kept_frames": len(rem_ladders), "weak": cal["calibration"]["weak_frames"]})
check(S, "lock calibration block == calibration's (ladders, margins, OFF medians, weak frames)", canon(m["calibration"]) == canon(cal["calibration"]))
en = m["epsilon_noun"]
check(S, "epsilon_noun == calibration's; = max(0.10, e90/4); informative <= 0.20",
      canon(en) == canon(cal["epsilon_noun"]) and en["epsilon"] == max(0.10, en["e90"] / 4) and en["informative"] == (en["epsilon"] <= 0.20), en)
pooled_ok = (canon(m["pooled"]) == canon(cal["pooled"])
             and canon([list(p) for p in rt.pooled_ladder(rem_ladders)]) == canon(cal["pooled"]["removal"])
             and canon([list(p) for p in rt.pooled_ladder(ins_ladders)]) == canon(cal["pooled"]["installation"]))
check(S, "pooled curves == calibration's and recompute from the D ladders", pooled_ok)
ids = list(rt.D_IDS)
recomputed_pe = md1.position_evaluable([cal["report"]["per_frame"][f]["perp_ratio"] for f in ids])
check(S, "position_evaluable == calibration's and recomputes from D's perp ratios",
      canon(m["position_evaluable"]) == canon(cal["position_evaluable"]) == canon(recomputed_pe), m["position_evaluable"])
check(S, "collinearity == calibration's", canon(m["collinearity"]) == canon(cal["collinearity"]), m["collinearity"])
pc_recomputed = rt.principal_cosine(spaces["primary"], spaces["held_out"])
check(S, "principal_cosine == calibration's and recomputes from the two read spaces",
      canon(m["principal_cosine"]) == canon(cal["principal_cosine"]) == canon(pc_recomputed), m["principal_cosine"])
check(S, "tolerances == calibration's == rt.TOLERANCES_70M", canon(m["tolerances"]) == canon(cal["tolerances"]) == canon(rt.TOLERANCES_70M))
arms = rt.arm_schedule(model="p70", k=1, layer=3, n_layers=rt.P70.n_layers, n_heads=rt.P70.n_heads, read_set=("L03.H04",), naive=cal["naive"])
expected_schedule = [{"tag": a.tag, "class": a.cls, "families": list(a.definition.families)} for a in arms]
check(S, "schedule == rt.arm_schedule(p70, k=1, L*=3) == calibration's; 119 arms",
      canon(m["schedule"]) == canon(expected_schedule) == canon(cal["schedule"]) and len(arms) == 119, len(arms))
# The plan's arm table (§ The arm tables), classes written out independently of rt.
VERDICT = {"REF@two", "PL@two", "NOOP@two", "NEC-READ@two", "SUF-READ@two", "NEC-OFF@two", "SUF-OFF@two", "NEC-PTX@two", "SUF-PTX@two", "SUF-NEG@two"}
QUALIFIER = {f"{side}-{name}@two" for side in ("NEC", "SUF") for name in ("LM50", "L25", "L50", "L75", "DX", "MD", "GRAD", "HREAD", "HOFF", "BREAD", "BOFF")} | {"NEC-AMP@two"}
plan_class = {a.tag: ("verdict" if a.tag in VERDICT else "qualifier" if a.tag in QUALIFIER else "secondary") for a in arms}
mismatch = [e["tag"] for e in m["schedule"] if e["class"] != plan_class[e["tag"]]]
counts = {c: sum(1 for e in m["schedule"] if e["class"] == c) for c in ("verdict", "qualifier", "secondary")}
check(S, "each arm's class is the plan table's (10 verdict, 23 qualifier, 86 secondary)",
      not mismatch and counts == {"verdict": 10, "qualifier": 23, "secondary": 86} and VERDICT | QUALIFIER <= set(plan_class), {"mismatch": mismatch, "counts": counts})
tags = [e["tag"] for e in m["schedule"]]
plan_order_1_75 = (["REF@two", "PL@two", "NOOP@two", "NEC-READ@two", "SUF-READ@two", "NEC-OFF@two", "SUF-OFF@two", "NEC-PTX@two", "SUF-PTX@two", "SUF-NEG@two"]
                   + [f"NEC-{q}@two" for q in ("LM50", "L25", "L50", "L75")] + [f"SUF-{q}@two" for q in ("LM50", "L25", "L50", "L75")] + ["NEC-AMP@two"]
                   + [f"{s}-{u}@two" for u in ("DX", "MD", "GRAD") for s in ("NEC", "SUF")]
                   + [f"{s}-{u}@two" for u in ("HREAD", "HOFF", "BREAD", "BOFF") for s in ("NEC", "SUF")]
                   + [f"{s}-{u}@two" for u in ("PT", "ABH-PT", "WPT") for s in ("NEC", "SUF")] + ["PC-SWAP-PL@two", "PC-SWAP-REF@two"]
                   + [f"{s}-{u}@two" for u in ("PC1", "LDA", "IX-MD", "IX-PC1", "IX-LDA", "IX-GRAD", "DX-FP", "NAT", "DORM") for s in ("NEC", "SUF")]
                   + [f"{s}-ISO-{j}@two" for j in range(1, 9) for s in ("NEC", "SUF")])
others = [f"L03.H0{h}" for h in range(8) if h != 4]
rest_expected = ([f"NEC-W-{h}@two" for h in others] + [f"SUF-W-{h}@two" for h in others] + [f"NEC-WS-{h}@two" for h in others]
                 + ["NEC-ATTN@two", "SUF-ATTN@two", "HEAD-NEC@two", "HEAD-SUF@two", "HEAD-NEC-V@two", "HEAD-SUF-V@two", "NEC-ABH@two", "SUF-ABH@two",
                    "NEC-SITE@two", "SUF-SITE@two", "NEC-PREV@two", "SUF-PREV@two", "NEC-UP@two"]
                 + [f"{n}@{c}" for c in ("three", "many") for n in ("PL", "NEC-READ", "SUF-READ", "NEC-OFF", "SUF-OFF")])
check(S, "arm order: rows 1-75 as the plan numbers them; then W/WS (7 other heads), ATTN only (DLA, TOP = L03.H04 in T), HEAD, ABH, SITE, PREV, UP, stratum",
      tags[:75] == plan_order_1_75 and tags[75:] == rest_expected, {"first_mismatch": next((i for i, (a, b) in enumerate(zip(tags, plan_order_1_75 + rest_expected)) if a != b), None)})
check(S, "gatekeeping (70M) is design §8.2 / plan § Statistics", m["gatekeeping"] == "stage 1, then one Holm stage over position, direction, B and H",
      m["gatekeeping"])
check(S, "lock model block holds exactly the runner's keys", sorted(m) == sorted(
    ["calibration_file", "calibration_sha256", "reads", "naive", "schedule", "direction_digests", "calibration", "pooled", "epsilon_noun",
     "position_evaluable", "collinearity", "principal_cosine", "tolerances", "gatekeeping", "manifests", "manifest_sha256"]), sorted(m))

# ---------------------------------------------------------------------------------------------------------------- 3
S = "3 manifests"
frames_c, reserve = R.confirmation_frames(payload)
prompts = {frame.frame_id: R.c_prompts(frame) for frame in frames_c}
s1 = R._plain_keys(frames_c, prompts, arms, "S1:")
s2 = R._plain_keys(frames_c, prompts, arms, "S2:") + R._arm_keys(frames_c, prompts, arms, "S2:")
check(S, "C = the committed confirmation's 36 frames, in order", [f.frame_id for f in frames_c] == [e["frame_id"] for e in payload["frames"]]
      and len(frames_c) == 36 and len(reserve) == 40, {"first": frames_c[0].frame_id, "last": frames_c[-1].frame_id})
check(S, "S1 == sorted(_plain_keys(C, 'S1:')); 144 unique keys", sorted(s1) == m["manifests"]["S1"] and len(s1) == len(set(s1)) == 144, len(s1))
check(S, "S2 == sorted(_plain_keys + _arm_keys (C, 'S2:')); 4,284 unique keys", sorted(s2) == m["manifests"]["S2"] and len(s2) == len(set(s2)) == 4284, len(s2))
check(S, "manifest_sha256 matches (canonical JSON of the sorted keys)",
      m["manifest_sha256"] == {"S1": pm.sha256_text(pm.canonical_json(sorted(s1))), "S2": pm.sha256_text(pm.canonical_json(sorted(s2)))}, m["manifest_sha256"])
tok = {"ref": 581, "two": 767, "three": 1264, "many": 1142}
ind_s1 = sorted(f"{f.frame_id}|{label}|{tok[label]}|S1:{tag}" for f in frames_c for label, tag in (("ref", "REF@two"), ("two", "PL@two"), ("three", "PL@three"), ("many", "PL@many")))
ind_s2 = sorted(f"{f.frame_id}|{('ref' if a.definition.prompt == 'ref' else a.cue)}|{tok['ref' if a.definition.prompt == 'ref' else a.cue]}|S2:{a.tag}"
                for f in frames_c for a in arms)
check(S, "independent string construction of S1 and S2 agrees", ind_s1 == m["manifests"]["S1"] and ind_s2 == m["manifests"]["S2"])
key_frames = {key.split("|")[0] for key in m["manifests"]["S1"] + m["manifests"]["S2"]}
reserve_ids, d_ids = {f.frame_id for f in reserve}, set(rt.D_IDS)
check(S, "manifest keys name only C frames (no reserve, no D frame)", key_frames == {f.frame_id for f in frames_c} and not key_frames & (reserve_ids | d_ids))
executed = R.g7_sequences(inputs, state)
frame_of = {f.frame_id: f for f in frames_c}
manifest_sequences = {frame_of[key.split("|")[0]].prompt_ids(int(key.split("|")[2])) for key in m["manifests"]["S1"] + m["manifests"]["S2"]}
reserve_sequences = set(rt.prompt_sequences(reserve))
check(S, "no manifest key's token sequence was executed (earlier ledgers 005-025, 101, 101-calibration; every 102 ledger)",
      not manifest_sequences & executed, {"manifest_sequences": len(manifest_sequences), "executed_sequences": len(executed)})
check(S, "no reserve sequence was executed either", not reserve_sequences & executed, len(reserve_sequences))
all_keys = {key for keys in inputs.executed.values() for key in keys} | {key for keys in state["ledgers"].values() for key in keys}
untagged = {"|".join(key.split("|")[:3]) for key in all_keys}
manifest_untagged = {"|".join(key.split("|")[:3]) for key in m["manifests"]["S2"]}
check(S, "no manifest key (tagged or untagged) is in any ledger by string", not (set(m["manifests"]["S1"]) | set(m["manifests"]["S2"])) & all_keys
      and not manifest_untagged & untagged, {"ledger_keys": len(all_keys), "ledgers": sorted(inputs.executed) + sorted(state["ledgers"])})

# ---------------------------------------------------------------------------------------------------------------- 4
S = "4 statistics"
expected_stats = {"holm_alpha": str(rt.HOLM_ALPHA), "floors": dict(rt.FAMILY_FLOORS), "magnitude": rt.MAGNITUDE, "h_noninferiority": rt.H_NONINFERIORITY,
                  "ps_count": rt.PS_COUNT, "pt_count": rt.PT_COUNT, "ps_band": rt.PS_BAND, "bootstrap": rt.BOOTSTRAP, "seed": rt.BOOTSTRAP_SEED,
                  "worst": {key: str(value) for key, value in rt.WORST.items()}}
check(S, "statistics block == rt's constants", canon(lock["statistics"]) == canon(expected_stats))
literal = {"holm_alpha": "1/40", "floors": {"R": 0.05, "I": 0.05, "position": 0.10, "direction": None, "B": 0.10, "H": 0.05}, "magnitude": 0.5,
           "h_noninferiority": 0.10, "ps_count": 27, "pt_count": 27, "ps_band": 0.05, "bootstrap": 10000, "seed": 20261015,
           "worst": {"N": "-inf", "S": "-inf", "Z": "-inf", "A_neg": "-inf", "B": "-inf", "H": "-inf", "NI_rem": "inf", "NI_ins": "inf", "F_rem": "inf", "F_ins": "-inf"}}
check(S, "statistics block == the plan's/design's literal values (Holm 1/40, floors, M 0.5, NI 0.10, PS/PT 27, band 0.05, 10,000, 20261015, WORST)",
      canon(lock["statistics"]) == canon(literal))
holm = {mm: tuple(rt.holm_thresholds(mm)) for mm in (1, 2, 3, 4)}
check(S, "Holm thresholds by rank: 25; 26/25; 26/26/25; 26/26/26/25", holm == {1: (25,), 2: (26, 25), 3: (26, 26, 25), 4: (26, 26, 26, 25)}, holm)
check(S, "other rule constants (H NI 26 of 36, collinearity 0.9, near-redundant 0.98, eps 0.05/4/0.10, eps_noun 0.10/0.20, tau 0.02/0.20)",
      (rt.H_NI_COUNT, rt.COLLINEARITY, rt.NEAR_REDUNDANT, rt.EPSILON_FLOOR, rt.EPSILON_DIVISOR, rt.EPSILON_CAP, rt.EPSILON_NOUN_FLOOR,
       rt.EPSILON_NOUN_CAP, rt.TAU_FLOOR, rt.TAU_CAP) == (26, 0.9, 0.98, 0.05, 4, 0.10, 0.10, 0.20, 0.02, 0.20))
check(S, "precondition 30 of 36 (design §8.1, plan PRECONDITION); n_frames 36",
      lock["precondition"] == rt.PRECONDITION == lock["configuration"]["precondition"] == 30 and lock["n_frames"] == rt.N_FRAMES == 36,
      {"precondition": lock["precondition"], "n_frames": lock["n_frames"]})
check(S, "scope string = rt.SCOPE_STRING for MD-1 v1", lock["scope"] == rt.SCOPE_STRING.format(version="1") and md1.VERSION == "MD-1 v1", lock["scope"])
check(S, "versions == 020's explore reference (the runtime check's target)", lock["versions"] == dict(inputs.runtime_reference["versions"]), lock["versions"])

# ---------------------------------------------------------------------------------------------------------------- 5
S = "5 preregistration.md"
with open(PREREG_PATH, encoding="utf-8") as handle:
    prereg = handle.read()
check(S, "preregistration.md == Runner.render_preregistration(lock), byte for byte", prereg == run.Runner.render_preregistration(lock), len(prereg))

# ---------------------------------------------------------------------------------------------------------------- 6
S = "6 the run"
pinned = rt.P70.spec
check(S, "launch record: exit 0, model_loads only 70M at the pinned revision, refused empty",
      run_record["exit_code"] == 0 and run_record["model_loads"] == [[pinned.model_id, pinned.revision]] == [["EleutherAI/pythia-70m-deduped",
      "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"]] and run_record["refused"] == [] and run_record["phase"] == "lock" and run_record["argv"] == ["lock"])
check(S, "launch record's code digests == current files == HEAD blobs",
      run_record["launcher_sha256"] == sha_file(f"{EXP}/evidence/launch_102.py") == head_blob_sha(f"{EXP_REL}/evidence/launch_102.py")
      and run_record["run_py_sha256"] == sha_file(f"{EXP}/run.py") == head_blob_sha(f"{EXP_REL}/run.py")
      and run_record["read_transfer_sha256"] == sha_file(f"{REPO}/src/neural_decompiler/read_transfer.py") == head_blob_sha("src/neural_decompiler/read_transfer.py"))
writes = run_record["allowed_writes"]
OUT = f"{REPO}/outputs/experiment-102"
allowed_paths = {f"{OUT}/.run.lock", f"{EXP}/preregistration-lock.json", f"{EXP}/preregistration.md", f"{OUT}/results.json"}


def allowed_write(path: str) -> bool:
    if path in allowed_paths:
        return True
    directory, name = os.path.split(path)
    return name.startswith(".") and name.endswith(".part") and f"{directory}/{name[1:].rsplit('.', 2)[0]}" in allowed_paths


targets = sorted({path for _, paths in writes for path in paths})
check(S, "writes only to the two lock files (with .part temporaries), the run lock and the state",
      all(allowed_write(p) for p in targets) and {e for e, _ in writes} <= {"open", "os.rename"}
      and not any(os.path.exists(p) for p in targets if p.endswith(".part")),
      [p.replace(REPO + "/", "") for p in targets])
check(S, "lock 'at' lies inside the launch window", run_record["started"][:19] <= lock["at"][:19] <= run_record["finished"][:19],
      [run_record["started"], lock["at"], run_record["finished"]])
payload_state = {k: v for k, v in state.items() if k != "state_sha256"}
check(S, "results state digest verifies", pm.sha256_text(pm.canonical_json(payload_state)) == state["state_sha256"], SHAS["state"])
expected_ledgers = {"calibrate|p70|r1|arms", "calibrate|p70|r1|grad", "calibrate|p70|r1|plain", "contract|p160|a1", "discover|p160|R0", "discover|p160|R1",
                    "discover|p160|R2", "retrodict|p70|a1|R0", "retrodict|p70|a1|R1", "retrodict|p70|a1|R2", "retrodict|p70|a1|RC"}
digest = {name: pm.sha256_text(pm.canonical_json(sorted(keys))) for name, keys in state["ledgers"].items()}
acc_md1, acc_disc, acc_cal = md1r["retrodiction"]["md1"]["accounting"], disc["md1"]["accounting"], cal["accounting"]
ledger_match = (all(digest[f"retrodict|p70|a1|{r}"] == acc_md1[r]["sha256"] for r in ("R0", "R1", "R2"))
                and digest["retrodict|p70|a1|RC"] == md1r["retrodiction"]["read_check"]["accounting"]["sha256"]
                and all(digest[f"discover|p160|{r}"] == acc_disc[r]["sha256"] for r in ("R0", "R1", "R2"))
                and all(digest[f"calibrate|p70|r1|{r}"] == acc_cal[r]["sha256"] for r in ("plain", "grad", "arms")))
check(S, "state has no ledger beyond those the committed records account for (none since calibration; no stage1|/confirm|)",
      set(state["ledgers"]) == expected_ledgers and ledger_match, {name: len(keys) for name, keys in state["ledgers"].items()})
contract_keys = state["ledgers"]["contract|p160|a1"]
check(S, "the contract ledger holds only the raw neutral/L0 prompts", all(key.split("|")[0].startswith("102-raw-") for key in contract_keys), contract_keys)
check(S, "state lock block agrees with the files", state["phases"]["lock"] == {"status": "written", "commit": lock["protocol_commit"], "models": ["p70"]},
      state["phases"]["lock"])
check(S, "state has no stage1/confirm phase; calibrate block = calibration record",
      not {"stage1", "confirm"} & set(state["phases"]) and state["phases"]["calibrate"]["models"]["p70"]["commit"] == cal_commit
      and state["phases"]["calibrate"]["models"]["p70"]["status"] == "calibrated" == cal["status"] and "fix_pending" not in state["phases"]["calibrate"])
check(S, "MD-1 discovery path unchanged since the MD-1 record (runner digests)", md1r["discovery_path"] == R.discovery_digests() == disc["discovery_path"])

print("\nguard audit:", json.dumps(guard.AUDIT)[:2000])
summary = {section: {"pass": sum(1 for c in checks if c["ok"]), "fail": [c["check"] for c in checks if not c["ok"]]} for section, checks in RESULTS.items()}
print("\nSUMMARY", json.dumps(summary, indent=1))
with open(os.path.join(SCRATCH, "verify_results.json"), "w", encoding="utf-8") as handle:
    json.dump({"head": HEAD, "shas": SHAS, "guard_self_test": GUARD_SELF_TEST, "audit": guard.AUDIT, "results": RESULTS, "summary": summary},
              handle, indent=1, default=str)
