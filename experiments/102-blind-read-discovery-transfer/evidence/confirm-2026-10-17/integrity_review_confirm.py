"""Experiment 102 confirm + report integrity review (an AI review by Claude, read-only; not human validation).

Runs under guard.py: writes inside the repository, non-git subprocesses, model loads and forward passes are refused.
Everything statistical is recomputed here by independent code (own medians, binomial tails, Holm, interpolation,
bootstrap row medians); run.py is imported only for the allowed read-only helpers, used as a cross-check.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
SP = "/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/exp102-integrity-confirm"
sys.path.insert(0, SP)
import guard  # noqa: E402

guard.install()

import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path("/Users/gaborhorvath-ulenius/myprojects/neural-decompiler")
EXP = REPO / "experiments/102-blind-read-discovery-transfer"
OUT = REPO / "outputs/experiment-102"
RESULTS: list[dict] = []
INFO: dict = {}


def check(section: str, name: str, ok: bool, evidence=None) -> bool:
    RESULTS.append({"section": section, "check": name, "ok": bool(ok), "evidence": evidence})
    print(f"[{'PASS' if ok else 'FAIL'}] {section} {name} -- {evidence if evidence is not None else ''}"[:1500])
    return bool(ok)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(Path(path).read_bytes())


def canon(value) -> str:  # the documented canonical JSON format, independently written
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_ok(payload: dict) -> bool:
    return payload.get("content_sha256") == sha_bytes(canon({k: v for k, v in payload.items() if k != "content_sha256"}).encode("utf-8"))


def git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def git_blob_sha256(rev: str, rel: str) -> str:
    data = subprocess.run(["git", "--no-optional-locks", "show", f"{rev}:{rel}"], cwd=REPO, capture_output=True, check=True).stdout
    return sha_bytes(data)


# ---------------------------------------------------------------------------- independent statistics
def tail(n: int, k: int) -> Fraction:
    return Fraction(sum(math.comb(n, j) for j in range(k, n + 1)), 2 ** n)


def med(values):
    s = sorted(float(v) for v in values)
    if not s:
        return None
    n = len(s)
    if n % 2:
        return s[n // 2]
    lo, hi = s[n // 2 - 1], s[n // 2]
    if math.isinf(lo) and math.isinf(hi) and lo != hi:
        return math.nan
    if math.isinf(lo):
        return lo
    if math.isinf(hi):
        return hi
    return 0.5 * (lo + hi)


ALPHA = Fraction(1, 40)


def holm(pvals: dict) -> dict:
    order = sorted(pvals.items(), key=lambda item: (item[1], item[0]))
    out = {name: False for name in pvals}
    for rank, (name, p) in enumerate(order):
        if p <= ALPHA / (len(order) - rank):
            out[name] = True
        else:
            break
    return out


def holm_thresholds(m: int, n: int = 36) -> list[int]:
    out = []
    for rank in range(m):
        level = ALPHA / (m - rank)
        out.append(next(k for k in range(n + 2) if k > n or tail(n, k) <= level))
    return out


def count_pos(values) -> int:
    return sum(1 for v in values if float(v) > 0.0)


def boot_index(n: int, seed: int, draws: int = 10_000) -> np.ndarray:
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, int(n), (int(draws), int(n)), generator=g).numpy()


def boot_interval(values, seed: int):
    """Frame bootstrap (10,000 resamples on torch's generator with ``seed``), nearest ranks 250 and 9,750 of the sorted row
    medians; my own row medians (mean of the two middle values for even n)."""
    vec = np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
    idx = boot_index(len(vec), seed)
    rows = np.sort(vec[idx], axis=1)  # NaN last
    valid = (~np.isnan(rows)).sum(axis=1)
    lo = rows[np.arange(rows.shape[0]), np.maximum(valid - 1, 0) // 2]
    hi = rows[np.arange(rows.shape[0]), np.minimum(valid // 2, rows.shape[1] - 1)]
    meds = np.sort(0.5 * (lo + hi))
    return [float(meds[250 - 1]), float(meds[9750 - 1])]


def interp(points, rho: float, slack: float = 1e-9) -> float:
    rho = float(rho)
    if not math.isfinite(rho):
        return math.nan
    low, high = points[0][0], points[-1][0]
    if low - slack <= rho < low:
        rho = low
    elif high < rho <= high + slack:
        rho = high
    if rho < low or rho > high:
        return math.nan
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= rho <= x1:
            if not (math.isfinite(y0) and math.isfinite(y1)):
                return math.nan
            return y0 + (y1 - y0) * (rho - x0) / (x1 - x0)
    return math.nan


REM_RUNGS = [("NEC-AMP", -1.0), ("NEC-LM50", -0.5), (None, 0.0), ("NEC-L25", 0.25), ("NEC-L50", 0.5), ("NEC-L75", 0.75), ("NEC-READ", 1.0)]
INS_RUNGS = [("SUF-NEG", -1.0), ("SUF-LM50", -0.5), (None, 0.0), ("SUF-L25", 0.25), ("SUF-L50", 0.5), ("SUF-L75", 0.75), ("SUF-READ", 1.0)]


def ladder(fr: dict, removal: bool):
    rungs = REM_RUNGS if removal else INS_RUNGS
    return [(rho, (1.0 if removal else 0.0) if name is None else float(fr[name])) for name, rho in rungs]


def ps_pred(fr: dict, arm: str, rho: float, lam: float) -> float:
    removal = arm.startswith("NEC-")
    own_off = (float(fr["NEC-OFF"]) - 1.0) if removal else float(fr["SUF-OFF"])
    return interp(ladder(fr, removal), rho) + lam * own_off


# ---------------------------------------------------------------------------- inputs
HEAD = git("rev-parse", "HEAD").strip()
confirm = json.loads((EXP / "confirm-result.json").read_text(encoding="utf-8"))
lock = json.loads((EXP / "preregistration-lock.json").read_text(encoding="utf-8"))
table = json.loads((EXP / "stage1-table.json").read_text(encoding="utf-8"))
payload = json.loads((EXP / "confirmation-v1.json").read_text(encoding="utf-8"))
discovery = json.loads((EXP / "discovery-160m.json").read_text(encoding="utf-8"))
state_text = (OUT / "results.json").read_text(encoding="utf-8")
state = json.loads(state_text)
run_confirm = json.loads((EXP / "evidence/confirm-2026-10-17/run-confirm-2026-10-17T151528.920301Z.json").read_text())
run_report = json.loads((EXP / "evidence/report-2026-10-17/run-report-2026-10-17T152033.627582Z.json").read_text())
sentinel = (EXP / "evidence/confirm-2026-10-17/confirm-c06f96a37538.sentinel").read_text()
report_md = (EXP / "report.md").read_text(encoding="utf-8")
saved = torch.load(OUT / "confirm/p70.pt", weights_only=True)
stage1_caps = torch.load(OUT / "stage1/p70.pt", weights_only=True)

S = "1 bindings"
# ---------------------------------------------------------------------------- 1. bindings and the barrier
check(S, "confirm-result.json content digest verifies (independent canonical JSON)", content_ok(confirm), confirm["content_sha256"])
check(S, "confirm-result protocol_commit == HEAD == launch head == sentinel head", confirm["protocol_commit"] == HEAD == run_confirm["head"] == run_report["head"]
      and HEAD in sentinel, {"protocol_commit": confirm["protocol_commit"], "HEAD": HEAD, "launch": run_confirm["head"], "report_launch": run_report["head"]})
sci_since = {}
for rev in ("2c79faf", "03c777d", "fb2d02e"):
    names = git("diff", "--no-renames", "--name-only", rev, "HEAD").splitlines()
    sci_since[rev] = [n for n in names if n.startswith("src/") or n == "experiments/102-blind-read-discovery-transfer/run.py"]
working = git("status", "--porcelain", "-z", "--untracked-files=all").split("\0")
working_paths = sorted({e[3:] for e in working if len(e) > 3})
sci_working = [p for p in working_paths if p.startswith("src/") or p == "experiments/102-blind-read-discovery-transfer/run.py"]
check(S, "no scientific path (src/, run.py) changed since the lock commit 2c79faf, its protocol commit 03c777d, or the table's fb2d02e; none uncommitted",
      all(not v for v in sci_since.values()) and not sci_working, {"since": sci_since, "uncommitted_scientific": sci_working, "uncommitted_all": working_paths})
check(S, "lock content digest verifies; table content digest verifies", content_ok(lock) and content_ok(table), [lock["content_sha256"], table["content_sha256"]])
bound = {"confirmation-v1.json": lock["files"]["confirmation"], "contract-v1.json": lock["files"]["contract"], "md1-record.json": lock["files"]["md1"],
         "discovery-160m.json": lock["files"]["discovery"], "calibration-p70.json": lock["models"]["p70"]["calibration_sha256"],
         "preregistration-lock.json": table["lock_sha256"]}
rows = {}
ok_bound = True
for name, expected in bound.items():
    rel = f"experiments/102-blind-read-discovery-transfer/{name}"
    working_sha, head_sha = sha_file(EXP / name), git_blob_sha256("HEAD", rel)
    rows[name] = {"expected": expected[:12], "working": working_sha[:12], "HEAD_blob": head_sha[:12]}
    ok_bound &= working_sha == head_sha == expected
for name in ("stage1-table.json", "preregistration.md"):
    rel = f"experiments/102-blind-read-discovery-transfer/{name}"
    working_sha, head_sha = sha_file(EXP / name), git_blob_sha256("HEAD", rel)
    rows[name] = {"working": working_sha[:12], "HEAD_blob": head_sha[:12]}
    ok_bound &= working_sha == head_sha
ok_bound &= git_blob_sha256("2c79faf", "experiments/102-blind-read-discovery-transfer/preregistration-lock.json") == sha_file(EXP / "preregistration-lock.json")
ok_bound &= git_blob_sha256("c06f96a", "experiments/102-blind-read-discovery-transfer/stage1-table.json") == sha_file(EXP / "stage1-table.json")
check(S, "every bound record = its HEAD blob = its bound sha256 (lock files, calibration, lock in table); lock = its 2c79faf blob; table = its c06f96a blob",
      ok_bound, rows)
# the confirmation's sha256 everywhere
conf_sha = sha_file(EXP / "confirmation-v1.json")
named = {"confirm": confirm.get("confirmation_sha256"), "lock": lock.get("confirmation_sha256"), "table": table.get("confirmation_sha256"),
         "state": state.get("confirmation_sha256"), "lock.files": lock["files"]["confirmation"]}
check(S, "the confirmation sha256 e17ffa98... is the same in the file, the result, the lock, the table and the state", all(v == conf_sha for v in named.values()),
      {"file": conf_sha[:12], **{k: (v or "")[:12] for k, v in named.items()}})


# the preregistration rendering, independently re-implemented from run.py's format
def render(lk):
    lines = ["# Experiment 102: preregistration (rendered from the lock)", "",
             f"Lock content sha256: `{lk['content_sha256']}`; protocol commit `{lk['protocol_commit']}`.", "",
             f"Scope: {lk['scope']}.", "", f"Discovery: {lk['discovery']['status']} ({lk['discovery'].get('stop')}).", ""]
    for tag, stop in lk.get("stopped", {}).items():
        lines.append(f"- {tag}: calibration stopped, `CALIBRATION_STOPPED_{stop['trigger']}` (terminal).")
    for tag, model in lk["models"].items():
        reads = model["reads"]
        lines += ["", f"## {tag}", "", f"- Read: layer {reads['layer']}, T = {reads['read_set']} (k = {reads['k']}; source {reads['primary_source']}).",
                  f"- Gatekeeping: {model['gatekeeping']}.", f"- Position evaluable: {model['position_evaluable']}.",
                  f"- Collinearity: {model['collinearity']}; principal cosine: {model['principal_cosine']}.",
                  f"- Margins and ε_noun: {(model['calibration'] or {}).get('margins')}; {model['epsilon_noun']}.",
                  f"- Arms per frame: {len(model['schedule'])}; S1 {len(model['manifests']['S1'])} keys, S2 {len(model['manifests']['S2'])} keys.",
                  f"- Tolerances: {model['tolerances']}."]
    lines += ["", "Labels, thresholds and orders: design revision 5 §8 and plan revision 10 § Statistics, bound by the lock's digest.", ""]
    return "\n".join(lines)


check(S, "preregistration.md is the lock's rendering (the barrier's _check_lock condition)", (EXP / "preregistration.md").read_text(encoding="utf-8") == render(lock))
check(S, "the table names the committed lock (lock_sha256 == lock file sha256)", table["lock_sha256"] == sha_file(EXP / "preregistration-lock.json"), table["lock_sha256"][:12])

# the barrier's G6: the stage-2 plain runs reproduce stage 1 (logits are not saved: the shifts are)
ids = list(saved["shifts"])
frames_payload = [entry["frame_id"] for entry in payload["frames"]][:36]
check(S, "the measurement file's 36 frames are C's 36 frames in the confirmation's order", ids == frames_payload, ids[:2])
t_shifts = table["models"]["p70"]["shifts"]
same_shifts = all(t_shifts[f]["c"][lab] == saved["shifts"][f]["c"][lab] for f in ids for lab in ("ref", "two", "three", "many")) and \
    all(t_shifts[f][k] == saved["shifts"][f][k] for f in ids for k in ("full_two", "full_three", "full_many")) and set(t_shifts) == set(ids)
check(S, "G6 corroboration: every stage-2 plain c̄ (ref, two, three, many) and Δc_full equals stage 1's bit for bit (144 runs)", same_shifts)
cbar_ok = all(float(saved["contrasts"][f][lab].mean()) == saved["shifts"][f]["c"][lab] for f in ids for lab in ("ref", "two", "three", "many"))
contr_shape = all(tuple(saved["contrasts"][f][lab].shape) == (79,) and saved["contrasts"][f][lab].dtype == torch.float64 for f in ids for lab in saved["contrasts"][f])
check(S, "each stage-2 plain run's saved 79 contrasts average to its recorded c̄ exactly", cbar_ok and contr_shape)
s1_keys = sorted(table["models"]["p70"]["logits_digests"])
check(S, "the table's 144 logits-digest keys are exactly the lock's S1 manifest", s1_keys == lock["models"]["p70"]["manifests"]["S1"], len(s1_keys))
s2_plain = sorted(k for k in lock["models"]["p70"]["manifests"]["S2"] if k.split("|")[3].split("@")[0] in ("S2:REF", "S2:PL"))
check(S, "the S2 plain keys map 1:1 onto the S1 digest keys (S2: -> S1:)", sorted(k.replace("|S2:", "|S1:") for k in s2_plain) == s1_keys, len(s2_plain))
check(S, "the confirm completed with no incident (any G6 digest mismatch raises an incident, exit 2)",
      run_confirm["exit_code"] == 0 and state["phases"]["confirm"]["status"] == "complete" and not state["phases"]["confirm"].get("incidents")
      and not list(EXP.glob("incident-*.json")), {"exit": run_confirm["exit_code"], "incident_files": [p.name for p in EXP.glob("incident-*.json")]})

# ---------------------------------------------------------------------------- 2. what ran
S = "2 what ran"
ledger = state["ledgers"].get("confirm|p70")
manifest = lock["models"]["p70"]["manifests"]["S2"]
check(S, "state ledger confirm|p70 == the lock's S2 manifest exactly (sorted); 4,284 distinct keys; sha256 c2d0699d...",
      ledger is not None and sorted(ledger) == manifest and len(set(ledger)) == len(ledger) == 4284
      and sha_bytes(canon(sorted(ledger)).encode()) == lock["models"]["p70"]["manifest_sha256"]["S2"] == "c2d0699d19c73d00184dc4480770bf0830948b71ef8944ba0ed075303a6b5ebd",
      {"n": len(ledger or []), "sha256": sha_bytes(canon(sorted(ledger or [])).encode())[:12]})
acc = confirm["results"]["p70"]["accounting"]
check(S, "accounting: planned = executed = 4,284, void [], sha256(sorted executed) = the S2 manifest sha256 (so no key ran twice or was missed)",
      acc["planned"] == acc["executed"] == 4284 and acc["void"] == [] and acc["sha256"] == lock["models"]["p70"]["manifest_sha256"]["S2"], acc)
other = {name: keys for name, keys in state["ledgers"].items() if name != "confirm|p70"}
overlap_102 = sorted(name for name, keys in other.items() if set(keys) & set(manifest))
check(S, "the S2 keys are in no other 102 ledger", not overlap_102, overlap_102)
check(S, "no confirm|p160 ledger; the lock binds p70 only; the result holds p70 only; the state's ledgers are the 12 earlier ones plus confirm|p70",
      "confirm|p160" not in state["ledgers"] and list(lock["models"]) == ["p70"] and list(confirm["results"]) == ["p70"] and list(confirm["measurements"]) == ["p70"]
      and sorted(n for n in state["ledgers"] if n.startswith("confirm")) == ["confirm|p70"] and not (OUT / "confirm/p160.pt").exists(),
      sorted(state["ledgers"]))
# the keys' frames and tokens: C only, no reserve
reserve_ids = {entry["frame_id"] for entry in payload.get("reserve", [])}
c_ids = set(frames_payload)
key_frames = {k.split("|")[0] for k in ledger}
cue_by_label = {"ref": 581, "two": 767, "three": 1264, "many": 1142}
key_tokens_ok = all(int(k.split("|")[2]) == cue_by_label[k.split("|")[1]] for k in ledger)
check(S, "every key names a C frame (36) with its label's cue token; no reserve frame id", key_frames == c_ids and not (key_frames & reserve_ids) and key_tokens_ok,
      {"frames": len(key_frames), "reserve_frames": len(reserve_ids)})


def frame_tokens(entry, cue):
    return tuple(entry["prefix_ids"]) + (int(cue),) + tuple(entry["suffix_ids"])


c_entries = {e["frame_id"]: e for e in payload["frames"]}
reserve_seqs = {frame_tokens(e, cue) for e in payload.get("reserve", []) for cue in cue_by_label.values()}
ledger_seqs = {frame_tokens(c_entries[k.split("|")[0]], int(k.split("|")[2])) for k in ledger}
check(S, "no ledger key's token sequence is a reserve prompt (by token ids)", not (ledger_seqs & reserve_seqs), {"ledger_sequences": len(ledger_seqs), "reserve_sequences": len(reserve_seqs)})
m_sha = sha_file(OUT / "confirm/p70.pt")
check(S, "the measurement file's sha256 = the result's binding", m_sha == confirm["measurements"]["p70"], m_sha)
n_arm_entries = sum(1 for f in ids for t in saved["measurements"][f] if not t.startswith("_"))
voids = [(f, t) for f in ids for t, e in saved["measurements"][f].items() if not t.startswith("_") and "void" in e]
check(S, "the file holds 36 x 115 edited-arm entries (4,140) + 36 x 4 plain contrast sets (144) = 4,284 runs; no void entry; failures {}",
      n_arm_entries == 4140 and sum(len(saved["contrasts"][f]) for f in ids) == 144 and not voids and saved["failures"] == {}, {"arms": n_arm_entries, "voids": len(voids)})

# the runner's own key construction (allowed helpers) against the manifest
spec = importlib.util.spec_from_file_location("run102_review", EXP / "run.py")
run102 = importlib.util.module_from_spec(spec)
sys.modules["run102_review"] = run102  # dataclasses resolve their module through sys.modules
spec.loader.exec_module(run102)
rt, md1, ri = run102.rt, run102.md1, run102.ri
runner = run102.Runner()
frames_c, reserve = runner.confirmation_frames(payload)
prompts = {frame.frame_id: runner.c_prompts(frame) for frame in frames_c}
naive = lock["models"]["p70"]["naive"]
schedule = rt.arm_schedule(model="p70", k=1, layer=3, n_layers=6, n_heads=8, read_set=("L03.H04",), naive=naive)
check(S, "the schedule rebuilt from the lock's reads and naive heads equals the lock's 119 (tag, class) entries",
      [(a.tag, a.cls) for a in schedule] == [(e["tag"], e["class"]) for e in lock["models"]["p70"]["schedule"]], len(schedule))
keys = runner._plain_keys(frames_c, prompts, schedule, "S2:") + runner._arm_keys(frames_c, prompts, schedule, "S2:")
check(S, "_plain_keys + _arm_keys (S2:) == the lock's S2 manifest; in run order they equal the ledger's order", sorted(keys) == manifest and keys == ledger,
      len(keys))
inputs = runner.inputs()
earlier = set()
for name, ks in inputs.executed.items():
    earlier |= set(ks)
check(S, "no S2 key is in any earlier experiment's ledger (005-025, 101, 101-calibration)", not (earlier & set(manifest)), len(earlier))
untagged_s2 = {"|".join(k.split("|")[:3]) for k in manifest}
earlier_untagged = {"|".join(k.split("|")[:3]) for k in earlier}
check(S, "no C prompt (untagged key) is in any earlier experiment's ledger", not (earlier_untagged & untagged_s2))
# sequences: C's prompts are executed only in stage1|p70 and confirm|p70 among 102's ledgers and nowhere earlier
frames_by_id = dict(inputs.frames_by_id)
frames_by_id.update({fid: run102._frame_from_entry(e) for fid, e in state.get("raw_frames", {}).items()})
earlier_seqs = set()
for name, ks in inputs.executed.items():
    earlier_seqs |= rt.executed_sequences(ks, frames_by_id, what=name)
for name, ks in state["ledgers"].items():
    if name.startswith(("stage1|", "confirm|")):
        continue
    earlier_seqs |= rt.executed_sequences(ks, frames_by_id, what=name)
c_seqs = set(rt.prompt_sequences(frames_c))
r_seqs = set(rt.prompt_sequences(reserve))
check(S, "G7 recheck: no C or reserve token sequence among the prompts executed before stage 1 (earlier ledgers and 102's other ledgers)",
      not (earlier_seqs & (c_seqs | r_seqs)), {"executed_before": len(earlier_seqs), "C": len(c_seqs), "reserve": len(r_seqs)})
INFO["reserve_frames"] = len(reserve)

# ---------------------------------------------------------------------------- 3. the labels, recomputed independently
S = "3 labels"
meas, shifts, contrasts = saved["measurements"], saved["shifts"], saved["contrasts"]
score = confirm["results"]["p70"]["score"]
cbar_match = all(float(e["contrasts"].mean()) == e["c_bar"] for f in ids for t, e in meas[f].items() if not t.startswith("_"))
check(S, "every arm's recorded c̄ is the mean of its saved 79 contrasts, exactly", cbar_match)
c_ref = {f: float(contrasts[f]["ref"].mean()) for f in ids}
full = {f: {cue: float(contrasts[f][cue].mean()) - c_ref[f] for cue in ("two", "three", "many")} for f in ids}
weak = {f: not (full[f]["two"] <= -1.0) for f in ids}
check(S, "precondition: 36 of 36 C frames with Δc_full ≤ −1 (threshold 30); equals the result's",
      sum(not w for w in weak.values()) == 36 == score["precondition"]["count"] and score["precondition"]["threshold"] == 30,
      {"max_full_two": max(full[f]["two"] for f in ids)})


def F(f, tag):
    e = meas[f][tag]
    cue = tag.rsplit("@", 1)[1]
    return (float(e["contrasts"].mean()) - c_ref[f]) / full[f][cue]


fr = {f: {t.rsplit("@", 1)[0]: F(f, t) for t in meas[f] if not t.startswith("_") and t.endswith("@two")} for f in ids}
vals = []
for f in ids:
    x = fr[f]
    f_rem, f_ins = x["NEC-READ"], x["SUF-READ"]
    vals.append({"F_rem": f_rem, "F_ins": f_ins, "N": x["NEC-OFF"] - f_rem, "S": f_ins - x["SUF-OFF"],
                 "A_neg": float(meas[f]["SUF-NEG@two"]["contrasts"].mean()) - c_ref[f],
                 "Z": min((1.0 - f_rem) - 2.0 * (1.0 - x["NEC-PTX"]), f_ins - 2.0 * x["SUF-PTX"]),
                 "B": min(x["NEC-DX"] - f_rem, f_ins - x["SUF-DX"]), "H": min(x["NEC-HOFF"] - x["NEC-HREAD"], x["SUF-HREAD"] - x["SUF-HOFF"]),
                 "NI_rem": x["NEC-HREAD"] - f_rem, "NI_ins": f_ins - x["SUF-HREAD"]})
maxdiff = max(abs(v[k] - r[k]) for v, r in zip(vals, score["values"]) for k in v)
exact = all(v[k] == r[k] for v, r in zip(vals, score["values"]) for k in v) and all(set(v) == set(r) for v, r in zip(vals, score["values"]))
check(S, "my per-frame values (F_rem, F_ins, N, S, A_neg, Z, B, H, NI) equal the result's 36 x 10 values", exact, {"max_abs_diff": maxdiff})
INFO["holm_thresholds"] = {"m2": holm_thresholds(2), "m4": holm_thresholds(4)}
check(S, "Holm thresholds by rank at α = 1/40: two families 26/25, four 26/26/26/25", holm_thresholds(2) == [26, 25] and holm_thresholds(4) == [26, 26, 26, 25],
      INFO["holm_thresholds"])
fam = {}
for name, stat in (("R", "N"), ("I", "S"), ("position", "Z"), ("direction", "A_neg"), ("B", "B"), ("H", "H")):
    series = [v[stat] for v in vals]
    fam[name] = {"count": count_pos(series), "p": tail(36, count_pos(series)), "median": med(series), "min": min(series)}
INFO["families"] = {k: {"count": v["count"], "p": float(v["p"]), "median": v["median"], "min": v["min"]} for k, v in fam.items()}
stage1 = holm({"R": fam["R"]["p"], "I": fam["I"]["p"]})
r_pass = stage1["R"] and fam["R"]["median"] >= 0.05
i_pass = stage1["I"] and fam["I"]["median"] >= 0.05
primary = {(True, True): "READ_EFFECTS_ESTABLISHED", (True, False): "READ_REMOVAL_ONLY", (False, True): "READ_INSTALLATION_ONLY",
           (False, False): "READ_EFFECTS_NOT_ESTABLISHED"}[(r_pass, i_pass)]
lab = score["label"]
det1 = lab["detail"]["stage1"]["summaries"]
check(S, f"stage 1: R count {fam['R']['count']}/36 (median N {fam['R']['median']:.4f} ≥ 0.05), I count {fam['I']['count']}/36 (median S {fam['I']['median']:.4f} ≥ 0.05); Holm rejects both -> PRIMARY {primary}",
      primary == lab["PRIMARY"] == "READ_EFFECTS_ESTABLISHED" and det1["R"]["count"] == fam["R"]["count"] and det1["I"]["count"] == fam["I"]["count"]
      and det1["R"]["median"] == fam["R"]["median"] and det1["I"]["median"] == fam["I"]["median"]
      and det1["R"]["p_value"] == float(fam["R"]["p"]) and det1["I"]["p_value"] == float(fam["I"]["p"]), {"recorded": lab["PRIMARY"]})
m_rem, m_ins = med([v["F_rem"] for v in vals]), med([v["F_ins"] for v in vals])
magnitude = "READ_CARRIES_HALF_OR_MORE" if (m_rem <= 0.5 and m_ins >= 0.5) else "READ_PARTIAL"
check(S, f"MAGNITUDE: median F_rem {m_rem:.6f} ≤ 0.5 and median F_ins {m_ins:.6f} ≥ 0.5 -> {magnitude}",
      magnitude == lab["MAGNITUDE"] and lab["detail"]["magnitude"]["median_F_rem"] == m_rem and lab["detail"]["magnitude"]["median_F_ins"] == m_ins, lab["MAGNITUDE"])
ni_frames = sum(1 for v in vals if v["NI_rem"] <= 0.10 and v["NI_ins"] <= 0.10)
ni_med = (med([v["NI_rem"] for v in vals]), med([v["NI_ins"] for v in vals]))
ni_pass = ni_frames >= 26 and ni_med[0] <= 0.10 and ni_med[1] <= 0.10
INFO["noninferiority"] = {"frames": ni_frames, "median_rem": ni_med[0], "median_ins": ni_med[1], "passes": ni_pass}
check(S, f"H non-inferiority: {ni_frames}/36 frames with both differences ≤ 0.10 (≥ 26), medians {ni_med[0]:.4f}, {ni_med[1]:.4f} ≤ 0.10 -> passes",
      ni_pass and lab["detail"]["noninferiority"] == {"frames": ni_frames, "median_rem": ni_med[0], "median_ins": ni_med[1], "passes": True})
position_evaluable = lock["models"]["p70"]["position_evaluable"]["evaluable"] and lock["models"]["p70"]["position_evaluable"]["median_ratio"] >= 0.5
stage = holm({name: fam[name]["p"] for name in ("position", "direction", "B", "H")})
floors = {"position": 0.10, "direction": None, "B": 0.10, "H": 0.05}
passes = {name: stage[name] and (floors[name] is None or fam[name]["median"] >= floors[name]) and (ni_pass if name == "H" else True)
          for name in ("position", "direction", "B", "H")}
position = "POSITION_SPECIFIC" if passes["position"] else "POSITION_SPECIFICITY_NOT_ESTABLISHED"
direction = "REVERSAL_DIRECTIONAL" if passes["direction"] else "REVERSAL_NOT_ESTABLISHED"
collinear = lock["models"]["p70"]["collinearity"]["median"] >= 0.9
near = lock["models"]["p70"]["principal_cosine"]["cosine"] >= 0.98
b_label = "PER_LENGTH_ADVANTAGE" if passes["B"] else ("NO_ADVANTAGE_COLLINEAR" if collinear else "NO_ADVANTAGE")
h_label = ("HELD_OUT_AXIS_NONINFERIOR" if passes["H"] else "HELD_OUT_AXIS_NOT_ESTABLISHED") + ("_NEAR_REDUNDANT" if near else "")
check(S, "70M Holm stage over position, direction, B and H (α 1/40, by rank), with floors 0.10/–/0.10/0.05 and H's non-inferiority: "
      + ", ".join(f"{n} {fam[n]['count']}/36 med {fam[n]['median']:.4f}" for n in ("position", "direction", "B", "H")),
      position == lab["POSITION"] and direction == lab["DIRECTION"] and b_label == lab["B"] and h_label == lab["H"]
      and lab["detail"]["stage2"] == {"position": passes["position"], "direction": passes["direction"]}
      and lab["detail"]["stage3"] == {"B": passes["B"], "H": passes["H"]} and position_evaluable,
      {"mine": [position, direction, b_label, h_label], "recorded": [lab["POSITION"], lab["DIRECTION"], lab["B"], lab["H"]],
       "position_evaluable": position_evaluable, "collinear": collinear, "near_redundant": near})

# PS
margins = lock["models"]["p70"]["calibration"]["margins"]
e_rem, e_ins = margins["epsilon_rem"], margins["epsilon_ins"]
ps_mine = {}
ps_rows = {}
for u in ("DX", "MD", "GRAD"):
    dev_r, dev_i = [], []
    for f in ids:
        x = fr[f]
        n_e, s_e = meas[f][f"NEC-{u}@two"], meas[f][f"SUF-{u}@two"]
        dev_r.append(x[f"NEC-{u}"] - ps_pred(x, f"NEC-{u}", n_e["rho_read"], n_e["lambda_read"]))
        dev_i.append(x[f"SUF-{u}"] - ps_pred(x, f"SUF-{u}", s_e["rho_read"], s_e["lambda_read"]))
    agree = sum(1 for a, b in zip(dev_r, dev_i) if abs(a) <= e_rem and abs(b) <= e_ins)
    sm = {"rem": med(dev_r), "ins": med(dev_i)}
    ps_mine[u] = {"agree": agree, "signed_rem": sm["rem"], "signed_ins": sm["ins"],
                  "passes": agree >= 27 and all(abs(v) <= 0.05 for v in sm.values()),
                  "agree_rem_only": sum(1 for a in dev_r if abs(a) <= e_rem), "agree_ins_only": sum(1 for b in dev_i if abs(b) <= e_ins)}
    ps_rows[u] = (dev_r, dev_i)
ps_label = "PROJECTION_SUFFICIENT" if all(v["passes"] for v in ps_mine.values()) else "PROJECTION_SUFFICIENCY_NOT_SUPPORTED"
INFO["ps"] = ps_mine
rec_ps = score["ps"]["edits"]
ps_same = all(rec_ps[u]["agree"] == ps_mine[u]["agree"] and rec_ps[u]["signed_medians"]["rem_plus"] == ps_mine[u]["signed_rem"]
              and rec_ps[u]["signed_medians"]["ins_plus"] == ps_mine[u]["signed_ins"] and rec_ps[u]["passes"] == ps_mine[u]["passes"] for u in ps_mine)
check(S, f"PS: margins ε_rem {e_rem}, ε_ins {e_ins} (informative); agreement DX {ps_mine['DX']['agree']}, MD {ps_mine['MD']['agree']}, GRAD {ps_mine['GRAD']['agree']} of 36 against 27 -> {ps_label}",
      ps_label == lab["PS"] == score["ps"]["label"] and ps_same and margins["informative"], {u: (v["agree"], round(v["signed_rem"], 4), round(v["signed_ins"], 4)) for u, v in ps_mine.items()})

# rho and lambda: recompute from the saved realized change and stage 1's captures of RESID_PRE.L3@p_c (bit-identical plain runs)
prim = lock["models"]["p70"]["reads"]["primary"]
w_c = torch.tensor(prim["covectors"][0], dtype=torch.float64)
w_hat = w_c / torch.linalg.vector_norm(w_c)
rho_err = lam_err = 0.0
p_c = {e["frame_id"]: len(e["prefix_ids"]) for e in payload["frames"]}
for f in ids:
    caps = stage1_caps[f]
    key = f"RESID_PRE.L3@{p_c[f]}"
    x_ref, x_two = caps["ref"][key].double().reshape(-1), caps["two"][key].double().reshape(-1)
    dx = x_two - x_ref
    centred = dx - dx.mean()
    read = (centred @ w_hat) * w_hat
    s = float(torch.linalg.vector_norm(read))
    off = centred - read
    u_off = off / torch.linalg.vector_norm(off)
    dr = float(dx @ w_c)
    for u in ("DX", "MD", "GRAD"):
        for side in ("NEC", "SUF"):
            e = meas[f][f"{side}-{u}@two"]
            delta = e["delta_read"].double()
            sign = -1.0 if side == "NEC" else 1.0
            rho = sign * float(delta @ w_c) / dr
            lam = sign * float((delta - delta.mean()) @ u_off) / s
            rho_err = max(rho_err, abs(rho - e["rho_read"]))
            lam_err = max(lam_err, abs(lam - e["lambda_read"]))
INFO["rho_lambda_recompute_max_abs"] = [rho_err, lam_err]
check(S, "the recorded realized ρ and λ of the 216 DX/MD/GRAD runs recompute from their saved realized change and stage 1's captures (≤ 1e-12)",
      rho_err <= 1e-12 and lam_err <= 1e-12, {"rho": rho_err, "lambda": lam_err})

# PT
pt_tab = table["models"]["p70"]["pt"]
cal = lock["models"]["p70"]["calibration"]
counts, informative = {}, {}
for arm, rows_ in pt_tab.items():
    informative[arm] = all(r["informative"] for r in rows_)
    counts[arm] = sum(1 for r in rows_ if (not weak[r["frame"]]) and math.isfinite(fr[r["frame"]][arm])
                      and abs(fr[r["frame"]][arm] - r["prediction"]) <= r["tau"])
inf_arms = [a for a in counts if informative[a]]
if len(inf_arms) * 2 < len(counts):
    pt_label = "PT_NOT_EVALUABLE"
else:
    pt_label = "FRAMES_WITHIN_SPREAD" if all(counts[a] >= 27 for a in inf_arms) else "FRAMES_NOT_WITHIN_SPREAD"
INFO["pt_counts"] = counts
check(S, "PT: per-arm frames within τ of the committed predictions, against 27: " + ", ".join(f"{a} {c}" for a, c in sorted(counts.items())) + f" -> {pt_label}",
      pt_label == lab["PT"] == score["pt"]["label"] and counts == score["pt"]["counts"] and sorted(inf_arms) == score["pt"]["informative_arms"])
# the table's informative flags from τ (DX by the median rule)
tau_ok = True
for arm, rows_ in pt_tab.items():
    taus = [r["tau"] for r in rows_]
    expect = (med(taus) <= 0.20) if arm.endswith("-DX") else None
    for r in rows_:
        tau_ok &= r["informative"] == (expect if expect is not None else r["tau"] <= 0.20)
check(S, "PT's informative flags follow from τ (≤ 0.20; DX by its median over C): all 8 arms informative", tau_ok and len(inf_arms) == 8)


# PT's predictions and τ, re-derived from the lock's frozen ladders and OFF medians at the table's ρ and λ
def pooled(ladders):
    return [(rho, med([dict(p)[rho] for p in ladders])) for rho in [r for r, _ in ladders[0]]]


def tau_of(ladders, rho):
    errs = []
    for i, pts in enumerate(ladders):
        others = [o for j, o in enumerate(ladders) if j != i]
        errs.append(abs(interp(pts, rho) - interp(pooled(others), rho)))
    errs = sorted(e for e in errs if math.isfinite(e))
    return max(0.02, errs[math.ceil(Fraction(90, 100) * len(errs)) - 1])


lad = {True: [[tuple(p) for p in pts] for pts in cal["removal_ladders"]], False: [[tuple(p) for p in pts] for pts in cal["install_ladders"]]}
pool = {k: pooled(v) for k, v in lad.items()}
pred_err = tau_err = 0.0
for arm, rows_ in pt_tab.items():
    removal = arm.startswith("NEC-")
    for r in rows_:
        pred = interp(pool[removal], r["rho"]) + r["lambda"] * (cal["off_median_rem"] if removal else cal["off_median_ins"])
        pred_err = max(pred_err, abs(pred - r["prediction"]))
        tau_err = max(tau_err, abs(tau_of(lad[removal], r["rho"]) - r["tau"]))
INFO["pt_prediction_recompute_max_abs"] = [pred_err, tau_err]
check(S, "the table's 288 PT predictions and τ recompute from the lock's ladders and OFF medians at the table's ρ, λ (≤ 1e-12)",
      pred_err <= 1e-12 and tau_err <= 1e-12, {"prediction": pred_err, "tau": tau_err})

# PER_ITEM
cells, by_noun, ps_cells = [], {}, []
ladder_names = [n for n, _ in REM_RUNGS + INS_RUNGS if n] + ["NEC-OFF", "SUF-OFF", "NEC-DX", "SUF-DX"]
for f in ids:
    ref = contrasts[f]["ref"]
    fl = contrasts[f]["two"] - ref
    for n in range(len(fl)):
        if not float(fl[n]) <= -1.0:
            continue
        nf = {name: float((meas[f][f"{name}@two"]["contrasts"][n] - ref[n]) / fl[n]) for name in ladder_names}
        cells.append({"F_rem": nf["NEC-READ"], "F_ins": nf["SUF-READ"]})
        by_noun.setdefault(n, []).append(nf["SUF-READ"])
        ps_cells.append((nf, {a: meas[f][f"{a}@two"]["rho_read"] for a in ("NEC-DX", "SUF-DX")}, {a: meas[f][f"{a}@two"]["lambda_read"] for a in ("NEC-DX", "SUF-DX")}))
share_rem = sum(1 for c in cells if abs(c["F_rem"]) <= 0.2) / len(cells)
share_ins = sum(1 for c in cells if abs(c["F_ins"] - 1.0) <= 0.2) / len(cells)
eps_noun = lock["models"]["p70"]["epsilon_noun"]
agree = 0
for nf, rho, lam in ps_cells:
    ok = True
    for a in ("NEC-DX", "SUF-DX"):
        p = ps_pred(nf, a, rho[a], lam[a])
        ok = ok and math.isfinite(p) and abs(nf[a] - p) <= eps_noun["epsilon"]
    agree += int(ok)
noun_share = agree / len(ps_cells)
exceptions = {}
for seed in (20261015, 20261001):
    exc = []
    for n, xs in by_noun.items():
        m = med(xs)
        up = boot_interval(xs, seed)[1]
        if m < 0.8 and up < 0.9:
            exc.append(n)
    exceptions[seed] = exc
low_nouns = sorted((n, round(med(xs), 4), len(xs)) for n, xs in by_noun.items() if med(xs) < 0.8)
per_item = {}
for seed in (20261015, 20261001):
    ok = len(cells) >= 300 and share_rem >= 0.8 and share_ins >= 0.8 and len(exceptions[seed]) <= 4 and noun_share >= 0.75
    per_item[seed] = "PER_ITEM_COMPLETE" if ok else ("NOT_EVALUABLE" if len(cells) < 300 else "PER_ITEM_INCOMPLETE")
INFO["per_item"] = {"cells": len(cells), "share_rem": share_rem, "share_ins": share_ins, "nouns": len(by_noun), "low_median_nouns": low_nouns,
                    "exceptions_seed_20261015": exceptions[20261015], "exceptions_seed_20261001": exceptions[20261001],
                    "noun_ps_share": noun_share, "ps_cells": len(ps_cells), "epsilon_noun": eps_noun}
check(S, f"PER_ITEM: {len(cells)} cells (≥ 300); shares {share_rem:.4f} and {share_ins:.4f} (≥ 0.80); exception nouns {len(exceptions[20261015])} (≤ 4; same under either seed); "
      f"noun-level PS on DX {noun_share:.4f} (≥ 0.75, ε_noun {eps_noun['epsilon']}) -> {per_item[20261015]}",
      per_item[20261015] == per_item[20261001] == lab["PER_ITEM"] == score["per_item"]["label"] and len(cells) == score["per_item"]["cells"]
      and noun_share == score["per_item"]["noun_ps_share"] and eps_noun["informative"], INFO["per_item"])
# the recorded per-noun medians and upper bounds (reported, in score.reported? no: only the label) -- compare via the runner below

# PC
pc_vals = [{"N": fr[f]["NEC-BOFF"] - fr[f]["NEC-BREAD"], "S": fr[f]["SUF-BREAD"] - fr[f]["SUF-BOFF"]} for f in ids]
pcN, pcS = [v["N"] for v in pc_vals], [v["S"] for v in pc_vals]
pc_fam = {"R": (count_pos(pcN), tail(36, count_pos(pcN)), med(pcN)), "I": (count_pos(pcS), tail(36, count_pos(pcS)), med(pcS))}
pc_stage = holm({"R": pc_fam["R"][1], "I": pc_fam["I"][1]})
pc_label = "PC_PASSED" if (pc_stage["R"] and pc_fam["R"][2] >= 0.05 and pc_stage["I"] and pc_fam["I"][2] >= 0.05) else "PC_FAILED"
bread_void = any("void" in meas[f][t] for f in ids for t in ("NEC-BREAD@two", "SUF-BREAD@two", "NEC-BOFF@two", "SUF-BOFF@two"))
INFO["pc"] = {"R": [pc_fam["R"][0], pc_fam["R"][2]], "I": [pc_fam["I"][0], pc_fam["I"][2]]}
check(S, f"PC: BREAD/BOFF R count {pc_fam['R'][0]}/36 (median {pc_fam['R'][2]:.4f}), I count {pc_fam['I'][0]}/36 (median {pc_fam['I'][2]:.4f}); Holm 26/25, floors 0.05 -> {pc_label}",
      pc_label == lab["PC"] == "PC_PASSED" and not bread_void and score["precondition"]["count"] >= 30)
check(S, "no arm voided, no gate failure: voided {}, void_runs {}, failures {} in the result and the file",
      score["voided"] == {} and score["void_runs"] == {} and score["failures"] == {} and saved["failures"] == {} and not voids)
mine_labels = {"PRIMARY": primary, "MAGNITUDE": magnitude, "POSITION": position, "DIRECTION": direction, "B": b_label, "H": h_label, "PS": ps_label,
               "PT": pt_label, "PER_ITEM": per_item[20261015], "PC": pc_label}
check(S, "all ten recomputed components equal the recorded label, confirm-result.labels and the state's",
      all(lab[k] == v for k, v in mine_labels.items()) and confirm["labels"]["p70"] == lab and state["phases"]["confirm"]["results"]["p70"]["score"]["label"] == lab,
      mine_labels)

# ---------------------------------------------------------------------------- the runner's own scoring (allowed, pure) reproduces the result
S = "3b runner cross-check"
again = run102.normalized(runner._score("p70", lock, table, saved, schedule))
check(S, "Runner._score on the saved measurements reproduces the recorded score byte for byte (the report's G6)",
      canon(again) == canon(confirm["results"]["p70"]["score"]) == canon(state["phases"]["confirm"]["results"]["p70"]["score"]))

# ---------------------------------------------------------------------------- 4. the 160M verdict
S = "4 verdict"
check(S, "the committed discovery record: status stop, stop CONSUMPTION_NOT_CONCENTRATED, content digest verifies, = the lock's discovery entry",
      content_ok(discovery) and discovery["status"] == "stop" and discovery["stop"] == "CONSUMPTION_NOT_CONCENTRATED"
      and lock["discovery"] == {"status": "stop", "stop": "CONSUMPTION_NOT_CONCENTRATED"} and (discovery.get("md1") or {}).get("stop") == "CONSUMPTION_NOT_CONCENTRATED"
      and (discovery.get("md1") or {}).get("found") in (False, None), {"status": discovery["status"], "stop": discovery["stop"]})
expected_verdict = {"verdict": "MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED", "scope": lock["scope"], "answers": "H1 is answered negatively for MD-1 as frozen"}
check(S, "design §8.6: a discovery stop -> MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED, 'H1 is answered negatively for MD-1 as frozen', the locked scope; no appended component",
      confirm["verdict"] == expected_verdict == state["phases"]["confirm"]["verdict"] and "appended" not in confirm["verdict"], confirm["verdict"])
v1 = rt.verdict_160m(None, discovery_stop="CONSUMPTION_NOT_CONCENTRATED", behavior_absent=False, incident=False, pc="PC_PASSED")
v2 = run102.Runner._verdict_from(lock["discovery"], lock.get("stopped", {}), {"p70": {"score": again}})
v3 = rt.verdict_160m(None, discovery_stop="CONSUMPTION_NOT_CONCENTRATED", behavior_absent=False, incident=False, pc="PC_FAILED")
check(S, "rt.verdict_160m and Runner._verdict_from give the recorded verdict; a failed PC would not be appended to a stop either",
      run102.normalized(v1) == run102.normalized(v2) == confirm["verdict"] and "appended" not in v3, {"pc_failed_case": v3.get("appended")})

# ---------------------------------------------------------------------------- 5. the report
S = "5 report"
lab_lines = dict(re.findall(r"^\| (\w+) \| `([A-Z_]+)` \|$", report_md, flags=re.M))
check(S, "report.md lists exactly the ten recorded components", lab_lines == {k: v for k, v in lab.items() if k != "detail"}, lab_lines)
check(S, "report.md states the verdict and the scope; precondition 36/36; voided arms none",
      "**160M verdict:** `MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`" in report_md and f"Scope: {lock['scope']}." in report_md
      and "Precondition 36/36; voided arms: none." in report_md and "appended" not in report_md and " + `" not in report_md)
check(S, "report.md says 'No label says that a variable has no causal role' and that the reviews are AI reviews",
      "No label says that a variable has no causal role." in report_md and "Every review of this run is an AI review unless a human is named." in report_md)
rep = dict((m[0], (m[1], m[2], m[3])) for m in re.findall(r"^- median (\w+): (\S+) \(95 % bootstrap \[(\S+), (\S+)\]\)$", report_md, flags=re.M))
medians_ok, iv_new, iv_old = True, {}, {}
for name in ("N", "S", "Z", "A_neg", "B", "H", "F_rem", "F_ins"):
    series = [v[name] for v in vals]
    m = med(series)
    medians_ok &= name in rep and float(rep[name][0]) == m and repr(m) == rep[name][0]
    iv_new[name] = boot_interval(series, 20261015)
    iv_old[name] = boot_interval(series, 20261001)
rep_iv = {name: [float(rep[name][1].rstrip(",")), float(rep[name][2])] for name in rep}
match_old = all(rep_iv[n] == iv_old[n] for n in rep_iv)
match_new = all(rep_iv[n] == iv_new[n] for n in rep_iv)
INFO["intervals"] = {"report": rep_iv, "seed_20261015": iv_new, "seed_20261001": iv_old}
check(S, "the report's eight medians equal my recomputed medians exactly (same repr)", medians_ok and len(rep) == 8, {n: rep[n][0] for n in rep})
check(S, "the report's bootstrap intervals equal the LOCKED seed 20261015 (10,000 resamples)", match_new,
      {"matches_seed_20261001_instead": match_old})
rec_med = score["reported"]["medians"]
check(S, "the report's numbers equal the result's reported medians and intervals", all(rec_med[n]["median"] == float(rep[n][0]) and rec_med[n]["interval"] == rep_iv[n] for n in rep))
check(S, "report.md's rendering time lies in the report run's window", "Rendered 2026-10-17T15:20:38+00:00" in report_md
      and run_report["started"] <= "2026-10-17T15:20:38" <= run_report["finished"])

# ---------------------------------------------------------------------------- 6. the runs
S = "6 runs"
check(S, "both run records: exit 0, refused [], argv [phase], head = HEAD; confirm's sentinel names HEAD and the start",
      run_confirm["exit_code"] == 0 == run_report["exit_code"] and run_confirm["refused"] == [] == run_report["refused"]
      and run_confirm["argv"] == ["confirm"] and run_report["argv"] == ["report"] and sentinel.strip() == f"confirm launched at {run_confirm['started']} on {HEAD}",
      {"confirm": [run_confirm["started"], run_confirm["finished"]], "report": [run_report["started"], run_report["finished"]]})
check(S, "confirm's model_loads = [[pythia-70m-deduped, e93a9faa...]] (rt.P70's pin); the report's is []",
      run_confirm["model_loads"] == [["EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"]] == [[rt.P70.spec.model_id, rt.P70.spec.revision]]
      and run_report["model_loads"] == [])
check(S, "the run records' code digests equal the committed run.py, read_transfer.py and launcher",
      run_confirm["run_py_sha256"] == run_report["run_py_sha256"] == sha_file(EXP / "run.py") == git_blob_sha256("HEAD", "experiments/102-blind-read-discovery-transfer/run.py")
      and run_confirm["read_transfer_sha256"] == sha_file(REPO / "src/neural_decompiler/read_transfer.py")
      and run_confirm["launcher_sha256"] == sha_file(EXP / "evidence/launch_102.py") == git_blob_sha256("HEAD", "experiments/102-blind-read-discovery-transfer/evidence/launch_102.py"))


def allowed_target(path: str) -> bool:
    rel = os.path.relpath(path, REPO)
    base = os.path.basename(path)
    return rel.startswith("outputs/experiment-102/") or (os.path.dirname(rel) == "experiments/102-blind-read-discovery-transfer"
                                                         and re.fullmatch(r"\.?(confirm-result\.json|report\.md)(\.[a-z0-9_]+\.part)?", base) is not None)


writes_c = [p for _, paths in run_confirm["allowed_writes"] for p in paths]
writes_r = [p for _, paths in run_report["allowed_writes"] for p in paths]
targets_c = sorted({os.path.relpath(p, REPO) for p in writes_c if not p.endswith(".part")})
targets_r = sorted({os.path.relpath(p, REPO) for p in writes_r if not p.endswith(".part")})
check(S, "writes went only to outputs/experiment-102/, confirm-result.json and report.md (each through a .part file and a rename)",
      all(allowed_target(p) for p in writes_c + writes_r)
      and targets_c == sorted(["outputs/experiment-102/.run.lock", "outputs/experiment-102/confirm/p70.pt",
                               "experiments/102-blind-read-discovery-transfer/confirm-result.json", "outputs/experiment-102/results.json"])
      and targets_r == sorted(["outputs/experiment-102/.run.lock", "experiments/102-blind-read-discovery-transfer/report.md", "outputs/experiment-102/results.json"]),
      {"confirm": targets_c, "report": targets_r, "confirm_results_json_writes": sum(1 for e, p in run_confirm["allowed_writes"] if e == "os.rename" and p[1].endswith("results.json"))})
leftover = [str(p.relative_to(REPO)) for d in (EXP, OUT, OUT / "confirm") for p in d.glob(".*.part")]
check(S, "no .part file or incident file is left", not leftover and not list(EXP.glob("incident-*.json")), leftover)
st = dict(state)
digest = st.pop("state_sha256")
check(S, "the state digest verifies; its confirm block = {complete, commit HEAD, results and verdict = the file's}; no running mark or incident anywhere",
      digest == sha_bytes(canon(st).encode()) and state["phases"]["confirm"]["status"] == "complete" and state["phases"]["confirm"]["commit"] == HEAD
      and canon(state["phases"]["confirm"]["results"]) == canon(confirm["results"]) and canon(state["phases"]["confirm"]["verdict"]) == canon(confirm["verdict"])
      and not any("running" in b or b.get("incidents") for b in state["phases"].values() if isinstance(b, dict))
      and state["phases"]["report"]["status"] == "rendered", {"report_block": state["phases"]["report"]})
prev = json.loads(json.dumps(st))
del prev["ledgers"]["confirm|p70"]
del prev["phases"]["confirm"]
report_block = prev["phases"].pop("report", None)
prev_text = canon({**prev, "state_sha256": sha_bytes(canon(prev).encode("utf-8"))}) + "\n"
prev_sha = sha_bytes(prev_text.encode("utf-8"))
check(S, "the state minus {confirm|p70, phases.confirm, phases.report} reproduces the stage-1-time state byte for byte (file sha256 eb620ddc... in the stage-1 review)",
      prev_sha == "eb620ddc0c406a2a70e8af5db98e0fc8dd5901b3a2a1f6fa855faa82b874a09b", prev_sha)


def mtime_utc(path: Path) -> str:
    return datetime.datetime.fromtimestamp(path.stat().st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


times = {"p70.pt": mtime_utc(OUT / "confirm/p70.pt"), "confirm-result.json": mtime_utc(EXP / "confirm-result.json"), "report.md": mtime_utc(EXP / "report.md"),
         "results.json": mtime_utc(OUT / "results.json")}
check(S, "file mtimes lie in their runs' windows (p70.pt and confirm-result.json in confirm's; report.md and results.json in the report's); the result's 'at' too",
      run_confirm["started"][:-1] <= times["p70.pt"] <= run_confirm["finished"][:-1] and run_confirm["started"][:-1] <= times["confirm-result.json"] <= run_confirm["finished"][:-1]
      and run_report["started"][:-1] <= times["report.md"] <= run_report["finished"][:-1] and run_report["started"][:-1] <= times["results.json"] <= run_report["finished"][:-1]
      and run_confirm["started"][:19] <= confirm["at"][:19] <= run_confirm["finished"][:19], {**times, "result_at": confirm["at"]})
check(S, "the runtime recorded in the result equals stage 1's (and 020's reference via check_runtime)", confirm["results"]["p70"]["runtime"] == table["models"]["p70"]["runtime"],
      confirm["results"]["p70"]["runtime"])
check(S, "the result's design and plan pins, versions and configuration equal the lock's and the table's",
      confirm["design"] == lock["design"] == table["design"] and confirm["plan"] == lock["plan"] == table["plan"] and confirm["versions"] == lock["versions"] == table["versions"]
      and confirm["configuration"] == lock["configuration"] == table["configuration"])

INFO["guard"] = {"refused": guard.AUDIT["refused"], "model_refusals": guard.AUDIT["model_refusals"], "subprocess_count": len(guard.AUDIT["subprocess"])}
print(json.dumps(INFO, indent=1, default=str)[:20000])
n_fail = sum(1 for r in RESULTS if not r["ok"])
print(f"\n{len(RESULTS)} checks, {n_fail} failed")
with open(f"{SP}/verify_results.json", "w", encoding="utf-8") as handle:
    json.dump({"results": RESULTS, "info": INFO}, handle, indent=1, default=str)
