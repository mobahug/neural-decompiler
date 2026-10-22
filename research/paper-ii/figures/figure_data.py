#!/usr/bin/env python3
"""Extract every value the paper II figures plot from committed records only (``git show <commit>:<path>``).

Each value set records its source (path, commit, key path). No value is computed beyond selecting and joining by the
records' own frame pairing. N-BEST's per-frame values are read as the records store them: 104's `null_values.N-BEST` is
the per-frame larger of its two best-ranked sets; in 105 both of D₂'s rankings give one set, {L22.H11, L23.H11, L23.H13}
(`x.n_best`). Run from the repository root:

    .venv/bin/python research/paper-ii/figures/figure_data.py

It writes ``research/paper-ii/figures/figure-data.json``.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "figure-data.json"

SOURCES = {
    "confirm_103": ("experiments/103-multi-stage-read-discovery/confirm-result.json", "1a19d0c"),
    "confirm_104": ("experiments/104-read-specificity-controls/confirm-result.json", "ab10ec0"),
    "confirm_105": ("experiments/105-cross-template-read/confirm-result.json", "24b0b46"),
    "lock_104": ("experiments/104-read-specificity-controls/preregistration-lock.json", "d73568f"),
    "lock_105": ("experiments/105-cross-template-read/preregistration-lock.json", "d67befe"),
    "discovery_103": ("experiments/103-multi-stage-read-discovery/discovery-410m.json", "759d4ef"),
    "md2_103": ("experiments/103-multi-stage-read-discovery/md2-record.json", "c49984d"),
    "discovery_105": ("experiments/105-cross-template-read/discovery-105.json", "1a9a11a"),
    "frames_105": ("experiments/105-cross-template-read/frames-105.json", "d073751"),
    "confirmation_104": ("experiments/104-read-specificity-controls/confirmation-104.json", "daebe73"),
    "confirm_106": ("experiments/106-position-test/confirm-result.json", "4d1a374"),
}

E101 = "experiments/101-read-component-intervention"
E102 = "experiments/102-blind-read-discovery-transfer"
E103 = "experiments/103-multi-stage-read-discovery"
E104 = "experiments/104-read-specificity-controls"
E105 = "experiments/105-cross-template-read"

# F5: every phase of 101-105 that froze frames, committed a procedure with its retrodiction record, locked, or ran a
# model, in commit order. (experiment, kind, label, models, commit, record, run record or (run record, its commit)).
# Kinds: frames (a frame set frozen); procedure (MD-1 or MD-2 committed with its retrodiction record); lock; contract
# (neutral prompts only); gate (spent data: calibration, retrodiction, reproduction); discovery (on frames the model
# had never run); stage1 (101's and 102's first confirmation stage: the reference runs on the confirmation frames and
# the per-frame prediction table, committed before any intervention); confirmation (once, on frames no model had run).
# The models are checked against each run record of the guarded launcher. Not drawn: launcher rehearsals and smoke tests
# (101), 102's verify re-derivations of its retrodiction and discovery, the locks' weight reads (101's and 102's locks
# loaded 70M's weights; no lock ran a prompt) and 101's report-phase read of 70M's weights.
F5_EVENTS = [
    ("101", "frames", "C₁₀₁", [], "a857f9a", f"{E101}/confirmation-v1.json", None),
    ("101", "gate", "D", ["70m"], "d502777", f"{E101}/calibration-v1.json", (f"{E101}/evidence/calibrate-2026-10-14/production_run.json", "3621eec")),
    ("101", "lock", "lock", [], "961e814", f"{E101}/preregistration-lock.json", None),
    ("101", "stage1", "C₁₀₁", ["70m"], "59d8ec4", f"{E101}/stage1/table.json", (f"{E101}/evidence/stage1-2026-10-14/production_run_20261014T130926706170Z.json", "f4e3a06")),
    ("101", "confirmation", "C₁₀₁", ["70m"], "a9b6b33", f"{E101}/evidence/closure-2026-10-14.md", f"{E101}/evidence/confirm-2026-10-14/production_run_20261014T174234317359Z.json"),
    ("102", "frames", "C", [], "b002ba8", f"{E102}/confirmation-v1.json", None),
    ("102", "contract", "neutral", ["160m"], "5a319b5", f"{E102}/contract-v1.json", f"{E102}/evidence/contract-2026-10-17/run-contract-2026-10-17T065237.569806Z.json"),
    ("102", "procedure", "MD-1", [], "2e270d7", f"{E102}/md1-record.json", None),
    ("102", "gate", "D", ["70m"], "2e270d7", f"{E102}/md1-record.json", f"{E102}/evidence/retrodict-2026-10-17/run-retrodict-2026-10-17T065401.173843Z.json"),
    ("102", "discovery", "D (stop)", ["160m"], "c5de9b7", f"{E102}/discovery-160m.json", f"{E102}/evidence/discover-2026-10-17/run-discover-2026-10-17T071445.097325Z.json"),
    ("102", "gate", "D", ["70m"], "03c777d", f"{E102}/calibration-p70.json", f"{E102}/evidence/calibrate-2026-10-17/run-calibrate-2026-10-17T074902.510474Z.json"),
    ("102", "lock", "lock", [], "2c79faf", f"{E102}/preregistration-lock.json", None),
    ("102", "stage1", "C", ["70m"], "c06f96a", f"{E102}/stage1-table.json", f"{E102}/evidence/stage1-2026-10-17/run-stage1-2026-10-17T081034.276639Z.json"),
    ("102", "confirmation", "C", ["70m"], "fcb11c5", f"{E102}/confirm-result.json", f"{E102}/evidence/confirm-2026-10-17/run-confirm-2026-10-17T151528.920301Z.json"),
    ("103", "frames", "C₃", [], "13252e5", f"{E103}/confirmation-103.json", None),
    ("103", "contract", "neutral", ["410m"], "0b279e8", f"{E103}/contract-410m.json", f"{E103}/evidence/contract-2026-10-18/run-contract-2026-10-18T154035.348256Z.json"),
    ("103", "procedure", "MD-2", [], "c49984d", f"{E103}/md2-record.json", None),
    ("103", "gate", "D", ["70m", "160m"], "c49984d", f"{E103}/md2-record.json", f"{E103}/evidence/retrodict-2026-10-18/run-retrodict-2026-10-18T154648.187587Z.json"),
    ("103", "discovery", "D", ["410m"], "759d4ef", f"{E103}/discovery-410m.json", f"{E103}/evidence/discover-2026-10-18/run-discover-2026-10-18T155444.828661Z.json"),
    ("103", "lock", "lock", [], "ebcae3d", f"{E103}/preregistration-lock.json", None),
    ("103", "confirmation", "C₃", ["70m", "160m", "410m"], "1a19d0c", f"{E103}/confirm-result.json", f"{E103}/evidence/confirm-2026-10-18/run-confirm-2026-10-18T171602.618772Z.json"),
    ("104", "frames", "C₄", [], "daebe73", f"{E104}/confirmation-104.json", None),
    ("104", "gate", "D", ["70m", "160m", "410m"], "093a841", f"{E104}/reproduction.json", f"{E104}/evidence/reproduce-2026-10-19/run-reproduce-2026-10-19T075744.482450Z.json"),
    ("104", "lock", "lock", [], "d73568f", f"{E104}/preregistration-lock.json", None),
    ("104", "confirmation", "C₄", ["70m", "160m", "410m"], "ab10ec0", f"{E104}/confirm-result.json", f"{E104}/evidence/confirm-2026-10-19/run-confirm-2026-10-19T083859.076862Z.json"),
    ("105", "frames", "D₂, C₂", [], "d073751", f"{E105}/frames-105.json", None),
    ("105", "gate", "D", ["70m", "410m"], "2ef0768", f"{E105}/reproduction.json", f"{E105}/evidence/reproduce-2026-10-20/run-reproduce-2026-10-20T193022.781086Z.json"),
    ("105", "discovery", "D₂", ["410m"], "1a9a11a", f"{E105}/discovery-105.json", f"{E105}/evidence/discover-2026-10-20/run-discover-2026-10-20T194513.640381Z.json"),
    ("105", "lock", "lock", [], "d67befe", f"{E105}/preregistration-lock.json", None),
    ("105", "confirmation", "C₂", ["70m", "160m", "410m"], "24b0b46", f"{E105}/confirm-result.json", f"{E105}/evidence/confirm-2026-10-20/run-confirm-2026-10-20T211030.739673Z.json"),
]


def git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def models_loaded(record: dict[str, Any]) -> list[str]:
    """The models a guarded launcher's run record loaded: ``model_loads`` (102-105), or the model ids that 101's
    launcher records name."""
    loads = record.get("model_loads")
    names = [(m[0] if isinstance(m, list) else str(m)) for m in loads] if isinstance(loads, list) else re.findall(r"pythia-[0-9]+m-deduped", json.dumps(record))
    return sorted({re.search(r"pythia-([0-9]+m)", name).group(1) for name in names})


def timeline() -> dict[str, Any]:
    """F5's events, each with its commit's date; refuses a run record whose models differ from the event's, and events
    out of commit order."""
    events = []
    for exp, kind, label, models, commit, record, run in F5_EVENTS:
        git("cat-file", "-e", f"{commit}:{record}")
        event = {"experiment": exp, "kind": kind, "label": label, "models": models, "commit": commit, "record": record,
                 "date": git("show", "-s", "--format=%cI", commit).strip()}
        if run is not None:
            path, run_commit = run if isinstance(run, tuple) else (run, commit)
            blob = subprocess.run(["git", "--no-optional-locks", "show", f"{run_commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
            loaded = models_loaded(json.loads(blob))
            if loaded != sorted(models):
                raise SystemExit(f"F5 {exp} {kind} {label}: the run record loads {loaded}, the event says {sorted(models)}")
            event["run_record"] = {"path": path, "commit": run_commit, "blob_sha256": hashlib.sha256(blob).hexdigest()}
        events.append(event)
    if [e["date"] for e in events] != sorted(e["date"] for e in events):
        raise SystemExit("F5: the events are not in commit order")
    return {"events": events}


def show(path: str, commit: str) -> dict[str, Any]:
    blob = subprocess.run(["git", "--no-optional-locks", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
    return json.loads(blob)


def provenance(name: str, key: str) -> dict[str, str]:
    path, commit = SOURCES[name]
    return {"path": path, "commit": commit, "key": key}


def main() -> None:
    rec = {name: show(*SOURCES[name]) for name in SOURCES}
    blobs = {name: hashlib.sha256(subprocess.run(["git", "--no-optional-locks", "show", f"{c}:{p}"], cwd=ROOT, capture_output=True,
                                                 check=True).stdout).hexdigest() for name, (p, c) in SOURCES.items()}
    data: dict[str, Any] = {"sources": {name: {"path": p, "commit": c, "blob_sha256": blobs[name]} for name, (p, c) in SOURCES.items()}}

    # F1: the 410M read's per-frame rec on the three fresh confirmation sets, with each set's preregistered comparator.
    s103 = rec["confirm_103"]["results"]["p410"]["score"]
    s104 = rec["confirm_104"]["results"]["p410"]["score"]
    s105 = rec["confirm_105"]["results"]["p410"]["score"]
    t104 = rec["lock_104"]["models"]["p410"]["names"]["T"]
    x105 = rec["lock_105"]["models"]["p410"]["names"]["X:T"]
    data["F1"] = {
        "C3": {"T": s103["per_frame"]["T"]["rec"], "comparator": s103["random_rec"],
               "comparator_label": "same-layer control R (one forced set)",
               "provenance": [provenance("confirm_103", "results.p410.score.per_frame.T.rec"), provenance("confirm_103", "results.p410.score.random_rec")]},
        "C4": {"T": s104["per_set"][t104]["rec"], "comparator": s104["null_values"]["N-BEST"],
               "comparator_label": "best-ranked disjoint heads (N-BEST)",
               "provenance": [provenance("confirm_104", f"results.p410.score.per_set.{t104}.rec"), provenance("confirm_104", "results.p410.score.null_values.N-BEST")]},
        "C2": {"T": s105["per_set"][x105]["rec"], "comparator": s105["x"]["n_best"],
               "comparator_label": "best-ranked disjoint heads (N-BEST)",
               "provenance": [provenance("confirm_105", f"results.p410.score.per_set.{x105}.rec"), provenance("confirm_105", "results.p410.score.x.n_best")]},
    }

    # F4: the paired comparison, C₂ against C₄, joined by frames-105.json's `paired` numbers and confirmation-104.json.
    number_to_c4 = {int(e["number"]): e["frame_id"] for e in rec["confirmation_104"]["frames"]}
    pairs = [(e["frame_id"], number_to_c4[int(e["paired"])], int(e["number"]), int(e["paired"])) for e in rec["frames_105"]["c2"] if e.get("paired") is not None]
    f4 = {}
    for tag, label in (("p410", "410M: T₄₁₀"), ("p160", "160M: T₁₆₀"), ("p70", "70M: T₇₀")):
        k5 = rec["lock_105"]["models"][tag]["names"]["X:T" if tag == "p410" else "T"]
        k4 = rec["lock_104"]["models"][tag]["names"]["T"]
        c2 = rec["confirm_105"]["results"][tag]["score"]["per_set"][k5]["rec"]
        c4 = rec["confirm_104"]["results"][tag]["score"]["per_set"][k4]["rec"]
        f4[tag] = {"label": label, "points": [{"c2_frame": a, "c4_frame": b, "c2_row": n, "c4_number": m, "c2": c2[a], "c4": c4[b]} for a, b, n, m in pairs],
                   "provenance": [provenance("confirm_105", f"results.{tag}.score.per_set.{k5}.rec"), provenance("confirm_104", f"results.{tag}.score.per_set.{k4}.rec"),
                                  provenance("frames_105", "c2[].paired"), provenance("confirmation_104", "frames[].number")]}
    data["F4"] = f4

    # F2: the cue-position consumption profiles R_c(l) and the stages each discovery formed.
    def profile(md2: dict[str, Any]) -> list[float]:
        r_c = md2["profiles"]["r_c"]
        return [float(r_c[str(layer)]) for layer in range(len(r_c))]

    d103, d105, m103 = rec["discovery_103"]["md2"], rec["discovery_105"]["md2"], rec["md2_103"]["models"]
    data["F2"] = {
        "410M on D (template 1)": {"r_c": profile(d103), "stages": [s["layer"] for s in d103["stages"]], "read": d103["chain"]["read_set"],
                                   "provenance": [provenance("discovery_103", "md2.profiles.r_c"), provenance("discovery_103", "md2.stages")]},
        "410M on D₂ (template 2)": {"r_c": profile(d105), "stages": [s["layer"] for s in d105["stages"]], "read": d105["chain"]["read_set"],
                                    "provenance": [provenance("discovery_105", "md2.profiles.r_c"), provenance("discovery_105", "md2.stages")]},
        "160M on D": {"r_c": profile(m103["p160"]), "stages": [s["layer"] for s in m103["p160"]["stages"]], "read": m103["p160"]["chain"]["read_set"],
                      "provenance": [provenance("md2_103", "models.p160.profiles.r_c")]},
        "70M on D": {"r_c": profile(m103["p70"]), "stages": [s["layer"] for s in m103["p70"]["stages"]], "read": m103["p70"]["chain"]["read_set"],
                     "provenance": [provenance("md2_103", "models.p70.profiles.r_c")]},
    }

    # F3: 410M's members: T and T − {h} on C₄ (104) and C₂ (105), per frame.
    n104, n105 = rec["lock_104"]["models"]["p410"]["names"], rec["lock_105"]["models"]["p410"]["names"]
    f3 = {}
    for name4, name5, label in (("T", "X:T", "T₄₁₀"), ("MEMBER-L07.H02", "X:MEMBER-L07.H02", "T₄₁₀ − L07.H02"),
                                ("MEMBER-L07.H10", "X:MEMBER-L07.H10", "T₄₁₀ − L07.H10"), ("MEMBER-L17.H04", "X:MEMBER-L17.H04", "T₄₁₀ − L17.H04")):
        f3[label] = {"C4": s104["per_set"][n104[name4]]["rec"], "C2": s105["per_set"][n105[name5]]["rec"],
                     "provenance": [provenance("confirm_104", f"results.p410.score.per_set.{n104[name4]}.rec"),
                                    provenance("confirm_105", f"results.p410.score.per_set.{n105[name5]}.rec")]}
    data["F3"] = f3

    # F5: the protocol and data timeline of 101-105.
    data["F5"] = timeline()

    # F6: Experiment 106 on C₆: T's per-frame rec at distance 1 and 2, and the parts of its distance-2 output read from the
    # cue's position and from the inserted word " very".
    f6 = {}
    for tag, label in (("p410", "410M: T₄₁₀"), ("p160", "160M: T₁₆₀"), ("p70", "70M: T₇₀")):
        score = rec["confirm_106"]["results"][tag]["score"]
        arms = (("d1_whole", "d1", "T-whole"), ("d2_whole", "d2", "T-whole"), ("d2_cue", "d2", "T-cue"), ("d2_mid", "d2", "T-mid"))
        f6[tag] = {"label": label, **{key: score[distance]["per_arm"][arm]["rec"] for key, distance, arm in arms},
                   "provenance": [provenance("confirm_106", f"results.{tag}.score.{distance}.per_arm.{arm}.rec") for _, distance, arm in arms]}
    data["F6"] = f6
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
