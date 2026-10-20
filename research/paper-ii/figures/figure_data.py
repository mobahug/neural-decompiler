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
}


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
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
