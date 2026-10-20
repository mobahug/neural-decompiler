#!/usr/bin/env python3
"""Run Experiment 105 through isolated phases (design revision 6:
``docs/superpowers/specs/2026-10-19-experiment-105-cross-template-read-design.md``).

- **``validate``** checks the pins, 103's and 104's committed records and their digests, the code binding (every file
  103's discovery record binds), the 84 candidates' eligibility and prompts, G7's sources and the ledgers'
  authentication; it writes nothing.
- **``freeze``** builds D₂ and C₂ (the tokenizer only) from the committed human check: each paired row as kept, else its
  checked alternate, else the next kept spare: ``frames-105.json``.
- **``reproduce``** is the gate on spent data: (a) the adapter's ``analyse`` on 103's 410M archive must give 103's
  committed record; (b) 36 410M runs on two D1 frames must equal the archive bit for bit; (e) the discovery path, end
  to end, on 70M over D must reproduce 102's archive, 103's joints and 103's 70M MD-2 record: ``reproduction.json``.
- **``discover``** runs MD-2 v1 (103's code, through a strict adapter) once on 410M over D₂: ``discovery-105.json``.
- **``lock``** (no forward pass) binds every set and arm, the manifests and the bindings: ``preregistration-lock.json``
  and ``preregistration.md``.
- **``confirm``** runs every C₂ patch once (70M, then 410M, then 160M): ``confirm-result.json``.
- **``report``** recomputes every score and the answer from the saved contrasts and renders ``report.md``.

Integrity: 102's, 103's and 104's machinery (the Executor's ledgers and exact-once accounting, the guards, atomic
records, the run lock, run ids, records before the state, the recovery of an interrupted run).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = ROOT
EXPERIMENT = "105"
EXPERIMENT_DIR = "experiments/105-cross-template-read"
RUNNER_PATH = f"{EXPERIMENT_DIR}/run.py"
EXP102 = "experiments/102-blind-read-discovery-transfer"
EXP103 = "experiments/103-multi-stage-read-discovery"
EXP104 = "experiments/104-read-specificity-controls"


def _load_104() -> Any:
    """104's runner as a library (and, through it, 103's and 102's); 104 is closed, so it is frozen at its last commit."""
    name = "experiment_104_run"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / EXP104 / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


run104 = _load_104()
run103 = run104.run103
run102 = run104.run102
from neural_decompiler import cue_rotation as cr  # noqa: E402
from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import read_chain as md2  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_intervention as ri  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402
from neural_decompiler import readout_decompilation as rd  # noqa: E402
from neural_decompiler.models import ModelSpec, load_model, seed_runtime, validate_runtime  # noqa: E402
from neural_decompiler.provenance import collect_versions  # noqa: E402

PhaseError = rt.PhaseError
IncidentError = rt.IncidentError
DESIGN = {"path": "docs/superpowers/specs/2026-10-19-experiment-105-cross-template-read-design.md", "revision": 6, "commit": "12c1d62"}
SCOPE = ("105 v1; MD-2 v1 (frozen) blind on Pythia-410M-deduped over a second sentence frame (a prepositional object); 103's reads "
         "(T410, T160, T70) across frames; the cue directly before the adjective (held fixed by the frozen code); coordinated one/two "
         "noun-number agreement; joint head-output patching at the target position; invariance of the localization to the sentence "
         "frame, not a general number read; not the model's algorithm; no claim of composition between the heads")
MODELS = run103.MODELS
MODEL_ORDER = ("p70", "p410", "p160")
FILES = {"human_check": "human-linguistic-check.json", "frames": "frames-105.json", "reproduction": "reproduction.json",
         "discovery": "discovery-105.json", "lock": "preregistration-lock.json", "preregistration": "preregistration.md",
         "confirm": "confirm-result.json", "report": "report.md"}
DURABLE = ("frames", "reproduction", "discovery", "lock", "confirm")
PHASES = ("validate", "freeze", "reproduce", "discover", "lock", "confirm", "report")
MODEL_PHASES = ("reproduce", "discover", "confirm")
RECORDS_103 = {"md2": "md2-record.json", "discovery": "discovery-410m.json", "confirmation": "confirmation-103.json",
               "human_check": "human-linguistic-check.json", "contract": "contract-410m.json"}
RECORDS_104 = {"lock": "preregistration-lock.json", "confirmation": "confirmation-104.json", "reproduction": "reproduction.json",
               "confirm": "confirm-result.json"}
PINS_103 = {**run104.LOCK_103_FILES, "human_check": "6e3f6fbacbc40eacb9f87cc06b4dcd03c002a89ea7050dd7337d805a2e80ce10",
            "contract": "fcfd60dd35233824c5353902e3af30d30ce1402ad0706c48f05cb0fbaec64ddc"}
PINS_104 = {"lock": "81a8d9d5806a9478bc701e9f83ddd5d97704558cb2c55e912239a45c7bf4ff4d",
            "confirmation": "1f12f47827c2d4a0e25647ce6189e359f2379581601498a47a2ea516c03e32c6",
            "reproduction": "2e509f81fdeec1d8828e57356edecb41ed5839f601ee6211c75bb48fc15dba04",
            "confirm": "447a210ba4b0c94783d354396339ca19fd704ebce28ac5b90c67509412497a83"}
ARCHIVES = {"p410": "outputs/experiment-103/measurements/discover-p410.pt", "p70_rounds": "outputs/experiment-102/measurements/retrodict-p70-a1.pt",
            "p70_joints": "outputs/experiment-103/measurements/retrodict-p70-a1.pt"}
ARCHIVE_PINS = {"p410": "3b13572513404f9181eed2c6245d8f2f45b776de9d9eeea738fc7f3170ebd8f2",
                "p70_rounds": "c9ff91053c214ae5af91ce024a902e77364fea26444029f268936fc484b96c11",
                "p70_joints": "04b7bca5df7553e958a5c6d386c1822357c8852d16485ef536a86ac8730759bd"}
LEDGERS_104 = ("confirm|p160", "confirm|p410", "confirm|p70", "reproduce|p160|a1", "reproduce|p410|a1", "reproduce|p70|a1")
TEMPLATE_ID = pm.COORDINATED_TEMPLATE  # the code's class "one adjective token after the cue" (pm.Frame enforces it)
FRAME_ID_FORMAT = "np-prep-105-{number}"
FAMILY = "template 2: a prepositional object"
PREPOSITIONS = ("with", "on", "through", "against", "across", "toward")  # design §2: no particle, no numeral idiom
ALTERNATE_OFFSET = 100  # a paired row n's alternate is numbered n + 100
LABELS = {"ref": "ref", "two": "two", "three": "three", "many": "many"}
N_FRAMES = 36
N_ALL, N_CUE = 100, 50
SEED_ALL, SEED_CUE = 20261020, 20261021
TOP_K = 6
CORE = ("L07.H02", "L17.H04")
T410 = ("L07.H02", "L07.H10", "L17.H04")
GATE_FRAMES = ("coordinated-adjective-2", "coordinated-adjective-fresh-1")  # D's first two D1 frames in pool order
GATE_PROFILES = (("PROFc", 0), ("PROFc", 7), ("PROFt", 7), ("PROFc", 17), ("PROFt", 17))
GATE_HEADS = ("L07.H02", "L17.H04")
EXCLUDED_410 = ("measurements", "ledgers", "accounting", "g3_max")  # what 103's discover added after analyse
EXCLUDED_70 = ("measurements", "accounting", "runtime", "checks")  # what 103's retrodict added after analyse
REPRODUCE_CAP = 2
GATE_E_COUNTS = {"rounds": 2736, "joints": 288}  # design §6(e): 144 + 864 + 1,728 round contrasts and 288 joint contrasts on 70M

# (number, paired frame (C₃ or C₄) or None, occupation, verb phrase with its preposition, adjective); design §4 and its appendix.
D2_ROWS = (
    (301, 101, "florist", "decorated with", "lovely"), (302, 105, "toymaker", "flipped through", "silly"), (303, 110, "climber", "scraped against", "ragged"),
    (304, 114, "cleaner", "wiped with", "moist"), (305, 115, "knitter", "worked with", "coarse"), (306, 120, "lumberjack", "pushed against", "mature"),
    (307, 122, "surveyor", "reported on", "rural"), (308, 130, "critic", "sat through", "terrible"), (309, 133, "botanist", "traveled across", "tropical"),
    (310, 140, "realtor", "walked through", "humid"), (311, 141, "farmer", "relied on", "fertile"), (312, 143, "landlord", "walked toward", "vacant"),
    (313, 152, "grocer", "cooked with", "canned"), (314, 154, "cook", "garnished with", "grated"), (315, 155, "waiter", "pointed toward", "boiled"),
    (316, 159, "bartender", "reached toward", "peeled"), (317, 160, "gardener", "strolled across", "pleasant"), (318, 166, "locksmith", "worked on", "tricky"),
    (319, 167, "jeweler", "searched through", "metallic"), (320, 168, "vendor", "snacked on", "fiery"), (321, 169, "electrician", "sorted through", "faulty"),
    (322, 170, "geologist", "hiked across", "coastal"), (323, 171, "hiker", "edged toward", "slippery"), (324, 172, "pharmacist", "experimented with", "potent"),
    (325, 173, "cyclist", "leaned against", "curved"), (326, 174, "designer", "settled on", "vibrant"), (327, 175, "mechanic", "stumbled across", "useless"),
    (328, 176, "carpenter", "crawled across", "uneven"), (329, 177, "plumber", "rummaged through", "usable"), (330, 178, "nutritionist", "commented on", "organic"),
    (331, 180, "chemist", "warned against", "harmful"), (332, 181, "winemaker", "nodded toward", "acidic"), (333, 182, "camper", "rested against", "burnt"),
    (334, 183, "janitor", "stepped across", "soaked"), (335, 184, "photographer", "hiked toward", "scenic"), (336, 185, "courier", "raced against", "speedy"),
)
C2_ROWS = (
    (337, 186, "engineer", "focused on", "robust"), (338, 187, "appraiser", "dealt with", "genuine"), (339, 190, "curator", "bid on", "expensive"),
    (340, 191, "cashier", "flicked through", "unused"), (341, 192, "mailman", "went through", "damaged"), (342, 193, "merchant", "competed against", "imported"),
    (343, 194, "shopkeeper", "glanced toward", "woven"), (344, 195, "innkeeper", "feasted on", "homemade"), (345, 196, "technician", "tinkered with", "electric"),
    (346, 198, "upholsterer", "hurried toward", "ripped"), (347, 199, "collector", "dug through", "discarded"), (348, 200, "sculptor", "labored on", "unfinished"),
    (349, 202, "fisherman", "struggled against", "tangled"), (350, 204, "porter", "stumbled against", "filled"), (351, 205, "confectioner", "competed with", "layered"),
    (352, 206, "builder", "braced against", "reinforced"), (353, 207, "inspector", "cautioned against", "flawed"), (354, 208, "decorator", "walked across", "painted"),
    (355, 210, "dentist", "motioned toward", "coated"), (356, 211, "illustrator", "gestured toward", "colorful"), (357, 212, "seamstress", "cut across", "dotted"),
    (358, 213, "cobbler", "tapped on", "durable"), (359, 214, "farmhand", "chewed on", "fibrous"), (360, 215, "installer", "struggled with", "flexible"),
    (361, 216, "welder", "cut through", "hardened"), (362, 217, "trucker", "backed against", "loaded"), (363, 218, "hotelier", "strolled through", "luxurious"),
    (364, 220, "skater", "glided across", "polished"), (365, 221, "potter", "turned toward", "porous"), (366, 222, "ranger", "trekked across", "pristine"),
    (367, 223, "caterer", "fried with", "refined"), (368, 224, "roofer", "climbed across", "seamless"), (369, 225, "secretary", "sifted through", "shredded"),
    (370, 226, "trapper", "waded across", "swollen"), (371, 227, "manufacturer", "sewed with", "synthetic"), (372, 229, "landscaper", "strode toward", "trimmed"),
)
SPARE_ROWS = (
    (373, None, "tinsmith", "toiled with", "heated"), (374, None, "physicist", "played with", "magnetic"), (375, None, "historian", "lectured on", "medieval"),
    (376, None, "woodcarver", "remarked on", "carved"), (377, None, "postmaster", "leafed through", "stamped"), (378, None, "recycler", "waded through", "crushed"),
    (379, None, "machinist", "knocked against", "molded"), (380, None, "deckhand", "pressed against", "fixed"), (381, None, "architect", "paced across", "spacious"),
    (382, None, "waitress", "hurried across", "slick"), (383, None, "optician", "squinted toward", "concave"), (384, None, "mountaineer", "climbed toward", "conical"),
)
ROWS = {row[0]: row for row in (*D2_ROWS, *C2_ROWS, *SPARE_ROWS)}
_json = run102._json
_write_atomic = run102._write_atomic
_save_durably = run102._save_durably
_remove_durably = run102._remove_durably
jsonable = run102.jsonable
normalized = run102.normalized
one_at_a_time = run102.one_at_a_time
Executor = run102.Executor
canonical = run103.canonical
ledger_digest = run103.ledger_digest
frame_from_entry = run103.frame_from_entry
all_cue_sequences = run103.all_cue_sequences
verify_snapshot = run103.verify_snapshot
canonical_heads = run104.canonical_heads
draw_sets = run104.draw_sets
nearest_rank = run104.nearest_rank
proxy = run104.proxy


class MismatchError(IncidentError):
    """A gate check that differs while the environment checks hold: a wiring or code defect (design §6)."""


class EnvironmentMismatch(IncidentError):
    """A fresh run on spent data differs from its archive: not a code defect; 105 stops for a reviewed design revision
    (design §6, as 104 §8)."""


def as_environment(error: IncidentError) -> IncidentError:
    """Gate (e): 103's round code raises an incident on a G3 value above the tolerance ("G3: …") and on an L0 patch that
    does not reproduce the plain logits ("G0: the L0 …"); on spent data these are the environment's, as in (b) (the
    review's N1). Any other incident stays one."""
    return EnvironmentMismatch(f"(e) {error}") if str(error).startswith(("G3:", "G0: the L0")) else error


def memory_note() -> dict[str, Any]:
    """macOS's free, inactive and speculative pages and its swap use (design §10); empty where unavailable."""
    import re
    import subprocess

    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+) bytes", vm).group(1))
        pages = sum(int(re.search(rf"Pages {name}:\s+(\d+)", vm).group(1)) for name in ("free", "inactive", "speculative"))
        swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        return {"pages_gib": round(page * pages / 1024 ** 3, 2), "swap": swap}
    except Exception:  # noqa: BLE001 - a note, never a failure
        return {}


def text_of(row: Sequence[Any]) -> str:
    return f"The {row[2]} {row[3]} {{cue}} {row[4]}"


def scientific_changes(paths: Sequence[str]) -> list[str]:
    runners = (RUNNER_PATH, f"{EXP104}/run.py", f"{EXP103}/run.py", f"{EXP102}/run.py")
    return sorted(path for path in paths if path.startswith("src/") or path in runners)


def module_digests(paths: Sequence[str]) -> dict[str, str]:
    return {path: rc.file_sha256(CODE_ROOT / path) for path in sorted(paths)}


def core_outcome(read_set: Sequence[str] | None, core: Sequence[str] = CORE) -> str:
    """H2 (design §3): both core heads, one, or neither; ``NO_READ`` without a read."""
    if read_set is None:
        return "NO_READ"
    found = sum(1 for head in core if head in set(read_set))
    return {2: "CORE_SAME", 1: "CORE_PARTIAL", 0: "CORE_NEITHER"}[found]


def h2_of(chain: Mapping[str, Any], t410: Sequence[str] = T410, core: Sequence[str] = CORE) -> dict[str, Any]:
    """H2 from MD-2's chain (design §3): computed only for a read (no stop); a NOT_REPLICATED candidate's overlap with
    T₄₁₀ is reported, with no force."""
    read_set = list(chain["read_set"]) if chain.get("stop") is None and chain.get("read_set") else None
    return {"outcome": core_outcome(read_set, core), "exact": read_set is not None and set(read_set) == set(t410),
            "size": len(read_set) if read_set else None, "shared_with_t410": sorted(set(read_set or ()) & set(t410)),
            "candidate_overlap": (sorted(set(chain.get("read_set") or ()) & set(t410)) if read_set is None and chain.get("read_set") else None)}


def h1_of(record: Mapping[str, Any]) -> dict[str, Any]:
    """H1's stage check (design §3): T₂'s stage layers, checked against {7, 17} only when MD-2 returned a read."""
    chain = record.get("chain") or {}
    found = chain.get("stop") is None and bool(chain.get("read_set"))
    layers = sorted(int(layer) for layer, _ in record.get("stage_layers", [])) if found else []
    return {"found": found, "stage_layers": layers, "stages_are_7_and_17": layers == [7, 17]}


def robustness_h2(cell: Mapping[str, Any], core: Sequence[str] = CORE) -> dict[str, Any]:
    """H2 in one cell of MD-2's robustness map; a cell whose decision needed a joint that was not measured is
    ``UNMEASURED``, with its message (design §5, calibration item 4)."""
    decision = cell.get("decision")
    if decision is None:
        return {"rule": cell.get("rule"), "value": cell.get("value"), "h2": "UNMEASURED", "unmeasured": cell.get("unmeasured"), "decision": None}
    read_set = decision["read_set"] if decision.get("stop") is None and decision.get("read_set") else None
    return {"rule": cell.get("rule"), "value": cell.get("value"), "h2": core_outcome(read_set, core), "decision": decision}


def average_ranks(values: Sequence[float]) -> list[float]:
    """Ranks from 1 for the smallest value, a tie taking its average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return out


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Spearman's correlation of paired values (average ranks for ties); None below 3 pairs or without variance."""
    if len(a) != len(b):
        raise ValueError("Spearman's correlation needs paired values")
    if len(a) < 3:
        return None
    ra, rb = average_ranks(a), average_ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def plain_median(values: Sequence[float]) -> float | None:
    return md2.median(values) if values else None


def paired_analysis(pairs: Sequence[Mapping[str, Any]], c2_rec: Mapping[str, float], c4_rec: Mapping[str, float], c2_weak: Sequence[str],
                    c4_weak: Sequence[str]) -> dict[str, Any]:
    """One read's paired comparison (design §3; descriptive, no force): over the pairs with neither frame weak, Spearman's
    correlation of ``rec`` on C₂ against ``rec`` on C₄ and the median paired difference (C₂ − C₄), overall, by the cue's
    shift ``p_c(C₂) − p_c(C₄)`` and by preposition; and every pair's row."""
    rows, used = [], []
    for pair in pairs:
        weak = pair["c2"] in set(c2_weak) or pair["c4"] in set(c4_weak)
        row = {"number": pair["number"], "paired": pair["paired"], "shift": pair["shift"], "preposition": pair["preposition"],
               "c2": float(c2_rec[pair["c2"]]), "c4": float(c4_rec[pair["c4"]]), "weak": weak}
        rows.append(row)
        if not weak and math.isfinite(row["c2"]) and math.isfinite(row["c4"]):
            used.append(row)

    def summary(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {"n": len(group), "median_difference": plain_median([row["c2"] - row["c4"] for row in group]),
                "median_c2": plain_median([row["c2"] for row in group]), "median_c4": plain_median([row["c4"] for row in group])}

    return {"pairs": len(rows), **summary(used), "excluded": [row["number"] for row in rows if row not in used],
            "spearman": spearman([row["c2"] for row in used], [row["c4"] for row in used]),
            "by_shift": {str(shift): summary([row for row in used if row["shift"] == shift]) for shift in sorted({row["shift"] for row in used})},
            "by_preposition": {prep: summary([row for row in used if row["preposition"] == prep]) for prep in sorted({row["preposition"] for row in used})},
            "rows": rows}


# §8's preregistered readings (rendered mechanically; the review's N7).
READINGS = {
    ("X_READ_TRANSFERS", "CORE_SAME"): "The read found on template 1 carries the effect on template 2, beyond the best other heads; and MD-2, blind, "
                                       "picks its two needed heads again. The localization is invariant to the frame (the subject, the verb, and the noun "
                                       "phrase's role, which is a prepositional object in every row), with adjacency, cue and adjective held fixed.",
    ("X_READ_TRANSFERS", "CORE_PARTIAL"): "The read transfers. MD-2's choice differs in one core head; read it with the calibration (ranks, coverage, "
                                          "robustness cells). The difference may come from MD-2's thresholds, not the model.",
    ("X_READ_TRANSFERS", "CORE_NEITHER"): "The read transfers, but MD-2 picks different heads on template 2. Its output depends on the frame, while the "
                                          "old read still carries the effect.",
    ("X_READ_TRANSFERS", "NO_READ"): "The read transfers, while the recipe stops on template 2: the recipe is fragile across frames.",
    ("X_READ_TRANSFERS_NOT_SPECIFIC", "any"): "T₄₁₀ carries the effect on template 2, and other heads carry a comparable share there: it is not "
                                              "beyond the best other heads.",
    ("X_READ_NOT_TRANSFERRED", "T2_CARRIES"): "The localization shifted with the frame: MD-2's template-2 read carries the effect on fresh template-2 "
                                              "frames, and T₄₁₀ does not. With CORE_SAME, the shift is in T₄₁₀'s other heads or in T₂'s added ones.",
    ("X_READ_NOT_TRANSFERRED", "T2_NOT_CARRIES"): "No compact set of heads tested carries the template-2 effect at p_t.",
    ("NOT_EVALUABLE", "any"): "Not evaluable.",
}
VERSUS_READINGS = {"BEATS": "MD-2's template-2 read carries more than the transferred read, by more than the margin in enough frames. "
                            "Re-discovery on the new frame adds value.",
                   "NOT_BEATS": "The transferred read is not shown to do worse than MD-2's template-2 read.",
                   "COINCIDES": "MD-2 found exactly T₄₁₀ again.",
                   "NOT_TESTED": "Not tested (an incident in 410M's runs, the precondition failed, or T₂ does not carry)."}
T2_CARRIES = ("T2_READ_NOT_SPECIFIC_VS_RANDOM_HEADS", "T2_READ_NOT_SPECIFIC_VS_CUE_ATTENDING_HEADS", "T2_READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS",
              "T2_READ_SET_SPECIFIC")  # T2_ rows 4–7
QUALIFICATION = "the two heads are in T₂, among other stages or heads"


def reading(p410: Mapping[str, Any], stage_layers: Sequence[int] | None) -> dict[str, Any]:
    """§8's reading row for 410M's answer, the first that matches, with the CORE_SAME qualification (|T₂| > 3, or stage
    layers other than {7, 17}) and T2_VS_T410's reading."""
    label = p410["x_label"]["label"]
    h2 = p410.get("h2") or {}
    outcome = h2.get("outcome")
    if label in ("X_NOT_EVALUABLE_INCIDENT", "X_CONFIRMATION_NOT_EVALUABLE"):
        key = ("NOT_EVALUABLE", "any")
    elif label == "X_READ_TRANSFERS":
        key = (label, outcome if outcome in ("CORE_SAME", "CORE_PARTIAL", "CORE_NEITHER") else "NO_READ")
    elif label == "X_READ_TRANSFERS_NOT_SPECIFIC":
        key = (label, "any")
    else:
        key = (label, "T2_CARRIES" if p410.get("t2_label") in T2_CARRIES else "T2_NOT_CARRIES")
    qualified = outcome == "CORE_SAME" and ((h2.get("size") or 0) > 3 or stage_layers is None or sorted(stage_layers) != [7, 17])
    versus = p410.get("t2_vs_t410")
    return {"row": list(key), "reading": READINGS[key], "qualification": QUALIFICATION if qualified else None,
            "stage_layers": None if stage_layers is None else sorted(stage_layers), "t2_vs_t410": versus,
            "t2_vs_t410_reading": VERSUS_READINGS.get(versus) if versus else None}


# ---------------------------------------------------------------------------
# MD-2 v1 through a strict adapter (design §5; the review's S3, route ii).


@dataclass(frozen=True)
class MD2Setup:
    """The three values 103's MD-2 code reads from its setup."""

    d_split: int = md1.D_SPLIT_SIZE
    thresholds: Mapping[str, float] = field(default_factory=lambda: dict(md2.THRESHOLDS))
    behavior_min: int = md1.BEHAVIOR_MIN

    def to_json(self) -> dict[str, Any]:
        return {"d_split": int(self.d_split), "thresholds": dict(self.thresholds), "behavior_min": int(self.behavior_min)}


class MD2Adapter:
    """103's MD-2 orchestration, unchanged (the functions of 103's class), bound to 105's executor and nothing else: any
    other attribute 103's code reaches raises."""

    __slots__ = ("setup", "_executor")
    md2_rounds = run103.Runner.md2_rounds
    analyse = run103.Runner.analyse
    joint_plan = run103.Runner.joint_plan
    run_joint = run103.Runner.run_joint
    tables = run103.Runner.__dict__["tables"]
    dla = run103.Runner.__dict__["dla"]
    arms = run103.Runner.__dict__["arms"]
    joint_detail = run103.Runner.__dict__["joint_detail"]
    joint_per_frame = run103.Runner.__dict__["joint_per_frame"]

    def __init__(self, setup: MD2Setup, executor: Callable[..., Any]) -> None:
        self.setup = setup
        self._executor = executor

    def executor(self, state: dict[str, Any], ledger: str, keys: Sequence[str], *, model: Any, config: rt.ModelConfig,
                 forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int]) -> Any:
        return self._executor(state, ledger, keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"103's MD-2 code reached {name!r}, which 105's adapter does not provide")


@dataclass(frozen=True)
class _DlaWeights:
    """Gate (a)'s shim: what ``dla`` reads of the weights, from the archive's own ``dla_inputs``."""

    ln_final_w: torch.Tensor
    eps: float


@dataclass(frozen=True)
class _DlaNouns:
    dw: torch.Tensor


def dla_shim(dla_inputs: Mapping[str, Any]) -> tuple[_DlaWeights, _DlaNouns, tuple[int, ...]]:
    """``dw`` is u_bar as one row and ``scorable`` is (0,), so ``dw[scorable].mean(0)`` is u_bar exactly."""
    return (_DlaWeights(dla_inputs["gamma"], float(dla_inputs["eps"])), _DlaNouns(dla_inputs["u_bar"].reshape(1, -1)), (0,))


def encoded(record: Mapping[str, Any]) -> dict[str, Any]:
    """A record as ``write_file`` stores it (before its digest)."""
    return ri.encode_nonfinite(jsonable(dict(record)))


# ---------------------------------------------------------------------------
# The sets (design §7).


def control_plan(read_set: Sequence[str], *, attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None],
                 dla: Mapping[str, float | None], n_layers: int, n_heads: int, greedy: Sequence[Sequence[str]], b_attn: Sequence[str] | None) -> dict[str, Any]:
    """104's control plan (its ``control_plan``) with 105's seeds: T; N-ALL and N-CUE; N-BEST; the members; B-DLA and
    B-TOP; the descriptive arms."""
    t = canonical_heads(read_set)
    k = len(t)
    heads = md1.all_heads(n_layers, n_heads)
    t_layers = {md1.label_parts(label)[0] for label in t}
    all_pool = [label for label in heads if label not in t]
    cue_pool = [label for label in heads if label not in t and md1.label_parts(label)[0] not in t_layers
                and attention.get(label) is not None and math.isfinite(float(attention[label])) and float(attention[label]) >= md2.ATTENTION_MIN]
    plan: dict[str, Any] = {
        "T": t, "k": k, "pools": {"N-ALL": all_pool, "N-CUE": cue_pool},
        "nulls": {"N-ALL": draw_sets(all_pool, k, N_ALL, SEED_ALL), "N-CUE": draw_sets(cue_pool, k, N_CUE, SEED_CUE)},
        "n_best": {"singleton": canonical_heads(md2.top_k({h: singleton_d1.get(h) for h in all_pool}, k)),
                   "dla": canonical_heads(md2.top_k({h: dla.get(h) for h in all_pool}, k))},
        "members": {label: [h for h in t if h != label] for label in t} if k >= 2 else {},
        "selection": {"B-DLA": canonical_heads(md2.top_k(dla, k)), "B-TOP": canonical_heads(md2.top_k(singleton_d1, k))},
    }
    plan["selection_coincides"] = {name: set(heads_) == set(t) for name, heads_ in plan["selection"].items()}
    descriptive: dict[str, list[str]] = {}
    index = next((i for i, heads_ in enumerate(greedy) if set(heads_) == set(t)), None)
    if index is not None:
        for step, heads_ in enumerate(greedy[index + 1:], start=1):
            descriptive[f"GREEDY+{step}"] = canonical_heads(heads_)
    for kk in range(1, TOP_K + 1):
        descriptive[f"DLA-TOP{kk}"] = canonical_heads(md2.top_k(dla, kk))
        descriptive[f"SINGLETON-TOP{kk}"] = canonical_heads(md2.top_k(singleton_d1, kk))
    if b_attn:
        descriptive["B-ATTN"] = canonical_heads(b_attn)
    descriptive["ALL-LAYERS"] = [label for layer in sorted(t_layers) for label in md1.heads_of_layer(layer, n_heads)]
    descriptive["U-CUE"] = list(cue_pool)
    descriptive["U-OUT"] = list(all_pool)
    plan["descriptive"] = descriptive
    return plan


def t410_plan(t410: Sequence[str], *, singleton_d1: Mapping[str, float | None], dla: Mapping[str, float | None], n_layers: int, n_heads: int,
              source: str, descriptive: bool) -> dict[str, Any]:
    """T₄₁₀'s cross-frame arms (design §7): T₄₁₀, its N-BEST (outside T₄₁₀, by the given tables), its members, and,
    unless T₂ is T₄₁₀, U-OUT and ALL-LAYERS."""
    t = canonical_heads(t410)
    outside = [label for label in md1.all_heads(n_layers, n_heads) if label not in t]
    plan = {"T": t, "tables": source,
            "n_best": {"singleton": canonical_heads(md2.top_k({h: singleton_d1.get(h) for h in outside}, len(t))),
                       "dla": canonical_heads(md2.top_k({h: dla.get(h) for h in outside}, len(t)))},
            "members": {label: [h for h in t if h != label] for label in t} if len(t) >= 2 else {}, "descriptive": {}}
    if descriptive:
        layers = sorted({md1.label_parts(label)[0] for label in t})
        plan["descriptive"] = {"U-OUT": list(outside), "ALL-LAYERS": [label for layer in layers for label in md1.heads_of_layer(layer, n_heads)]}
    return plan


def plan_arms(named: Sequence[tuple[str, Sequence[str]]]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The distinct head sets to measure (``S0`` is the first named set) and every named set's key."""
    sets: dict[str, list[str]] = {}
    key_of: dict[tuple[str, ...], str] = {}
    names: dict[str, str] = {}
    for name, heads in named:
        heads_t = tuple(canonical_heads(heads))
        if not heads_t:
            raise PhaseError(f"{name} is an empty set")
        if name in names:
            raise PhaseError(f"the set name {name} repeats")
        if heads_t not in key_of:
            key_of[heads_t] = f"S{len(key_of)}"
            sets[key_of[heads_t]] = list(heads_t)
        names[name] = key_of[heads_t]
    return sets, names


def named_sets_104(plan: Mapping[str, Any], prefix: str = "") -> list[tuple[str, list[str]]]:
    """104's naming of a control plan's sets (its ``plan_arms``), with an optional prefix."""
    named: list[tuple[str, list[str]]] = [(f"{prefix}T", plan["T"])]
    for null in ("N-ALL", "N-CUE"):
        named += [(f"{prefix}{null}-{i:03d}", heads) for i, heads in enumerate(plan["nulls"][null])]
    named += [(f"{prefix}N-BEST-{name.upper()}", heads) for name, heads in plan["n_best"].items()]
    named += [(f"{prefix}MEMBER-{label}", heads) for label, heads in plan["members"].items()]
    named += [(f"{prefix}{name}", heads) for name, heads in plan["selection"].items()]
    named += [(f"{prefix}{name}", heads) for name, heads in plan["descriptive"].items()]
    return named


def named_sets_t410(plan: Mapping[str, Any]) -> list[tuple[str, list[str]]]:
    named: list[tuple[str, list[str]]] = [("X:T", plan["T"])]
    named += [(f"X:N-BEST-{name.upper()}", heads) for name, heads in plan["n_best"].items()]
    named += [(f"X:MEMBER-{label}", heads) for label, heads in plan["members"].items()]
    named += [(f"X:{name}", heads) for name, heads in plan["descriptive"].items()]
    return named


# ---------------------------------------------------------------------------
# The runner.


@dataclass(frozen=True)
class Setup:
    """What a phase reads besides its records (production's, or a test world's, which the real repository refuses)."""

    name: str
    models: Mapping[str, rt.ModelConfig]
    d_ids: tuple[str, ...]  # 102's D, for the gate
    n_frames: int
    precondition: int
    md2: MD2Setup
    gate_frames: tuple[str, ...] = GATE_FRAMES
    gate_heads: tuple[str, ...] = GATE_HEADS
    gate_profiles: tuple[tuple[str, int], ...] = GATE_PROFILES
    t410: tuple[str, ...] = T410  # 103's 410M read (checked against 103's discovery record)
    core: tuple[str, ...] = CORE  # its heads 104 found NEEDED (checked against 104's result)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "models": {tag: config.to_json() for tag, config in self.models.items()}, "d_ids": list(self.d_ids),
                "n_frames": int(self.n_frames), "precondition": int(self.precondition), "md2": self.md2.to_json(), "gate_frames": list(self.gate_frames),
                "gate_heads": list(self.gate_heads), "gate_profiles": [list(item) for item in self.gate_profiles], "t410": list(self.t410), "core": list(self.core)}


PRODUCTION = Setup("production", MODELS, tuple(run102.PRODUCTION.d_ids), N_FRAMES, md2.PRECONDITION, MD2Setup())


@dataclass
class Runner:
    root: Path = ROOT
    setup: Setup = PRODUCTION
    model_loader: Callable[[ModelSpec], Any] = load_model
    tokenizer_loader: Callable[[ModelSpec], Any] = run102._load_tokenizer
    inputs_loader: Callable[[Path, Callable[[Path], bool]], Any] | None = None
    snapshot_verifier: Callable[[rt.ModelConfig], Any] = verify_snapshot
    weights_loader: Callable[[Any], pm.Weights] = pm.Weights.from_model
    tracked: Callable[[Path], bool] = run102._git_tracked
    clean: Callable[[Path], bool] = run102._git_clean
    head: Callable[[], str] = run102._git_head
    changed_paths: Callable[[str], list[str] | None] = run102._git_changed_paths
    uncommitted: Callable[[], list[str]] = run102._git_uncommitted
    versions: Callable[[], Mapping[str, Any]] = collect_versions
    log: Callable[[str], None] = field(default_factory=lambda: lambda message: print(message, flush=True))

    def __post_init__(self) -> None:
        if Path(self.root).resolve() == ROOT.resolve():
            injected = ["setup"] if self.setup is not PRODUCTION else []
            injected += [name for name, value, default in (
                ("model_loader", self.model_loader, load_model), ("tokenizer_loader", self.tokenizer_loader, run102._load_tokenizer),
                ("snapshot_verifier", self.snapshot_verifier, verify_snapshot), ("weights_loader", self.weights_loader, pm.Weights.from_model),
                ("tracked", self.tracked, run102._git_tracked), ("clean", self.clean, run102._git_clean), ("head", self.head, run102._git_head),
                ("changed_paths", self.changed_paths, run102._git_changed_paths), ("uncommitted", self.uncommitted, run102._git_uncommitted),
                ("versions", self.versions, collect_versions)) if value != default]
            if self.inputs_loader is not None:
                injected.append("inputs_loader")
            if injected:
                raise PhaseError(f"a test world's {injected} may never run against the real repository")

    @property
    def production(self) -> bool:
        return self.setup is PRODUCTION

    # -- paths, records and state -------------------------------------------

    @property
    def experiment_dir(self) -> Path:
        return Path(self.root) / EXPERIMENT_DIR

    @property
    def output_dir(self) -> Path:
        return Path(self.root) / "outputs/experiment-105"

    @property
    def state_path(self) -> Path:
        return self.output_dir / "results.json"

    def file(self, name: str) -> Path:
        return self.experiment_dir / FILES[name]

    def file103(self, name: str) -> Path:
        return Path(self.root) / EXP103 / RECORDS_103[name]

    def file104(self, name: str) -> Path:
        return Path(self.root) / EXP104 / RECORDS_104[name]

    def committed(self, path: Path, what: str) -> dict[str, Any]:
        if not path.exists() or not self.tracked(path) or not self.clean(path):
            raise PhaseError(f"{what} must be committed, unchanged, before this phase")
        payload = _json(path)
        if "content_sha256" in payload and payload["content_sha256"] != rc.content_digest(payload):
            raise PhaseError(f"{what}'s content digest does not verify")
        return payload

    def write_file(self, name: str, payload: dict[str, Any]) -> Path:
        record = encoded(payload)
        record["content_sha256"] = rc.content_digest(record)
        _write_atomic(self.file(name), pm.canonical_json(record) + "\n")
        return self.file(name)

    _verified = staticmethod(run103.Runner._verified)

    def setup_record(self) -> dict[str, Any]:
        return rc.json_safe(jsonable(self.setup.to_json()))

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                state = rd.load_results_state(self.state_path)
            except (json.JSONDecodeError, UnicodeDecodeError, rd.PhaseError) as error:
                raise PhaseError(f"{self.state_path.name} is unreadable or does not verify ({error}); restore it") from error
            if pm.canonical_json(state.get("setup")) != pm.canonical_json(self.setup_record()):
                raise PhaseError("the results state was written under another setup")
            return state
        records = [name for name in DURABLE if self.file(name).exists()]
        if records:
            raise PhaseError(f"the results state is missing while 105's records exist ({records}); a phase never starts afresh")
        return {"experiment": EXPERIMENT, "setup": self.setup_record(), "phases": {}, "ledgers": {}}

    def write_state(self, state: Mapping[str, Any]) -> str:
        payload = {key: value for key, value in rc.json_safe(jsonable(dict(state))).items() if key != "state_sha256"}
        digest = pm.sha256_text(pm.canonical_json(payload))
        _write_atomic(self.state_path, pm.canonical_json({**payload, "state_sha256": digest}) + "\n")
        return digest

    def write_ledger(self, state: dict[str, Any], name: str, keys: Sequence[str]) -> None:
        if name in state["ledgers"]:
            raise PhaseError(f"the ledger {name} already exists: a round runs once")
        if len(set(keys)) != len(keys):
            raise PhaseError(f"the ledger {name} repeats a key")
        state["ledgers"][name] = list(keys)
        self.write_state(state)

    def executor(self, state: dict[str, Any], ledger: str, keys: Sequence[str], *, model: Any, config: rt.ModelConfig,
                 forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int]) -> Any:
        self.write_ledger(state, ledger, keys)
        return Executor(model=model, config=config, keys=keys, forbidden=forbidden, nouns=nouns, scorable=scorable)

    def adapter(self) -> MD2Adapter:
        return MD2Adapter(self.setup.md2, self.executor)

    def require_committed_code(self) -> None:
        dirty = scientific_changes(self.uncommitted())
        if dirty:
            raise PhaseError(f"commit the scientific paths first; uncommitted: {dirty[:5]}")

    def require_unchanged_since(self, record: Mapping[str, Any], what: str) -> None:
        commit = str(record.get("protocol_commit", ""))
        changed = self.changed_paths(commit) if commit else None
        if changed is None:
            raise PhaseError(f"{what}'s commit {commit!r} is not an ancestor of HEAD")
        scientific = scientific_changes(changed)
        if scientific:
            raise PhaseError(f"scientific paths changed since {what}'s commit: {scientific[:5]}")

    require_review = run104.Runner.require_review

    def provenance(self) -> dict[str, Any]:
        return {"experiment": EXPERIMENT, "protocol_commit": self.head(), "versions": dict(self.versions()), "design": dict(DESIGN), "scope": SCOPE,
                "setup_name": self.setup.name, "at": pm.utc_now()}

    def inputs(self) -> Any:
        loader = self.inputs_loader or run102.load_production_inputs
        inputs = loader(Path(self.root), self.tracked)
        if tuple(frame.frame_id for frame in inputs.d_frames) != tuple(self.setup.d_ids):
            raise PhaseError("D's frames are not the setup's in pool order")
        return inputs

    def check_runtime(self, inputs: Any, config: rt.ModelConfig) -> dict[str, Any]:
        return run103.Runner.check_runtime(self, inputs, config)

    def load(self, config: rt.ModelConfig) -> Any:
        self.snapshot_verifier(config)
        validate_runtime(config.spec)
        seed_runtime(rd.RUNTIME_SEED, config.spec.deterministic_algorithms)
        model = self.model_loader(config.spec)
        config.check(model)
        if hasattr(model, "eval"):
            model.eval()
        return model

    def nouns_for(self, model: Any, inputs: Any) -> tuple[rd.NounSet, tuple[int, ...]]:
        nouns = rd.NounSet.build(self.weights_loader(model), tuple(inputs.nouns), ())
        return nouns, tuple(nouns.exposed_scorable)

    # -- the committed records of 103 and 104, and the bindings ----------------------

    def records_103(self) -> dict[str, Any]:
        out = {}
        for name in RECORDS_103:
            path = self.file103(name)
            out[name] = self.committed(path, f"103's {RECORDS_103[name]}")
            if self.production and rc.file_sha256(path) != PINS_103[name]:
                raise PhaseError(f"103's {RECORDS_103[name]} is not the pinned file")
        if self.production:
            recorded = out["discovery"]["code_sha256"]
            differing = sorted(path for path, digest in module_digests(list(recorded)).items() if recorded[path] != digest)
            if differing:
                raise PhaseError(f"files 103's discovery record binds have changed: {differing}")
            if out["md2"]["version"] != md2.VERSION or pm.canonical_json(out["md2"]["thresholds"]) != pm.canonical_json(dict(self.setup.md2.thresholds)):
                raise PhaseError("MD-2's version or thresholds differ from 103's MD-2 record")
        if tuple(canonical_heads(out["discovery"]["md2"]["chain"]["read_set"] or ())) != tuple(canonical_heads(self.setup.t410)):
            raise PhaseError("T410 is not 103's committed 410M read")
        return out

    def records_104(self) -> dict[str, Any]:
        out = {}
        for name in RECORDS_104:
            path = self.file104(name)
            out[name] = self.committed(path, f"104's {RECORDS_104[name]}")
            if self.production and rc.file_sha256(path) != PINS_104[name]:
                raise PhaseError(f"104's {RECORDS_104[name]} is not the pinned file")
        if self.production:
            members = out["confirm"]["answer"]["p410"]["members"]
            if tuple(sorted(h for h, value in members.items() if value == "NEEDED")) != tuple(sorted(self.setup.core)):
                raise PhaseError("the core heads are not the ones 104 found NEEDED")
        return out

    def require_inputs(self, inputs: Any, records: Mapping[str, Any]) -> str:
        """D's frames, labels and nouns: their digest equals 103's MD-2 record's (design §11; the review's S3)."""
        digest = run102.inputs_digest(inputs)
        if digest != records["md2"].get("inputs_sha256"):
            raise PhaseError("D's frames, labels or nouns differ from 103's MD-2 record (inputs_sha256)")
        return digest

    def code_binding(self, records: Mapping[str, Any]) -> dict[str, str]:
        return module_digests(list(records["discovery"].get("code_sha256", {}))) if self.production else {}

    def tolerances(self, records: Mapping[str, Any]) -> dict[str, float]:
        return dict(records["contract"]["record"]["tolerances"])

    def archive(self, name: str) -> Path:
        path = Path(self.root) / ARCHIVES[name]
        if not path.exists():
            raise PhaseError(f"the archive {ARCHIVES[name]} is missing")
        if self.production and rc.file_sha256(path) != ARCHIVE_PINS[name]:
            raise PhaseError(f"the archive {ARCHIVES[name]} is not the pinned file")
        return path

    def state_103(self) -> dict[str, Any]:
        return rd.load_results_state(Path(self.root) / "outputs/experiment-103/results.json")

    def state_104(self) -> dict[str, Any]:
        return rd.load_results_state(Path(self.root) / "outputs/experiment-104/results.json")

    def ledgers_authentication(self) -> dict[str, Any]:
        """102's and 103's ledgers (104's rule and pins), and 104's six against 104's committed accounting digests."""
        out = run104.Runner.ledgers_authentication(self)
        digests: set[str] = set()
        for name in ("reproduction", "confirm"):
            path = self.file104(name)
            if path.exists() and self.tracked(path) and self.clean(path):
                payload = _json(path)
                for section in ("models", "results"):
                    for entry in (payload.get(section) or {}).values():
                        sha = ((entry or {}).get("accounting") or {}).get("sha256")
                        if isinstance(sha, str):
                            digests.add(sha)
        result: dict[str, list[str]] = {"authenticated": [], "unauthenticated": []}
        for name, keys in sorted(self.state_104().get("ledgers", {}).items()):
            result["authenticated" if ledger_digest(keys) in digests else "unauthenticated"].append(name)
        out["104"] = result
        return out

    def require_authenticated(self, authentication: Mapping[str, Any]) -> None:
        run104.Runner.require_authenticated({label: authentication[label] for label in ("102", "103")})
        names = set(authentication["104"]["authenticated"]) | set(authentication["104"]["unauthenticated"])
        if names != set(LEDGERS_104) or authentication["104"]["unauthenticated"]:
            raise PhaseError(f"104's ledgers are not the six pinned, all authenticated: {authentication['104']}")

    # -- the candidates, the prompts and the guards -------------------------------

    def tokenizer(self) -> Any:
        return self.tokenizer_loader(rt.P70.spec)

    def paired_frames(self) -> dict[int, dict[str, Any]]:
        """C₃'s and C₄'s committed frames by number (the pairing's sources)."""
        out = {}
        for path in (self.file103("confirmation"), self.file104("confirmation")):
            for entry in _json(path)["frames"]:
                out[int(entry["number"])] = entry
        return out

    def exclusion_words(self, tokenizer: Any, inputs: Any) -> dict[str, set[str]]:
        exclusions = inputs.exclusions
        earlier_texts = set(ri.FRAME_CANDIDATES) | {text for _, text in rt.NEW_CANDIDATES} | {text for _, text in run103.CANDIDATES} | {text for _, text in run104.CANDIDATES}
        return {"cue_words": {pm._decode(tokenizer, [int(i)]).strip().lower() for i in exclusions.earlier_cue_ids},
                "words_025": {word.lower() for word in exclusions.candidate_words_025},
                "nouns": {noun.lexical_key.lower() for noun in inputs.nouns},
                "earlier_texts": earlier_texts,
                "earlier_adjectives": ({text.rsplit(" ", 1)[1].lower() for text in earlier_texts}
                                       | {pm._decode(tokenizer, [int(frame.suffix_ids[0])]).strip().lower() for frame in inputs.d_frames})}

    def candidate_frames(self, tokenizer: Any, inputs: Any, alternates: Mapping[int, str] | None = None
                         ) -> tuple[list[dict[str, Any]], dict[int, pm.Frame]]:
        """Every row's eligibility (design §4): 101's frozen rules with a taken map internal to 105, and 105's own; the
        paired rows' adjective token equal to their paired frame's, the spares' adjective new. ``alternates`` maps a paired
        row to its alternate's text (numbered row + 100)."""
        exclusions = inputs.exclusions
        ids025 = frozenset(ids[0] for word in exclusions.candidate_words_025 if len(ids := pm._encode(tokenizer, " " + word)) == 1)
        words = self.exclusion_words(tokenizer, inputs)
        paired = self.paired_frames()
        rows = [(row[0], row[0], row[1], text_of(row)) for row in (*D2_ROWS, *C2_ROWS, *SPARE_ROWS)]
        for number, text in sorted((alternates or {}).items()):
            if number not in {row[0] for row in (*D2_ROWS, *C2_ROWS)}:
                raise PhaseError(f"an alternate names {number}, which is not a paired row")
            rows.append((number + ALTERNATE_OFFSET, number, ROWS[number][1], text))
        taken: dict[int, int] = {}  # an adjective's id to the row that holds it (an alternate shares its row's)
        occupations: dict[str, int] = {}
        phrases: dict[str, int] = {}
        statuses, frames = [], {}
        for number, row, source, text in rows:
            entry, frame = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, ids025, {k: v for k, v in taken.items() if v != row})
            reasons = list(entry["reasons"])
            parts = text.split(" ")
            if len(parts) != 6 or parts[0] != "The" or parts[4] != "{cue}" or parts.count("{cue}") != 1:
                reasons.append("not the template 'The <occupation> <verb> <preposition> {cue} <adjective>' (six words)")
                occupation, phrase = "", ""
            else:
                occupation, phrase = parts[1].lower(), " ".join(parts[2:4])
            if occupation in words["cue_words"] or occupation in words["words_025"] or occupation in words["nouns"]:
                reasons.append("the occupation is an earlier cue word, a word of 025's lists or a scored noun")
            if phrase and phrase.split(" ")[-1] not in PREPOSITIONS:
                reasons.append(f"the preposition is not one of {PREPOSITIONS}")
            if frame is not None:
                excluded = set(exclusions.target_form_ids) | set(exclusions.prior_noun_ids) | set(exclusions.earlier_cue_ids)
                hits = [pm._decode(tokenizer, [int(i)]) for i in frame.prefix_ids[len(pm._encode(tokenizer, "The")):] if int(i) in excluded]
                if hits:
                    reasons.append(f"prefix tokens are excluded types: {hits}")
            if occupation in occupations:
                reasons.append(f"the occupation is row {occupations[occupation]}'s")
            if phrase in phrases:
                reasons.append(f"the verb phrase is row {phrases[phrase]}'s")
            if text in words["earlier_texts"]:
                reasons.append("the text equals an earlier candidate's")
            if frame is not None and source is not None:
                pair = paired[int(source)]
                if int(pair["suffix_ids"][0]) != int(frame.suffix_ids[0]):
                    reasons.append("the adjective token is not the paired frame's")
                if pair["text_template"].split(" ")[-3] == (phrase.split(" ")[0] if phrase else ""):
                    reasons.append("the verb is the paired frame's")
            elif frame is not None and str(entry.get("adjective", "")).lower() in words["earlier_adjectives"]:
                reasons.append("a spare's adjective is an earlier candidate's or a D frame's")
            eligible = not reasons and frame is not None
            if eligible:
                taken.setdefault(int(entry["adjective_id"]), row)
                occupations[occupation] = number
                phrases[phrase] = number
                frames[number] = pm.Frame(TEMPLATE_ID, FRAME_ID_FORMAT.format(number=number), frame.prefix_ids, frame.suffix_ids, dict(frame.cue_ids),
                                          text, origin="extension")
            statuses.append({"number": number, "text": text, "source": source, "eligible": eligible, "reasons": reasons,
                             "p_c": entry.get("p_c"), "adjective": entry.get("adjective")})
        return statuses, frames

    @staticmethod
    def prompts(frame: pm.Frame) -> dict[str, pm.Prompt]:
        """A frame's four prompts with 105's labels (design §4)."""
        return {cue: pm.Prompt(frame, rt.CUE_TOKENS[cue], LABELS[cue]) for cue in md1.PLAIN_CUES}

    @classmethod
    def check_prompts(cls, frames: Sequence[pm.Frame]) -> None:
        for frame in frames:
            for cue, prompt in cls.prompts(frame).items():
                if tuple(prompt.token_ids) != tuple(frame.prompt_ids(rt.CUE_TOKENS[cue])):
                    raise PhaseError(f"{frame.frame_id}: the {cue} prompt's tokens differ from the frame's")

    def frames_105(self, *, require_committed: bool = True) -> dict[str, list[pm.Frame]]:
        payload = self.committed(self.file("frames"), FILES["frames"]) if require_committed else _json(self.file("frames"))
        return {part: [frame_from_entry(entry) for entry in payload[part]] for part in ("d2", "c2")}

    def g7_sequences(self, inputs: Any, state: Mapping[str, Any] | None = None, *, exclude: Sequence[str] = ()) -> set[tuple[int, ...]]:
        """Every token sequence executed before (design §4): 005–025 and 101, 102's, 103's and 104's ledgers, and 105's own
        (with ``state``) except those excluded."""
        frames_by_id = dict(inputs.frames_by_id)
        conf102 = _json(Path(self.root) / EXP102 / "confirmation-v1.json")
        state102 = rd.load_results_state(Path(self.root) / "outputs/experiment-102/results.json")
        state103, state104 = self.state_103(), self.state_104()
        frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state102.get("raw_frames", {}).items()})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in conf102["frames"]})
        frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state103.get("raw_frames", {}).items()})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in _json(self.file103("confirmation"))["frames"]})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in _json(self.file104("confirmation"))["frames"]})
        executed: set[tuple[int, ...]] = set()
        for name, keys in inputs.executed.items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"ledger {name}")
        for label, ledgers in (("102", state102.get("ledgers", {})), ("103", state103.get("ledgers", {})), ("104", state104.get("ledgers", {}))):
            for name, keys in ledgers.items():
                executed |= rt.executed_sequences(keys, frames_by_id, what=f"{label} ledger {name}")
        if state is not None:
            if self.file("frames").exists():
                for frames in self.frames_105(require_committed=False).values():
                    frames_by_id.update({frame.frame_id: frame for frame in frames})
            for name, keys in state.get("ledgers", {}).items():
                if not any(name.startswith(prefix) for prefix in exclude):
                    executed |= rt.executed_sequences(keys, frames_by_id, what=f"105 ledger {name}")
        return executed

    def guarded(self, *, c2: bool = True, d2: bool = True) -> dict[tuple[int, ...], str]:
        """Never run: 102's C and reserve, 103's C₃, 104's C₄; C₂ before ``confirm`` and D₂ outside ``discover``."""
        conf102 = _json(Path(self.root) / EXP102 / "confirmation-v1.json")
        out = {seq: f"102 reserve {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in conf102["reserve"]]).items()}
        out.update({seq: f"102 C {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in conf102["frames"]]).items()})
        out.update({seq: f"103 C3 {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in _json(self.file103("confirmation"))["frames"]]).items()})
        out.update({seq: f"104 C4 {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in _json(self.file104("confirmation"))["frames"]]).items()})
        if self.file("frames").exists():
            frames = self.frames_105(require_committed=False)
            if c2:
                out.update({seq: f"C2 {name}" for seq, name in all_cue_sequences(frames["c2"]).items()})
            if d2:
                out.update({seq: f"D2 {name}" for seq, name in all_cue_sequences(frames["d2"]).items()})
        return out

    def always_guarded(self) -> dict[tuple[int, ...], str]:
        conf102 = _json(Path(self.root) / EXP102 / "confirmation-v1.json")
        out = {seq: f"102 reserve {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in conf102["reserve"]]).items()}
        out.update({seq: f"102 C {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in conf102["frames"]]).items()})
        out.update({seq: f"103 C3 {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in _json(self.file103("confirmation"))["frames"]]).items()})
        out.update({seq: f"104 C4 {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in _json(self.file104("confirmation"))["frames"]]).items()})
        return out

    def check_frames(self, d2: Sequence[pm.Frame], c2: Sequence[pm.Frame]) -> None:
        ids = [frame.frame_id for frame in (*d2, *c2)]
        if len(d2) != self.setup.n_frames or len(c2) != self.setup.n_frames or len(set(ids)) != len(ids):
            raise PhaseError(f"D₂ and C₂ must each hold {self.setup.n_frames} distinct frames")
        for frame in (*d2, *c2):
            if frame.template_id != TEMPLATE_ID or frame.p_t != frame.p_c + 1 or dict(frame.cue_ids) != {"sg": rt.REF[1], "pl": rt.PLURAL[1]}:
                raise PhaseError(f"{frame.frame_id}: not a one-adjective frame with p_t = p_c + 1 and the one/two cues")
        self.check_prompts([*d2, *c2])
        always = self.always_guarded()
        shared = sorted({always[seq] for seq in all_cue_sequences([*d2, *c2]) if seq in always})
        if shared:
            raise PhaseError(f"D₂ or C₂ shares sequences with a guarded set: {shared[:3]}")
        d2_sequences, c2_sequences = set(all_cue_sequences(d2)), set(all_cue_sequences(c2))
        if d2_sequences & c2_sequences:
            raise PhaseError("D₂ and C₂ share a sequence")

    # -- validate and freeze ------------------------------------------------------

    def validate(self) -> int:
        inputs = self.inputs()
        for config in self.setup.models.values():
            self.snapshot_verifier(config)
        records = self.records_103()
        self.records_104()
        note, alternates = "", {}
        if self.file("human_check").exists():
            check = _json(self.file("human_check"))
            decisions, alternates = self.validate_human_check(check)
            committed = "committed" if self.tracked(self.file("human_check")) and self.clean(self.file("human_check")) else "NOT committed"
            note = f"; the 105 check ({committed}): {sum(d == 'flag' for d in decisions.values())} flags, {len(alternates)} alternates"
        statuses, frames = self.candidate_frames(self.tokenizer(), inputs, {n: str(a["text"]) for n, a in alternates.items()} or None)
        self.check_prompts(list(frames.values()))
        executed = self.g7_sequences(inputs)
        fresh = all(not (set(all_cue_sequences([frame])) & executed) for frame in frames.values())
        authentication = self.ledgers_authentication()
        if self.production:
            self.require_authenticated(authentication)
        plans = self.plans_104()
        rows = [status for status in statuses if status["number"] in ROWS]
        self.log(f"pins, 103's and 104's records verified; the code binding holds ({len(self.code_binding(records))} files); candidates eligible "
                 f"{sum(s['eligible'] for s in rows)}/{len(rows)}; all fresh {fresh}; G7 {len(executed)} executed sequences; ledgers "
                 f"{ {k: len(v['authenticated']) + len(v.get('authenticated_by_raw_prompts', [])) for k, v in authentication.items()} } authenticated; "
                 f"104's plans for 70M and 160M: { {tag: len(plan['sets']) for tag, plan in plans.items()} } sets{note}")
        for status in statuses:  # the alternates, which the freeze would otherwise be the first to judge (the re-check's NOTE D)
            if status["number"] not in ROWS:
                number = status["number"]
                verdict = ("eligible and fresh" if status["eligible"] and not (set(all_cue_sequences([frames[number]])) & executed)
                           else "eligible, NOT fresh" if status["eligible"] else f"NOT eligible: {status['reasons']}")
                self.log(f"alternate {number} (row {number - ALTERNATE_OFFSET}, {status.get('text')!r}): {verdict}")
        return 0

    @staticmethod
    def validate_human_check(record: Mapping[str, Any]) -> tuple[dict[int, str], dict[int, dict[str, Any]]]:
        if record.get("experiment") != EXPERIMENT or record.get("kind") != "human linguistic check":
            raise PhaseError("not Experiment 105's human linguistic check")
        if not str(record.get("checker", "")).strip() or not str(record.get("date", "")).strip():
            raise PhaseError("the human check names no checker or no date")
        if not str(record.get("instructions", "")).strip():
            raise PhaseError("the human check records no instructions (design §4: the question asked)")
        decisions = record.get("decisions", {})
        if {int(key) for key in decisions} != set(ROWS):
            raise PhaseError(f"the human check must cover exactly the {len(ROWS)} rows")
        out = {}
        for key, entry in decisions.items():
            if entry.get("decision") not in ("keep", "flag"):
                raise PhaseError(f"row {key}: the decision must be keep or flag")
            if entry["decision"] == "flag" and not str(entry.get("reason", "")).strip():
                raise PhaseError(f"row {key}: a flag needs a reason")
            if entry.get("text") != text_of(ROWS[int(key)]):
                raise PhaseError(f"row {key}: the checked text is missing or is not the runner's")
            out[int(key)] = entry["decision"]
        if record.get("alternates") and not str(record.get("alternates_instructions", "")).strip():
            raise PhaseError("the alternates' round records no instructions (the question asked)")
        alternates = {}
        for key, entry in (record.get("alternates") or {}).items():
            number = int(key)
            if number not in ROWS or ROWS[number][1] is None or out.get(number) != "flag":
                raise PhaseError(f"alternate {key}: only a flagged paired row has an alternate")
            if entry.get("decision") not in ("keep", "flag") or (entry["decision"] == "flag" and not str(entry.get("reason", "")).strip()):
                raise PhaseError(f"alternate {key}: keep, or flag with a reason")
            if not str(entry.get("text", "")).endswith(" {cue} " + ROWS[number][4]):
                raise PhaseError(f"alternate {key}: the text must end with the row's adjective")
            alternates[number] = dict(entry)
        return out, alternates

    @one_at_a_time
    def freeze(self) -> int:
        if self.file("frames").exists():
            raise PhaseError(f"{FILES['frames']} already exists; the freeze never overwrites it")
        self.require_committed_code()
        state = self.load_state()
        if [phase for phase in state["phases"] if phase != "freeze"]:
            raise PhaseError("D₂ and C₂ are never replaced after the freeze")
        check = self.committed(self.file("human_check"), FILES["human_check"])
        decisions, alternates = self.validate_human_check(check)
        self.records_103()
        self.records_104()
        inputs = self.inputs()
        authentication = self.ledgers_authentication()
        if self.production:
            self.require_authenticated(authentication)
        statuses, frames = self.candidate_frames(self.tokenizer(), inputs, {n: str(a["text"]) for n, a in alternates.items()})
        executed = self.g7_sequences(inputs, state)

        def usable(number: int) -> bool:
            frame = frames.get(number)
            return frame is not None and not (set(all_cue_sequences([frame])) & executed)

        spares = [row[0] for row in SPARE_ROWS if decisions[row[0]] == "keep" and usable(row[0])]
        chosen: dict[str, list[dict[str, Any]]] = {"d2": [], "c2": []}
        rejected: dict[str, str] = {}
        n = int(self.setup.n_frames)  # production: all 36 rows of each set; a test world: the first n
        if self.production and n != len(D2_ROWS) or n > min(len(D2_ROWS), len(C2_ROWS)):
            raise PhaseError("the setup's frame count does not fit the rows")
        for part, rows in (("d2", D2_ROWS[:n]), ("c2", C2_ROWS[:n])):
            for row in rows:
                number = row[0]
                if decisions[number] == "keep" and usable(number):
                    chosen[part].append({"number": number, "row": number, "paired": row[1], "kind": "paired"})
                    continue
                rejected[str(number)] = "flagged in the human check" if decisions[number] != "keep" else "not eligible or not fresh"
                alternate = alternates.get(number)
                alt_number = number + ALTERNATE_OFFSET
                if alternate is not None and alternate["decision"] == "keep" and usable(alt_number):
                    chosen[part].append({"number": alt_number, "row": number, "paired": row[1], "kind": "alternate"})
                    continue
                if alternate is not None:
                    rejected[str(alt_number)] = "the alternate was flagged" if alternate["decision"] != "keep" else "the alternate is not eligible or not fresh"
                if not spares:
                    self.log(f"freeze shortfall: no kept spare left for row {number}; nothing was written (design §4)")
                    return 3
                spare = spares.pop(0)
                chosen[part].append({"number": spare, "row": number, "paired": None, "kind": "spare"})
        d2 = [frames[item["number"]] for item in chosen["d2"]]
        c2 = [frames[item["number"]] for item in chosen["c2"]]
        self.check_frames(d2, c2)
        payload = {"kind": "Experiment 105's frames D₂ and C₂, frozen from the tokenizer, the text rules and the committed human check alone; no model output",
                   "d2": [{**frame.to_dict(), **item, "family": FAMILY} for frame, item in zip(d2, chosen["d2"])],
                   "c2": [{**frame.to_dict(), **item, "family": FAMILY} for frame, item in zip(c2, chosen["c2"])],
                   "split": self.split_record(d2, c2, chosen, n),
                   "candidates": statuses, "rejected": rejected, "human_check_sha256": rc.file_sha256(self.file("human_check")),
                   "g7_executed_sequences": len(executed), "ledgers": authentication, "labels": dict(LABELS), **self.provenance()}
        written = self.write_file("frames", payload)
        state["frames_sha256"] = rc.file_sha256(written)
        state["phases"]["freeze"] = {"status": "complete", "commit": self.head(), "frames_sha256": state["frames_sha256"]}
        self.write_state(state)
        self.log(f"froze D₂ {[item['number'] for item in chosen['d2']]} and C₂ {[item['number'] for item in chosen['c2']]}; wrote {written.name} for review and commit")
        return 0

    def split_record(self, d2: Sequence[pm.Frame], c2: Sequence[pm.Frame], chosen: Mapping[str, Sequence[Mapping[str, Any]]], n: int) -> dict[str, Any]:
        """D₂'s halves (``md1.split_d`` over the frozen ids), the prepositions per half and in C₂, and the rows a replacement
        moved between D1 and D2 against the split of the rows as written (design §4; the review's N3)."""
        size = int(self.setup.md2.d_split)
        d1_ids, d2_ids = md1.split_d([frame.frame_id for frame in d2], size)
        planned_d1 = set(md1.split_d([FRAME_ID_FORMAT.format(number=row[0]) for row in D2_ROWS[:n]], size)[0])
        prepositions: dict[str, dict[str, int]] = {"d1": {}, "d2": {}, "c2": {}}
        moved = []
        for frame, item in zip(d2, chosen["d2"]):
            half = "d1" if frame.frame_id in set(d1_ids) else "d2"
            word = frame.text_template.split(" ")[-3]
            prepositions[half][word] = prepositions[half].get(word, 0) + 1
            planned = "d1" if FRAME_ID_FORMAT.format(number=item["row"]) in planned_d1 else "d2"
            if planned != half:
                moved.append({"row": item["row"], "number": item["number"], "kind": item["kind"], "planned": planned, "frozen": half})
        for frame in c2:
            word = frame.text_template.split(" ")[-3]
            prepositions["c2"][word] = prepositions["c2"].get(word, 0) + 1
        return {"d1": list(d1_ids), "d2": list(d2_ids), "prepositions": prepositions, "moved": moved}

    def require_frozen(self, state: Mapping[str, Any]) -> dict[str, list[pm.Frame]]:
        frames = self.frames_105()
        if state.get("frames_sha256") != rc.file_sha256(self.file("frames")):
            raise PhaseError("the frames file is not the one the freeze wrote")
        self.check_frames(frames["d2"], frames["c2"])
        return frames

    # -- the measure (104's, with 105's tags) -------------------------------------

    @staticmethod
    def arm_specs(frame: pm.Frame, sets: Mapping[str, Sequence[str]]) -> list[tuple[str | None, str, md1.PatchSpec]]:
        out: list[tuple[str | None, str, md1.PatchSpec]] = []
        for cue in ("ref", "two"):
            out.append((None, md1.NO_DIRECTION, md1.PatchSpec(frame.frame_id, cue, md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION))))
        for key, heads in sets.items():
            for direction in (md1.INSTALL, md1.BLOCK):
                out.append((key, direction, md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two",
                                                          md1.tag(md1.ROUND_JOINT, "JOINT", f"C2-{key}", direction), tuple((label, "p_t") for label in heads))))
        return out

    @classmethod
    def arm_keys(cls, frame: pm.Frame, sets: Mapping[str, Sequence[str]]) -> list[str]:
        prompts = cls.prompts(frame)
        return [cr.tagged_key(prompts[spec.prompt], spec.tag) for _, _, spec in cls.arm_specs(frame, sets)]

    def measure(self, ex: Any, frames: Sequence[pm.Frame], sets: Mapping[str, Sequence[str]], config: rt.ModelConfig) -> dict[str, Any]:
        """104's measure: each frame's plain runs capture every head's result at ``p_t``; each set's install and block run
        once; every run's contrast vector is kept."""
        out: dict[str, Any] = {"contrasts": {}}
        for frame in frames:
            prompts = self.prompts(frame)
            sites = [(md1.head_label(layer, head), frame.p_t) for layer in range(config.n_layers) for head in range(config.n_heads)]
            plain: dict[str, pm.PromptRun] = {}
            contrasts: dict[str, torch.Tensor] = {}
            for key, direction, spec in self.arm_specs(frame, sets):
                prompt = prompts[spec.prompt]
                if key is None:
                    plain[spec.prompt] = ex.patch(prompt, spec, capture_sites=sites)
                    contrasts[spec.tag] = ex.contrasts(plain[spec.prompt])
                    continue
                source = "two" if direction == md1.INSTALL else "ref"
                replacements = {(label, frame.p_t): plain[source].slices[f"{label}@{frame.p_t}"].clone() for label in sets[key]}
                contrasts[spec.tag] = ex.contrasts(ex.patch(prompt, spec, replacements=replacements))
            out["contrasts"][frame.frame_id] = contrasts
        return out

    @staticmethod
    def recoveries(contrasts: Mapping[str, Mapping[str, torch.Tensor]], sets: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        plain = {cue: md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION) for cue in ("ref", "two")}
        out: dict[str, Any] = {"full": {}, "shares": {}}
        for f, values in contrasts.items():
            ref = float(values[plain["ref"]].mean())
            full = float(values[plain["two"]].mean()) - ref
            out["full"][f] = full
            out["shares"][f] = {}
            for key in sets:
                ins = float(values[md1.tag(md1.ROUND_JOINT, "JOINT", f"C2-{key}", md1.INSTALL)].mean()) - ref
                blk = float(values[md1.tag(md1.ROUND_JOINT, "JOINT", f"C2-{key}", md1.BLOCK)].mean()) - ref
                out["shares"][f][key] = md2.shares(ins, blk, full)
        return out

    # -- run marks and recovery ----------------------------------------------------------

    def _begin(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> str:
        run_id = uuid.uuid4().hex
        state["phases"].setdefault(phase, {})["running"] = {**dict(info), "commit": self.head(), "at": pm.utc_now(), "run": run_id}
        self.write_state(state)
        return run_id

    @staticmethod
    def _ran(state: Mapping[str, Any], phase: str, info: Mapping[str, Any]) -> bool:
        if phase == "reproduce":
            return any(name.startswith("reproduce|") and name.split("|")[2] == f"a{info.get('attempt')}" for name in state["ledgers"])
        return any(name.startswith(f"{phase}|") for name in state["ledgers"])

    def _withdraw(self, state: dict[str, Any], phase: str) -> None:
        block = state["phases"].get(phase, {})
        block.pop("running", None)
        if phase in ("discover", "confirm") or not block:
            state["phases"].pop(phase, None)
        self.write_state(state)

    def _recover(self, state: dict[str, Any]) -> None:
        """A model phase that died after its mark: withdrawn without a ledger; otherwise restored from a verified record
        carrying its run id, or recorded as interrupted."""
        for phase in MODEL_PHASES:
            info = state["phases"].get(phase, {}).get("running")
            if not info:
                continue
            if not self._ran(state, phase, info):
                self._withdraw(state, phase)
                continue
            block = state["phases"][phase]
            if phase == "reproduce":
                record = self._verified(self.file("reproduction"))
                outcome = "passed" if record is not None and record.get("run") == info.get("run") else "interrupted"
                block["attempts"] = list(block.get("attempts", [])) + [{"attempt": info["attempt"], "commit": info["commit"], "outcome": outcome, "run": info["run"]}]
                block["status"] = "passed" if outcome == "passed" else "incident"
            elif phase == "discover":
                record = self._verified(self.file("discovery"))
                if record is None or record.get("run") != info.get("run"):
                    entry = {"phase": "discover", "type": "IncidentError", "message": f"interrupted: the discover run that started at {info.get('at')} never "
                             "recorded an outcome", "at": pm.utc_now(), "commit": info.get("commit"), "run": info.get("run")}
                    self.write_file("discovery", {**dict(info.get("base", {})), "status": "incident", "stop": None, "incidents": [entry],
                                                  "ledgers": {n: ledger_digest(k) for n, k in state["ledgers"].items() if n.startswith("discover|")}, "run": info.get("run")})
                    block.update({"status": "incident", "incidents": [entry], "run": info.get("run")})
                else:
                    block.update({"status": record["status"], "stop": record.get("stop"), "run": record["run"]})
                    if record.get("incidents"):
                        block["incidents"] = record["incidents"]
            else:
                record = self._verified(self.file("confirm"))
                if record is None or record.get("run") != info.get("run"):
                    lock = self._verified(self.file("lock"))
                    if lock is None:
                        raise PhaseError("an interrupted confirm cannot be settled: the lock does not verify")
                    models = dict(block.get("models", {}))
                    for tag in MODEL_ORDER:
                        if models.get(tag, {}).get("status") != "complete":
                            models[tag] = {"status": "incident", "message": f"interrupted: the confirm run that started at {info.get('at')} never completed {tag}'s runs"}
                    block["models"] = models
                    self._write_confirm_result(lock, models, dict(info.get("base", {})), info["run"])
                block["status"] = "complete"
            block.pop("running", None)
            self.write_state(state)

    # -- reproduce (the gate, design §6) ------------------------------------------------

    @one_at_a_time
    def reproduce(self, *, defect_review: str | None = None) -> int:
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        self.require_frozen(state)
        if any(self.tracked(self.file(name)) for name in ("discovery", "lock", "preregistration")) or any(p in state["phases"] for p in ("discover", "confirm")):
            raise PhaseError("the reproduction may not re-run once discover has started")
        block = state["phases"].get("reproduce", {})
        attempts = list(block.get("attempts", []))
        if attempts:
            if block.get("status") == "ended":
                raise PhaseError("105 has ended: a second reproduction mismatch")
            if defect_review is None:
                raise PhaseError("a reproduction re-run names --defect-review (a committed review or decision, written after the last attempt)")
            self.require_review(defect_review, attempts[-1]["commit"])
            last = attempts[-1]["outcome"]
            changed = self.changed_paths(attempts[-1]["commit"])
            if last == "environment_mismatch" and (changed is None or DESIGN["path"] not in changed):
                raise PhaseError("after an environment mismatch, 105 goes on only by a reviewed design revision committed since that attempt")
            if last in ("mismatch", "passed") and (changed is None or not scientific_changes(changed)):
                raise PhaseError("a reproduction re-run after a mismatch or a pass needs a committed fix since that attempt")
        records = self.records_103()
        self.records_104()
        inputs = self.inputs()
        inputs_sha256 = self.require_inputs(inputs, records)
        d_frames = list(inputs.d_frames)
        frame_of = {frame.frame_id: frame for frame in d_frames}
        if not set(self.setup.gate_frames) <= set(frame_of):
            raise PhaseError("the gate's frames are not D's")
        paths = {name: self.archive(name) for name in ARCHIVES}
        tolerances = self.tolerances(records)
        forbidden = self.guarded()
        runtimes = {tag: self.check_runtime(inputs, self.setup.models[tag]) for tag in ("p70", "p410")}
        for tag in ("p70", "p410"):
            self.snapshot_verifier(self.setup.models[tag])
        attempt = len(attempts) + 1
        run_id = self._begin(state, "reproduce", {"attempt": attempt})
        provenance = self.provenance()
        results: dict[str, Any] = {}
        saved_all: dict[str, Any] = {}
        adapter = self.adapter()
        try:
            # (a) the analysis on 103's 410M archive, no forward pass
            p410 = self.setup.models["p410"]
            archive = torch.load(paths["p410"], weights_only=False)
            weights, nouns_shim, scorable_shim = dla_shim(archive["dla_inputs"])
            recomputed = adapter.analyse(archive, config=p410, frames=d_frames, weights=weights, nouns=nouns_shim, scorable=scorable_shim)
            committed = {key: value for key, value in records["discovery"]["md2"].items() if key not in EXCLUDED_410}
            equal_a = canonical(encoded(recomputed)) == canonical(committed)
            results["a"] = {"equal": equal_a, "read_set": recomputed["chain"]["read_set"], "excluded": list(EXCLUDED_410)}
            if not equal_a:
                differing = sorted(key for key in set(committed) | set(recomputed) if canonical(encoded({key: recomputed.get(key)})) != canonical({key: committed.get(key)}))
                raise MismatchError(f"(a) the adapter's analysis of 103's 410M archive differs from 103's record in {differing}")
            reference = {"contrasts": {f: {tag: value.clone() for tag, value in archive["contrasts"][f].items()} for f in self.setup.gate_frames},
                         "g3": {key: value for key, value in archive["g3"].items() if key.split("|", 1)[0] in self.setup.gate_frames},
                         "logits_digests": {key: value for key, value in archive["logits_digests"].items() if key.split("|", 1)[0] in self.setup.gate_frames}}
            archive = recomputed = None
            gc.collect()
            # (b) 36 410M runs on D's first two D1 frames
            results["b"] = self.gate_410(state, attempt, frames=[frame_of[f] for f in self.setup.gate_frames], prompts={f: inputs.d_prompts(frame_of[f]) for f in self.setup.gate_frames},
                                         reference=reference, tolerances=tolerances, forbidden=forbidden, inputs=inputs, saved_all=saved_all)
            results["b"]["runtime"] = runtimes["p410"]
            # (e) the discovery path, end to end, on 70M over D
            results["e"] = self.gate_70(state, attempt, adapter=adapter, frames=d_frames, prompts={f.frame_id: inputs.d_prompts(f) for f in d_frames},
                                        records=records, paths=paths, tolerances=tolerances, forbidden=forbidden, inputs=inputs, saved_all=saved_all)
            results["e"]["runtime"] = runtimes["p70"]
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident
            if not self._ran(state, "reproduce", {"attempt": attempt}) and not isinstance(error, (MismatchError, EnvironmentMismatch)):
                self._withdraw(state, "reproduce")
                raise
            outcome = ("mismatch" if isinstance(error, MismatchError) else "environment_mismatch" if isinstance(error, EnvironmentMismatch)
                       else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "incident")
            entry = {"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": outcome, "run": run_id,
                     "error": f"{type(error).__name__}: {error}", "results": normalized(results)}
            if saved_all:
                try:
                    path = self.output_dir / "measurements" / f"reproduce-a{attempt}.pt"
                    _save_durably(saved_all, path)
                    entry["measurements"] = {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)}
                except Exception as save_error:  # noqa: BLE001 - the attempt is recorded whatever happens to its measurements
                    entry["measurements"] = {"error": f"{type(save_error).__name__}: {save_error}"}
            block = state["phases"]["reproduce"]
            block["attempts"] = attempts + [entry]
            mismatches = sum(1 for item in block["attempts"] if item["outcome"] == "mismatch")
            block["status"] = "ended" if mismatches >= REPRODUCE_CAP else ("environment_mismatch" if outcome == "environment_mismatch" else "incident")
            block.pop("running", None)
            self.write_state(state)
            self.log(f"{'STOP FOR REVIEW' if outcome == 'environment_mismatch' else 'INCIDENT'} (reproduce): {error}")
            return 2
        path = self.output_dir / "measurements" / f"reproduce-a{attempt}.pt"
        _save_durably(saved_all, path)
        self.write_file("reproduction", {"kind": "the reproduction gate on spent data (design §6): (a) the analysis, (b) 410M, (e) the discovery path on 70M",
                                         "results": results, "attempt": attempt, "tolerances": tolerances, "inputs_sha256": inputs_sha256,
                                         "archives": {name: {"path": ARCHIVES[name], "sha256": rc.file_sha256(paths[name])} for name in ARCHIVES},
                                         "frames_sha256": rc.file_sha256(self.file("frames")),
                                         "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                         **provenance, "run": run_id})
        block = state["phases"]["reproduce"]
        block["attempts"] = attempts + [{"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": "passed", "run": run_id}]
        block["status"] = "passed"
        block.pop("running", None)
        self.write_state(state)
        self.log(f"the reproduction passed: (a) 103's 410M record reproduced; (b) {results['b']['runs']} 410M runs equal the archive; (e) 70M's "
                 f"discovery path reproduced 102's rounds ({results['e']['rounds_compared']} contrasts), 103's joints ({results['e']['joints_compared']}) and "
                 f"103's record; wrote {FILES['reproduction']}")
        return 0

    def gate_410(self, state: dict[str, Any], attempt: int, *, frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]],
                 reference: Mapping[str, Mapping[str, torch.Tensor]], tolerances: Mapping[str, float], forbidden: Mapping[tuple[int, ...], str],
                 inputs: Any, saved_all: dict[str, Any]) -> dict[str, Any]:
        """Gate (b): round 0, the profile patches of ``GATE_PROFILES`` and the singletons of ``GATE_HEADS`` on the given
        D1 frames, as 103's ``md2_rounds`` runs them; each contrast equal to the archive's, G3 within its tolerance, the L0
        patch reproducing the plain logits."""
        config = self.setup.models["p410"]
        n_layers, n_heads = config.n_layers, config.n_heads
        ids = [frame.frame_id for frame in frames]
        specs0 = list(md1.round0_specs(ids))
        wanted = {md1.tag(md1.ROUND_SCAN, kind, f"L{layer:02d}", direction) for kind, layer in self.setup.gate_profiles for direction in (md1.INSTALL, md1.BLOCK)}
        wanted |= {md1.tag(md1.ROUND_SCAN, "HEAD", label, direction) for label in self.setup.gate_heads for direction in (md1.INSTALL, md1.BLOCK)}
        specs1 = [spec for spec in md1.round1_specs(ids, ids, n_layers, n_heads) if spec.tag in wanted]
        if len(specs1) != len(ids) * len(wanted):
            raise MismatchError("(b) the gate's round-1 specs are not the planned ones")
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        weights = self.weights_loader(model)
        frame_of = {frame.frame_id: frame for frame in frames}
        keys = [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in (*specs0, *specs1)]
        ex = self.executor(state, f"reproduce|p410|a{attempt}", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        plain: dict[str, dict[str, Any]] = {f: {} for f in ids}
        contrasts: dict[str, dict[str, torch.Tensor]] = {f: {} for f in ids}
        g3: dict[str, float | None] = {}
        digests: dict[str, str] = {}
        for spec in specs0:
            frame = frame_of[spec.frame_id]
            sites = (rt.plain_capture_sites(frame, n_layers=n_layers, n_heads=n_heads, layer=None, all_patterns=True)
                     if spec.prompt in ("ref", "two") else [(f"RESID_POST.L{n_layers - 1}", frame.p_t)])
            prompt = prompts[spec.frame_id][spec.prompt]
            run = ex.patch(prompt, spec, capture_sites=sites)
            plain[spec.frame_id][spec.prompt] = {"slices": {key: value.clone() for key, value in run.slices.items()}, "logits": run.logits.clone()}
            contrasts[spec.frame_id][spec.tag] = ex.contrasts(run)
            digests[cr.tagged_key(prompt, spec.tag)] = rc.tensor_digest(run.logits.double())
        l0_equal = True
        for spec in specs1:
            frame = frame_of[spec.frame_id]
            parsed = md1.parse_tag(spec.tag)
            source = "two" if parsed["direction"] == md1.INSTALL else "ref"
            replacements = {}
            for key, position in spec.sites:
                index = frame.p_c if position == "p_c" else frame.p_t
                replacements[(key, index)] = plain[spec.frame_id][source]["slices"][f"{key}@{index}"].clone()
            site = next(iter(replacements))
            capture: list[tuple[str, int]] = []
            if parsed["kind"] in ("PROFc", "PROFt"):
                layer = int(site[0].rsplit("L", 1)[1])
                capture = [site, (f"RESID_POST.L{layer}", site[1]), (f"L{layer:02d}.MLP", site[1])] + [(md1.head_label(layer, h), site[1]) for h in range(n_heads)]
            prompt = prompts[spec.frame_id][spec.prompt]
            run = ex.patch(prompt, spec, replacements=replacements, capture_sites=capture)
            contrasts[spec.frame_id][spec.tag] = ex.contrasts(run)
            digests[cr.tagged_key(prompt, spec.tag)] = rc.tensor_digest(run.logits.double())
            if parsed["kind"] in ("PROFc", "PROFt"):
                g3[cr.tagged_key(prompt, spec.tag)] = rt.g3_value(run, run102._SiteOnly(site), weights, n_heads=n_heads)
                if parsed["kind"] == "PROFc" and parsed["detail"] == "L00" and not torch.equal(run.logits, plain[spec.frame_id][source]["logits"]):
                    l0_equal = False
        accounting = ex.finish()
        saved_all["b"] = {"contrasts": contrasts, "g3": g3, "logits_digests": digests}
        differing = [f"{f}|{tag}" for f in ids for tag, value in contrasts[f].items()
                     if tag not in reference["contrasts"][f] or not torch.equal(value, reference["contrasts"][f][tag])]
        differing += [f"g3 {key}" for key, value in g3.items() if reference["g3"].get(key) != value]
        differing += [f"digest {key}" for key, value in digests.items() if reference["logits_digests"].get(key) != value]
        g3_max = max((value for value in g3.values() if value is not None), default=None)
        out = {"runs": len(keys), "frames": ids, "equal": not differing, "differing": differing[:10], "g3_max": g3_max, "l0_equal": l0_equal,
               "g3_compared": len(g3), "digests_compared": len(digests), "accounting": accounting}
        if differing:
            raise EnvironmentMismatch(f"(b) {len(differing)} of {len(keys)} 410M contrasts differ from 103's archive, e.g. {differing[:3]}")
        if g3_max is not None and g3_max > float(tolerances["G3"]):
            raise EnvironmentMismatch(f"(b) G3 {g3_max:.3g} exceeds {tolerances['G3']}")
        if not l0_equal:
            raise EnvironmentMismatch("(b) the L0 patch at p_c does not reproduce the plain logits bit for bit")
        model = ex = None
        gc.collect()
        return out

    def gate_70(self, state: dict[str, Any], attempt: int, *, adapter: MD2Adapter, frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]],
                records: Mapping[str, Any], paths: Mapping[str, Path], tolerances: Mapping[str, float], forbidden: Mapping[tuple[int, ...], str],
                inputs: Any, saved_all: dict[str, Any]) -> dict[str, Any]:
        """Gate (e): the discovery path (the adapter's ``md2_rounds``, rounds 0 and 1 included, then ``analyse``) on 70M
        over D; its rounds equal 102's archive, its joints 103's, its record 103's 70M record."""
        config = self.setup.models["p70"]
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        weights = self.weights_loader(model)
        ids = [frame.frame_id for frame in frames]
        saved: dict[str, Any] = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {},
                                 "dla_inputs": {"u_bar": nouns.dw[list(scorable)].double().mean(dim=0), "gamma": weights.ln_final_w.double().reshape(-1),
                                                "eps": float(weights.eps)}}
        try:
            adapter.md2_rounds(state, f"reproduce|p70|a{attempt}", model=model, config=config, frames=frames, prompts=prompts, saved=saved, measure01=True,
                               tolerances=dict(rt.TOLERANCES_70M), forbidden=forbidden, nouns=nouns, scorable=scorable, weights=weights, persist=lambda: None)
        except IncidentError as error:
            mapped = as_environment(error)
            if mapped is error:
                raise
            raise mapped from error
        saved_all["e"] = {"contrasts": saved["contrasts"], "joint": saved["joint"], "g3": saved["g3"], "accounting": saved["accounting"]}
        rounds = torch.load(paths["p70_rounds"], weights_only=False)
        compared, differing = 0, []
        for f in ids:
            for tag, value in saved["contrasts"][f].items():
                theirs = rounds["contrasts"].get(f, {}).get(tag)
                if theirs is None:
                    differing.append(f"{f}|{tag} (not archived)")
                    continue
                compared += 1
                if not torch.equal(value, theirs):
                    differing.append(f"{f}|{tag}")
        g3_equal = {key: rounds["g3"].get(key) for key in saved["g3"]} == saved["g3"]
        rounds = None
        if differing:
            raise EnvironmentMismatch(f"(e) 70M's rounds differ from 102's archive in {len(differing)} contrasts, e.g. {differing[:3]}")
        if not g3_equal:
            raise EnvironmentMismatch("(e) 70M's G3 values differ from 102's archive")
        joints = torch.load(paths["p70_joints"], weights_only=False)
        joints_compared, joint_differing = 0, []
        for f in ids:
            for tag, value in saved["joint"].get(f, {}).items():
                theirs = joints["joint"].get(f, {}).get(tag)
                if theirs is None:
                    joint_differing.append(f"{f}|{tag} (not archived)")
                    continue
                joints_compared += 1
                if not torch.equal(value, theirs):
                    joint_differing.append(f"{f}|{tag}")
        joints = None
        if joint_differing:
            raise MismatchError(f"(e) 70M's joints differ from 103's in {len(joint_differing)} contrasts, e.g. {joint_differing[:3]}")
        if self.production and (compared, joints_compared) != (GATE_E_COUNTS["rounds"], GATE_E_COUNTS["joints"]):
            raise MismatchError(f"(e) {compared} round and {joints_compared} joint contrasts were compared; the design states {GATE_E_COUNTS}")
        record = adapter.analyse(saved, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
        committed = {key: value for key, value in records["md2"]["models"]["p70"].items() if key not in EXCLUDED_70}
        if canonical(encoded(record)) != canonical(committed):
            differing_keys = sorted(key for key in set(committed) | set(record) if canonical(encoded({key: record.get(key)})) != canonical({key: committed.get(key)}))
            raise MismatchError(f"(e) 70M's MD-2 record differs from 103's in {differing_keys}")
        g3_values = [value for value in saved["g3"].values() if value is not None]
        out = {"rounds_compared": compared, "joints_compared": joints_compared, "read_set": record["chain"]["read_set"], "record_equal": True,
               "g3_max": max(g3_values) if g3_values else None, "tolerances": dict(rt.TOLERANCES_70M), "accounting": dict(saved["accounting"]),
               "excluded": list(EXCLUDED_70)}
        model = weights = saved = None
        gc.collect()
        return out

    # -- discover (410M, blind, once; design §5) ------------------------------------------

    @one_at_a_time
    def discover(self) -> int:
        frames_record = self.committed(self.file("frames"), FILES["frames"])
        reproduction = self.committed(self.file("reproduction"), FILES["reproduction"])
        self.require_committed_code()
        self.require_unchanged_since(reproduction, FILES["reproduction"])
        state = self.load_state()
        self._recover(state)
        frames = self.require_frozen(state)
        if "discover" in state["phases"] or self.file("discovery").exists():
            raise PhaseError("the 410M discovery runs once and is never re-run")
        if state["phases"].get("reproduce", {}).get("status") != "passed" or reproduction.get("run") != state["phases"]["reproduce"]["attempts"][-1]["run"]:
            raise PhaseError("the discovery needs the last reproduction attempt's pass")
        if reproduction.get("frames_sha256") != rc.file_sha256(self.file("frames")):
            raise PhaseError("the reproduction was not run under the committed frames")
        records = self.records_103()
        self.records_104()
        inputs = self.inputs()
        inputs_sha256 = self.require_inputs(inputs, records)
        if reproduction.get("inputs_sha256") != inputs_sha256:
            raise PhaseError("the reproduction was not run under D's inputs (inputs_sha256)")
        d2 = frames["d2"]
        prompts = {frame.frame_id: self.prompts(frame) for frame in d2}
        rt.assert_fresh(all_cue_sequences([*d2, *frames["c2"]]), self.g7_sequences(inputs, state), what="the discovery barrier")
        forbidden = self.guarded(c2=True, d2=False)
        tolerances = self.tolerances(records)
        config = self.setup.models["p410"]
        runtime = self.check_runtime(inputs, config)
        self.snapshot_verifier(config)
        base = {"kind": "the 410M discovery on D₂ (blind; design §5)", "frames_sha256": rc.file_sha256(self.file("frames")),
                "reproduction_sha256": rc.file_sha256(self.file("reproduction")), "contract_sha256": rc.file_sha256(self.file103("contract")),
                "md2_record_sha256": rc.file_sha256(self.file103("md2")), "code_sha256": self.code_binding(records),
                "runner_sha256": rc.file_sha256(CODE_ROOT / RUNNER_PATH), "md2_version": md2.VERSION, "md2_setup": self.setup.md2.to_json(),
                "tolerances": tolerances, "runtime": runtime, "inputs_sha256": inputs_sha256, "d2": [frame.frame_id for frame in d2], **self.provenance()}
        ids = [frame.frame_id for frame in d2]
        path = self.output_dir / "measurements" / "discover-p410.pt"
        saved: dict[str, Any] = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {}}

        def persist() -> None:
            _save_durably(saved, path)
            self.log(f"discover: saved the measurements; memory {memory_note()}")

        run_id = self._begin(state, "discover", {"base": base})
        prefix = "discover|p410"
        try:
            model = self.load(config)
            nouns, scorable = self.nouns_for(model, inputs)
            weights = self.weights_loader(model)
            saved["dla_inputs"] = {"u_bar": nouns.dw[list(scorable)].double().mean(dim=0), "gamma": weights.ln_final_w.double().reshape(-1), "eps": float(weights.eps)}
            adapter = self.adapter()
            adapter.md2_rounds(state, prefix, model=model, config=config, frames=d2, prompts=prompts, saved=saved, measure01=True, tolerances=tolerances,
                               forbidden=forbidden, nouns=nouns, scorable=scorable, weights=weights, persist=persist)
            persist()
            record = adapter.analyse(saved, config=config, frames=d2, weights=weights, nouns=nouns, scorable=scorable)
            again = adapter.analyse(torch.load(path, weights_only=False), config=config, frames=d2, weights=weights, nouns=nouns, scorable=scorable)
            if canonical(record) != canonical(again):
                raise IncidentError("G0: the discovery does not recompute from its saved measurements bit for bit")
            g3 = [value for value in saved["g3"].values() if value is not None]
            record.update({"measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                           "ledgers": {name: ledger_digest(keys) for name, keys in state["ledgers"].items() if name.startswith(prefix)},
                           "accounting": dict(saved["accounting"]), "g3_max": max(g3) if g3 else None})
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident; Q4 is NOT_EVALUABLE_INCIDENT
            if not self._ran(state, "discover", {}):
                self._withdraw(state, "discover")
                raise
            entry = {"phase": "discover", "type": type(error).__name__, "message": str(error) or type(error).__name__, "at": pm.utc_now(),
                     "commit": base["protocol_commit"], "run": run_id}
            self.write_file("discovery", {**base, "status": "incident", "stop": None, "incidents": [entry],
                                          "ledgers": {n: ledger_digest(k) for n, k in state["ledgers"].items() if n.startswith("discover|")}, "run": run_id})
            block = state["phases"]["discover"]
            block.update({"status": "incident", "incidents": [entry], "run": run_id})
            block.pop("running", None)
            self.write_state(state)
            self.log(f"INCIDENT (discover): {entry['message']}; Q4 is NOT_EVALUABLE_INCIDENT; confirm still runs T410's and the smaller models' parts")
            return 2
        chain = record["chain"]
        found = chain["stop"] is None
        status = "result" if found else "stop"
        try:  # descriptive and recomputable from the record: never an incident after the once-only runs (the review's S4)
            summary = self.discovery_summary(record, records["discovery"]["md2"], config, t410=self.setup.t410, core=self.setup.core)
        except Exception as error:  # noqa: BLE001
            summary = {"error": f"{type(error).__name__}: {error}"}
        written = self.write_file("discovery", {**base, "status": status, "stop": chain["stop"], "md2": record, "summary": summary, "run": run_id})
        state["phases"]["discover"].update({"status": status, "stop": chain["stop"], "run": run_id})
        state["phases"]["discover"].pop("running", None)
        self.write_state(state)
        self.log(f"the 410M discovery on D₂: {status} ({chain['stop'] or chain['read_set']}); H2 {(summary.get('h2') or {}).get('outcome')}; wrote "
                 f"{written.name}; an integrity review follows")
        return 0

    @staticmethod
    def discovery_summary(record: Mapping[str, Any], record_d: Mapping[str, Any], config: rt.ModelConfig, *, t410: Sequence[str] = T410,
                          core: Sequence[str] = CORE) -> dict[str, Any]:
        """H1's stage check, H2 and the calibration (design §5; descriptive, no force), from the records alone."""
        chain = record.get("chain") or {}
        read_set = list(chain["read_set"]) if chain.get("stop") is None and chain.get("read_set") else None
        out: dict[str, Any] = {"read_set": read_set, "stop": chain.get("stop"), "h1": h1_of(record), "h2": h2_of(chain, t410, core)}
        heads = md1.all_heads(config.n_layers, config.n_heads)

        def ranks(table: Mapping[str, float | None]) -> dict[str, int | None]:
            values = {h: float(v) for h, v in table.items() if v is not None and math.isfinite(float(v))}
            return {h: (1 + sum(1 for other in values.values() if other > values[h]) if h in values else None) for h in t410}

        def spearman_tables(a: Mapping[str, float | None], b: Mapping[str, float | None]) -> float | None:
            common = [h for h in heads if a.get(h) is not None and b.get(h) is not None and math.isfinite(float(a[h])) and math.isfinite(float(b[h]))]
            return spearman([float(a[h]) for h in common], [float(b[h]) for h in common])

        tables = ("singleton_d1", "dla", "attention")
        if all(key in record for key in tables):
            calibration: dict[str, Any] = {"ranks": {key: {"d2": ranks(record[key]), "d": ranks(record_d[key])} for key in tables}}
            calibration["spearman"] = {key: spearman_tables(record[key], record_d[key]) for key in ("singleton_d1", "dla")}
            calibration["top10_overlap"] = {key: len(set(md2.top_k(record[key], 10)) & set(md2.top_k(record_d[key], 10))) for key in ("singleton_d1", "dla")}
            r_c = (record.get("profiles") or {}).get("r_c")
            calibration["r_c"] = {"d2": r_c, "d": (record_d.get("profiles") or {}).get("r_c"), "drops_d2": record.get("drops"), "drops_d": record_d.get("drops")}
            first = canonical_heads(core)[0] if core else None
            layer = md1.label_parts(first)[0] if first else None
            stage = next((item for item in (*record.get("stages", []), *record.get("filled", [])) if int(item["layer"]) == layer and item.get("skipped") is None), None)
            single = record["singleton_d1"].get(first) if first else None
            calibration["first_core_head_coverage"] = {"head": first, "layer": layer,
                                                       "coverage": (float(single) / float(stage["delta"]) if stage and single is not None and float(stage["delta"]) else None)}
            calibration["robustness"] = [robustness_h2(cell, core) for cell in record.get("robustness", [])]
            out["calibration"] = calibration
        return out

    # -- lock -------------------------------------------------------------------

    def plans_104(self) -> dict[str, dict[str, Any]]:
        """104's committed plans for 70M and 160M (their sets, names and null draws), verbatim."""
        lock = self.committed(self.file104("lock"), "104's lock")
        return {tag: {key: lock["models"][tag][key] for key in ("plan", "sets", "names", "proxies")} for tag in ("p70", "p160")}

    def lock_models(self, frames: Mapping[str, Sequence[pm.Frame]], discovery: Mapping[str, Any], records: Mapping[str, Any]) -> dict[str, Any]:
        """Every model's plans, distinct sets, names, proxies and manifest, from the committed records alone (design §7)."""
        c2 = list(frames["c2"])
        config = self.setup.models["p410"]
        md2_record = discovery.get("md2") if discovery.get("status") in ("result", "stop") else None
        tables_ok = bool(md2_record) and all(key in md2_record for key in ("attention", "singleton_d1", "dla"))
        d_record = records["discovery"]["md2"]
        source = md2_record if tables_ok else d_record
        found = bool(md2_record) and (md2_record.get("chain") or {}).get("stop") is None and bool((md2_record.get("chain") or {}).get("read_set"))
        t2 = canonical_heads(md2_record["chain"]["read_set"]) if found else None
        named: list[tuple[str, list[str]]] = []
        plan_t2 = None
        if found:
            plan_t2 = control_plan(t2, attention=md2_record["attention"], singleton_d1=md2_record["singleton_d1"], dla=md2_record["dla"], n_layers=config.n_layers,
                                   n_heads=config.n_heads, greedy=[list(point["set"]) for point in md2_record.get("greedy_curve", [])],
                                   b_attn=(md2_record.get("comparison_sets") or {}).get("baselines", {}).get("B-ATTN"))
            named += named_sets_104(plan_t2)
        plan_x = t410_plan(self.setup.t410, singleton_d1=source["singleton_d1"], dla=source["dla"], n_layers=config.n_layers, n_heads=config.n_heads,
                           source="D2" if tables_ok else "D (fallback: 103's tables)", descriptive=not (found and set(t2) == set(self.setup.t410)))
        named += named_sets_t410(plan_x)
        sets, names = plan_arms(named)
        models: dict[str, Any] = {}
        singleton = source["singleton_d1"]
        p410 = {"found": found, "t2": t2, "plan_t2": plan_t2, "plan_x": plan_x, "t2_vs_t410": None if not found else {"coincides": set(t2) == set(self.setup.t410)},
                "sets": sets, "names": names, "proxies": {key: proxy(heads, singleton) for key, heads in sets.items()}}
        for tag, model in (("p410", p410), *[(tag, dict(plan)) for tag, plan in self.plans_104().items()]):
            manifest = sorted({key for frame in c2 for key in self.arm_keys(frame, model["sets"])})
            model["manifest"] = manifest
            model["manifest_sha256"] = pm.sha256_text(pm.canonical_json(manifest))
            models[tag] = model
        return models

    @one_at_a_time
    def lock(self) -> int:
        state = self.load_state()
        self._recover(state)
        frames = self.require_frozen(state)
        discovery = self.committed(self.file("discovery"), FILES["discovery"])
        reproduction = self.committed(self.file("reproduction"), FILES["reproduction"])
        self.require_committed_code()
        self.require_unchanged_since(discovery, FILES["discovery"])
        block = state["phases"].get("discover", {})
        if block.get("status") not in ("result", "stop", "incident") or discovery.get("run") != block.get("run"):
            raise PhaseError("the lock needs the committed discovery record of the discover run")
        if discovery.get("frames_sha256") != rc.file_sha256(self.file("frames")) or discovery.get("reproduction_sha256") != rc.file_sha256(self.file("reproduction")):
            raise PhaseError("the discovery record does not bind the committed frames and reproduction")
        if "confirm" in state["phases"] or any(self.tracked(self.file(name)) for name in ("lock", "preregistration")):
            raise PhaseError("the lock is committed (or confirm has started); it is never rewritten")
        records = self.records_103()
        self.records_104()
        inputs_sha256 = self.require_inputs(self.inputs(), records)
        self.require_measurements(reproduction, "the reproduction")
        if discovery.get("status") in ("result", "stop"):
            self.rederive_discovery(discovery, frames["d2"])
        models = self.lock_models(frames, discovery, records)
        payload = {"kind": "Experiment 105's preregistration lock", "inputs_sha256": inputs_sha256,
                   "files": {name: rc.file_sha256(self.file(name)) for name in ("frames", "reproduction", "discovery", "human_check")},
                   "files_103": {name: rc.file_sha256(self.file103(name)) for name in RECORDS_103},
                   "files_104": {name: rc.file_sha256(self.file104(name)) for name in RECORDS_104},
                   "modules": self.code_binding(records), "runner_sha256": rc.file_sha256(CODE_ROOT / RUNNER_PATH), "models": models,
                   "statistics": {"alpha": str(md2.ALPHA), "carries_median": md2.CARRIES_MEDIAN, "carries_frame": md2.CARRIES_FRAME,
                                  "carries_count": md2.CARRIES_COUNT, "share_median": md2.SHARE_MEDIAN, "margin": md2.MARGIN,
                                  "precondition": self.setup.precondition, "percentile": str(run104.PERCENTILE), "n_all": N_ALL, "n_cue": N_CUE,
                                  "seed_all": SEED_ALL, "seed_cue": SEED_CUE, "bootstrap_seed": md2.BOOTSTRAP_SEED, "bootstrap_resamples": md2.BOOTSTRAP_RESAMPLES},
                   "c2": [frame.frame_id for frame in frames["c2"]], **self.provenance()}
        written = self.write_file("lock", payload)
        _write_atomic(self.file("preregistration"), self.render_preregistration(_json(written)))
        state["phases"]["lock"] = {"status": "written", "commit": payload["protocol_commit"]}
        self.write_state(state)
        self.log(f"wrote the lock ({ {tag: len(m['sets']) for tag, m in models.items()} } distinct sets); it is committed after an AI integrity review")
        return 0

    def require_measurements(self, record: Mapping[str, Any], what: str) -> Path:
        entry = record.get("measurements") or {}
        path = Path(self.root) / str(entry.get("file", ""))
        if not entry.get("file") or not path.is_file() or rc.file_sha256(path) != entry.get("sha256"):
            raise PhaseError(f"{what}'s measurements are missing or are not the record's (sha256)")
        return path

    def rederive_discovery(self, discovery: Mapping[str, Any], d2: Sequence[pm.Frame]) -> None:
        """G0 for the discovery with no model (gate (a)'s mechanism; the review's N6): the saved measurements' sha256, then the
        adapter's ``analyse`` on them, with the DLA shim from their own ``dla_inputs``, equals the committed record."""
        path = self.require_measurements(discovery["md2"], "the discovery")
        saved = torch.load(path, weights_only=False)
        weights, nouns, scorable = dla_shim(saved["dla_inputs"])
        again = self.adapter().analyse(saved, config=self.setup.models["p410"], frames=list(d2), weights=weights, nouns=nouns, scorable=scorable)
        saved = None
        gc.collect()
        stored = {key: value for key, value in discovery["md2"].items() if key not in EXCLUDED_410}
        if canonical(encoded(again)) != canonical(stored):
            raise PhaseError("G0: the discovery record does not re-derive from its saved measurements")

    @staticmethod
    def render_preregistration(lock: Mapping[str, Any]) -> str:
        lines = ["# Experiment 105: preregistration (rendered from the lock)", "",
                 f"Lock content sha256: `{lock['content_sha256']}`; protocol commit `{lock['protocol_commit']}`; design revision {lock['design']['revision']}.", "",
                 f"Scope: {lock['scope']}", ""]
        p410 = lock["models"]["p410"]
        lines += ["## p410", "", f"- T₂ = {p410['t2']} (MD-2 {'found a read' if p410['found'] else 'returned no read'} on D₂).",
                  f"- T₄₁₀'s arms (tables: {p410['plan_x']['tables']}): N-BEST singleton {p410['plan_x']['n_best']['singleton']}, DLA {p410['plan_x']['n_best']['dla']}; "
                  f"members {p410['plan_x']['members']}."]
        if p410["plan_t2"]:
            plan = p410["plan_t2"]
            lines += [f"- T₂'s plan: N-ALL {len(plan['nulls']['N-ALL'])} sets (pool {len(plan['pools']['N-ALL'])}), N-CUE {len(plan['nulls']['N-CUE'])} sets "
                      f"(pool {len(plan['pools']['N-CUE'])}); N-BEST singleton {plan['n_best']['singleton']}, DLA {plan['n_best']['dla']}; members {plan['members']}; "
                      f"selection {plan['selection']} (coincides {plan['selection_coincides']}); T2_VS_T410 {p410['t2_vs_t410']}."]
        lines += [f"- {len(p410['sets'])} distinct sets; manifest {len(p410['manifest'])} keys (sha256 `{p410['manifest_sha256']}`).", ""]
        for tag in ("p70", "p160"):
            model = lock["models"][tag]
            lines += [f"## {tag}", "", f"- 104's plan, verbatim: T = {model['plan']['T']}; {len(model['sets'])} distinct sets; manifest {len(model['manifest'])} keys "
                      f"(sha256 `{model['manifest_sha256']}`).", ""]
        lines += [f"Statistics and outcomes: design revision {lock['design']['revision']} §7–§8, bound by the lock's digest and the protocol commit.", ""]
        return "\n".join(lines)

    # -- confirm ----------------------------------------------------------------

    @one_at_a_time
    def confirm(self) -> int:
        lock = self.committed(self.file("lock"), FILES["lock"])
        self.require_committed_code()
        self.require_unchanged_since(lock, FILES["lock"])
        state = self.load_state()
        self._recover(state)
        if "confirm" in state["phases"] or self.file("confirm").exists():
            raise PhaseError("confirm runs once")
        frames = self.require_frozen(state)
        prereg = self.file("preregistration")
        if not prereg.exists() or not self.tracked(prereg) or not self.clean(prereg) or prereg.read_text(encoding="utf-8") != self.render_preregistration(lock):
            raise PhaseError("preregistration.md must be the lock's rendering, committed and unchanged")
        for name, digest in lock["files"].items():
            if rc.file_sha256(self.file(name)) != digest:
                raise PhaseError(f"{FILES[name]} is not the file the lock binds")
        records = self.records_103()
        self.records_104()
        for label, files, getter in (("103", lock["files_103"], self.file103), ("104", lock["files_104"], self.file104)):
            for name, digest in files.items():
                if rc.file_sha256(getter(name)) != digest:
                    raise PhaseError(f"{label}'s {name} is not the file the lock binds")
        if lock["modules"] != self.code_binding(records) or lock["runner_sha256"] != rc.file_sha256(CODE_ROOT / RUNNER_PATH):
            raise PhaseError("the code differs from the lock's digests")
        discovery = self.committed(self.file("discovery"), FILES["discovery"])
        if canonical(lock["models"]) != canonical(self.lock_models(frames, discovery, records)):
            raise PhaseError("the lock's models are not the ones its records give")
        inputs = self.inputs()
        if run102.inputs_digest(inputs) != lock["inputs_sha256"]:
            raise PhaseError("D's frames, labels or nouns differ from the lock's (inputs_sha256)")
        if self.production:
            self.require_authenticated(self.ledgers_authentication())
        c2 = frames["c2"]
        runtimes = {}
        for tag in MODEL_ORDER:
            self.snapshot_verifier(self.setup.models[tag])
            runtimes[tag] = self.check_runtime(inputs, self.setup.models[tag])
        rt.assert_fresh(all_cue_sequences(c2), self.g7_sequences(inputs, state, exclude=("confirm|",)), what="the confirm barrier")
        forbidden = self.guarded(c2=False, d2=True)
        base = {"kind": "Experiment 105's result (written once; the report recomputes it)", "lock_sha256": rc.file_sha256(self.file("lock")),
                "runtimes": runtimes, **self.provenance()}
        run_id = self._begin(state, "confirm", {"base": base})
        block = state["phases"]["confirm"]
        block["models"] = {}
        interrupted: BaseException | None = None
        for index, tag in enumerate(MODEL_ORDER):
            model_lock = lock["models"][tag]
            config = self.setup.models[tag]
            model = ex = None
            try:
                model = self.load(config)
                nouns, scorable = self.nouns_for(model, inputs)
                ordered = [key for frame in c2 for key in self.arm_keys(frame, model_lock["sets"])]
                if sorted(ordered) != model_lock["manifest"] or len(ordered) != len(set(ordered)):
                    raise IncidentError(f"{tag}: the confirm keys are not the lock's manifest")
                ex = self.executor(state, f"confirm|{tag}", ordered, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                measured = self.measure(ex, c2, model_lock["sets"], config)
                accounting = ex.finish()
                path = self.output_dir / "confirm" / f"{tag}.pt"
                _save_durably(measured, path)
                score = self.score_model(tag, self.recoveries(measured["contrasts"], model_lock["sets"]), model_lock, self.setup.precondition)
                block["models"][tag] = {"status": "complete", "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                        "accounting": accounting, "score": normalized(score)}
                self.write_state(state)
            except BaseException as error:  # noqa: BLE001 - an incident voids this model's labels
                if not any(name.startswith("confirm|") for name in state["ledgers"]):
                    self._withdraw(state, "confirm")
                    raise
                block["models"][tag] = {"status": "incident", "message": f"{type(error).__name__}: {error}", "at": pm.utc_now()}
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    for later in MODEL_ORDER[index + 1:]:
                        block["models"][later] = {"status": "incident", "message": "not run: the confirm run was interrupted", "at": pm.utc_now()}
                    interrupted = error
                self.write_state(state)
                if interrupted is not None:
                    break
            finally:
                model = ex = None
                gc.collect()
        written = self._write_confirm_result(lock, block["models"], base, run_id)
        block["status"] = "complete"
        block.pop("running", None)
        self.write_state(state)
        result = _json(written)
        self.log(f"confirm complete; T410 across frames: {result['answer']['p410'].get('x_label')}; T2: {result['answer']['p410'].get('t2_label')}; wrote {written.name}")
        return 2 if interrupted is not None or any(entry["status"] != "complete" for entry in block["models"].values()) else 0

    def _write_confirm_result(self, lock: Mapping[str, Any], models: Mapping[str, Any], base: Mapping[str, Any], run: str | None) -> Path:
        results = {tag: {key: entry[key] for key in ("measurements", "accounting", "score")} for tag, entry in models.items() if entry["status"] == "complete"}
        incidents = {tag: entry["message"] for tag, entry in models.items() if entry["status"] != "complete"}
        discovery = self._verified(self.file("discovery")) or {}
        return self.write_file("confirm", {**dict(base), "results": results, "incidents": incidents,
                                           "answer": self.answer(lock, discovery, results, incidents), "run": run})

    # -- the scores and the answer (design §7–§8) ------------------------------------------

    @staticmethod
    def score_model(tag: str, measured: Mapping[str, Any], model_lock: Mapping[str, Any], precondition: int = md2.PRECONDITION) -> dict[str, Any]:
        """70M and 160M: 104's score. 410M: 104's score of T₂'s plan (if any), T2_VS_T410, and T₄₁₀'s cross-frame family."""
        if tag != "p410":
            return run104.Runner.score(measured, model_lock, precondition)
        names = model_lock["names"]
        frames = sorted(measured["full"])
        weak = {f: md1.weak(measured["full"][f]) for f in frames}
        count = sum(1 for f in frames if not weak[f])
        met = count >= int(precondition)

        def rec(name: str) -> dict[str, float]:
            return {f: float(measured["shares"][f][names[name]]["rec"]) for f in frames}

        per_set = {key: {part: {f: float(measured["shares"][f][key][part]) for f in frames} for part in ("ins", "blk", "rec")} for key in model_lock["sets"]}
        out: dict[str, Any] = {"precondition": {"count": count, "threshold": int(precondition), "met": met}, "weak": [f for f in frames if weak[f]],
                               "per_set": per_set,
                               "medians": {key: {part: md2.median(md2.guarded(values[part], weak, frames)) for part in ("ins", "blk", "rec")} for key, values in per_set.items()}}
        if model_lock["found"]:
            t2_lock = {"plan": model_lock["plan_t2"], "sets": model_lock["sets"], "names": names}
            out["t2"] = run104.Runner.score(measured, t2_lock, precondition)
            versus = {"coincides": bool(model_lock["t2_vs_t410"]["coincides"])}
            if not versus["coincides"]:  # both directions, descriptive (design §3; the review's S2)
                t_rec, x_rec_t = rec("T"), rec("X:T")
                used = [f for f in frames if not weak[f]]
                versus["descriptive"] = {"frames": len(used), "t2_minus_t410_above_margin": sum(1 for f in used if t_rec[f] - x_rec_t[f] > md2.MARGIN),
                                         "t410_minus_t2_above_margin": sum(1 for f in used if x_rec_t[f] - t_rec[f] > md2.MARGIN),
                                         "median_difference": plain_median([t_rec[f] - x_rec_t[f] for f in used])}
            if met and not versus["coincides"] and out["t2"].get("carries") and out["t2"]["carries"]["label"] == "CARRIES":
                test = md2.beats(rec("T"), rec("X:T"), weak, frames)
                reverse = sum(1 for f in frames if not weak[f] and rec("X:T")[f] - rec("T")[f] > md2.MARGIN)
                versus.update({"test": {**test, "p": str(test["p"])}, "holm": md2.holm({"T2_VS_T410": test["p"]}), "reverse_wins": reverse})
            out["t2_vs_t410"] = versus
        x_rec = per_set[names["X:T"]]
        n_best = {f: max(rec("X:N-BEST-SINGLETON")[f], rec("X:N-BEST-DLA")[f]) for f in frames}
        cross: dict[str, Any] = {"n_best": n_best}
        if met:
            cross["carries"] = md2.carries(x_rec["rec"], x_rec["ins"], x_rec["blk"], weak, frames)
            if cross["carries"]["label"] == "CARRIES":
                test = md2.beats(x_rec["rec"], n_best, weak, frames)
                cross["specificity"] = {"test": {**test, "p": str(test["p"])}, "holm": md2.holm({"BEATS_BEST_OTHER_HEADS": test["p"]})}
                members = {h: md2.beats(x_rec["rec"], rec(f"X:MEMBER-{h}"), weak, frames) for h in model_lock["plan_x"]["members"]}
                cross["members"] = {"tests": {h: {**v, "p": str(v["p"])} for h, v in members.items()}, "holm": md2.holm({h: v["p"] for h, v in members.items()})}
            cross["members_margin0"] = {h: sum(1 for f in frames if not weak[f] and x_rec["rec"][f] - rec(f"X:MEMBER-{h}")[f] > 0) for h in model_lock["plan_x"]["members"]}
        out["x"] = cross
        return out

    @staticmethod
    def x_label(score: Mapping[str, Any] | None, incident: str | None) -> dict[str, Any]:
        """T₄₁₀ on C₂ (design §8's table)."""
        if incident is not None or score is None:
            return {"label": "X_NOT_EVALUABLE_INCIDENT"}
        if not score["precondition"]["met"]:
            return {"label": "X_CONFIRMATION_NOT_EVALUABLE"}
        cross = score["x"]
        carries = cross["carries"]["label"]
        if carries != "CARRIES":
            return {"label": "X_READ_NOT_TRANSFERRED", "carries": carries}
        beaten = bool(cross["specificity"]["holm"].get("BEATS_BEST_OTHER_HEADS"))
        members = {h: ("NEEDED" if cross["members"]["holm"].get(h) else "NOT_SHOWN_NEEDED") for h in cross["members"]["tests"]}
        return {"label": "X_READ_TRANSFERS" if beaten else "X_READ_TRANSFERS_NOT_SPECIFIC", "carries": carries, "members": members}

    def answer(self, lock: Mapping[str, Any], discovery: Mapping[str, Any], results: Mapping[str, Any], incidents: Mapping[str, str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for tag, prefix in (("p70", "T70_"), ("p160", "T160_")):
            answer = run104.Runner.model_answer((results.get(tag) or {}).get("score"), lock["models"][tag], incidents.get(tag))
            answer["label"] = prefix + answer["label"]
            out[tag] = answer
        model_lock = lock["models"]["p410"]
        score = (results.get("p410") or {}).get("score")
        incident = incidents.get("p410")
        status = discovery.get("status")
        discovery_label = ("MD2_FOUND" if status == "result" else f"MD2_STOPPED_{discovery.get('stop')}" if status == "stop" else "NOT_EVALUABLE_INCIDENT")
        summary = discovery.get("summary") or {}
        h2 = summary.get("h2")
        if h2 is None:  # an incident has no read; a summary that failed (the review's S4) is recomputed from the chain
            chain = (discovery.get("md2") or {}).get("chain") or {}
            h2 = h2_of(chain, self.setup.t410, self.setup.core) if status in ("result", "stop") else {"outcome": "NO_READ"}
        p410: dict[str, Any] = {"discovery": discovery_label, "h2": h2, "x_label": self.x_label(score, incident)}
        if not model_lock["found"]:
            p410["t2_label"] = "T2_NO_READ"
        else:
            t2_lock = {"plan": model_lock["plan_t2"], "sets": model_lock["sets"], "names": model_lock["names"]}
            t2 = run104.Runner.model_answer((score or {}).get("t2") if score else None, t2_lock, incident)
            p410["t2_label"] = "T2_" + t2["label"]
            p410["t2"] = t2
            versus = (score or {}).get("t2_vs_t410") or {}
            if model_lock["t2_vs_t410"]["coincides"]:
                p410["t2_vs_t410"] = "COINCIDES"
            elif "holm" in versus:
                p410["t2_vs_t410"] = "BEATS" if versus["holm"].get("T2_VS_T410") else "NOT_BEATS"
            else:
                p410["t2_vs_t410"] = "NOT_TESTED"
        out["p410"] = p410
        return out

    # -- report -----------------------------------------------------------------

    @one_at_a_time
    def report(self) -> int:
        state = self.load_state()
        self._recover(state)
        result = self._verified(self.file("confirm")) if self.file("confirm").exists() else None
        if self.file("confirm").exists() and result is None:
            raise PhaseError(f"{FILES['confirm']}'s content digest does not verify")
        lines = ["# Experiment 105: report", "", f"Scope: {SCOPE}", ""]
        if result is None:
            lines += ["No confirmation result exists yet.", ""]
        else:
            lock = self.committed(self.file("lock"), FILES["lock"])
            if rc.file_sha256(self.file("lock")) != result["lock_sha256"]:
                raise PhaseError("the result was not written under the committed lock")
            discovery = self.committed(self.file("discovery"), FILES["discovery"])
            if discovery.get("status") in ("result", "stop"):
                self.rederive_discovery(discovery, self.frames_105()["d2"])
            scores = {}
            for tag, entry in result["results"].items():
                path = Path(self.root) / entry["measurements"]["file"]
                if rc.file_sha256(path) != entry["measurements"]["sha256"]:
                    raise PhaseError(f"{tag}: the saved measurements are not the result's")
                saved = torch.load(path, weights_only=False)
                score = self.score_model(tag, self.recoveries(saved["contrasts"], lock["models"][tag]["sets"]), lock["models"][tag], int(lock["statistics"]["precondition"]))
                if canonical(score) != canonical(entry["score"]):
                    raise PhaseError(f"G0: {tag}'s score does not recompute from its saved contrasts")
                scores[tag] = score
            answer = self.answer(lock, discovery, {tag: {"score": score} for tag, score in scores.items()}, result["incidents"])
            if canonical(answer) != canonical(result["answer"]):
                raise PhaseError("G0: the answer does not recompute from the saved measurements")
            lines += self.render_result(result, lock, discovery, scores, self.paired_reads(lock, scores))
            runner_sha256 = rc.file_sha256(CODE_ROOT / RUNNER_PATH)
            lines += [f"Rendered by the runner with sha256 `{runner_sha256}`; the lock binds `{lock['runner_sha256']}` "
                      f"({'the same runner' if runner_sha256 == lock['runner_sha256'] else 'NOT the locked runner: this rendering is not bound by the lock'}).", ""]
        lines += ["No label says that a head outside a read has no causal role, or that a read is the model's algorithm. \"Read\" means attention "
                  "from the adjective to the cue directly before it: correlational, with no position test, and 105 cannot tell a number-reading head from "
                  "a previous-token head. Every review of this run is an AI review unless a human is named.", ""]
        _write_atomic(self.file("report"), "\n".join(lines))
        self.log("rendered report.md")
        return 0

    def paired_reads(self, lock: Mapping[str, Any], scores: Mapping[str, Any]) -> dict[str, Any]:
        """§3's paired comparisons (descriptive, no force): each read's per-frame ``rec`` on C₂ (105's scores) against its
        ``rec`` on C₄, recomputed from 104's saved contrasts (verified against 104's committed digests) with 104's recoveries
        and 104's lock names. A model whose 104 measurements are missing or do not verify is reported as unavailable."""
        records104 = self.records_104()
        frames_record = self.committed(self.file("frames"), FILES["frames"])
        c4_entries = {int(entry["number"]): entry for entry in records104["confirmation"]["frames"]}
        pairs = []
        for entry in frames_record["c2"]:
            if entry.get("paired") is None:
                continue
            if int(entry["paired"]) not in c4_entries:
                raise PhaseError(f"C₂'s {entry['frame_id']} names the C₄ frame {entry['paired']}, which 104's confirmation set lacks")
            c2_frame, c4_frame = frame_from_entry(entry), frame_from_entry(c4_entries[int(entry["paired"])])
            pairs.append({"number": int(entry["number"]), "paired": int(entry["paired"]), "c2": c2_frame.frame_id, "c4": c4_frame.frame_id,
                          "shift": int(c2_frame.p_c) - int(c4_frame.p_c), "preposition": c2_frame.text_template.split(" ")[-3]})
        out: dict[str, Any] = {"pairs": len(pairs), "unpaired": [int(entry["number"]) for entry in frames_record["c2"] if entry.get("paired") is None],
                               "reads": {}, "unavailable": {}}
        for tag in MODEL_ORDER:
            if tag not in scores:
                out["unavailable"][tag] = "105 has no score for this model (an incident)"
                continue
            entry = (((records104["confirm"].get("results") or {}).get(tag) or {}).get("measurements")) or {}
            path = Path(self.root) / str(entry.get("file", ""))
            if not entry.get("file") or not path.is_file():
                out["unavailable"][tag] = f"104's measurements ({entry.get('file')}) are missing"
                continue
            if rc.file_sha256(path) != entry.get("sha256"):
                out["unavailable"][tag] = f"104's measurements ({entry.get('file')}) do not verify against 104's confirm-result.json"
                continue
            model104, model105 = records104["lock"]["models"][tag], lock["models"][tag]
            key104, key105 = model104["names"]["T"], model105["names"]["X:T" if tag == "p410" else "T"]
            if canonical_heads(model104["sets"][key104]) != canonical_heads(model105["sets"][key105]):
                raise PhaseError(f"{tag}: 104's T is not the read 105 measured")
            saved = torch.load(path, weights_only=False)
            measured = run104.Runner.recoveries(saved["contrasts"], {key104: model104["sets"][key104]})
            saved = None
            missing = sorted({pair["c4"] for pair in pairs} - set(measured["full"]))
            if missing:
                raise PhaseError(f"{tag}: 104's measurements lack the C₄ frames {missing[:3]}")
            c4_rec = {f: float(measured["shares"][f][key104]["rec"]) for f in measured["full"]}
            c4_weak = [f for f, full in measured["full"].items() if md1.weak(full)]
            out["reads"][tag] = {"heads": list(model105["sets"][key105]),
                                 **paired_analysis(pairs, scores[tag]["per_set"][key105]["rec"], c4_rec, scores[tag]["weak"], c4_weak)}
        return out

    def render_result(self, result: Mapping[str, Any], lock: Mapping[str, Any], discovery: Mapping[str, Any], scores: Mapping[str, Any],
                      paired: Mapping[str, Any] | None = None) -> list[str]:
        def num(value: Any) -> str:
            return "—" if value is None else (f"{value:.3f}" if isinstance(value, float) and math.isfinite(value) else str(value))

        answer = result["answer"]
        p410 = answer["p410"]
        summary = discovery.get("summary") or {}
        md2_record = discovery.get("md2") or {}
        stage_layers = (sorted(int(layer) for layer, _ in md2_record.get("stage_layers", [])) if p410["h2"].get("outcome") not in (None, "NO_READ")
                        and "stage_layers" in md2_record else None)
        read = reading(p410, stage_layers)
        lines = [f"**410M:** discovery `{p410['discovery']}`; H2 `{p410['h2'].get('outcome')}` (exact {p410['h2'].get('exact')}); T₄₁₀ across frames "
                 f"`{p410['x_label']['label']}`; T₂ `{p410.get('t2_label')}`; T2_VS_T410 `{p410.get('t2_vs_t410')}`.", "",
                 f"- 160M: `{answer['p160']['label']}`; members {answer['p160'].get('members')}.",
                 f"- 70M: `{answer['p70']['label']}`.", "",
                 "## The preregistered reading (design §8, chosen mechanically)", "",
                 f"- Row: T₄₁₀ on C₂ `{read['row'][0]}`, H2 and T₂ `{read['row'][1]}`.", f"- Reading: {read['reading']}"]
        if read["qualification"]:
            lines.append(f"- Qualification of CORE_SAME (|T₂| = {p410['h2'].get('size')}, stage layers {read['stage_layers']}): {read['qualification']}.")
        if read["t2_vs_t410"]:
            lines.append(f"- T2_VS_T410 `{read['t2_vs_t410']}`: {read['t2_vs_t410_reading']}")
        lines.append("")
        if summary.get("error"):  # the review's S4 path: T₂, H1 and H2 from the MD-2 record and the answer (the re-check's NOTE A)
            chain = md2_record.get("chain") or {}
            lines += ["## The discovery on D₂ (410M)", "", f"- The descriptive summary failed at discover ({summary['error']}); T₂, H1 and H2 "
                      "below are taken from the MD-2 record and the answer, and the calibration is not available.",
                      f"- T₂ = {list(chain['read_set']) if chain.get('stop') is None and chain.get('read_set') else None} (stop {chain.get('stop')}); "
                      f"H1 {h1_of(md2_record)}.", f"- H2: {p410['h2']}.", ""]
        elif summary:
            lines += ["## The discovery on D₂ (410M)", "", f"- T₂ = {summary.get('read_set')} (stop {summary.get('stop')}); H1 {summary.get('h1')}.",
                      f"- H2: {summary.get('h2')}.", ""]
            calibration = summary.get("calibration")
            if calibration:
                lines += [f"- Ranks (D₂ / D): {calibration['ranks']}.", f"- Spearman D₂ vs D: {calibration['spearman']}; top-10 overlap {calibration['top10_overlap']}.",
                          f"- The first core head's coverage of its stage's Δ on D₂: {calibration['first_core_head_coverage']}.",
                          f"- Drops D₂ {calibration['r_c']['drops_d2']}; D {calibration['r_c']['drops_d']}.",
                          f"- H2 by robustness cell: {[(cell['rule'], cell['value'], cell['h2']) for cell in calibration['robustness']]}.", ""]
                unmeasured = [(cell["rule"], cell["value"], cell.get("unmeasured")) for cell in calibration["robustness"] if cell["h2"] == "UNMEASURED"]
                if unmeasured:
                    lines += [f"- Unmeasured cells: {unmeasured}.", ""]
        for tag in [tag for tag in MODEL_ORDER if tag in scores]:
            score, model_lock = scores[tag], lock["models"][tag]
            names, sets = model_lock["names"], model_lock["sets"]
            frames = sorted(next(iter(score["per_set"].values()))["rec"])
            weak = {f: f in score["weak"] for f in frames}
            lines += [f"## {tag}", "", f"- Precondition {score['precondition']['count']}/{len(frames)}; answer {answer[tag]}.", ""]
            lines += ["| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |", "|---|---|---|---|---|---|"]
            for name in sorted(names, key=lambda n: (not (n == "T" or n.startswith("X:T")), n)):
                if name.startswith("N-ALL-") or name.startswith("N-CUE-"):
                    continue
                key = names[name]
                cells = []
                for part in ("rec", "ins", "blk"):
                    values = md2.guarded(score["per_set"][key][part], weak, frames)
                    low, high = md2.bootstrap_interval(values)
                    cells.append(f"{num(md2.median(values))} [{num(low)}, {num(high)}]")
                proxy_value = model_lock.get("proxies", {}).get(key)
                lines.append(f"| {name} | {', '.join(sets[key])} | {num(proxy_value)} | {' | '.join(cells)} |")
            lines.append("")
            if tag == "p410" and "x" in score:
                lines.append(f"- T₄₁₀ across frames: CARRIES {score['x'].get('carries')}; N-BEST {score['x'].get('specificity')}; members {score['x'].get('members')}; "
                             f"margin-0 {score['x'].get('members_margin0')}.")
                if "t2" in score:
                    lines.append(f"- T₂: {({k: score['t2'].get(k) for k in ('carries', 'specificity', 'members', 'selection', 'members_margin0')})}; T2_VS_T410 {score.get('t2_vs_t410')}.")
                versus = (score.get("t2_vs_t410") or {}).get("descriptive")
                if versus:
                    lines.append(f"- T₂ against T₄₁₀ on C₂, both directions (descriptive, {versus['frames']} non-weak frames): T₂ − T₄₁₀ > {md2.MARGIN} in "
                                 f"{versus['t2_minus_t410_above_margin']}, T₄₁₀ − T₂ > {md2.MARGIN} in {versus['t410_minus_t2_above_margin']}; median "
                                 f"difference {num(versus['median_difference'])}.")
                lines.append("")
        lines += self.render_paired(paired, num)
        if result.get("incidents"):
            lines += ["## Incidents", "", *[f"- {tag}: {message}" for tag, message in result["incidents"].items()], ""]
        return lines

    @staticmethod
    def render_paired(paired: Mapping[str, Any] | None, num: Callable[[Any], str]) -> list[str]:
        lines = ["## Paired comparisons with C₄ (design §3; descriptive, no force)", ""]
        if paired is None:
            return lines + ["- Not computed.", ""]
        lines += [f"- {paired['pairs']} pairs of a C₂ frame and its C₄ frame (the same adjective token); unpaired (spare-filled) C₂ frames: "
                  f"{paired['unpaired'] or 'none'}. A pair with either frame weak is excluded.", ""]
        for tag, why in paired.get("unavailable", {}).items():
            lines.append(f"- {tag}: unavailable ({why}).")
        for tag, read in paired.get("reads", {}).items():
            lines += ["", f"### {tag}: {', '.join(read['heads'])}", "",
                      f"- {read['n']} pairs used (excluded {read['excluded'] or 'none'}); Spearman {num(read['spearman'])}. Over the {read['n']} pairs used: "
                      f"median rec C₂ {num(read['median_c2'])}, C₄ {num(read['median_c4'])}; median paired difference (C₂ − C₄) "
                      f"{num(read['median_difference'])}. These medians are over the pairs used, not the confirm table's medians over every frame "
                      "(a weak frame counts there as −∞).",
                      "- By the cue's shift p_c(C₂) − p_c(C₄), over the pairs used: " + "; ".join(
                          f"{shift}: n {v['n']}, median rec C₂ {num(v['median_c2'])}, C₄ {num(v['median_c4'])}, difference {num(v['median_difference'])}"
                          for shift, v in read["by_shift"].items()) + ".",
                      "- By preposition, over the pairs used: " + "; ".join(
                          f"{prep}: n {v['n']}, median rec C₂ {num(v['median_c2'])}, C₄ {num(v['median_c4'])}, difference {num(v['median_difference'])}"
                          for prep, v in read["by_preposition"].items()) + ".", "",
                      "| C₂ row | C₄ frame | shift | preposition | rec C₂ | rec C₄ | difference | excluded (weak) |", "|---|---|---|---|---|---|---|---|"]
            lines += [f"| {row['number']} | {row['paired']} | {row['shift']} | {row['preposition']} | {num(row['c2'])} | {num(row['c4'])} | "
                      f"{num(row['c2'] - row['c4'])} | {'yes' if row['weak'] else ''} |" for row in read["rows"]]
        lines.append("")
        return lines

def main(argv: Sequence[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--defect-review", default=None, help="reproduce: the committed review of a re-run")
    args = parser.parse_args(argv)
    runner = runner or Runner()
    try:
        if args.phase == "reproduce":
            return runner.reproduce(defect_review=args.defect_review)
        if args.defect_review:
            raise PhaseError(f"{args.phase} takes no review")
        return getattr(runner, args.phase)()
    except PhaseError as error:
        runner.log(f"refused: {error}")
        return 1
    except IncidentError as error:
        runner.log(f"INCIDENT: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
