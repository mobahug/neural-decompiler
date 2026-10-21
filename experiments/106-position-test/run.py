#!/usr/bin/env python3
"""Run Experiment 106 through isolated phases (design revision 4: ``docs/superpowers/specs/2026-10-21-experiment-106-position-test-design.md``).

- **``validate``** checks the pins, 103's records and the read sets, the code binding, every candidate's eligibility in
  both forms and G7's sources; it writes nothing.
- **``freeze``** builds E₆ (C₃'s gradable frames at distance 2), C₆ (36 kept rows, both distances), the ordered spares and
  the gate's frames from the tokenizer and the committed linguistic check: ``frames-106.json``.
- **``reproduce``** is the gate on spent data: (a) two C₃ frames per model at distance 1, whose plain runs and T's whole
  patch must equal 103's archive bit for bit, with the split's identity check and the all-sources split against the
  whole patch; (b) two D frames per model at distance 2, the gap path's identity and all-sources checks:
  ``reproduction.json``.
- **``explore``** runs E₆ at distance 2 on every model once (two rounds): ``exploration-106.json``.
- **``lock``** (no forward pass), after the user's committed check of C₆ (``user-check.json``), binds the final C₆, the
  sets, the thresholds and E₆'s predictions: ``preregistration-lock.json`` and ``preregistration.md``.
- **``confirm``** runs C₆ at both distances on every model once: ``confirm-result.json``.
- **``report``** recomputes every score and label from the saved contrasts and attention rows and renders ``report.md``.

Integrity: 102's to 105's machinery (102's Executor with its ledgers written before a round and its exact-once
accounting, the G7 guard, atomic records, the run lock, run ids, records before the state, refusal to re-run a
once-only phase). No bound file is edited: the gap frame and the split live in ``neural_decompiler.position_test``.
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
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = ROOT
EXPERIMENT = "106"
EXPERIMENT_DIR = "experiments/106-position-test"
RUNNER_PATH = f"{EXPERIMENT_DIR}/run.py"
MODULE_PATH = "src/neural_decompiler/position_test.py"
EXP102 = "experiments/102-blind-read-discovery-transfer"
EXP103 = "experiments/103-multi-stage-read-discovery"
EXP104 = "experiments/104-read-specificity-controls"
EXP105 = "experiments/105-cross-template-read"


def _load_105() -> Any:
    """105's runner as a library (and, through it, 104's, 103's and 102's); 105 is closed, so it is frozen at its last commit."""
    name = "experiment_105_run"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / EXP105 / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


run105 = _load_105()
run104 = run105.run104
run103 = run105.run103
run102 = run105.run102
from neural_decompiler import cue_rotation as cr  # noqa: E402
from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import position_test as ptest  # noqa: E402
from neural_decompiler import read_chain as md2  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_intervention as ri  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402
from neural_decompiler import readout_decompilation as rd  # noqa: E402
from neural_decompiler.models import ModelSpec, load_model  # noqa: E402
from neural_decompiler.provenance import collect_versions  # noqa: E402

PhaseError = rt.PhaseError
IncidentError = rt.IncidentError
DESIGN = {"path": "docs/superpowers/specs/2026-10-21-experiment-106-position-test-design.md", "revision": 4, "commit": "8ccad6d"}
SCOPE = ("106 v1; coordinated one/two noun-number agreement on Pythia-70M/160M/410M-deduped; 103's frozen reads (T70, T160, T410); "
         "the cue directly before the adjective (distance 1) against one inserted word, \" very\" (distance 2); joint head-output patching "
         "at the target, whole and split by source position (the cue, the inserted word, the target, the prefix; joint and value only); "
         "where the read heads take the cue's information from at distance 2, not the model's algorithm; no claim beyond the inserted "
         "word, the template and the three models")
MODELS = run103.MODELS
MODEL_ORDER = ("p70", "p160", "p410")
READ_SETS = {"p70": ("L03.H04",), "p160": ("L03.H01", "L07.H07", "L11.H00"), "p410": ("L07.H02", "L07.H10", "L17.H04")}
FILES = {"check": "linguistic-check.json", "user_check": "user-check.json", "frames": "frames-106.json", "reproduction": "reproduction.json",
         "exploration": "exploration-106.json",
         "lock": "preregistration-lock.json", "preregistration": "preregistration.md", "confirm": "confirm-result.json", "report": "report.md"}
DURABLE = ("frames", "reproduction", "exploration", "lock", "confirm")
PHASES = ("validate", "freeze", "reproduce", "explore", "lock", "confirm", "report")
MODEL_PHASES = ("reproduce", "explore", "confirm")
RECORDS_103 = {"md2": "md2-record.json", "discovery": "discovery-410m.json", "confirmation": "confirmation-103.json",
               "contract": "contract-410m.json", "confirm": "confirm-result.json"}
PINS_103 = {"md2": run105.PINS_103["md2"], "discovery": run105.PINS_103["discovery"], "confirmation": run105.PINS_103["confirmation"],
            "contract": run105.PINS_103["contract"],
            "confirm": "a03332d849eb26adfc533ee18d6f45810de922c119a1eb72e79800043a1ed230"}
CONTRACT_102 = "contract-v1.json"
PIN_102_CONTRACT = "4a9e7bf646962dd803195ca6a15d30011b7087598b7e9a4c5f523707ab9828b2"
CUES = {"ref": rt.REF[1], "two": rt.PLURAL[1]}  # 581 ("one") and 767 ("two")
INSERT_ID = 1077  # " very" in the GPT-NeoX tokenizer (checked at validate and freeze)
GATE_C3 = (120, 130)  # the first two C₃ frames outside E₆ (design §7, step 4)
GATE_D = ("coordinated-adjective-2", "coordinated-adjective-fresh-1")  # 105's gate frames: D's first two D1 frames in pool order
HEAD_CAP = 32  # explore's second round: at most this many cue-attending heads outside T per model (design §4)
ALL_SPLIT_TOLERANCE = 1e-3  # nat: the all-sources split against the whole patch, per run (design §7, step 4)
FORMATS = {"c6_d1": "pos-106-d1-{number}", "c6_d2": "pos-106-d2-{number}", "e6": "pos-106-e-{number}", "gate_d": "pos-106-g-{frame_id}"}
# C₆'s candidates (design §2): number and text, verbatim; the linguistic check covers every one.
CANDIDATES = (
    (601, "Ivo and Petra wrapped {cue} fragile"), (602, "Mira and Bram lifted {cue} heavy"), (603, "Ilse and Cyril framed {cue} bright"),
    (604, "Hanne and Gustav stitched {cue} thick"), (605, "Ines and Juno dusted {cue} shiny"), (606, "Ignaz and Kaja installed {cue} narrow"),
    (607, "Lotte and Konrad sorted {cue} tiny"), (608, "Maren and Lorenz bought {cue} cheap"), (609, "Milo and Oda built {cue} sturdy"),
    (610, "Nils and Pia gathered {cue} smooth"), (611, "Oskar and Pavel hauled {cue} massive"), (612, "Saga and Tove traded {cue} rare"),
    (613, "Rasmus and Sven washed {cue} soft"), (614, "Zora and Anton dyed {cue} pale"), (615, "Berit and Casper shelved {cue} thin"),
    (616, "Dagny and Emil picked {cue} ripe"), (617, "Kasper and Linnea honed {cue} sharp"), (618, "Magnus and Olaf mounted {cue} tall"),
    (619, "Pernille and Rune arranged {cue} delicate"), (620, "Sigrid and Torben displayed {cue} vivid"), (621, "Ulla and Valter sewed {cue} warm"),
    (622, "Wenche and Arvid cut {cue} fresh"), (623, "Bodil and Carsten scraped {cue} sticky"), (624, "Ditte and Einar waxed {cue} sleek"),
    (625, "Freja and Gorm frosted {cue} dense"), (626, "Hedda and Ivar tightened {cue} loose"), (627, "Jette and Knud laced {cue} tight"),
    (628, "Lene and Mogens glazed {cue} shallow"), (629, "Nanna and Ove paved {cue} wide"), (630, "Pernilla and Rolf rented {cue} comfortable"),
    (631, "Solveig and Troels sold {cue} popular"), (632, "Unni and Vagn copied {cue} famous"), (633, "Asta and Bjorn designed {cue} modern"),
    (634, "Dorte and Erling guarded {cue} precious"), (635, "Gerda and Harald photographed {cue} charming"), (636, "Inger and Jens cooked {cue} spicy"),
    (637, "Karin and Leif braised {cue} tender"), (638, "Merete and Niels carried {cue} costly"), (639, "Oline and Preben oiled {cue} quiet"),
    (640, "Ragna and Steen tested {cue} loud"), (641, "Tilde and Ivo knitted {cue} cozy"), (642, "Petra and Mira bent {cue} stiff"),
    (643, "Bram and Ilse tidied {cue} messy"), (644, "Cyril and Hanne mixed {cue} sour"), (645, "Juno and Ignaz brewed {cue} bitter"),
    (646, "Kaja and Lotte sanded {cue} rough"), (647, "Oda and Nils penned {cue} neat"), (648, "Pia and Oskar ordered {cue} fancy"),
    (649, "Pavel and Saga poured {cue} cool"), (650, "Tove and Rasmus climbed {cue} steady"), (651, "Sven and Tobias split {cue} hollow"),
    (652, "Ulrich and Xenia plastered {cue} solid"), (653, "Anton and Berit hemmed {cue} plain"), (654, "Casper and Dagny ate {cue} rich"),
    (655, "Greta and Hilde polished {cue} old"), (656, "Agnes and Elin stacked {cue} large"), (657, "Liv and Mette unpacked {cue} detailed"),
    (658, "Signe and Brita folded {cue} dry"), (659, "Kari and Randi ironed {cue} wet"), (660, "Trine and Marit glued {cue} rigid"),
    (661, "Ronja and Tuva sealed {cue} deep"), (662, "Alva and Leni repaired {cue} unusual"), (663, "Stina and Hege assembled {cue} complicated"),
    (664, "Linn and Unn printed {cue} elaborate"), (665, "Vilde and Ylva baked {cue} authentic"), (666, "Ebba and Maja boiled {cue} small"),
    (667, "Elsie and Hanna peeled {cue} rotten"), (668, "Freya and Jonna planted {cue} exotic"), (669, "Gudrun and Klara harvested {cue} healthy"),
    (670, "Lilja and Malin displayed {cue} impressive"), (671, "Nelly and Rut arranged {cue} traditional"), (672, "Siri and Tyra emptied {cue} dirty"),
    (673, "Asa and Britt packaged {cue} fuzzy"), (674, "Cilla and Doris renovated {cue} dull"), (675, "Edda and Gunn refurbished {cue} advanced"),
    (676, "Fanny and Karla sawed {cue} strong"), (677, "Hedvig and Dag diced {cue} mild"), (678, "Ingeborg and Kai recharged {cue} powerful"),
    (679, "Jorid and Lise calibrated {cue} sophisticated"), (680, "Mina and Thora lubricated {cue} reliable"), (681, "Rakel and Vanja recycled {cue} basic"),
    (682, "Halvor and Lasse cataloged {cue} primitive"), (683, "Joakim and Morten translated {cue} interesting"), (684, "Ebbe and Bo photocopied {cue} accurate"),
    (685, "Aksel and Gunnar maintained {cue} efficient"), (686, "Jarle and Finn stocked {cue} affordable"), (687, "Mads and Pelle staged {cue} dramatic"),
    (688, "Stig and Vidar stored {cue} dangerous"), (689, "Ronnie and Cosmo brewed {cue} aromatic"), (690, "Dalia and Elmer unloaded {cue} hazardous"),
    (691, "Ottilie and Farah stacked {cue} reflective"), (692, "Helmi and Goran laminated {cue} transparent"), (693, "Ilka and Jalle excavated {cue} ancient"),
    (694, "Kaisa and Matti installed {cue} secure"), (695, "Orvar and Nadja engraved {cue} intricate"), (696, "Raila and Sami archived {cue} obscure"),
    (697, "Laila and Tarja purchased {cue} sensible"), (698, "Urho and Veikko repaired {cue} luminous"), (699, "Aino and Eero ladled {cue} generous"),
    (700, "Lempi and Mauno digitized {cue} faded"), (701, "Niilo and Onni simmered {cue} hearty"), (702, "Seppo and Pentti unpacked {cue} portable"),
    (703, "Jukka and Riitta exhibited {cue} decorative"), (704, "Kerttu and Taisto designed {cue} functional"), (705, "Eila and Kalle tiled {cue} ordinary"),
    (706, "Vappu and Leena shared {cue} delicious"), (707, "Martti and Oiva cataloged {cue} peculiar"),
    (708, "Agda and Bodo designed {cue} angular"), (709, "Ceri and Dorit printed {cue} distinctive"), (710, "Ennio and Fiete bought {cue} impractical"),
    (711, "Gesa and Hauke imported {cue} inexpensive"), (712, "Imke and Jorn glued {cue} irregular"), (713, "Peer and Piet upholstered {cue} uncomfortable"),
    (714, "Lenja and Merle auctioned {cue} uncommon"), (715, "Nele and Onno dismantled {cue} unstable"), (716, "Silke and Ole unboxed {cue} versatile"),
    (717, "Rieke and Thore reprinted {cue} iconic"), (718, "Ulrike and Wolf unearthed {cue} mysterious"), (719, "Antje and Bente crafted {cue} realistic"),
    (720, "Claas and Dirk renovated {cue} historic"), (721, "Enno and Frauke installed {cue} effective"), (722, "Gesche and Heiko exhibited {cue} bizarre"),
    (723, "Insa and Jannes upgraded {cue} outdated"), (724, "Kerstin and Lutz leased {cue} economical"), (725, "Meike and Nico unrolled {cue} lightweight"),
    (726, "Ocke and Pauline patented {cue} innovative"), (727, "Uwe and Vicco unloaded {cue} cumbersome"), (728, "Arne and Wenke grafted {cue} resilient"),
    (729, "Swantje and Birte advertised {cue} desirable"), (730, "Tjark and Elke reserved {cue} exclusive"),
)
ROWS = dict(CANDIDATES)
_json = run102._json
_write_atomic = run102._write_atomic
_save_durably = run102._save_durably
jsonable = run102.jsonable
normalized = run102.normalized
one_at_a_time = run102.one_at_a_time
Executor = run102.Executor
canonical = run103.canonical
ledger_digest = run103.ledger_digest
all_cue_sequences = run103.all_cue_sequences
canonical_heads = run104.canonical_heads
verify_snapshot = run103.verify_snapshot


class MismatchError(IncidentError):
    """A gate check that differs while the environment checks hold: a wiring or code defect."""


class EnvironmentMismatch(IncidentError):
    """A fresh run on spent data differs from its archive: 106 stops for a reviewed design revision."""


def d2_text(text: str) -> str:
    return text.replace("{cue}", "{cue} very")


def scientific_changes(paths: Sequence[str]) -> list[str]:
    runners = (RUNNER_PATH, f"{EXP105}/run.py", f"{EXP104}/run.py", f"{EXP103}/run.py", f"{EXP102}/run.py")
    return sorted(path for path in paths if path.startswith("src/") or path in runners)


def module_digests(paths: Sequence[str]) -> dict[str, str]:
    return {path: rc.file_sha256(CODE_ROOT / path) for path in sorted(paths)}


def freeze_order(usable: Sequence[int], decisions: Mapping[int, str], notes: Mapping[int, str]) -> list[int]:
    """The freeze's order (design §2): the eligible, fresh rows kept without a note in number order, then those kept with a
    borderline note in number order; flagged rows never."""
    kept = sorted(int(n) for n in usable if decisions[int(n)] == "keep")
    return [n for n in kept if not notes[n]] + [n for n in kept if notes[n]]


def plain_tag(cue: str) -> str:
    return md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION)


def arm_tag(detail: str, direction: str) -> str:
    return md1.tag(md1.ROUND_JOINT, "JOINT", detail, direction)


def prompts_of(frame: pm.Frame) -> dict[str, pm.Prompt]:
    """A frame's ``one`` (ref) and ``two`` prompts (102's labels)."""
    return {cue: pm.Prompt(frame, CUES[cue], cue) for cue in ("ref", "two")}


# ---------------------------------------------------------------------------
# The arms (design §4, §5).


@dataclass(frozen=True)
class Arm:
    """One patch: a set of heads at ``p_t`` (whole, or one part of the source split), or the residual entering a layer at
    the cue (``p_c``) or the inserted word (``p_m``)."""

    name: str
    heads: tuple[str, ...] = ()
    part: str = "whole"  # whole | cue | mid | self | prefix | all | cueV | midV | prefixV (heads); p_c | p_m (a residual)
    layer: int | None = None

    @property
    def detail(self) -> str:
        return f"P6-{self.name}"

    @property
    def split(self) -> bool:
        return bool(self.heads) and self.part != "whole"

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "heads": list(self.heads), "part": self.part, "layer": self.layer}


def head_arms(prefix: str, heads: Sequence[str], parts: Sequence[str]) -> list[Arm]:
    return [Arm(f"{prefix}-{part}", tuple(canonical_heads(heads)), part) for part in parts]


def t_arms(read_set: Sequence[str], *, gap: bool, per_head: bool) -> list[Arm]:
    """T's arms (design §5.4): at distance 1 the whole patch and the cue part; at distance 2 the whole patch, the joint
    parts cue, mid, self and prefix, and the value-only parts cueV and midV; with ``per_head`` and |T| > 1, each head's
    whole patch and its cue and mid parts."""
    arms = head_arms("T", read_set, ("whole", "cue", "mid", "self", "prefix", "cueV", "midV") if gap else ("whole", "cue"))
    if gap and per_head and len(read_set) > 1:
        for head in canonical_heads(read_set):
            arms += head_arms(head, (head,), ("whole", "cue", "mid"))
    return arms


def profile_arms(n_layers: int) -> list[Arm]:
    """§4's residual profiles at distance 2: the residual entering each layer at ``p_c`` (RC) and at ``p_m`` (RM)."""
    return [Arm(f"RC-L{layer:02d}", part="p_c", layer=layer) for layer in range(int(n_layers))] + \
           [Arm(f"RM-L{layer:02d}", part="p_m", layer=layer) for layer in range(int(n_layers))]


def is_t_arm(entry: str) -> bool:
    """A void run of T's arms or of a T head's own arms (not a second-round head's, ``P6-X-…``, nor a profile's); ``entry``
    is ``frame_id|tag`` or a bare tag."""
    tag = entry[entry.index("MD1|"):] if "MD1|" in entry else entry
    detail = md1.parse_tag(tag)["detail"]
    return detail.startswith("P6-") and not detail.startswith(("P6-X-", "P6-RC-", "P6-RM-"))


def first_outside(read_set: Sequence[str], n_layers: int, n_heads: int) -> str:
    """The first head in layer order outside T: the rehearsal's second-round head (design §7, step 4)."""
    return next(label for layer in range(int(n_layers)) for head in range(int(n_heads)) if (label := md1.head_label(layer, head)) not in set(read_set))


def select_round2(attention: Mapping[str, Any], e6: Sequence[pm.Frame], weak: Mapping[str, bool], read_set: Sequence[str], n_layers: int, n_heads: int,
                  cap: int) -> list[str]:
    """§4's second round: the heads outside T whose median attention from ``p_t`` to the cue at distance 2, over E₆'s
    non-weak frames, is at least 0.1; at most ``cap``, the highest first (ties by label)."""
    heads = [md1.head_label(layer, head) for layer in range(int(n_layers)) for head in range(int(n_heads))]
    to_cue = frame_attention(attention, e6, heads, WHERE["d2"]["cue"])
    ids = [frame.frame_id for frame in e6]
    medians = {head: ptest.nonweak_median(to_cue[head], weak, ids) for head in heads}
    candidates = sorted(((value, head) for head, value in medians.items() if head not in set(read_set) and value is not None and value >= md2.ATTENTION_MIN),
                        key=lambda item: (-item[0], item[1]))
    return [head for _, head in candidates[: int(cap)]]


def round2_arms(heads: Sequence[str]) -> list[Arm]:
    """§4's second round: each cue-attending head outside T alone, whole and its cue part."""
    return [arm for head in canonical_heads(heads) for arm in head_arms(f"X-{head}", (head,), ("whole", "cue"))]


def plan_specs(frame: pm.Frame, arms: Sequence[Arm], *, plain: bool = True) -> list[tuple[Arm | None, str, md1.PatchSpec]]:
    """The runs of a frame, in order: its two plain runs (unless ``plain`` is false), then each arm's install and block."""
    out: list[tuple[Arm | None, str, md1.PatchSpec]] = []
    if plain:
        out += [(None, md1.NO_DIRECTION, md1.PatchSpec(frame.frame_id, cue, plain_tag(cue))) for cue in ("ref", "two")]
    for arm in arms:
        for direction in (md1.INSTALL, md1.BLOCK):
            out.append((arm, direction, md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two", arm_tag(arm.detail, direction))))
    return out


def plan_keys(frame: pm.Frame, arms: Sequence[Arm], *, plain: bool = True) -> list[str]:
    prompts = prompts_of(frame)
    return [cr.tagged_key(prompts[spec.prompt], spec.tag) for _, _, spec in plan_specs(frame, arms, plain=plain)]


# ---------------------------------------------------------------------------
# The measure (design §5): plain runs with their captures, then each arm once through the Executor.


def run_plain(ex: Any, frame: pm.Frame, sites: Sequence[tuple[str, int]]) -> tuple[dict[str, pm.PromptRun], dict[str, torch.Tensor]]:
    prompts = prompts_of(frame)
    plain: dict[str, pm.PromptRun] = {}
    contrasts: dict[str, torch.Tensor] = {}
    for cue in ("ref", "two"):
        spec = md1.PatchSpec(frame.frame_id, cue, plain_tag(cue))
        plain[cue] = ex.patch(prompts[cue], spec, capture_sites=sites)
        contrasts[spec.tag] = ex.contrasts(plain[cue])
    return plain, contrasts


def head_inputs(plain: Mapping[str, pm.PromptRun], heads: Sequence[str], p_t: int) -> dict[str, dict[str, ptest.HeadInputs]]:
    return {cue: {head: ptest.HeadInputs.from_slices(run.slices, head, p_t) for head in heads} for cue, run in plain.items()}


def identity_errors(programs: Mapping[int, ptest.ValueProgram], inputs: Mapping[str, Mapping[str, ptest.HeadInputs]]) -> dict[str, float]:
    """§5.6: every split head's recomputed result against its captured one, in both plain runs."""
    out = {}
    for cue, by_head in inputs.items():
        for head, values in by_head.items():
            layer, index = md1.label_parts(head)
            out[f"{head}@{cue}"] = ptest.reconstruction_error(programs[layer], index, values)
    return out


def replacements_for(arm: Arm, frame: pm.Frame, plain: Mapping[str, pm.PromptRun], recipient: str, donor: str,
                     programs: Mapping[int, ptest.ValueProgram], inputs: Mapping[str, Mapping[str, ptest.HeadInputs]]) -> dict[tuple[str, int], torch.Tensor]:
    if not arm.heads:
        position = frame.p_c if arm.part == "p_c" else getattr(frame, "p_m")
        key = f"RESID_PRE.L{arm.layer}"
        return {(key, position): plain[donor].slices[f"{key}@{position}"].clone()}
    out: dict[tuple[str, int], torch.Tensor] = {}
    for head in arm.heads:
        if arm.part == "whole":
            out[(head, frame.p_t)] = plain[donor].slices[f"{head}@{frame.p_t}"].clone()
        else:
            layer, index = md1.label_parts(head)
            mode, sources = ptest.part_spec(frame, arm.part)
            out[(head, frame.p_t)] = ptest.split_replacement(programs[layer], index, inputs[recipient][head], inputs[donor][head], sources, mode=mode)
    return out


def run_arms(ex: Any, frame: pm.Frame, plain: Mapping[str, pm.PromptRun], arms: Sequence[Arm], programs: Mapping[int, ptest.ValueProgram],
             tolerance: float) -> dict[str, Any]:
    """Each arm's install and block once. A split arm whose heads fail §5.6's identity check in this frame is void (accounted,
    never run)."""
    split_heads = sorted({head for arm in arms if arm.split for head in arm.heads})
    inputs = head_inputs(plain, split_heads, frame.p_t)
    errors = identity_errors(programs, inputs)
    failed = sorted({key.split("@")[0] for key, value in errors.items() if not (math.isfinite(value) and value <= float(tolerance))})
    prompts = prompts_of(frame)
    contrasts: dict[str, torch.Tensor] = {}
    void: list[str] = []
    for arm, direction, spec in plan_specs(frame, arms, plain=False):
        recipient, donor = ("ref", "two") if direction == md1.INSTALL else ("two", "ref")
        if arm.split and set(arm.heads) & set(failed):
            ex.skip(prompts[recipient], spec.tag, f"the split's identity check failed for {sorted(set(arm.heads) & set(failed))}")
            void.append(f"{frame.frame_id}|{spec.tag}")
            continue
        replacements = replacements_for(arm, frame, plain, recipient, donor, programs, inputs)
        contrasts[spec.tag] = ex.contrasts(ex.patch(prompts[recipient], spec, replacements=replacements))
    return {"contrasts": contrasts, "identity": errors, "identity_failed": failed, "void": void}


def attention_rows(plain: Mapping[str, pm.PromptRun], frame: pm.Frame, n_layers: int) -> dict[str, dict[str, torch.Tensor]]:
    """Every layer's attention row at ``p_t`` in both plain runs (``[heads, keys]``, float64), saved for the report."""
    return {f"L{layer}": {cue: run.slices[f"ATTN_PATTERN.L{layer}@{frame.p_t}"].double().squeeze(0).squeeze(1).clone() for cue, run in plain.items()}
            for layer in range(int(n_layers))}


def programs_for(model: Any, heads: Sequence[str], loader: Callable[[Any, int, Sequence[int]], ptest.ValueProgram]) -> dict[int, ptest.ValueProgram]:
    """The value programs of the given heads, one per layer, holding only those heads (design §5.4; the review's S2)."""
    by_layer: dict[int, set[int]] = {}
    for label in heads:
        layer, head = md1.label_parts(label)
        by_layer.setdefault(layer, set()).add(head)
    return {layer: loader(model, layer, sorted(chosen)) for layer, chosen in sorted(by_layer.items())}


def layers_of(heads: Sequence[str]) -> list[int]:
    return sorted({md1.label_parts(head)[0] for head in heads})


# ---------------------------------------------------------------------------
# Recoveries and scores (design §6).


def recoveries(contrasts: Mapping[str, Mapping[str, torch.Tensor]], arms: Sequence[Arm]) -> dict[str, Any]:
    """Per frame ``Δc_full`` and each arm's ``ins``, ``blk`` and ``rec`` (``md2.shares``); a void arm is ``None``."""
    out: dict[str, Any] = {"full": {}, "shares": {}}
    for frame_id, values in contrasts.items():
        ref = float(values[plain_tag("ref")].mean())
        full = float(values[plain_tag("two")].mean()) - ref
        out["full"][frame_id] = full
        out["shares"][frame_id] = {}
        for arm in arms:
            ins_tag, blk_tag = arm_tag(arm.detail, md1.INSTALL), arm_tag(arm.detail, md1.BLOCK)
            if ins_tag not in values or blk_tag not in values:
                out["shares"][frame_id][arm.name] = None
                continue
            out["shares"][frame_id][arm.name] = md2.shares(float(values[ins_tag].mean()) - ref, float(values[blk_tag].mean()) - ref, full)
    return out


def per_arm(measured: Mapping[str, Any], frames: Sequence[str], arm: str) -> dict[str, dict[str, float]] | None:
    """An arm's ``ins``/``blk``/``rec`` per frame, or ``None`` if the arm is void in any frame."""
    if any(measured["shares"][frame].get(arm) is None for frame in frames):
        return None
    return {part: {frame: float(measured["shares"][frame][arm][part]) for frame in frames} for part in ("ins", "blk", "rec")}


def summary(values: Mapping[str, Mapping[str, float]] | None, weak: Mapping[str, bool], frames: Sequence[str]) -> dict[str, Any] | None:
    """Each part's median (weak frames worst) and its 95 % frame-bootstrap interval; descriptive."""
    if values is None:
        return None
    out = {}
    for part in ("ins", "blk", "rec"):
        guarded = md2.guarded(values[part], weak, frames)
        low, high = md2.bootstrap_interval(guarded)
        out[part] = {"median": md2.median(guarded), "interval": [low, high]}
    return out


def frame_attention(attention: Mapping[str, Any], frames: Sequence[pm.Frame], heads: Sequence[str], where: Callable[[pm.Frame], int]) -> dict[str, dict[str, float]]:
    """Per head, and for T (``"T"``, the mean over its heads), each frame's attention from ``p_t`` to ``where(frame)`` (§5.5)."""
    out: dict[str, dict[str, float]] = {head: {} for head in heads}
    out["T"] = {}
    for frame in frames:
        rows = attention[frame.frame_id]
        for head in heads:
            layer, index = md1.label_parts(head)
            out[head][frame.frame_id] = ptest.attention_to(rows[f"L{layer}"], index, where(frame))
        out["T"][frame.frame_id] = ptest.mean_attention(rows, heads, where(frame))
    return out


WHERE = {"d1": {"cue": lambda frame: frame.p_c, "offset2": lambda frame: frame.p_c - 1},
         "d2": {"cue": lambda frame: frame.p_c, "mid": lambda frame: frame.p_m}}


def distance_score(measured: Mapping[str, Any], frames: Sequence[pm.Frame], arms: Sequence[Arm], attention: Mapping[str, Any], heads: Sequence[str],
                   where: Mapping[str, Callable[[pm.Frame], int]], *, scaled: bool) -> dict[str, Any]:
    """One distance: per-frame values, weak frames, each arm's summary, the attention medians (non-weak frames) and the
    per-frame attention of each head and of T, and T's ``carries`` when its whole patch ran there."""
    ids = [frame.frame_id for frame in frames]
    weak = {frame: md1.weak(measured["full"][frame]) for frame in ids}
    values = {arm.name: per_arm(measured, ids, arm.name) for arm in arms}
    att = {name: frame_attention(attention, frames, heads, fn) for name, fn in where.items()}
    out: dict[str, Any] = {"frames": ids, "full": {frame: measured["full"][frame] for frame in ids}, "weak": [frame for frame in ids if weak[frame]],
                           "count": sum(1 for frame in ids if not weak[frame]), "per_arm": values,
                           "summaries": {name: summary(value, weak, ids) for name, value in values.items()},
                           "attention": {name: {who: ptest.nonweak_median(per_frame, weak, ids) for who, per_frame in by.items()} for name, by in att.items()},
                           "attention_per_frame": att}
    whole = values.get("T-whole")
    if whole is not None:
        out["carries"] = (ptest.carries_scaled if scaled else md2.carries)(whole["rec"], whole["ins"], whole["blk"], weak, ids)
    return out


def score_pairs(contrasts: Mapping[str, Any], attention: Mapping[str, Any], pairs: Sequence[tuple[pm.Frame, pm.Frame]], read_set: Sequence[str], *,
                d1_arms: Sequence[Arm], d2_arms: Sequence[Arm], scaled: bool) -> dict[str, Any]:
    """§6 on paired frames (a distance-1 and a distance-2 form): the precondition per distance (``⌈(30/36) n⌉``); at
    distance 2, when its precondition holds, the source label, the whole read and both qualifiers (T's, and each head's,
    descriptive); the paired differences of ``rec(T)`` and ``rec_cue``; every arm's summary and the attention medians."""
    by_name: dict[str, Arm] = {}
    for arm in (*d1_arms, *d2_arms):
        by_name.setdefault(arm.name, arm)
    measured = recoveries(contrasts, list(by_name.values()))
    d1_frames, d2_frames = [d1 for d1, _ in pairs], [d2 for _, d2 in pairs]
    d1 = distance_score(measured, d1_frames, d1_arms, attention, read_set, WHERE["d1"], scaled=scaled)
    d2 = distance_score(measured, d2_frames, d2_arms, attention, read_set, WHERE["d2"], scaled=scaled)
    threshold = ptest.precondition_threshold(len(pairs))
    out: dict[str, Any] = {"n": len(pairs), "precondition": {"d1": d1["count"], "d2": d2["count"], "threshold": threshold,
                                                             "d1_met": d1["count"] >= threshold, "d2_met": d2["count"] >= threshold}, "d1": d1, "d2": d2}
    weak1 = {frame: frame in set(d1["weak"]) for frame in d1["frames"]}
    weak2 = {frame: frame in set(d2["weak"]) for frame in d2["frames"]}
    id_pairs = [(f2.frame_id, f1.frame_id) for f1, f2 in pairs]
    if out["precondition"]["d2_met"]:
        parts = {name: d2["per_arm"].get(arm) for name, arm in (("cue", "T-cue"), ("mid", "T-mid"), ("self", "T-self"), ("prefix", "T-prefix"),
                                                                ("whole", "T-whole"))}
        carries = (d2.get("carries") or {}).get("label")
        if any(value is None for value in parts.values()):
            out["source"] = {"label": "SPLIT_NOT_EVALUABLE", "void_parts": sorted(name for name, value in parts.items() if value is None)}
        else:
            label = ptest.source_label({name: value["rec"] for name, value in parts.items()}, weak2, d2["frames"], carries=carries)
            out["source"] = {key: value for key, value in label.items() if key != "p_values"}
            out["source_p"] = {key: str(value) for key, value in label["p_values"].items()}
        out["distance_label"] = ptest.distance_label(d2.get("carries") or {})
        a1, a2 = d1["attention_per_frame"], d2["attention_per_frame"]

        def qualifier(who: str) -> dict[str, Any]:
            return ptest.cue_qualifier(a2["cue"][who], a2["mid"][who], a1["cue"][who], a1["offset2"][who], weak2, weak1, id_pairs)

        out["cue_qualifier"] = qualifier("T")
        out["cue_qualifier_heads"] = {head: qualifier(head) for head in read_set}
        mid, mid_value = parts["mid"], d2["per_arm"].get("T-midV")
        out["relay_qualifier"] = (ptest.relay_qualifier(mid_value["rec"], mid["rec"], a2["mid"]["T"], a2["cue"]["T"], weak2, d2["frames"])
                                  if mid_value is not None and mid is not None else {"qualifier": None})
    out["paired"] = {name: (ptest.paired_difference(d2["per_arm"][name]["rec"], d1["per_arm"][name]["rec"], weak2, weak1, id_pairs)
                            if d2["per_arm"].get(name) is not None and d1["per_arm"].get(name) is not None else None) for name in ("T-whole", "T-cue")}
    return out


def qualifier_of(score: Mapping[str, Any]) -> str | None:
    label = (score.get("source") or {}).get("label")
    if label == "CUE_READ":
        return (score.get("cue_qualifier") or {}).get("qualifier")
    if label == "RELAY_READ":
        return (score.get("relay_qualifier") or {}).get("qualifier")
    if label == "READ_VIA_OTHER_SOURCES":
        return "+".join((score.get("source") or {}).get("via") or []) or None
    return None


CHECKED = {"user": "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)",
           "waiver": "C₆ checked by an AI agent only (the user waived the check)"}


def answer_of(score: Mapping[str, Any] | None, incident: str | None, prediction: Mapping[str, Any] | None, checked: str) -> dict[str, Any]:
    """A model's labels (design §6), the first that applies: an incident; the precondition at distance 2; else the source
    label with its qualifier, the whole read at distance 2 and the distance-1 control (a failure there qualifies the
    distance-2 labels), and whether E₆'s predicted label recurred (None when there was no prediction)."""
    if incident is not None or score is None:
        return {"label": "NOT_EVALUABLE_INCIDENT", "incident": incident, "checked": checked}
    pre = score["precondition"]
    if not pre["d2_met"]:
        return {"label": "PRECONDITION_FAILED", "precondition": pre, "checked": checked}
    d1_carries = (score["d1"].get("carries") or {}).get("label") if pre["d1_met"] else "PRECONDITION_FAILED_AT_D1"
    out = {"label": score["source"]["label"], "qualifier": qualifier_of(score), "distance_label": score.get("distance_label"), "d1_control": d1_carries,
           "qualified_by_d1": d1_carries != "CARRIES", "checked": checked}
    if prediction is not None:
        predicted = prediction.get("source_label")
        out["predicted"] = predicted
        out["predicted_qualifier"] = prediction.get("qualifier")
        out["prediction_met"] = None if predicted in (None, "NONE") else predicted == out["label"]
        out["distance_predicted"] = prediction.get("distance_label")
        out["distance_prediction_met"] = None if prediction.get("distance_label") in (None, "NONE") else prediction.get("distance_label") == out["distance_label"]
    return out


def holm_family(scores: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """§6: the six one-sided sign tests (each model's cue over mid and mid over cue) under Holm at 0.025; reported beside
    the labels, whose count threshold (27 of 36, p = 0.00197) is below every Holm threshold (the smallest 0.025/6)."""
    p_values = {}
    for tag, score in scores.items():
        if score["precondition"]["d2_met"] and score.get("source_p"):
            for name, value in score["source_p"].items():
                p_values[f"{tag}:{name}"] = Fraction(str(value))
    return {"p": {name: str(value) for name, value in p_values.items()}, "holm": md2.holm(p_values) if p_values else {}}


# ---------------------------------------------------------------------------
# The runner.


@dataclass(frozen=True)
class Setup:
    """What a phase reads besides its records (production's, or a test world's, which the real repository refuses)."""

    name: str
    models: Mapping[str, rt.ModelConfig]
    read_sets: Mapping[str, tuple[str, ...]]
    d_ids: tuple[str, ...]
    n_frames: int
    precondition: int
    gate_c3: tuple[int, ...] = GATE_C3
    gate_d: tuple[str, ...] = GATE_D
    head_cap: int = HEAD_CAP
    model_order: tuple[str, ...] = MODEL_ORDER

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "models": {tag: config.to_json() for tag, config in self.models.items()},
                "read_sets": {tag: list(heads) for tag, heads in self.read_sets.items()}, "d_ids": list(self.d_ids), "n_frames": int(self.n_frames),
                "precondition": int(self.precondition), "gate_c3": list(self.gate_c3), "gate_d": list(self.gate_d), "head_cap": int(self.head_cap),
                "model_order": list(self.model_order)}


PRODUCTION = Setup("production", MODELS, READ_SETS, tuple(run102.PRODUCTION.d_ids), 36, md2.PRECONDITION)


@dataclass
class Runner:
    root: Path = ROOT
    setup: Setup = PRODUCTION
    model_loader: Callable[[ModelSpec], Any] = load_model
    tokenizer_loader: Callable[[ModelSpec], Any] = run102._load_tokenizer
    inputs_loader: Callable[[Path, Callable[[Path], bool]], Any] | None = None
    snapshot_verifier: Callable[[rt.ModelConfig], Any] = verify_snapshot
    weights_loader: Callable[[Any], pm.Weights] = pm.Weights.from_model
    program_loader: Callable[[Any, int, Sequence[int]], ptest.ValueProgram] = ptest.ValueProgram.from_model
    tracked: Callable[[Path], bool] = run102._git_tracked
    clean: Callable[[Path], bool] = run102._git_clean
    head: Callable[[], str] = run102._git_head
    changed_paths: Callable[[str], list[str] | None] = run102._git_changed_paths
    uncommitted: Callable[[], list[str]] = run102._git_uncommitted
    versions: Callable[[], Mapping[str, Any]] = collect_versions
    external: Any = None  # a test world's spent-data references (``External``); production reads the committed records
    log: Callable[[str], None] = field(default_factory=lambda: lambda message: print(message, flush=True))
    _spent: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if Path(self.root).resolve() == ROOT.resolve():
            injected = ["setup"] if self.setup is not PRODUCTION else []
            injected += [name for name, value, default in (
                ("model_loader", self.model_loader, load_model), ("tokenizer_loader", self.tokenizer_loader, run102._load_tokenizer),
                ("snapshot_verifier", self.snapshot_verifier, verify_snapshot), ("weights_loader", self.weights_loader, pm.Weights.from_model),
                ("program_loader", self.program_loader, ptest.ValueProgram.from_model), ("tracked", self.tracked, run102._git_tracked),
                ("clean", self.clean, run102._git_clean), ("head", self.head, run102._git_head), ("changed_paths", self.changed_paths, run102._git_changed_paths),
                ("uncommitted", self.uncommitted, run102._git_uncommitted), ("versions", self.versions, collect_versions)) if value != default]
            if self.inputs_loader is not None:
                injected.append("inputs_loader")
            if self.external is not None:
                injected.append("external")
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
        return Path(self.root) / "outputs/experiment-106"

    @property
    def state_path(self) -> Path:
        return self.output_dir / "results.json"

    def file(self, name: str) -> Path:
        return self.experiment_dir / FILES[name]

    def committed(self, path: Path, what: str) -> dict[str, Any]:
        if not path.exists() or not self.tracked(path) or not self.clean(path):
            raise PhaseError(f"{what} must be committed, unchanged, before this phase")
        payload = _json(path)
        if "content_sha256" in payload and payload["content_sha256"] != rc.content_digest(payload):
            raise PhaseError(f"{what}'s content digest does not verify")
        return payload

    def write_file(self, name: str, payload: dict[str, Any]) -> Path:
        record = ri.encode_nonfinite(jsonable(dict(payload)))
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
            raise PhaseError(f"the results state is missing while 106's records exist ({records}); a phase never starts afresh")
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

    load = run105.Runner.load

    def nouns_for(self, model: Any, inputs: Any) -> tuple[rd.NounSet, tuple[int, ...]]:
        nouns = rd.NounSet.build(self.weights_loader(model), tuple(inputs.nouns), ())
        return nouns, tuple(nouns.exposed_scorable)

    def tokenizer(self) -> Any:
        return self.tokenizer_loader(rt.P70.spec)

    # -- the spent data: 103's records, the tolerances and the guards ---------------------

    def spent(self) -> "External":
        """The spent-data references (production: the committed, pinned records; a test world: its own)."""
        if self.external is not None:
            return self.external
        if self._spent is None:
            self._spent = production_external(self)
        return self._spent

    # -- the frames -----------------------------------------------------------

    def candidate_rows(self, tokenizer: Any, inputs: Any, spent: "External") -> tuple[list[dict[str, Any]], dict[int, tuple[pm.Frame, ptest.GapFrame]]]:
        """Every row's eligibility (design §2): 101's frozen rules through ``ri.candidate_status`` with a taken map internal to 106;
        the text and the adjective new against every earlier candidate (101–105) and D; the distance-2 form's tokenizer check."""
        exclusions = inputs.exclusions
        ids025 = frozenset(ids[0] for word in exclusions.candidate_words_025 if len(ids := pm._encode(tokenizer, " " + word)) == 1)
        taken: dict[int, int] = {}
        statuses, frames = [], {}
        d_adjectives = {int(frame.suffix_ids[0]) for frame in inputs.d_frames}
        excluded = set(exclusions.target_form_ids) | set(exclusions.prior_noun_ids) | set(exclusions.earlier_cue_ids)
        for number, text in CANDIDATES:
            entry, frame = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, ids025, taken)
            reasons = list(entry["reasons"])
            if text in spent.earlier_texts:
                reasons.append("the text equals an earlier candidate's")
            if text.rsplit(" ", 1)[1].lower() in spent.earlier_adjectives:
                reasons.append("the adjective is an earlier candidate's")
            pair = None
            if frame is not None:
                if int(frame.suffix_ids[0]) in d_adjectives:
                    reasons.append("the adjective is a D frame's")
                hits = [pm._decode(tokenizer, [int(i)]) for i in frame.prefix_ids if int(i) in excluded]
                if hits:
                    reasons.append(f"prefix tokens are excluded types: {hits}")  # 105's rule (its run.py:850–854)
                d1 = pm.Frame(pm.COORDINATED_TEMPLATE, FORMATS["c6_d1"].format(number=number), frame.prefix_ids, frame.suffix_ids, dict(CUE_IDS),
                              text, origin="extension")
                d2 = ptest.gap_frame(d1, INSERT_ID, FORMATS["c6_d2"].format(number=number), d2_text(text))
                reasons += [f"distance 2: {reason}" for reason in ptest.gap_reasons(tokenizer, d2, CUE_IDS)]
                pair = (d1, d2)
            eligible = not reasons and pair is not None
            if eligible:
                taken[int(entry["adjective_id"])] = number
                frames[number] = pair
            statuses.append({"number": number, "text": text, "eligible": eligible, "reasons": reasons, "p_c": entry.get("p_c"), "adjective": entry.get("adjective")})
        return statuses, frames

    def e6_frames(self, tokenizer: Any, spent: "External", gradable: Mapping[int, str]) -> tuple[list[ptest.GapFrame], dict[int, str]]:
        """E₆: C₃'s frames whose adjective the check marks gradable ("yes"), at distance 2, in C₃ order (design §2)."""
        out, rejected = [], {}
        for number, frame in spent.c3_frames.items():
            if gradable.get(number) != "yes":
                continue
            d2 = ptest.gap_frame(frame, INSERT_ID, FORMATS["e6"].format(number=number), d2_text(frame.text_template))
            reasons = ptest.gap_reasons(tokenizer, d2, CUE_IDS)
            if reasons:
                rejected[number] = "; ".join(reasons)
                continue
            out.append(d2)
        return out, rejected

    def gate_d_frames(self, tokenizer: Any, inputs: Any) -> list[ptest.GapFrame]:
        by_id = {frame.frame_id: frame for frame in inputs.d_frames}
        out = []
        for frame_id in self.setup.gate_d:
            frame = by_id[frame_id]
            d2 = ptest.gap_frame(frame, INSERT_ID, FORMATS["gate_d"].format(frame_id=frame_id), d2_text(frame.text_template))
            reasons = ptest.gap_reasons(tokenizer, d2, CUE_IDS)
            if reasons:
                raise PhaseError(f"the gate's D frame {frame_id} has no clean distance-2 form: {reasons}")
            out.append(d2)
        return out

    def frames_106(self, *, require_committed: bool = True) -> dict[str, Any]:
        payload = self.committed(self.file("frames"), FILES["frames"]) if require_committed else _json(self.file("frames"))

        def pairs(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            return [{"number": int(entry["number"]), "d1": ptest.frame_from_entry(entry["d1"]), "d2": ptest.frame_from_entry(entry["d2"])} for entry in entries]

        return {"e6": [ptest.frame_from_entry(entry) for entry in payload["e6"]], "c6": pairs(payload["c6"]), "spares": pairs(payload["spares"]),
                "gate_d": [ptest.frame_from_entry(entry) for entry in payload["gate"]["d"]], "gate_c3": [int(n) for n in payload["gate"]["c3"]]}

    def own_sequences(self, frames: Mapping[str, Any]) -> dict[str, dict[tuple[int, ...], str]]:
        rows = [*frames["c6"], *frames.get("spares", [])]
        return {"e6": {seq: f"E6 {name}" for seq, name in all_cue_sequences(frames["e6"]).items()},
                "c6": {seq: f"C6 {name}" for seq, name in all_cue_sequences([f for pair in rows for f in (pair["d1"], pair["d2"])]).items()},
                "gate_d": {seq: f"gate D {name}" for seq, name in all_cue_sequences(frames["gate_d"]).items()}}

    def check_frames(self, frames: Mapping[str, Any], spent: "External") -> None:
        c6 = frames["c6"]
        rows = [*c6, *frames.get("spares", [])]
        if len(c6) != self.setup.n_frames or len({pair["number"] for pair in rows}) != len(rows):
            raise PhaseError(f"C₆ must hold {self.setup.n_frames} distinct rows, distinct from the spares")
        for pair in rows:
            d1, d2 = pair["d1"], pair["d2"]
            if type(d1) is not pm.Frame or d1.p_t != d1.p_c + 1 or dict(d1.cue_ids) != CUE_IDS:
                raise PhaseError(f"{d1.frame_id}: not a distance-1 one/two frame")
            if not isinstance(d2, ptest.GapFrame) or d2.prefix_ids != d1.prefix_ids or d2.suffix_ids != (INSERT_ID, d1.suffix_ids[0]):
                raise PhaseError(f"{d2.frame_id}: not the distance-2 form of {d1.frame_id}")
        for frame in (*frames["e6"], *frames["gate_d"]):
            if not isinstance(frame, ptest.GapFrame) or frame.suffix_ids[0] != INSERT_ID or dict(frame.cue_ids) != CUE_IDS:
                raise PhaseError(f"{frame.frame_id}: not a distance-2 one/two frame")
        own = self.own_sequences(frames)
        groups = list(own.values())
        for i, first in enumerate(groups):
            for second in groups[i + 1:]:
                if set(first) & set(second):
                    raise PhaseError("E₆, C₆ and the gate's D frames share a sequence")
        shared = sorted({spent.guarded[seq] for group in groups for seq in group if seq in spent.guarded})
        if shared:
            raise PhaseError(f"106's frames share sequences with a guarded set: {shared[:3]}")

    def require_frozen(self, state: Mapping[str, Any]) -> dict[str, Any]:
        frames = self.frames_106()
        if state.get("frames_sha256") != rc.file_sha256(self.file("frames")):
            raise PhaseError("the frames file is not the one the freeze wrote")
        self.check_frames(frames, self.spent())
        return frames

    # -- validate and freeze ------------------------------------------------------

    @staticmethod
    def validate_check(record: Mapping[str, Any], c3_numbers: Sequence[int]) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
        """The linguistic check (design §2): every row keep or flag (a flag with a reason; a kept row may carry a note, which
        orders it after the rows kept without one), the checked texts the runner's, and C₃'s gradability verdicts."""
        if record.get("experiment") != EXPERIMENT or record.get("kind") != "linguistic check":
            raise PhaseError("not Experiment 106's linguistic check")
        for key in ("checker", "date", "instructions", "deviation"):
            if not str(record.get(key, "")).strip():
                raise PhaseError(f"the linguistic check records no {key}")
        decisions, notes = {}, {}
        rows = record.get("decisions", {})
        if {int(key) for key in rows} != set(ROWS):
            raise PhaseError(f"the linguistic check must cover exactly the {len(ROWS)} rows")
        for key, entry in rows.items():
            number = int(key)
            if entry.get("decision") not in ("keep", "flag"):
                raise PhaseError(f"row {key}: the decision must be keep or flag")
            if entry["decision"] == "flag" and not str(entry.get("reason", "")).strip():
                raise PhaseError(f"row {key}: a flag needs a reason")
            if entry.get("text") != ROWS[number]:
                raise PhaseError(f"row {key}: the checked text is missing or is not the runner's")
            decisions[number] = entry["decision"]
            notes[number] = str(entry.get("note", "")).strip()
        gradable = {}
        verdicts = record.get("gradable", {})
        if {int(key) for key in verdicts} != set(int(n) for n in c3_numbers):
            raise PhaseError("the gradability verdicts must cover exactly C₃'s frames")
        for key, entry in verdicts.items():
            if entry.get("verdict") not in ("yes", "borderline", "no"):
                raise PhaseError(f"C₃ {key}: the gradability verdict must be yes, borderline or no")
            gradable[int(key)] = entry["verdict"]
        return decisions, notes, gradable

    @staticmethod
    def validate_user_check(record: Mapping[str, Any], c6: Sequence[int], spares: Sequence[int]) -> tuple[dict[int, str], bool]:
        """The user's check of C₆ before the lock (design §2, which documents the schema): the question asked
        (``instructions``, verbatim), whether any exploration result had been shown (``exploration_results_shown``), and
        either the user's waiver (``waiver.text``, verbatim) or the user's answer (``answer``, verbatim) with a keep or flag (a
        flag with a reason) for every frozen C₆ row and any spare the user was shown, each with the row's text. An ``e6_view``
        field (the user's view of E₆'s sentences) is recorded and changes nothing."""
        if record.get("experiment") != EXPERIMENT or record.get("kind") != "user check of C6":
            raise PhaseError("not Experiment 106's user check of C₆")
        for key in ("checker", "date", "instructions"):
            if not str(record.get(key, "")).strip():
                raise PhaseError(f"the user check records no {key}")
        if not isinstance(record.get("exploration_results_shown"), bool):
            raise PhaseError("the user check records no exploration_results_shown (true or false)")
        waiver = record.get("waiver")
        rows = record.get("decisions") or {}
        if waiver is not None:
            if not str((waiver or {}).get("text", "")).strip() or rows:
                raise PhaseError("a waiver quotes the user's words and carries no decisions")
            return {}, True
        if not str(record.get("answer", "")).strip():
            raise PhaseError("the user check quotes no answer")
        numbers = {int(key) for key in rows}
        if not set(int(n) for n in c6) <= numbers or not numbers <= set(int(n) for n in (*c6, *spares)):
            raise PhaseError("the user check must decide every frozen C₆ row, and only C₆ rows and spares")
        decisions = {}
        for key, entry in rows.items():
            if entry.get("decision") not in ("keep", "flag") or (entry["decision"] == "flag" and not str(entry.get("reason", "")).strip()):
                raise PhaseError(f"row {key}: keep, or flag with a reason")
            if entry.get("text") != ROWS[int(key)]:
                raise PhaseError(f"row {key}: the checked text is missing or is not the runner's")
            decisions[int(key)] = entry["decision"]
        return decisions, False

    def final_c6(self, frames: Mapping[str, Any], *, require_committed: bool = True) -> tuple[list[int], str, str]:
        """C₆ as the lock takes it: the frozen rows the user keeps, filled to 36 from the spares in their frozen order (each one
        the user decided and kept); every frozen row after a waiver. Returns the numbers, the qualifier and the record's sha256."""
        path = self.file("user_check")
        record = self.committed(path, FILES["user_check"]) if require_committed else _json(path)
        c6 = [pair["number"] for pair in frames["c6"]]
        spares = [pair["number"] for pair in frames["spares"]]
        decisions, waived = self.validate_user_check(record, c6, spares)
        if waived:
            return sorted(c6), CHECKED["waiver"], rc.file_sha256(path)
        kept = [n for n in c6 if decisions[n] == "keep"]
        for number in spares:
            if len(kept) >= self.setup.n_frames:
                break
            if number not in decisions:
                raise PhaseError(f"the spare {number} is needed but the user check does not decide it")
            if decisions[number] == "keep":
                kept.append(number)
        if len(kept) < self.setup.n_frames:
            raise PhaseError(f"C₆ falls short after the user check ({len(kept)} < {self.setup.n_frames}); 106 stops for a reviewed revision")
        return sorted(kept), CHECKED["user"], rc.file_sha256(path)

    def validate(self) -> int:
        inputs = self.inputs()
        for config in self.setup.models.values():
            self.snapshot_verifier(config)
        spent = self.spent()
        tokenizer = self.tokenizer()
        if tuple(pm._encode(tokenizer, ptest.INSERT_WORD)) != (INSERT_ID,):
            raise PhaseError(f"{ptest.INSERT_WORD!r} is not the single token {INSERT_ID}")
        statuses, frames = self.candidate_rows(tokenizer, inputs, spent)
        executed = spent.executed
        fresh = {number: not (set(all_cue_sequences(pair)) & executed) for number, pair in frames.items()}
        note = ""
        if self.file("check").exists():
            check = _json(self.file("check"))
            decisions, notes, gradable = self.validate_check(check, list(spent.c3_frames))
            committed = "committed" if self.tracked(self.file("check")) and self.clean(self.file("check")) else "NOT committed"
            kept = [n for n in decisions if decisions[n] == "keep" and n in frames and fresh[n]]
            e6, rejected = self.e6_frames(tokenizer, spent, gradable)
            note = (f"; the check ({committed}): {sum(d == 'flag' for d in decisions.values())} flags, {len(kept)} kept, eligible and fresh "
                    f"({sum(1 for n in kept if not notes[n])} without a note); E₆ {len(e6)} frames (rejected {rejected or 'none'})")
        self.gate_d_frames(tokenizer, inputs)
        self.log(f"pins and 103's records verified; read sets {dict(spent.read_sets)}; tolerances {dict(spent.tolerances)}; candidates eligible "
                 f"{sum(s['eligible'] for s in statuses)}/{len(statuses)}, fresh {sum(fresh.values())}; G7 {len(executed)} executed sequences{note}")
        for status in statuses:
            if not status["eligible"]:
                self.log(f"  row {status['number']} ({status['text']!r}): NOT eligible: {status['reasons']}")
        return 0

    @one_at_a_time
    def freeze(self) -> int:
        if self.file("frames").exists():
            raise PhaseError(f"{FILES['frames']} already exists; the freeze never overwrites it")
        self.require_committed_code()
        state = self.load_state()
        if [phase for phase in state["phases"] if phase != "freeze"]:
            raise PhaseError("106's frames are never replaced after the freeze")
        spent = self.spent()
        check = self.committed(self.file("check"), FILES["check"])
        decisions, notes, gradable = self.validate_check(check, list(spent.c3_frames))
        inputs = self.inputs()
        tokenizer = self.tokenizer()
        statuses, frames = self.candidate_rows(tokenizer, inputs, spent)
        executed = spent.executed
        usable = [n for n, _ in CANDIDATES if n in frames and not (set(all_cue_sequences(frames[n])) & executed)]
        ordered = freeze_order(usable, decisions, notes)
        if len(ordered) < self.setup.n_frames:
            self.log(f"freeze shortfall: {len(ordered)} kept, eligible and fresh rows < {self.setup.n_frames}; nothing was written (design §2)")
            return 3
        chosen = ordered[: self.setup.n_frames]
        spares = ordered[self.setup.n_frames:]
        e6, rejected_e6 = self.e6_frames(tokenizer, spent, gradable)
        stale = sorted(name for seq, name in all_cue_sequences(e6).items() if seq in executed)
        if stale:
            raise PhaseError(f"E₆'s distance-2 sequences were executed before: {stale[:3]}")
        gate_d = self.gate_d_frames(tokenizer, inputs)
        c6 = [{"number": n, "d1": frames[n][0], "d2": frames[n][1]} for n in sorted(chosen)]
        spare_pairs = [{"number": n, "d1": frames[n][0], "d2": frames[n][1]} for n in spares]
        built = {"e6": e6, "c6": c6, "spares": spare_pairs, "gate_d": gate_d, "gate_c3": list(self.setup.gate_c3)}
        self.check_frames(built, spent)
        if set(self.setup.gate_c3) & {int(frame.frame_id.rsplit("-", 1)[1]) for frame in e6} or not set(self.setup.gate_c3) <= set(spent.c3_frames):
            raise PhaseError("the gate's C₃ frames must be C₃ frames outside E₆")
        payload = {"kind": "Experiment 106's frames E₆, C₆ and the gate's, frozen from the tokenizer, the text rules and the committed linguistic check alone; no model output",
                   "e6": [{**frame.to_dict(), "number": int(frame.frame_id.rsplit("-", 1)[1]), "adjective": pm._decode(tokenizer, [frame.suffix_ids[1]]).strip()} for frame in e6],
                   "c6": [{"number": pair["number"], "note": notes[pair["number"]], "d1": pair["d1"].to_dict(), "d2": pair["d2"].to_dict()} for pair in c6],
                   "spares": [{"number": pair["number"], "note": notes[pair["number"]], "d1": pair["d1"].to_dict(), "d2": pair["d2"].to_dict()}
                              for pair in spare_pairs],
                   "gate": {"c3": list(self.setup.gate_c3), "d": [frame.to_dict() for frame in gate_d]},
                   "order": ordered, "chosen": sorted(chosen), "e6_rejected": {str(k): v for k, v in rejected_e6.items()},
                   "candidates": statuses, "check_sha256": rc.file_sha256(self.file("check")), "g7_executed_sequences": len(executed),
                   "insert": {"word": ptest.INSERT_WORD, "id": INSERT_ID}, **self.provenance()}
        written = self.write_file("frames", payload)
        state["frames_sha256"] = rc.file_sha256(written)
        state["phases"]["freeze"] = {"status": "complete", "commit": self.head(), "frames_sha256": state["frames_sha256"]}
        self.write_state(state)
        self.log(f"froze C₆ {sorted(chosen)}, the spares {spares} and E₆ ({len(e6)} frames); wrote {written.name} for review and commit")
        return 0

    # -- run marks ----------------------------------------------------------------

    def _begin(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> str:
        run_id = uuid.uuid4().hex
        state["phases"].setdefault(phase, {})["running"] = {**dict(info), "commit": self.head(), "at": pm.utc_now(), "run": run_id}
        self.write_state(state)
        return run_id

    @staticmethod
    def _ran(state: Mapping[str, Any], phase: str, info: Mapping[str, Any]) -> bool:
        if phase == "reproduce":
            return any(name.startswith("reproduce|") and name.endswith(f"|a{info.get('attempt')}") for name in state["ledgers"])
        return any(name.startswith(f"{phase}|") for name in state["ledgers"])

    def _withdraw(self, state: dict[str, Any], phase: str) -> None:
        block = state["phases"].get(phase, {})
        block.pop("running", None)
        if phase in ("explore", "confirm") or not block:
            state["phases"].pop(phase, None)
        self.write_state(state)

    def _recover(self, state: dict[str, Any]) -> None:
        """A model phase that died after its mark: withdrawn without a ledger; otherwise recorded as interrupted (explore and
        confirm keep a record carrying their run id, written with whatever completed)."""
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
            else:
                name = "exploration" if phase == "explore" else "confirm"
                record = self._verified(self.file(name))
                if record is None or record.get("run") != info.get("run"):
                    models = dict(block.get("models", {}))
                    for tag in self.setup.model_order:
                        if models.get(tag, {}).get("status") != "complete":
                            models[tag] = {"status": "incident", "message": f"interrupted: the {phase} run that started at {info.get('at')} never completed {tag}'s runs"}
                    block["models"] = models
                    self._write_model_record(phase, models, dict(info.get("base", {})), info["run"])
                block["status"] = "complete"
                block["run"] = info["run"]
            block.pop("running", None)
            self.write_state(state)

    # -- reproduce (the gate on spent data, design §7 step 4) ---------------------------

    @one_at_a_time
    def reproduce(self, *, defect_review: str | None = None) -> int:
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        frames = self.require_frozen(state)
        if any(phase in state["phases"] for phase in ("explore", "confirm")) or self.file("exploration").exists():
            raise PhaseError("the reproduction may not re-run once explore has started")
        block = state["phases"].get("reproduce", {})
        attempts = list(block.get("attempts", []))
        if attempts:
            if defect_review is None:
                raise PhaseError("a reproduction re-run names --defect-review (a committed review or decision, written after the last attempt)")
            self.require_review(defect_review, attempts[-1]["commit"])
            changed = self.changed_paths(attempts[-1]["commit"])
            if attempts[-1]["outcome"] == "environment_mismatch" and (changed is None or DESIGN["path"] not in changed):
                raise PhaseError("after an environment mismatch, 106 goes on only by a reviewed design revision committed since that attempt")
            if attempts[-1]["outcome"] in ("mismatch", "passed") and (changed is None or not scientific_changes(changed)):
                raise PhaseError("a reproduction re-run after a mismatch or a pass needs a committed fix since that attempt")
        spent = self.spent()
        inputs = self.inputs()
        runtimes, archives = self.preflight(spent, inputs)  # every snapshot and archive before the mark (the review's S4)
        attempt = len(attempts) + 1
        run_id = self._begin(state, "reproduce", {"attempt": attempt})
        provenance = self.provenance()
        results: dict[str, Any] = {}
        saved: dict[str, Any] = {}
        try:
            for tag in self.setup.model_order:
                results[tag] = self.gate(state, attempt, tag, frames=frames, spent=spent, inputs=inputs, saved=saved, archive=archives[tag])
                results[tag]["runtime"] = runtimes[tag]
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident
            if not self._ran(state, "reproduce", {"attempt": attempt}) and not isinstance(error, (MismatchError, EnvironmentMismatch)):
                self._withdraw(state, "reproduce")
                raise
            outcome = ("mismatch" if isinstance(error, MismatchError) else "environment_mismatch" if isinstance(error, EnvironmentMismatch)
                       else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "incident")
            entry = {"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": outcome, "run": run_id,
                     "error": f"{type(error).__name__}: {error}", "results": normalized(results)}
            if saved:
                try:
                    path = self.output_dir / "measurements" / f"reproduce-a{attempt}.pt"
                    _save_durably(saved, path)
                    entry["measurements"] = {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)}
                except Exception as save_error:  # noqa: BLE001
                    entry["measurements"] = {"error": f"{type(save_error).__name__}: {save_error}"}
            block = state["phases"]["reproduce"]
            block["attempts"] = attempts + [entry]
            block["status"] = "environment_mismatch" if outcome == "environment_mismatch" else "incident"
            block.pop("running", None)
            self.write_state(state)
            self.log(f"{'STOP FOR REVIEW' if outcome == 'environment_mismatch' else 'INCIDENT'} (reproduce): {error}")
            return 2
        path = self.output_dir / "measurements" / f"reproduce-a{attempt}.pt"
        _save_durably(saved, path)
        self.write_file("reproduction", {"kind": "the reproduction gate on spent data (design §7, step 4)", "results": results, "attempt": attempt,
                                         "frames_sha256": rc.file_sha256(self.file("frames")), "tolerances": dict(spent.tolerances),
                                         "all_split_tolerance": ALL_SPLIT_TOLERANCE, "archives": spent.archive_pins,
                                         "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                         **provenance, "run": run_id})
        block = state["phases"]["reproduce"]
        block["attempts"] = attempts + [{"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": "passed", "run": run_id}]
        block["status"] = "passed"
        block.pop("running", None)
        self.write_state(state)
        self.log(f"the reproduction passed: {({tag: {k: v for k, v in r.items() if k in ('runs', 'identity_max', 'all_split_max')} for tag, r in results.items()})}; "
                 f"wrote {FILES['reproduction']}")
        return 0

    def preflight(self, spent: "External", inputs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Every model's snapshot, runtime and 103 archive, checked before a model phase's mark."""
        runtimes, archives = {}, {}
        for tag in self.setup.model_order:
            self.snapshot_verifier(self.setup.models[tag])
            runtimes[tag] = self.check_runtime(inputs, self.setup.models[tag])
            archives[tag] = spent.archive(tag)
        return runtimes, archives

    def gate(self, state: dict[str, Any], attempt: int, tag: str, *, frames: Mapping[str, Any], spent: "External", inputs: Any,
             saved: dict[str, Any], archive: Mapping[str, Any]) -> dict[str, Any]:
        """One model's gate (design §7, step 4): (a) the C₃ gate frames at distance 1 (plain, T whole, T all-sources split)
        against 103's archive; (b) the gate's D frames at distance 2, every distance-2 path explore will use: T whole and
        the joint and value-only parts, one head of a multi-head T alone, one head outside T alone (a second-round arm),
        ``R_m(0)`` and the value-only prefix part (both bit for bit: they change nothing). The identity check, and the
        all-sources split against the whole patch, on every frame."""
        config = self.setup.models[tag]
        read_set = list(self.setup.read_sets[tag])
        tolerance = float(spent.tolerances[tag])
        c3 = [spent.c3_frames[number] for number in frames["gate_c3"]]
        gate_d = list(frames["gate_d"])
        outside = first_outside(read_set, config.n_layers, config.n_heads)
        arms_a = head_arms("T", read_set, ("whole", "all"))
        arms_b = head_arms("T", read_set, ("whole", "all", "cue", "mid", "self", "prefix", "cueV", "midV", "prefixV")) + [Arm("RM-L00", part="p_m", layer=0)]
        arms_b += [Arm("RC-L01", part="p_c", layer=1), Arm("RM-L01", part="p_m", layer=1)]  # a profile arm at each position above layer 0
        if len(read_set) > 1:
            arms_b += head_arms(canonical_heads(read_set)[0], (canonical_heads(read_set)[0],), ("whole", "cue", "mid"))
        arms_b += round2_arms([outside])
        keys = [key for frame in c3 for key in plan_keys(frame, arms_a)] + [key for frame in gate_d for key in plan_keys(frame, arms_b)]
        allowed = {seq for frame in c3 for seq in (frame.prompt_ids(CUES["ref"]), frame.prompt_ids(CUES["two"]))}
        allowed |= {seq for frame in gate_d for seq in (frame.prompt_ids(CUES["ref"]), frame.prompt_ids(CUES["two"]))}
        forbidden = {seq: name for seq, name in self.forbidden(frames, spent).items() if seq not in allowed}
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        programs = programs_for(model, [*read_set, outside], self.program_loader)
        ex = self.executor(state, f"reproduce|{tag}|a{attempt}", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        out: dict[str, Any] = {"frames": {}, "differing": [], "not_bitwise": [], "outside_head": outside}
        contrasts_all: dict[str, Any] = {}
        identity_max, all_max = 0.0, 0.0
        for frame, arms in [*[(frame, arms_a) for frame in c3], *[(frame, arms_b) for frame in gate_d]]:
            sites = ptest.capture_sites(frame, n_layers=config.n_layers, n_heads=config.n_heads, value_layers=layers_of([*read_set, outside]),
                                        profile=isinstance(frame, ptest.GapFrame))  # R_m(0) needs the input of layer 0 at p_m
            plain, contrasts = run_plain(ex, frame, sites)
            measured = run_arms(ex, frame, plain, arms, programs, tolerance)
            contrasts.update(measured["contrasts"])
            contrasts_all[frame.frame_id] = contrasts
            errors = measured["identity"]
            if measured["identity_failed"]:
                raise MismatchError(f"({tag}) the split's identity check failed on {frame.frame_id}: {measured['identity_failed']}")
            identity_max = max([identity_max, *errors.values()])
            gaps = {}
            for direction in (md1.INSTALL, md1.BLOCK):
                whole = float(contrasts[arm_tag(Arm("T-whole").detail, direction)].mean())
                every = float(contrasts[arm_tag(Arm("T-all").detail, direction)].mean())
                gaps[direction] = abs(every - whole)
            if not all(math.isfinite(gap) and gap <= ALL_SPLIT_TOLERANCE for gap in gaps.values()):
                raise MismatchError(f"({tag}) the all-sources split differs from the whole patch on {frame.frame_id}: {gaps} > {ALL_SPLIT_TOLERANCE} nat")
            all_max = max([all_max, *gaps.values()])
            entry = {"identity": errors, "all_split_gap": gaps, "full": float(contrasts[plain_tag("two")].mean()) - float(contrasts[plain_tag("ref")].mean())}
            if isinstance(frame, ptest.GapFrame):  # R_m(0) and the prefix's value-only part change nothing: bit for bit
                bitwise = {f"{name}|{direction}": torch.equal(contrasts[arm_tag(Arm(name).detail, direction)], contrasts[plain_tag("ref" if direction == md1.INSTALL else "two")])
                           for name in ("RM-L00", "T-prefixV") for direction in (md1.INSTALL, md1.BLOCK)}
                entry["bitwise"] = bitwise
                out["not_bitwise"] += [f"{frame.frame_id}|{key}" for key, equal in bitwise.items() if not equal]
            if frame.frame_id in {f.frame_id for f in c3}:
                reference = archive.get(frame.frame_id, {})
                compared = {plain_tag("ref"): plain_tag("ref"), plain_tag("two"): plain_tag("two"),
                            arm_tag(Arm("T-whole").detail, md1.INSTALL): arm_tag("C3-T", md1.INSTALL), arm_tag(Arm("T-whole").detail, md1.BLOCK): arm_tag("C3-T", md1.BLOCK)}
                differing = [ours for ours, theirs in compared.items() if theirs not in reference or not torch.equal(contrasts[ours], reference[theirs])]
                entry["archive_equal"] = not differing
                out["differing"] += [f"{frame.frame_id}|{tag_}" for tag_ in differing]
            out["frames"][frame.frame_id] = entry
        accounting = ex.finish()
        saved[tag] = {"contrasts": contrasts_all}
        out.update({"runs": len(keys), "identity_max": identity_max, "identity_tolerance": tolerance, "all_split_max": all_max, "accounting": accounting})
        model = ex = programs = None
        gc.collect()
        if out["differing"]:
            raise EnvironmentMismatch(f"({tag}) {len(out['differing'])} contrasts differ from 103's archive, e.g. {out['differing'][:3]}")
        if out["not_bitwise"]:
            raise MismatchError(f"({tag}) a patch that changes nothing did not reproduce the plain contrasts bit for bit: {out['not_bitwise'][:4]}")
        return out

    def forbidden(self, frames: Mapping[str, Any], spent: "External") -> dict[tuple[int, ...], str]:  # design §2's guards
        """Every spent set (102's C and reserve, C₃, C₄, 105's D₂ and C₂) and 106's own frames; a phase lifts only its own
        one/two prompts (design §2)."""
        out = dict(spent.guarded)
        for group in self.own_sequences(frames).values():
            out.update(group)
        return out

    # -- explore (E₆ at distance 2, once; design §4–§5) ----------------------------------

    @one_at_a_time
    def explore(self) -> int:
        reproduction = self.committed(self.file("reproduction"), FILES["reproduction"])
        self.committed(self.file("frames"), FILES["frames"])
        self.require_committed_code()
        self.require_unchanged_since(reproduction, FILES["reproduction"])
        state = self.load_state()
        self._recover(state)
        frames = self.require_frozen(state)
        if "explore" in state["phases"] or self.file("exploration").exists():
            raise PhaseError("explore runs once and is never re-run")
        block = state["phases"].get("reproduce", {})
        if block.get("status") != "passed" or reproduction.get("run") != block["attempts"][-1]["run"]:
            raise PhaseError("explore needs the last reproduction attempt's pass")
        spent = self.spent()
        inputs = self.inputs()
        e6 = list(frames["e6"])
        rt.assert_fresh(all_cue_sequences(e6), spent.executed | self.own_executed(state, frames), what="the explore barrier")
        runtimes, archives = self.preflight(spent, inputs)  # every snapshot and archive before the mark (the review's S4)
        base = {"kind": "Experiment 106's exploration on E₆ at distance 2 (descriptive; it sets the lock's predictions)",
                "frames_sha256": rc.file_sha256(self.file("frames")), "reproduction_sha256": rc.file_sha256(self.file("reproduction")), "runtimes": runtimes,
                **self.provenance()}
        run_id = self._begin(state, "explore", {"base": base})
        block = state["phases"]["explore"]
        block["models"] = {}
        interrupted: BaseException | None = None
        for index, tag in enumerate(self.setup.model_order):
            progress: dict[str, Any] = {"t_void": [], "d1_plain_equal_103": {}}
            try:
                block["models"][tag] = self.explore_model(state, tag, frames=frames, spent=spent, inputs=inputs, archive=archives[tag], progress=progress)
                self.write_state(state)
            except BaseException as error:  # noqa: BLE001 - an incident voids this model's exploration
                if not any(name.startswith("explore|") for name in state["ledgers"]):
                    self._withdraw(state, "explore")
                    raise
                block["models"][tag] = {"status": "incident", "message": f"{type(error).__name__}: {error}", "at": pm.utc_now(), **progress}
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    for later in self.setup.model_order[index + 1:]:
                        block["models"][later] = {"status": "incident", "message": "not run: the explore run was interrupted", "at": pm.utc_now()}
                    interrupted = error
                self.write_state(state)
                if interrupted is not None:
                    break
            finally:
                gc.collect()
        written = self._write_model_record("explore", block["models"], base, run_id)
        block["status"] = "complete"
        block["run"] = run_id
        block.pop("running", None)
        self.write_state(state)
        record = _json(written)
        stops = exploration_stops(record)
        self.log(f"explore complete; E₆'s labels: { {tag: (entry.get('predictions') or {}).get('source_label') for tag, entry in record['models'].items()} }; "
                 f"wrote {written.name}" + (f"; 106 STOPS before the lock: {stops}" if stops else ""))
        return 2 if interrupted is not None or stops or any(entry["status"] != "complete" for entry in block["models"].values()) else 0

    def e6_pairs(self, frames: Mapping[str, Any], spent: "External") -> list[tuple[pm.Frame, ptest.GapFrame]]:
        """E₆'s frames paired with their distance-1 forms, C₃'s frames (design §2)."""
        return [(spent.c3_frames[int(frame.frame_id.rsplit("-", 1)[1])], frame) for frame in frames["e6"]]

    def explore_model(self, state: dict[str, Any], tag: str, *, frames: Mapping[str, Any], spent: "External", inputs: Any,
                      archive: Mapping[str, Any], progress: dict[str, Any] | None = None) -> dict[str, Any]:
        """E₆ on one model (design §4): round 1 runs each frame's distance-1 plain runs (C₃'s spent prompts, for the d1 weak
        flags and the attention baseline; compared with 103's archive) and, at distance 2, the plain runs, T's arms and the
        residual profiles; round 2 the cue-attending heads outside T, alone. Each round loads only its heads' value programs."""
        config = self.setup.models[tag]
        read_set = list(self.setup.read_sets[tag])
        tolerance = float(spent.tolerances[tag])
        pairs = self.e6_pairs(frames, spent)
        allowed = {frame.prompt_ids(CUES[cue]) for pair in pairs for frame in pair for cue in ("ref", "two")}
        forbidden = {seq: name for seq, name in self.forbidden(frames, spent).items() if seq not in allowed}
        arms1 = t_arms(read_set, gap=True, per_head=True) + profile_arms(config.n_layers)
        keys1 = [key for d1, d2 in pairs for key in (*plan_keys(d1, []), *plan_keys(d2, arms1))]
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        programs = programs_for(model, read_set, self.program_loader)
        ex = self.executor(state, f"explore|{tag}|r1", keys1, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        contrasts: dict[str, dict[str, torch.Tensor]] = {}
        attention: dict[str, Any] = {}
        identity: dict[str, Any] = {}
        void: list[str] = []
        d1_equal: dict[str, bool] = {}
        plains: dict[str, dict[str, pm.PromptRun]] = {}
        for d1, d2 in pairs:
            plain1, contrasts1 = run_plain(ex, d1, ptest.capture_sites(d1, n_layers=config.n_layers, n_heads=config.n_heads, value_layers=()))
            contrasts[d1.frame_id] = contrasts1
            attention[d1.frame_id] = attention_rows(plain1, d1, config.n_layers)
            d1_equal[d1.frame_id] = d1_matches(contrasts1, archive.get(d1.frame_id, {}))
            if progress is not None:
                progress["d1_plain_equal_103"] = dict(d1_equal)
            plain1 = None
            sites = ptest.capture_sites(d2, n_layers=config.n_layers, n_heads=config.n_heads, value_layers=range(config.n_layers))
            plain, frame_contrasts = run_plain(ex, d2, sites)
            measured = run_arms(ex, d2, plain, arms1, programs, tolerance)
            frame_contrasts.update(measured["contrasts"])
            contrasts[d2.frame_id] = frame_contrasts
            attention[d2.frame_id] = attention_rows(plain, d2, config.n_layers)
            identity[d2.frame_id] = measured["identity"]
            void += measured["void"]
            if progress is not None:
                progress["t_void"] = [entry for entry in void if is_t_arm(entry)]
            plains[d2.frame_id] = plain
        accounting1 = ex.finish()
        programs = None
        gc.collect()
        e6 = [d2 for _, d2 in pairs]
        measured1 = recoveries({frame.frame_id: contrasts[frame.frame_id] for frame in e6}, [])
        weak = {frame.frame_id: md1.weak(measured1["full"][frame.frame_id]) for frame in e6}
        chosen = select_round2(attention, e6, weak, read_set, config.n_layers, config.n_heads, self.setup.head_cap)
        arms2 = round2_arms(chosen)
        accounting2 = None
        if arms2:
            keys2 = [key for frame in e6 for key in plan_keys(frame, arms2, plain=False)]
            programs = programs_for(model, chosen, self.program_loader)
            ex = self.executor(state, f"explore|{tag}|r2", keys2, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
            for frame in e6:
                measured = run_arms(ex, frame, plains[frame.frame_id], arms2, programs, tolerance)
                contrasts[frame.frame_id].update(measured["contrasts"])
                identity[frame.frame_id].update(measured["identity"])
                void += measured["void"]
            accounting2 = ex.finish()
        model = ex = programs = plains = None
        gc.collect()
        path = self.output_dir / "explore" / f"{tag}.pt"
        _save_durably({"contrasts": contrasts, "attention": attention, "identity": identity}, path)
        score = self.score_explore(tag, contrasts, attention, pairs, read_set, chosen, config.n_layers, config.n_heads)
        t_void = [tag_ for tag_ in void if is_t_arm(tag_)]
        return {"status": "complete", "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                "accounting": {"r1": accounting1, "r2": accounting2}, "round2_heads": chosen, "void": void, "t_void": t_void, "d1_plain_equal_103": d1_equal,
                "identity_max": max((value for by_frame in identity.values() for value in by_frame.values()), default=None),
                "score": normalized(score), "predictions": normalized(predictions_of(score, void=bool(t_void)))}

    @staticmethod
    def score_explore(tag: str, contrasts: Mapping[str, Any], attention: Mapping[str, Any], pairs: Sequence[tuple[pm.Frame, ptest.GapFrame]],
                      read_set: Sequence[str], round2: Sequence[str], n_layers: int, n_heads: int) -> dict[str, Any]:
        """E₆'s score: §6's rules on its ``n`` frames (scaled thresholds), the residual profiles, every head's attention at
        distance 2 and the second round's heads."""
        d2_arms = t_arms(read_set, gap=True, per_head=True) + profile_arms(n_layers) + round2_arms(round2)
        score = score_pairs(contrasts, attention, pairs, read_set, d1_arms=[], d2_arms=d2_arms, scaled=True)
        e6 = [d2 for _, d2 in pairs]
        ids = [frame.frame_id for frame in e6]
        weak = {frame: frame in set(score["d2"]["weak"]) for frame in ids}
        all_heads = [md1.head_label(layer, head) for layer in range(int(n_layers)) for head in range(int(n_heads))]
        score["attention_all"] = {name: {head: ptest.nonweak_median(values, weak, ids) for head, values in frame_attention(attention, e6, all_heads, fn).items()
                                         if head != "T"} for name, fn in WHERE["d2"].items()}
        summaries = score["d2"]["summaries"]
        score["profiles"] = {kind: {str(layer): ((summaries.get(f"{kind}-L{layer:02d}") or {}).get("rec") or {}).get("median") for layer in range(int(n_layers))}
                             for kind in ("RC", "RM")}
        score["round2"] = {head: {"whole": (summaries.get(f"X-{head}-whole") or {}).get("rec"), "cue": (summaries.get(f"X-{head}-cue") or {}).get("rec")}
                           for head in round2}
        score["model"] = tag
        return score

    def own_executed(self, state: Mapping[str, Any], frames: Mapping[str, Any], *, exclude: Sequence[str] = ()) -> set[tuple[int, ...]]:
        """The sequences 106's own ledgers ran (G7 within 106)."""
        spent = self.spent()
        rows = [*frames["c6"], *frames.get("spares", [])]
        by_id = {frame.frame_id: frame for frame in (*frames["e6"], *frames["gate_d"], *[f for pair in rows for f in (pair["d1"], pair["d2"])],
                                                     *spent.c3_frames.values())}
        out: set[tuple[int, ...]] = set()
        for name, keys in state.get("ledgers", {}).items():
            if not any(name.startswith(prefix) for prefix in exclude):
                out |= rt.executed_sequences(keys, by_id, what=f"106 ledger {name}")
        return out

    def _write_model_record(self, phase: str, models: Mapping[str, Any], base: Mapping[str, Any], run: str | None) -> Path:
        if phase == "explore":
            entries = {tag: {key: entry[key] for key in ("measurements", "accounting", "round2_heads", "void", "t_void", "d1_plain_equal_103", "identity_max",
                                                     "score", "predictions")}
                       if entry.get("status") == "complete" else {"status": "incident", "message": entry.get("message"), "predictions": predictions_of(None),
                                                                   "t_void": list(entry.get("t_void") or []),
                                                                   "d1_plain_equal_103": dict(entry.get("d1_plain_equal_103") or {})}
                       for tag, entry in models.items()}
            return self.write_file("exploration", {**dict(base), "models": entries, "run": run})
        lock = self._verified(self.file("lock")) or {}
        results = {tag: {key: entry[key] for key in ("measurements", "accounting", "void", "identity_max", "score")} for tag, entry in models.items()
                   if entry.get("status") == "complete"}
        incidents = {tag: entry["message"] for tag, entry in models.items() if entry.get("status") != "complete"}
        split_incidents = {tag: f"the split's identity check failed in confirm: {len(entry['void'])} void runs" for tag, entry in results.items() if entry["void"]}
        checked = str(lock.get("checked") or CHECKED["waiver"])
        answers = {tag: answer_of((results.get(tag) or {}).get("score"), incidents.get(tag), (lock.get("predictions") or {}).get(tag), checked) for tag in self.setup.model_order}
        family = holm_family({tag: entry["score"] for tag, entry in results.items()})
        return self.write_file("confirm", {**dict(base), "results": results, "incidents": incidents, "split_incidents": split_incidents, "answer": answers,
                                           "holm": family, "run": run})

    # -- lock ---------------------------------------------------------------------

    def c6_pairs(self, frames: Mapping[str, Any], numbers: Sequence[int]) -> list[dict[str, Any]]:
        """The final C₆'s rows (frozen rows and spares) by number, in number order."""
        by_number = {pair["number"]: pair for pair in (*frames["c6"], *frames["spares"])}
        return [by_number[int(n)] for n in sorted(int(n) for n in numbers)]

    def lock_payload(self, frames: Mapping[str, Any], exploration: Mapping[str, Any], numbers: Sequence[int]) -> dict[str, Any]:
        models = {}
        c6 = self.c6_pairs(frames, numbers)
        for tag in self.setup.model_order:
            read_set = list(self.setup.read_sets[tag])
            manifest = sorted(key for pair in c6 for key in (*plan_keys(pair["d1"], t_arms(read_set, gap=False, per_head=False)),
                                                            *plan_keys(pair["d2"], t_arms(read_set, gap=True, per_head=True))))
            models[tag] = {"T": read_set, "arms_d1": [arm.to_json() for arm in t_arms(read_set, gap=False, per_head=False)],
                           "arms_d2": [arm.to_json() for arm in t_arms(read_set, gap=True, per_head=True)], "manifest": manifest,
                           "manifest_sha256": pm.sha256_text(pm.canonical_json(manifest))}
        predictions = {tag: (exploration["models"].get(tag) or {}).get("predictions") or predictions_of(None) for tag in self.setup.model_order}
        return {"models": models, "predictions": predictions, "c6": [pair["number"] for pair in c6]}

    @one_at_a_time
    def lock(self) -> int:
        state = self.load_state()
        self._recover(state)
        frames = self.require_frozen(state)
        exploration = self.committed(self.file("exploration"), FILES["exploration"])
        reproduction = self.committed(self.file("reproduction"), FILES["reproduction"])
        self.require_committed_code()
        self.require_unchanged_since(exploration, FILES["exploration"])
        block = state["phases"].get("explore", {})
        if block.get("status") != "complete" or exploration.get("run") != block.get("run"):
            raise PhaseError("the lock needs the committed exploration record of the explore run")
        if exploration.get("frames_sha256") != rc.file_sha256(self.file("frames")) or exploration.get("reproduction_sha256") != rc.file_sha256(self.file("reproduction")):
            raise PhaseError("the exploration record does not bind the committed frames and reproduction")
        stops = exploration_stops(exploration)
        if stops:
            raise PhaseError(f"the exploration stops 106 before the lock ({stops}); a reviewed revision decides (design §5.6, §7)")
        if "confirm" in state["phases"] or any(self.tracked(self.file(name)) for name in ("lock", "preregistration")):
            raise PhaseError("the lock is committed (or confirm has started); it is never rewritten")
        numbers, checked, user_check_sha256 = self.final_c6(frames)  # the user's check (or waiver), committed (design §2)
        self.rederive_exploration(exploration, frames)
        spent = self.spent()
        payload = {"kind": "Experiment 106's preregistration lock", **self.lock_payload(frames, exploration, numbers), "checked": checked,
                   "files": {name: rc.file_sha256(self.file(name)) for name in ("check", "user_check", "frames", "reproduction", "exploration")},
                   "records": dict(spent.record_pins), "modules": self.modules(spent), "runner_sha256": rc.file_sha256(CODE_ROOT / RUNNER_PATH),
                   "statistics": {"precondition": self.setup.precondition, "count_fraction": ptest.COUNT_FRACTION, "source_median": ptest.SOURCE_MEDIAN,
                                  "margin": ptest.SOURCE_MARGIN, "content_margin": ptest.CONTENT_MARGIN, "value_share": ptest.VALUE_SHARE,
                                  "carries_median": md2.CARRIES_MEDIAN, "carries_frame": md2.CARRIES_FRAME, "carries_count": md2.CARRIES_COUNT,
                                  "share_median": md2.SHARE_MEDIAN, "alpha": str(md2.ALPHA), "bootstrap_seed": md2.BOOTSTRAP_SEED,
                                  "bootstrap_resamples": md2.BOOTSTRAP_RESAMPLES, "tolerances": dict(spent.tolerances)},
                   "user_check_sha256": user_check_sha256, "reproduction_run": reproduction.get("run"), **self.provenance()}
        written = self.write_file("lock", payload)
        _write_atomic(self.file("preregistration"), self.render_preregistration(_json(written)))
        state["phases"]["lock"] = {"status": "written", "commit": payload["protocol_commit"]}
        self.write_state(state)
        self.log(f"wrote the lock (predictions { {tag: (p or {}).get('source_label') for tag, p in payload['predictions'].items()} }); it is committed after an AI integrity review")
        return 0

    def modules(self, spent: "External") -> dict[str, str]:
        """The digests the lock binds: the new module, 103's code binding, and 104's and 105's runners (the review's N2)."""
        return {**module_digests([MODULE_PATH, f"{EXP104}/run.py", f"{EXP105}/run.py"]), **spent.code_binding}

    def rederive_exploration(self, exploration: Mapping[str, Any], frames: Mapping[str, Any]) -> None:
        """G0 for the exploration: every complete model's score and predictions recompute from its saved measurements, and so
        do the fields that gate the lock (the round-2 heads, the void runs of T, the identity maximum, and the distance-1
        comparison with 103's archive)."""
        spent = self.spent()
        pairs = self.e6_pairs(frames, spent)
        for tag, entry in exploration["models"].items():
            if "score" not in entry:
                continue
            path = self.require_measurements(entry, f"{tag}'s exploration")
            saved = torch.load(path, weights_only=False)
            config = self.setup.models[tag]
            read_set = list(self.setup.read_sets[tag])
            e6 = [d2 for _, d2 in pairs]
            full = recoveries({frame.frame_id: saved["contrasts"][frame.frame_id] for frame in e6}, [])["full"]
            weak = {frame.frame_id: md1.weak(full[frame.frame_id]) for frame in e6}
            chosen = select_round2(saved["attention"], e6, weak, read_set, config.n_layers, config.n_heads, self.setup.head_cap)
            arms = t_arms(read_set, gap=True, per_head=True) + profile_arms(config.n_layers) + round2_arms(chosen)
            void = sorted(f"{frame.frame_id}|{arm_tag(arm.detail, direction)}" for frame in e6 for arm in arms if arm.split
                          for direction in (md1.INSTALL, md1.BLOCK) if arm_tag(arm.detail, direction) not in saved["contrasts"][frame.frame_id])
            archive = spent.archive(tag)
            d1_equal = {d1.frame_id: d1_matches(saved["contrasts"][d1.frame_id], archive.get(d1.frame_id, {})) for d1, _ in pairs}
            identity_max = max((value for by_frame in saved["identity"].values() for value in by_frame.values()), default=None)
            if chosen != list(entry["round2_heads"]) or void != sorted(entry["void"]) or sorted(v for v in void if is_t_arm(v)) != sorted(entry["t_void"]) \
                    or d1_equal != dict(entry["d1_plain_equal_103"]) or canonical(identity_max) != canonical(entry["identity_max"]):
                raise PhaseError(f"G0: {tag}'s exploration gates (round-2 heads, void runs, d1 comparison, identity) do not re-derive")
            score = self.score_explore(tag, saved["contrasts"], saved["attention"], pairs, read_set, entry["round2_heads"], config.n_layers, config.n_heads)
            saved = None
            if canonical(normalized(score)) != canonical(entry["score"]) or \
                    canonical(normalized(predictions_of(score, void=bool(entry.get("t_void"))))) != canonical(entry["predictions"]):
                raise PhaseError(f"G0: {tag}'s exploration does not re-derive from its saved measurements")

    def require_measurements(self, record: Mapping[str, Any], what: str) -> Path:
        entry = record.get("measurements") or {}
        path = Path(self.root) / str(entry.get("file", ""))
        if not entry.get("file") or not path.is_file() or rc.file_sha256(path) != entry.get("sha256"):
            raise PhaseError(f"{what}'s measurements are missing or are not the record's (sha256)")
        return path

    @staticmethod
    def render_preregistration(lock: Mapping[str, Any]) -> str:
        lines = ["# Experiment 106: preregistration (rendered from the lock)", "",
                 f"Lock content sha256: `{lock['content_sha256']}`; protocol commit `{lock['protocol_commit']}`; design revision {lock['design']['revision']}.", "",
                 f"Scope: {lock['scope']}", "", f"C₆: {lock['c6']} ({lock['checked']}).", ""]
        for tag, model in lock["models"].items():
            prediction = lock["predictions"].get(tag) or {}
            lines += [f"## {tag}", "", f"- T = {model['T']}; manifest {len(model['manifest'])} keys (sha256 `{model['manifest_sha256']}`).",
                      f"- Predicted from E₆: source label `{prediction.get('source_label')}` (qualifier {prediction.get('qualifier')}), whole read at distance 2 "
                      f"`{prediction.get('distance_label')}`; "
                      f"medians rec(T) {prediction.get('median_rec_T')}, rec_cue {prediction.get('median_rec_cue')}, rec_mid {prediction.get('median_rec_mid')}.", ""]
        lines += [f"Statistics and labels: design revision {lock['design']['revision']} §6, bound by the lock's digest and the protocol commit.", ""]
        return "\n".join(lines)

    # -- confirm ------------------------------------------------------------------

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
        spent = self.spent()
        if dict(lock["records"]) != dict(spent.record_pins) or lock["modules"] != self.modules(spent) or lock["runner_sha256"] != rc.file_sha256(CODE_ROOT / RUNNER_PATH):
            raise PhaseError("the code or the records differ from the lock's digests")
        exploration = self.committed(self.file("exploration"), FILES["exploration"])
        numbers, checked, _ = self.final_c6(frames)
        if canonical(self.lock_payload(frames, exploration, numbers)) != canonical({key: lock[key] for key in ("models", "predictions", "c6")}) or checked != lock["checked"]:
            raise PhaseError("the lock's models, predictions and C₆ are not the ones its records give")
        inputs = self.inputs()
        c6 = self.c6_pairs(frames, lock["c6"])
        c6_frames = [f for pair in c6 for f in (pair["d1"], pair["d2"])]
        rt.assert_fresh(all_cue_sequences(c6_frames), spent.executed | self.own_executed(state, frames), what="the confirm barrier")
        runtimes = {}
        for tag in self.setup.model_order:
            self.snapshot_verifier(self.setup.models[tag])
            runtimes[tag] = self.check_runtime(inputs, self.setup.models[tag])
        base = {"kind": "Experiment 106's result (written once; the report recomputes it)", "lock_sha256": rc.file_sha256(self.file("lock")), "runtimes": runtimes,
                **self.provenance()}
        run_id = self._begin(state, "confirm", {"base": base})
        block = state["phases"]["confirm"]
        block["models"] = {}
        interrupted: BaseException | None = None
        allowed = {frame.prompt_ids(CUES[cue]) for frame in c6_frames for cue in ("ref", "two")}  # one/two only (design §2)
        forbidden = {seq: name for seq, name in self.forbidden(frames, spent).items() if seq not in allowed}
        for index, tag in enumerate(self.setup.model_order):
            try:
                block["models"][tag] = self.confirm_model(state, tag, lock=lock, c6=c6, spent=spent, inputs=inputs, forbidden=forbidden)
                self.write_state(state)
            except BaseException as error:  # noqa: BLE001 - an incident voids this model's labels
                if not any(name.startswith("confirm|") for name in state["ledgers"]):
                    self._withdraw(state, "confirm")
                    raise
                block["models"][tag] = {"status": "incident", "message": f"{type(error).__name__}: {error}", "at": pm.utc_now()}
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    for later in self.setup.model_order[index + 1:]:
                        block["models"][later] = {"status": "incident", "message": "not run: the confirm run was interrupted", "at": pm.utc_now()}
                    interrupted = error
                self.write_state(state)
                if interrupted is not None:
                    break
            finally:
                gc.collect()
        written = self._write_model_record("confirm", block["models"], base, run_id)
        block["status"] = "complete"
        block["run"] = run_id
        block.pop("running", None)
        self.write_state(state)
        result = _json(written)
        self.log(f"confirm complete; labels { {tag: answer.get('label') for tag, answer in result['answer'].items()} }; wrote {written.name}")
        return 2 if interrupted is not None or any(entry["status"] != "complete" for entry in block["models"].values()) else 0

    def confirm_model(self, state: dict[str, Any], tag: str, *, lock: Mapping[str, Any], c6: Sequence[Mapping[str, Any]], spent: "External", inputs: Any,
                      forbidden: Mapping[tuple[int, ...], str]) -> dict[str, Any]:
        config = self.setup.models[tag]
        read_set = list(self.setup.read_sets[tag])
        tolerance = float(spent.tolerances[tag])
        arms1, arms2 = t_arms(read_set, gap=False, per_head=False), t_arms(read_set, gap=True, per_head=True)
        ordered = [key for pair in c6 for key in (*plan_keys(pair["d1"], arms1), *plan_keys(pair["d2"], arms2))]
        if sorted(ordered) != lock["models"][tag]["manifest"] or len(ordered) != len(set(ordered)):
            raise IncidentError(f"{tag}: the confirm keys are not the lock's manifest")
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        programs = programs_for(model, read_set, self.program_loader)
        ex = self.executor(state, f"confirm|{tag}", ordered, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        contrasts: dict[str, dict[str, torch.Tensor]] = {}
        attention: dict[str, Any] = {}
        identity: dict[str, Any] = {}
        void: list[str] = []
        for pair in c6:
            for frame, arms in ((pair["d1"], arms1), (pair["d2"], arms2)):
                sites = ptest.capture_sites(frame, n_layers=config.n_layers, n_heads=config.n_heads, value_layers=layers_of(read_set))
                plain, frame_contrasts = run_plain(ex, frame, sites)
                measured = run_arms(ex, frame, plain, arms, programs, tolerance)
                frame_contrasts.update(measured["contrasts"])
                contrasts[frame.frame_id] = frame_contrasts
                attention[frame.frame_id] = attention_rows(plain, frame, config.n_layers)
                identity[frame.frame_id] = measured["identity"]
                void += measured["void"]
        accounting = ex.finish()
        model = ex = programs = None
        gc.collect()
        path = self.output_dir / "confirm" / f"{tag}.pt"
        _save_durably({"contrasts": contrasts, "attention": attention, "identity": identity}, path)
        score = self.score_model(tag, contrasts, attention, c6, read_set, self.setup.precondition)
        return {"status": "complete", "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)}, "accounting": accounting,
                "void": void, "identity_max": max((value for by_frame in identity.values() for value in by_frame.values()), default=None),
                "score": normalized(score)}

    @staticmethod
    def score_model(tag: str, contrasts: Mapping[str, Any], attention: Mapping[str, Any], c6: Sequence[Mapping[str, Any]], read_set: Sequence[str],
                    precondition: int) -> dict[str, Any]:
        """C₆'s score for one model (design §6): the paired forms, T's arms at both distances."""
        pairs = [(pair["d1"], pair["d2"]) for pair in c6]
        score = score_pairs(contrasts, attention, pairs, read_set, d1_arms=t_arms(read_set, gap=False, per_head=False),
                            d2_arms=t_arms(read_set, gap=True, per_head=True), scaled=False)
        if score["precondition"]["threshold"] != int(precondition):
            raise PhaseError(f"{tag}: the precondition {score['precondition']['threshold']} is not the lock's {precondition}")
        score["model"] = tag
        return score

    # -- report -------------------------------------------------------------------

    @one_at_a_time
    def report(self) -> int:
        state = self.load_state()
        self._recover(state)
        result = self._verified(self.file("confirm")) if self.file("confirm").exists() else None
        if self.file("confirm").exists() and result is None:
            raise PhaseError(f"{FILES['confirm']}'s content digest does not verify")
        lines = ["# Experiment 106: report", "", f"Scope: {SCOPE}", ""]
        if result is None:
            lines += ["No confirmation result exists yet.", ""]
        else:
            lock = self.committed(self.file("lock"), FILES["lock"])
            if rc.file_sha256(self.file("lock")) != result["lock_sha256"]:
                raise PhaseError("the result was not written under the committed lock")
            frames = self.frames_106()
            exploration = self.committed(self.file("exploration"), FILES["exploration"])
            self.rederive_exploration(exploration, frames)
            scores = {}
            c6 = self.c6_pairs(frames, lock["c6"])
            for tag, entry in result["results"].items():
                path = self.require_measurements(entry, f"{tag}'s confirmation")
                saved = torch.load(path, weights_only=False)
                read_set = list(self.setup.read_sets[tag])
                score = self.score_model(tag, saved["contrasts"], saved["attention"], c6, read_set, int(lock["statistics"]["precondition"]))
                if canonical(normalized(score)) != canonical(entry["score"]):
                    raise PhaseError(f"G0: {tag}'s score does not recompute from its saved measurements")
                identity_max = max((value for by_frame in saved["identity"].values() for value in by_frame.values()), default=None)
                expected = [f"{frame.frame_id}|{arm_tag(arm.detail, direction)}" for pair in c6
                            for frame, arms in ((pair["d1"], t_arms(read_set, gap=False, per_head=False)), (pair["d2"], t_arms(read_set, gap=True, per_head=True)))
                            for arm in arms if arm.split for direction in (md1.INSTALL, md1.BLOCK)
                            if arm_tag(arm.detail, direction) not in saved["contrasts"][frame.frame_id]]
                if canonical(identity_max) != canonical(entry["identity_max"]) or sorted(expected) != sorted(entry["void"]):
                    raise PhaseError(f"G0: {tag}'s identity maximum or void runs do not recompute from its saved measurements")
                scores[tag] = score
                saved = None
            answers = {tag: answer_of(scores.get(tag), result["incidents"].get(tag), (lock.get("predictions") or {}).get(tag), str(lock["checked"]))
                       for tag in self.setup.model_order}
            if canonical(answers) != canonical(result["answer"]) or canonical(holm_family(scores)) != canonical(result["holm"]):
                raise PhaseError("G0: the answer or the Holm family does not recompute from the saved measurements")
            lines += render_result(result, lock, exploration, scores)
            runner_sha256 = rc.file_sha256(CODE_ROOT / RUNNER_PATH)
            lines += [f"Rendered by the runner with sha256 `{runner_sha256}`; the lock binds `{lock['runner_sha256']}` "
                      f"({'the same runner' if runner_sha256 == lock['runner_sha256'] else 'NOT the locked runner: this rendering is not bound by the lock'}).", ""]
        lines += ["No label says that a head outside a read has no causal role, or that a read is the model's algorithm. The source split assigns a "
                  "head's output at the target to its key positions linearly; its parts' effects are measured downstream and need not sum to the "
                  "whole. Every review of this run is an AI review unless a human is named; C₆'s linguistic check is stated with every label.", ""]
        _write_atomic(self.file("report"), "\n".join(lines))
        self.log("rendered report.md")
        return 0


# ---------------------------------------------------------------------------
# The predictions (design §6) and the report's rendering.


def d1_matches(contrasts: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor]) -> bool:
    """A distance-1 plain pair against 103's archive, bit for bit (§7, step 5)."""
    return all(tag in reference and tag in contrasts and torch.equal(contrasts[tag], reference[tag]) for tag in (plain_tag("ref"), plain_tag("two")))


def exploration_stops(record: Mapping[str, Any]) -> dict[str, Any]:
    """What stops 106 before the lock (design §5.6, §7): a split arm of T void in explore (an identity failure), or a
    distance-1 plain run of E₆ that does not equal 103's archive bit for bit. A second-round head's failure stops nothing."""
    stops: dict[str, Any] = {}
    for tag, entry in (record.get("models") or {}).items():
        t_void = entry.get("t_void") or []
        mismatched = sorted(frame for frame, equal in (entry.get("d1_plain_equal_103") or {}).items() if not equal)
        if t_void:
            stops[f"{tag}:identity"] = f"{len(t_void)} void split runs of T, e.g. {t_void[:2]}"
        if mismatched:
            stops[f"{tag}:d1_archive"] = mismatched
    return stops


def predictions_of(score: Mapping[str, Any] | None, *, void: bool = False) -> dict[str, Any]:
    """E₆'s label, qualifier and medians, as the lock's predictions for C₆ (design §6); ``NONE`` after an incident, a
    failed precondition at distance 2 or a void split arm."""
    if score is None or void or not score["precondition"]["d2_met"]:
        return {"source_label": "NONE", "qualifier": None, "distance_label": "NONE"}
    summaries = score["d2"].get("summaries") or {}

    def median(name: str) -> float | None:
        entry = summaries.get(name)
        return None if entry is None else entry["rec"]["median"]

    return {"source_label": score["source"]["label"], "qualifier": qualifier_of(score), "distance_label": score.get("distance_label"),
            "median_rec_T": median("T-whole"), "median_rec_cue": median("T-cue"), "median_rec_mid": median("T-mid"), "frames": score["n"],
            "count_threshold": ptest.count_threshold(score["n"]), "precondition_threshold": score["precondition"]["threshold"]}


def render_result(result: Mapping[str, Any], lock: Mapping[str, Any], exploration: Mapping[str, Any], scores: Mapping[str, Any]) -> list[str]:
    def num(value: Any) -> str:
        return "—" if value is None else (f"{value:.3f}" if isinstance(value, float) and math.isfinite(value) else str(value))

    lines = [f"## Labels (design §6; {lock['checked']})", "",
             "| model | label | qualifier | whole read at d2 | d1 control | predicted from E₆ | met | C₆'s check |", "|---|---|---|---|---|---|---|---|"]
    for tag, answer in result["answer"].items():
        lines.append(f"| {tag} | `{answer.get('label')}` | {answer.get('qualifier')} | {answer.get('distance_label')} | {answer.get('d1_control')} | "
                     f"{answer.get('predicted')} ({answer.get('predicted_qualifier')}) | {answer.get('prediction_met')} | {answer.get('checked')} |")
    lines += ["", f"Holm over the sign tests: {result.get('holm')}.", ""]
    for tag, score in scores.items():
        lines += [f"## {tag}", "", f"- Precondition: {score['precondition']}.", f"- d1 carries: {score['d1'].get('carries')}.",
                  f"- d2 carries: {score['d2'].get('carries')}.", f"- Source: {score.get('source')}.", f"- Cue qualifier: {score.get('cue_qualifier')}.",
                  f"- Relay qualifier: {score.get('relay_qualifier')}.", f"- Each head's cue qualifier (descriptive): {score.get('cue_qualifier_heads')}.",
                  f"- Paired d2 − d1: {score.get('paired')}.", "",
                  "| distance | arm | median rec [95 % CI] | median ins | median blk |", "|---|---|---|---|---|"]
        for distance in ("d1", "d2"):
            for name, entry in score[distance]["summaries"].items():
                if entry is None:
                    lines.append(f"| {distance} | {name} | void | | |")
                    continue
                lines.append(f"| {distance} | {name} | {num(entry['rec']['median'])} [{num(entry['rec']['interval'][0])}, {num(entry['rec']['interval'][1])}] | "
                             f"{num(entry['ins']['median'])} | {num(entry['blk']['median'])} |")
        lines += ["", f"- Attention at d1 (to the cue; to the offset-2 position): {score['d1']['attention']}.",
                  f"- Attention at d2 (to the cue; to the inserted word): {score['d2']['attention']}.", ""]
    lines += ["## E₆ (exploration, descriptive; its distance-2 sentences had the AI gradability check only)", ""]
    for tag, entry in exploration["models"].items():
        lines.append(f"- {tag}: predictions {entry.get('predictions')}; second-round heads {entry.get('round2_heads')}.")
    lines.append("")
    if result.get("incidents"):
        lines += ["## Incidents", "", *[f"- {tag}: {message}" for tag, message in result["incidents"].items()], ""]
    return lines


# ---------------------------------------------------------------------------
# The spent data (production: the committed records, pinned).


CUE_IDS = {"sg": CUES["ref"], "pl": CUES["two"]}


@dataclass
class External:
    """The spent-data references a phase reads: the read sets, the tolerances, C₃'s frames and archive, the guarded and
    executed sequences, the earlier candidates' texts and adjectives, the record pins and the code binding."""

    read_sets: Mapping[str, tuple[str, ...]]
    tolerances: Mapping[str, float]
    c3_frames: Mapping[int, pm.Frame]
    guarded: Mapping[tuple[int, ...], str]
    executed: set[tuple[int, ...]]
    earlier_texts: set[str]
    earlier_adjectives: set[str]
    record_pins: Mapping[str, str]
    code_binding: Mapping[str, str]
    archive_pins: Mapping[str, Any]
    archive_loader: Callable[[str], Mapping[str, Mapping[str, torch.Tensor]]]

    def archive(self, tag: str) -> Mapping[str, Mapping[str, torch.Tensor]]:
        return self.archive_loader(tag)


def authenticate_105(runner: Runner, root: Path, state105: Mapping[str, Any]) -> list[str]:
    """105's ledgers whose sorted keys' sha256 is not an accounting or ledger digest in 105's committed records (none, when
    every ledger authenticates; design §7 step 1)."""
    digests: set[str] = set()

    def walk(value: Any, accounting: bool) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key == "sha256" and accounting and isinstance(item, str):
                    digests.add(item)
                if key == "ledgers" and isinstance(item, Mapping):
                    digests.update(digest for digest in item.values() if isinstance(digest, str))
                walk(item, accounting or key in ("accounting", "ledgers"))
        elif isinstance(value, list):
            for item in value:
                walk(item, accounting)

    for name in ("reproduction", "discovery", "confirm"):
        walk(runner.committed(root / EXP105 / run105.FILES[name], f"105's {run105.FILES[name]}"), False)
    return sorted(name for name, keys in state105.get("ledgers", {}).items() if ledger_digest(keys) not in digests)


def production_external(runner: Runner) -> External:
    """103's records (pinned), 102's 160M contract (pinned), 105's runner's guards and G7 sources, and 103's confirm archive."""
    root = Path(runner.root)
    records = {}
    for name, filename in RECORDS_103.items():
        path = root / EXP103 / filename
        records[name] = runner.committed(path, f"103's {filename}")
        if rc.file_sha256(path) != PINS_103[name]:
            raise PhaseError(f"103's {filename} is not the pinned file")
    contract102 = runner.committed(root / EXP102 / CONTRACT_102, f"102's {CONTRACT_102}")
    if rc.file_sha256(root / EXP102 / CONTRACT_102) != PIN_102_CONTRACT:
        raise PhaseError(f"102's {CONTRACT_102} is not the pinned file")
    recorded = records["discovery"]["code_sha256"]
    differing = sorted(path for path, digest in module_digests(list(recorded)).items() if recorded[path] != digest)
    if differing:
        raise PhaseError(f"files 103's discovery record binds have changed: {differing}")
    found = {"p70": records["md2"]["models"]["p70"]["chain"]["read_set"], "p160": records["md2"]["models"]["p160"]["chain"]["read_set"],
             "p410": records["discovery"]["md2"]["chain"]["read_set"]}
    for tag, heads in READ_SETS.items():
        if canonical_heads(found[tag] or ()) != canonical_heads(heads):
            raise PhaseError(f"{tag}: the read set is not 103's committed read ({found[tag]})")
    tolerances = {"p70": float(rt.TOLERANCES_70M["G5_output"]), "p160": float(contract102["record"]["tolerances"]["G5_output"]),
                  "p410": float(records["contract"]["record"]["tolerances"]["G5_output"])}
    c3 = {int(entry["number"]): run103.frame_from_entry(entry) for entry in records["confirmation"]["frames"]}
    runner105 = run105.Runner(root=root)
    inputs = runner.inputs()
    authentication = runner105.ledgers_authentication()
    runner105.require_authenticated(authentication)  # 102's, 103's and 104's ledgers (105's rule)
    state105 = rd.load_results_state(root / "outputs/experiment-105/results.json")
    unauthenticated = authenticate_105(runner, root, state105)
    if unauthenticated:
        raise PhaseError(f"105's ledgers {unauthenticated} do not match 105's committed accounting digests")
    executed = runner105.g7_sequences(inputs, state105)
    guarded = runner105.guarded(c2=True, d2=True)
    texts = set(ri.FRAME_CANDIDATES) | {text for _, text in rt.NEW_CANDIDATES} | {text for _, text in run103.CANDIDATES} | \
        {text for _, text in run104.CANDIDATES} | {run105.text_of(row) for row in run105.ROWS.values()}
    adjectives = {text.rsplit(" ", 1)[1].lower() for text in texts}
    archive_pins = {tag: dict(records["confirm"]["results"][tag]["measurements"]) for tag in READ_SETS}

    def archive_loader(tag: str) -> Mapping[str, Mapping[str, torch.Tensor]]:
        entry = archive_pins[tag]
        path = root / entry["file"]
        if not path.is_file() or rc.file_sha256(path) != entry["sha256"]:
            raise PhaseError(f"103's {tag} confirm archive is missing or is not the one 103's result binds")
        return torch.load(path, weights_only=False)["contrasts"]

    record_pins = {f"103/{name}": rc.file_sha256(root / EXP103 / filename) for name, filename in RECORDS_103.items()}
    record_pins["102/contract"] = rc.file_sha256(root / EXP102 / CONTRACT_102)
    return External(READ_SETS, tolerances, c3, guarded, executed, texts, adjectives, record_pins, module_digests(list(recorded)), archive_pins, archive_loader)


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
