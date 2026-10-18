#!/usr/bin/env python3
"""Run Experiment 103 through isolated phases (design revision 5:
``docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md``).

- **``validate``** checks the pins (70M, 160M, 410M), 102's committed records and the archived measurements 103
  reuses, the 77 candidates' tokenizer eligibility, the reserve frames, the G7 sources (with 102's ledgers
  authenticated against its committed accounting) and the human check if it is committed; it writes nothing.
- **``freeze``** builds C₃ (tokenizer only) from the committed human check: the reserve frames kept in both checks, then
  the kept new candidates, in number order, each fresh under G7; ``confirmation-103.json``.
- **``contract``** runs 410M on the neutral prompts only (102's contract measure): ``contract-410m.json``.
- **``retrodict``** runs MD-2's joint rounds on 70M's and 160M's spent D (rounds 0 and 1 from 102's archives); 70M
  must give {L03.H04}, 160M {L03.H01, L07.H07, L11.H00}, and every re-measured patch must match the committed one
  within 1e-9: ``retrodiction-a<n>.json`` and, on a pass, ``md2-record.json`` (with MD-2's code digests).
- **``discover``** runs MD-2 once, blind, on 410M's D: ``discovery-410m.json``.
- **``lock``** binds every read set, comparison set, manifest and §6 rule: ``preregistration-lock.json`` and
  ``preregistration.md``.
- **``confirm``** runs every C₃ patch once: ``confirm-result.json``.
- **``report``** recomputes every score from the saved confirmation measurements and renders ``report.md``, without a
  forward pass.

Integrity (102's machinery, reused from its runner): a ledger on disk before any prompt of a round; exact-once
accounting; the guarded token sequences (C₃ and 102's C and reserve before ``confirm``); atomic, durable records and
measurements, saved after every round and re-derived bit for bit (G0); the run lock taken by every phase method.
Interruptions (design §5, revision 4): every model phase marks its run with a fresh id before its first ledger; the next
invocation withdraws a run that wrote no ledger, restores one whose record verifies and carries its id, and otherwise
records an interrupted incident under the run's own commit. Records are written before the state that clears the mark.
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
CODE_ROOT = ROOT  # the code's digests always come from this checkout, a test world's included
EXPERIMENT = "103"
EXPERIMENT_DIR = "experiments/103-multi-stage-read-discovery"
RUNNER_PATH = f"{EXPERIMENT_DIR}/run.py"
EXP102 = "experiments/102-blind-read-discovery-transfer"
RUN102_PATH = ROOT / EXP102 / "run.py"


def _load_102() -> Any:
    """102's runner as a library (its top-level helpers: the Executor, the durable writers, the run lock, the inputs);
    102 is closed, so this file is frozen at its last commit."""
    name = "experiment_102_run"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RUN102_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


run102 = _load_102()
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


class MismatchError(IncidentError):
    """A re-measured patch, a recomputed table or a retrodicted output that differs from the committed one: a code defect
    (design §4.7), counted toward the end of 103."""


DESIGN = {"path": "docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md", "revision": 5, "commit": "5a313d9"}
P410 = rt.ModelConfig("p410", ModelSpec("EleutherAI/pythia-410m-deduped", "c4fc8d586d62df497f1f9b69d66d3ca419992d3e", "cpu", "float32", False),
                      24, 16, 1024, 64)
MODELS = {"p70": rt.P70, "p160": rt.P160, "p410": P410}
MODEL_ORDER = ("p70", "p160", "p410")
SNAPSHOT_410 = {"config.json": "d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6",
                "model.safetensors": "e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae",
                "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
                "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
                "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f"}
FILES = {"human_check": "human-linguistic-check.json", "confirmation": "confirmation-103.json", "contract": "contract-410m.json",
         "md2": "md2-record.json", "discovery": "discovery-410m.json", "lock": "preregistration-lock.json",
         "preregistration": "preregistration.md", "confirm": "confirm-result.json", "report": "report.md"}
DURABLE = ("confirmation", "contract", "md2", "discovery", "lock", "confirm")
PHASES = ("validate", "freeze", "contract", "retrodict", "discover", "lock", "confirm", "report")
MODEL_PHASES = ("contract", "retrodict", "discover", "confirm")
RECORDS_102 = {"md1": "md1-record.json", "discovery": "discovery-160m.json", "confirmation": "confirmation-v1.json",
               "human_check": "human-linguistic-check.json", "diagnostic": "post-closure-2026-10-17/chain_diagnostic.json"}
ARCHIVES = {"p70": "outputs/experiment-102/measurements/retrodict-p70-a1.pt", "p160": "outputs/experiment-102/measurements/discover-p160.pt"}
RESERVE = (100, 101, 105, 107, 109, 110, 112)
RESERVE_TEXTS = {100: "Troy and Viola trained {cue} handsome", 101: "Victor and Wanda planted {cue} lovely", 105: "Colin and Daisy bought {cue} silly",
                 107: "Felix and Gemma fed {cue} tame", 109: "Henry and Irene scrubbed {cue} filthy", 110: "Isaac and Julia mended {cue} ragged",
                 112: "Keith and Linda calmed {cue} restless"}
CANDIDATES = (
    # revision 3 (53)
    (113, "Aaron and Bella stirred {cue} creamy"), (114, "Blake and Carla baked {cue} moist"), (115, "Calvin and Dora knitted {cue} coarse"),
    (116, "Damon and Eve painted {cue} grim"), (117, "Elliot and Fay wrote {cue} harsh"), (118, "Floyd and Gina packed {cue} handy"),
    (119, "Gordon and Holly repaired {cue} idle"), (120, "Hector and Inez pruned {cue} mature"), (121, "Jonah and Kate dressed {cue} naked"),
    (122, "Karl and Lucy mapped {cue} rural"), (123, "Liam and Maya comforted {cue} sad"), (124, "Marcus and Nell hired {cue} sober"),
    (125, "Nolan and Oscar climbed {cue} steep"), (126, "Polly and Perry followed {cue} strict"), (127, "Quinn and Rose answered {cue} stupid"),
    (128, "Roger and Sara noticed {cue} subtle"), (129, "Simon and Tess heard {cue} sudden"), (130, "Tyler and Uma cooked {cue} terrible"),
    (131, "Walter and Wilma removed {cue} toxic"), (132, "Xavier and Yvonne read {cue} tragic"), (133, "Zack and Zelda planted {cue} tropical"),
    (134, "Arthur and Brenda found {cue} weird"), (135, "Cecil and Diane carried {cue} awkward"), (136, "Ethan and Frida guarded {cue} sacred"),
    (137, "Gavin and Harriet questioned {cue} hostile"), (138, "Hugo and Ingrid taught {cue} gifted"), (139, "Jasper and June crossed {cue} rugged"),
    (140, "Kevin and Lorna toured {cue} humid"), (141, "Martin and Molly farmed {cue} fertile"), (142, "Nathan and Nadia packed {cue} sterile"),
    (143, "Oliver and Peggy rented {cue} vacant"), (144, "Rupert and Ruby avoided {cue} crowded"), (145, "Stuart and Stella fed {cue} pregnant"),
    (146, "Trevor and Tilly pulled {cue} stubborn"), (147, "Vernon and Vivian scolded {cue} selfish"), (148, "Warren and Winnie calmed {cue} furious"),
    (149, "Bruno and Cora wrote {cue} sincere"), (150, "Dylan and Elsa chained {cue} vicious"), (151, "Fergus and Gloria soaked {cue} dried"),
    (152, "Harvey and Iona opened {cue} canned"), (153, "Jerome and Kira toasted {cue} sliced"), (154, "Lionel and Mabel melted {cue} grated"),
    (155, "Morris and Nancy peeled {cue} boiled"), (156, "Neville and Olivia served {cue} fried"), (157, "Percy and Quinta sold {cue} roasted"),
    (158, "Reggie and Selma sliced {cue} smoked"), (159, "Spencer and Thea chopped {cue} peeled"), (160, "Terrence and Yara rented {cue} pleasant"),
    (161, "Vaughn and Zara took {cue} precise"), (162, "Wesley and Abby questioned {cue} guilty"), (163, "Clive and Delia punished {cue} cruel"),
    (164, "Edgar and Hope entertained {cue} bored"), (165, "Fabian and Jade cleaned {cue} clear"),
    # revision 4 (24): new names, verbs with inanimate objects only
    (166, "Patrick and Edwin solved {cue} tricky"), (167, "Steven and Florence polished {cue} metallic"), (168, "Whitney and Conrad bottled {cue} fiery"),
    (169, "Andrew and Dorothy rewired {cue} faulty"), (170, "Daniel and Shirley paved {cue} coastal"), (171, "Peter and Stanley mopped {cue} slippery"),
    (172, "Thomas and Edith brewed {cue} potent"), (173, "William and Harold welded {cue} curved"), (174, "David and Leonard printed {cue} vibrant"),
    (175, "Elizabeth and Sidney recycled {cue} useless"), (176, "Joseph and Timothy sanded {cue} uneven"), (177, "Michael and Wallace salvaged {cue} usable"),
    (178, "Philip and Bernard harvested {cue} organic"), (179, "Sarah and Gerald ironed {cue} sheer"), (180, "Gideon and Jeremy stored {cue} harmful"),
    (181, "Ronald and Frances sipped {cue} acidic"), (182, "Basil and Dennis scraped {cue} burnt"), (183, "Lambert and Russell wrung {cue} soaked"),
    (184, "Adrian and Joan mapped {cue} scenic"), (185, "Albert and Howard docked {cue} speedy"), (186, "Lloyd and Roland assembled {cue} robust"),
    (187, "Duncan and Byron shipped {cue} genuine"), (188, "Norman and Esther sharpened {cue} useful"), (189, "Herbert and Martha melted {cue} pure"),
)


def _reciprocal(verb: str) -> str:
    return f"reciprocal-capable verb ('{verb} one another')"


# Every advisory AI flag shown to the checker (design §3), and the round that raised it.
AI_FLAGS = {
    119: "arguable: 'idle' with 'repaired' reads oddly", 123: "reciprocal-capable verb ('comforted one another'); arguable noun reading ('the sad')",
    126: _reciprocal("followed"), 127: "arguable reciprocal reading ('answered one another')", 137: _reciprocal("questioned"),
    138: "arguable: a noun reading ('the gifted')", 144: _reciprocal("avoided"), 147: _reciprocal("scolded"),
    162: "reciprocal-capable verb ('questioned one another'); a noun reading ('the guilty')", 163: _reciprocal("punished"),
    164: _reciprocal("entertained"), 165: "arguable: an adverb or verb reading ('clean … clear')",
    121: _reciprocal("dressed"), 124: _reciprocal("hired"), 145: _reciprocal("fed"), 148: _reciprocal("calmed"),
    100: _reciprocal("trained"), 107: _reciprocal("fed"), 109: _reciprocal("scrubbed"), 112: _reciprocal("calmed"), 116: _reciprocal("painted"),
    117: _reciprocal("wrote"), 128: _reciprocal("noticed"), 129: _reciprocal("heard"), 131: _reciprocal("removed"), 132: _reciprocal("read"),
    134: _reciprocal("found"), 135: _reciprocal("carried"), 136: _reciprocal("guarded"), 139: _reciprocal("crossed"), 146: _reciprocal("pulled"),
    149: _reciprocal("wrote"), 150: _reciprocal("chained"), 151: _reciprocal("soaked"), 153: _reciprocal("toasted"), 156: _reciprocal("served"),
    157: _reciprocal("sold"), 161: _reciprocal("took"),
    179: "arguable: 'sheer' reads mostly as an intensifier ('sheer luck')", 189: "arguable: 'pure' mostly modifies mass nouns ('pure gold')",
    113: "reciprocal-capable verb ('stirred one another' to action)", 118: "reciprocal-capable verb ('packed one another' into a car)",
    125: _reciprocal("climbed"), 142: "reciprocal-capable verb ('packed one another' into a car)", 158: _reciprocal("sliced"),
}
FLAG_ROUNDS = {
    "revision 3's list, shown 2026-10-17": (119, 123, 126, 127, 137, 138, 144, 147, 162, 163, 164, 165),
    "the implementation review's N3, shown 2026-10-18": (121, 124, 145, 148),
    "the reciprocal rule applied to every row, shown 2026-10-18": (100, 107, 109, 112, 116, 117, 128, 129, 131, 132, 134, 135, 136, 139, 146,
                                                                   149, 150, 151, 153, 156, 157, 161),
    "revision 4's new candidates, shown 2026-10-18": (179, 189),
    "the AI re-check's advisory (likely and borderline), shown 2026-10-18": (113, 118, 125, 142, 158),
}
FRAME_ID_FORMAT = "coordinated-adjective-103-{number}"
N_FRAMES = 36
MATCH_TOLERANCE = 1e-9
THREADS = 4
CONTRACT_CAP = 3  # attempts that end without a contract; the third ends the 410M part (design §5, revision 4)
MISMATCH_CAP = 2  # retrodiction attempts ending in a mismatch or MD2_RETRODICTION_FAILED; the second ends 103
EXPECTED_T = {"p70": ("L03.H04",), "p160": ("L03.H01", "L07.H07", "L11.H00")}
DIAGNOSTIC_SETS = {("L03.H01",): "L3", ("L03.H01", "L07.H07"): "L3+L7", ("L03.H01", "L07.H07", "L11.H00"): "L3+L7+L11",
                   ("L03.H01", "L07.H07", "L10.H09", "L11.H00"): "chain4"}
PREDICTIONS = {"p160": {"median_rec": 0.81, "median_ins": 0.92, "median_blk": 0.70},
               "p70": {"median_rec": 0.83, "median_ins": 0.86, "median_blk": 0.80, "minimum_rec": 0.75}}
_json = run102._json
_write_atomic = run102._write_atomic
_save_durably = run102._save_durably
_remove_durably = run102._remove_durably
jsonable = run102.jsonable
normalized = run102.normalized
one_at_a_time = run102.one_at_a_time
Executor = run102.Executor


def scientific_changes(paths: Sequence[str]) -> list[str]:
    """103's scientific paths: ``src/``, this runner and 102's runner (which it imports)."""
    return sorted(path for path in paths if path.startswith("src/") or path in (RUNNER_PATH, f"{EXP102}/run.py"))


def code_digests() -> dict[str, str]:
    """The sha256 of every scientific file (``src/neural_decompiler``, this runner, 102's runner), from this checkout."""
    paths = sorted(str(path.relative_to(CODE_ROOT)) for path in (CODE_ROOT / "src/neural_decompiler").glob("*.py"))
    return {path: rc.file_sha256(CODE_ROOT / path) for path in [*paths, RUNNER_PATH, f"{EXP102}/run.py"]}


def verify_snapshot(config: rt.ModelConfig) -> dict[str, str]:
    """Every pinned snapshot file's sha256 (70M and 160M through ``rt``'s pins, 410M through 103's)."""
    if config.tag != "p410":
        return rt.verify_snapshot(config)
    root = rt.snapshot_directory(config)
    found = {}
    for name in sorted(SNAPSHOT_410):
        path = root / name
        if not path.exists():
            raise PhaseError(f"p410: the snapshot file {name} is missing from {root}")
        found[name] = rc.file_sha256(path)
    differing = sorted(name for name in SNAPSHOT_410 if found[name] != SNAPSHOT_410[name])
    if differing:
        raise PhaseError(f"p410: snapshot files differ from the pins: {differing}")
    return found


def frame_from_entry(entry: Mapping[str, Any]) -> pm.Frame:
    return pm.Frame(entry["template_id"], entry["frame_id"], tuple(entry["prefix_ids"]), tuple(entry["suffix_ids"]), dict(entry["cue_ids"]),
                    entry["text_template"], origin=entry.get("origin", "extension"))


def one_two_prompts(frame: pm.Frame) -> dict[str, pm.Prompt]:
    """A frame's ``one`` (ref) and ``two`` prompts, with 102's labels (cue ids 581 and 767)."""
    return {"ref": pm.Prompt(frame, rt.CUE_TOKENS["ref"], "ref"), "two": pm.Prompt(frame, rt.CUE_TOKENS["two"], "two")}


def all_cue_sequences(frames: Sequence[pm.Frame]) -> dict[tuple[int, ...], str]:
    """Every cue variant's token sequence of ``frames`` (ref, two, three, many), for the guards."""
    return dict(rt.prompt_sequences(frames))


def canonical(value: Any) -> str:
    return pm.canonical_json(normalized(value))


def ledger_digest(keys: Sequence[str]) -> str:
    return pm.sha256_text(pm.canonical_json(sorted(keys)))


@dataclass(frozen=True)
class Setup:
    """What a phase reads besides its records: the models, D's frames and split, C₃'s size, the behavior minimum, MD-2's
    thresholds, the precondition, the retrodiction's expected sets and the diagnostic sets (production's, or a test
    world's, which the real repository refuses)."""

    name: str
    models: Mapping[str, rt.ModelConfig]
    d_ids: tuple[str, ...]
    d_split: int
    n_frames: int
    behavior_min: int
    thresholds: Mapping[str, float]
    precondition: int
    expected_t: Mapping[str, tuple[str, ...]]
    diagnostic_sets: Mapping[tuple[str, ...], str]

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "models": {tag: config.to_json() for tag, config in self.models.items()}, "d_ids": list(self.d_ids),
                "d_split": int(self.d_split), "n_frames": int(self.n_frames), "behavior_min": int(self.behavior_min),
                "thresholds": dict(self.thresholds), "precondition": int(self.precondition),
                "expected_t": {tag: list(heads) for tag, heads in self.expected_t.items()},
                "diagnostic_sets": {"+".join(heads): name for heads, name in self.diagnostic_sets.items()}}


PRODUCTION = Setup("production", MODELS, tuple(run102.PRODUCTION.d_ids), int(run102.PRODUCTION.d_split), N_FRAMES, md1.BEHAVIOR_MIN,
                   dict(md2.THRESHOLDS), md2.PRECONDITION, EXPECTED_T, DIAGNOSTIC_SETS)


@dataclass
class Runner:
    root: Path = ROOT
    setup: Setup = PRODUCTION
    model_loader: Callable[[ModelSpec], Any] = load_model
    tokenizer_loader: Callable[[ModelSpec], Any] = run102._load_tokenizer
    inputs_loader: Callable[[Path, Callable[[Path], bool]], Any] | None = None
    raw_prompt_builder: Callable[[Any], Mapping[str, pm.Prompt]] = rt.raw_prompts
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
        if Path(self.root).resolve() == ROOT.resolve():  # every knob but the log is the production one (implementation review, S7)
            injected = ["setup"] if self.setup is not PRODUCTION else []
            injected += [name for name, value, default in (
                ("model_loader", self.model_loader, load_model), ("tokenizer_loader", self.tokenizer_loader, run102._load_tokenizer),
                ("raw_prompt_builder", self.raw_prompt_builder, rt.raw_prompts), ("snapshot_verifier", self.snapshot_verifier, verify_snapshot),
                ("weights_loader", self.weights_loader, pm.Weights.from_model), ("tracked", self.tracked, run102._git_tracked),
                ("clean", self.clean, run102._git_clean), ("head", self.head, run102._git_head),
                ("changed_paths", self.changed_paths, run102._git_changed_paths), ("uncommitted", self.uncommitted, run102._git_uncommitted),
                ("versions", self.versions, collect_versions)) if value != default]
            if self.inputs_loader is not None:
                injected.append("inputs_loader")
            if injected:
                raise PhaseError(f"a test world's {injected} may never run against the real repository")

    @property
    def production(self) -> bool:
        return self.setup is PRODUCTION

    # -- paths and records ----------------------------------------------------

    @property
    def experiment_dir(self) -> Path:
        return Path(self.root) / EXPERIMENT_DIR

    @property
    def output_dir(self) -> Path:
        return Path(self.root) / "outputs/experiment-103"

    @property
    def state_path(self) -> Path:
        return self.output_dir / "results.json"

    def file(self, name: str) -> Path:
        return self.experiment_dir / FILES[name]

    def attempt_file(self, attempt: int) -> Path:
        return self.experiment_dir / f"retrodiction-a{int(attempt)}.json"

    def file102(self, name: str) -> Path:
        return Path(self.root) / EXP102 / RECORDS_102[name]

    def committed(self, path: Path, what: str) -> dict[str, Any]:
        if not path.exists() or not self.tracked(path) or not self.clean(path):
            raise PhaseError(f"{what} must be committed, unchanged, before this phase")
        payload = _json(path)
        if "content_sha256" in payload and payload["content_sha256"] != rc.content_digest(payload):
            raise PhaseError(f"{what}'s content digest does not verify")
        return payload

    def write_file(self, name: str | None, payload: dict[str, Any], *, path: Path | None = None) -> Path:
        encoded = ri.encode_nonfinite(jsonable(payload))
        encoded["content_sha256"] = rc.content_digest(encoded)
        target = path if path is not None else self.file(str(name))
        _write_atomic(target, pm.canonical_json(encoded) + "\n")
        return target

    @staticmethod
    def _verified(path: Path) -> dict[str, Any] | None:
        """A record that exists, parses and whose content digest verifies; otherwise ``None``."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(payload, dict) or payload.get("content_sha256") != rc.content_digest(payload):
            return None
        return payload

    def setup_record(self) -> dict[str, Any]:
        return rc.json_safe(jsonable(self.setup.to_json()))

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                state = rd.load_results_state(self.state_path)
            except (json.JSONDecodeError, UnicodeDecodeError, rd.PhaseError) as error:
                raise PhaseError(f"{self.state_path.name} is unreadable or does not verify ({error}); restore it — a phase never starts afresh") from error
            if pm.canonical_json(state.get("setup")) != pm.canonical_json(self.setup_record()):
                raise PhaseError("the results state was written under another setup")
            return state
        records = [name for name in DURABLE if self.file(name).exists()]
        if records:
            raise PhaseError(f"the results state is missing while 103's records exist ({records}); a phase never starts afresh")
        return {"experiment": EXPERIMENT, "setup": self.setup_record(), "phases": {}, "ledgers": {}, "raw_frames": {}}

    def write_state(self, state: Mapping[str, Any]) -> str:
        payload = {key: value for key, value in rc.json_safe(jsonable(dict(state))).items() if key != "state_sha256"}
        digest = pm.sha256_text(pm.canonical_json(payload))
        _write_atomic(self.state_path, pm.canonical_json({**payload, "state_sha256": digest}) + "\n")
        return digest

    def write_ledger(self, state: dict[str, Any], name: str, keys: Sequence[str]) -> None:
        """A ledger on disk before any prompt of a round runs (exact-once accounting by name)."""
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

    def require_review(self, review: str, since: str) -> None:
        """A re-run's review: a committed, unchanged file, committed after ``since`` (the last attempt's commit)."""
        path = Path(review)
        if path.is_absolute():
            try:
                path = path.resolve().relative_to(Path(self.root).resolve())
            except ValueError as error:
                raise PhaseError("the re-run's review must be inside the repository") from error
        full = Path(self.root) / path
        if not full.exists() or not self.tracked(full) or not self.clean(full):
            raise PhaseError("the re-run's review file must be committed")
        changed = self.changed_paths(since)
        if changed is None or path.as_posix() not in changed:
            raise PhaseError("the re-run's review must be committed after the last attempt")

    def provenance(self) -> dict[str, Any]:
        return {"experiment": EXPERIMENT, "protocol_commit": self.head(), "versions": dict(self.versions()), "design": dict(DESIGN),
                "scope": md2.SCOPE, "setup_name": self.setup.name, "at": pm.utc_now()}

    def inputs(self) -> Any:
        loader = self.inputs_loader or run102.load_production_inputs
        inputs = loader(Path(self.root), self.tracked)
        if tuple(frame.frame_id for frame in inputs.d_frames) != tuple(self.setup.d_ids):
            raise PhaseError(f"D's frames are not the setup's {len(self.setup.d_ids)} in pool order")
        return inputs

    def check_runtime(self, inputs: Any, config: rt.ModelConfig) -> dict[str, Any]:
        """The runtime and versions of 020's explore, as 101 and 102 checked (a refusal otherwise); only a test world may
        lack the reference."""
        info = validate_runtime(config.spec)
        runtime = {"device": info.device, "backend": info.backend, "dtype": info.dtype_name, "deterministic_algorithms": config.spec.deterministic_algorithms,
                   "torch_num_threads": int(torch.get_num_threads())}
        reference = inputs.runtime_reference
        if reference is None:
            if self.production:
                raise PhaseError("the production inputs carry no runtime reference")
            return runtime
        recorded = {key: value for key, value in reference["runtime"].items() if key not in ("seed", "control_seed")}
        if runtime != recorded:
            raise PhaseError(f"the runtime {runtime} differs from the reference {recorded}")
        if dict(self.versions()) != dict(reference["versions"]):
            raise PhaseError(f"the dependency versions {dict(self.versions())} differ from the reference {dict(reference['versions'])}")
        return runtime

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

    # -- run marks and recovery (design §5, revision 4) -------------------------------

    def _begin(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> str:
        """Mark a model phase as running before its first ledger, with a fresh run id and the run's own commit."""
        run_id = uuid.uuid4().hex
        state["phases"].setdefault(phase, {})["running"] = {**dict(info), "commit": self.head(), "at": pm.utc_now(), "run": run_id}
        self.write_state(state)
        return run_id

    @staticmethod
    def _end(state: dict[str, Any], phase: str) -> None:
        state["phases"].get(phase, {}).pop("running", None)

    @staticmethod
    def _ran(state: Mapping[str, Any], phase: str, info: Mapping[str, Any]) -> bool:
        """Whether a run wrote its first ledger (before it, nothing ran: a withdrawal, not an incident)."""
        names = list(state["ledgers"])
        if phase == "contract":
            return f"contract|p410|a{info.get('attempt')}" in names
        if phase == "retrodict":
            return any(name.startswith((f"retrodict|p70|a{info.get('attempt')}|", f"retrodict|p160|a{info.get('attempt')}|")) for name in names)
        return any(name.startswith(f"{phase}|") for name in names)

    def _withdraw(self, state: dict[str, Any], phase: str) -> None:
        block = state["phases"].get(phase, {})
        block.pop("running", None)
        if phase in ("discover", "confirm") or not block:
            state["phases"].pop(phase, None)
        self.write_state(state)

    @staticmethod
    def _interrupted(phase: str, info: Mapping[str, Any]) -> dict[str, Any]:
        return {"phase": phase, "type": "IncidentError", "message": f"interrupted: the {phase} run that started at {info.get('at')} never recorded an outcome",
                "at": pm.utc_now(), "commit": info.get("commit"), "interrupted": True, "run": info.get("run"),
                **{key: info[key] for key in ("attempt",) if key in info}}

    def _recover(self, state: dict[str, Any]) -> None:
        """Settle every model phase whose run died after its mark: withdrawn without a ledger; otherwise restored from a
        verified record carrying its id, or recorded as an interrupted incident."""
        for phase in MODEL_PHASES:
            info = state["phases"].get(phase, {}).get("running")
            if not info:
                continue
            if not self._ran(state, phase, info):
                self._withdraw(state, phase)
                continue
            getattr(self, f"_recover_{phase}")(state, state["phases"][phase], info)
            state["phases"][phase].pop("running", None)
            self.write_state(state)

    def _recover_contract(self, state: dict[str, Any], block: dict[str, Any], info: Mapping[str, Any]) -> None:
        attempts = list(block.get("attempts", []))
        record = self._verified(self.file("contract"))
        if record is not None and record.get("run") == info.get("run"):
            block["attempts"] = attempts + [{"attempt": info["attempt"], "kind": info.get("kind"), "commit": info["commit"], "outcome": "held",
                                             "run": info["run"]}]
            block["status"] = "complete"
            return
        entry = self._interrupted("contract", info)
        block["attempts"] = attempts + [{"attempt": info["attempt"], "kind": info.get("kind"), "commit": info["commit"], "outcome": "interrupted",
                                         "run": info["run"]}]
        block["incidents"] = list(block.get("incidents", [])) + [entry]
        block["status"] = "incident"
        self._maybe_end_410(state, block)

    def _recover_retrodict(self, state: dict[str, Any], block: dict[str, Any], info: Mapping[str, Any]) -> None:
        """A retrodiction is restored only from its attempt file (written after its MD-2 record on a pass); any other
        interrupted run is recorded as interrupted, and an MD-2 record it left is removed."""
        attempts = list(block.get("attempts", []))
        written = self._verified(self.attempt_file(info["attempt"]))
        if written is not None and written.get("run") == info.get("run"):
            restorable = written["outcome"] != "passed" or (self._verified(self.file("md2")) or {}).get("run") == info.get("run")
            if restorable:
                block["attempts"] = attempts + [self._attempt_summary(written)]
                block["status"] = self._retrodict_status(block["attempts"])
                return
        candidate = self._verified(self.file("md2"))
        if self.file("md2").exists() and (candidate is None or candidate.get("run") == info.get("run")):
            _remove_durably(self.file("md2"))
        entry = self._interrupted("retrodict", info)
        summary = {key: info[key] for key in ("attempt", "kind", "version", "thresholds", "review", "commit") if key in info}
        self.write_file(None, {"experiment": EXPERIMENT, "kind": "a retrodiction attempt", **summary, "outcome": "interrupted", "incident": entry,
                               "run": info["run"]}, path=self.attempt_file(info["attempt"]))
        block["attempts"] = attempts + [{**summary, "outcome": "interrupted", "run": info["run"]}]
        block["incidents"] = list(block.get("incidents", [])) + [entry]
        block["status"] = self._retrodict_status(block["attempts"])

    def _recover_discover(self, state: dict[str, Any], block: dict[str, Any], info: Mapping[str, Any]) -> None:
        record = self._verified(self.file("discovery"))
        if record is not None and record.get("run") == info.get("run"):
            block.update({"status": record["status"], "stop": record.get("stop"), "run": info["run"]})
            if record["status"] == "incident":
                block["incidents"] = list(record.get("incidents", []))
            return
        entry = self._interrupted("discover", info)
        self._write_discovery_incident(state, dict(info.get("base", {})), [entry], info["run"])
        block.update({"status": "incident", "incidents": [entry], "run": info["run"]})

    def _recover_confirm(self, state: dict[str, Any], block: dict[str, Any], info: Mapping[str, Any]) -> None:
        record = self._verified(self.file("confirm"))
        if record is not None and record.get("run") == info.get("run"):
            block["status"] = "complete"
            return
        lock, discovery = self._verified(self.file("lock")), self._verified(self.file("discovery"))
        if lock is None or discovery is None:
            raise PhaseError("an interrupted confirm cannot be settled: the lock or the discovery record does not verify")
        models = dict(block.get("models", {}))
        for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
            if models.get(tag, {}).get("status") != "complete":
                models[tag] = {"status": "incident", "message": f"interrupted: the confirm run that started at {info.get('at')} never completed {tag}'s runs"}
        block["models"] = models
        self._write_confirm_result(lock, discovery, models, dict(info.get("base", {})), info["run"])
        block["status"] = "complete"

    def record_incident(self, state: dict[str, Any], phase: str, error: BaseException, **extra: Any) -> int:
        block = state["phases"].setdefault(phase, {})
        run = (block.get("running") or {}).get("run")
        entry = {"phase": phase, "type": type(error).__name__, "message": str(error) or type(error).__name__, "at": pm.utc_now(), "commit": self.head(),
                 **({"run": run} if run else {}), **extra}
        block["incidents"] = list(block.get("incidents", [])) + [entry]
        if block.get("status") != "ended":  # the 410M part's end, or 103's, is never undone by a later incident
            block["status"] = "incident"
        block.pop("running", None)
        self.write_state(state)
        self.log(f"INCIDENT ({phase}): {entry['message']}")
        return 2

    # -- the frames and the guards ----------------------------------------------

    def tokenizer(self) -> Any:
        return self.tokenizer_loader(rt.P70.spec)  # byte-identical for 70M, 160M and 410M (authorization record)

    def candidate_frames(self, tokenizer: Any, inputs: Any) -> tuple[list[dict[str, Any]], dict[int, pm.Frame]]:
        """The 77 new candidates through 101's eligibility rules, continuing 102's taken map; every earlier candidate's
        adjective, and every D frame's, excluded."""
        exclusions = inputs.exclusions
        ids025 = frozenset(ids[0] for word in exclusions.candidate_words_025 if len(ids := pm._encode(tokenizer, " " + word)) == 1)
        taken: dict[int, int] = {}
        for number, text in [*enumerate(ri.FRAME_CANDIDATES, start=1), *rt.NEW_CANDIDATES]:
            entry, _ = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, ids025, taken)
            if entry["eligible"]:
                taken[int(entry["adjective_id"])] = number
        earlier_texts = set(ri.FRAME_CANDIDATES) | {text for _, text in rt.NEW_CANDIDATES}
        earlier_adjectives = {text.rsplit(" ", 1)[1].lower() for text in earlier_texts}
        d_adjective_ids = {int(frame.suffix_ids[0]) for frame in inputs.d_frames}
        statuses, frames = [], {}
        for number, text in CANDIDATES:
            entry, frame = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, ids025, taken)
            reasons = list(entry["reasons"])
            if text in earlier_texts:
                reasons.append("the text equals an earlier candidate's")
            if text.rsplit(" ", 1)[1].lower() in earlier_adjectives:
                reasons.append("the adjective is an earlier candidate's")
            if frame is not None and int(frame.suffix_ids[0]) in d_adjective_ids:
                reasons.append("the adjective is a D frame's")
            eligible = not reasons
            statuses.append({"number": number, "text": text, "eligible": eligible, "reasons": reasons, "ai_flag": AI_FLAGS.get(number, "")})
            if eligible and frame is not None:
                taken[int(entry["adjective_id"])] = number
                frames[number] = pm.Frame(frame.template_id, FRAME_ID_FORMAT.format(number=number), frame.prefix_ids, frame.suffix_ids,
                                          dict(frame.cue_ids), frame.text_template, origin="extension")
        return statuses, frames

    def reserve_frames(self) -> dict[int, pm.Frame]:
        payload = self.committed(self.file102("confirmation"), "102's confirmation-v1.json")
        by_number = {int(entry["number"]): frame_from_entry(entry) for entry in payload["reserve"]}
        missing = [number for number in RESERVE if number not in by_number]
        if missing:
            raise PhaseError(f"102's reserve lacks {missing}")
        differing = [number for number in RESERVE if self.production and by_number[number].text_template != RESERVE_TEXTS[number]]
        if differing:
            raise PhaseError(f"102's reserve frames {differing} are not the texts the human check showed")
        return {number: by_number[number] for number in RESERVE}

    def guarded_102(self) -> dict[tuple[int, ...], str]:
        """102's C and reserve frames, by token sequence: guarded everywhere except where 103 chose a reserve frame for
        C₃ (then only in ``confirm``)."""
        payload = _json(self.file102("confirmation"))
        out = {sequence: f"102 reserve {name}" for sequence, name in all_cue_sequences([frame_from_entry(e) for e in payload["reserve"]]).items()}
        out.update({sequence: f"102 C {name}" for sequence, name in all_cue_sequences([frame_from_entry(e) for e in payload["frames"]]).items()})
        return out

    def state_102(self) -> dict[str, Any]:
        return rd.load_results_state(Path(self.root) / "outputs/experiment-102/results.json")

    def g7_sequences(self, inputs: Any, state: Mapping[str, Any] | None = None, *, exclude: Sequence[str] = ()) -> set[tuple[int, ...]]:
        """Every token sequence executed before (design §3): the earlier ledgers (005–025, 101) through the frame sources;
        every 102 ledger (D, C, the raw contract prompts); 103's own ledgers (with ``state``) except those whose names start
        with a prefix in ``exclude``. 102's post-closure diagnostic ran D's sequences only."""
        payload = _json(self.file102("confirmation"))
        frames_by_id = dict(inputs.frames_by_id)
        state102 = self.state_102()
        frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state102.get("raw_frames", {}).items()})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in payload["frames"]})
        executed: set[tuple[int, ...]] = set()
        for name, keys in inputs.executed.items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"ledger {name}")
        for name, keys in state102.get("ledgers", {}).items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"102 ledger {name}")
        if state is not None:
            frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state.get("raw_frames", {}).items()})
            if self.file("confirmation").exists():
                frames_by_id.update({frame.frame_id: frame for frame in self.c3_frames(require_committed=False)})
            for name, keys in state.get("ledgers", {}).items():
                if not any(name.startswith(prefix) for prefix in exclude):
                    executed |= rt.executed_sequences(keys, frames_by_id, what=f"103 ledger {name}")
        return executed

    def ledgers_102_authentication(self) -> dict[str, list[str]]:
        """102's ledgers whose sorted keys' sha256 is an accounting digest in 102's committed records (N2); the others are
        listed as unauthenticated (102's raw contract ledger records no accounting)."""
        digests: set[str] = set()

        def walk(value: Any, accounting: bool) -> None:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    if key == "sha256" and accounting and isinstance(item, str):
                        digests.add(item)
                    walk(item, accounting or key == "accounting")
            elif isinstance(value, list):
                for item in value:
                    walk(item, accounting)

        for path in sorted((Path(self.root) / EXP102).rglob("*.json")):
            if self.tracked(path) and self.clean(path):
                walk(_json(path), False)
        out: dict[str, list[str]] = {"authenticated": [], "unauthenticated": []}
        for name, keys in sorted(self.state_102().get("ledgers", {}).items()):
            out["authenticated" if ledger_digest(keys) in digests else "unauthenticated"].append(name)
        return out

    def c3_frames(self, *, require_committed: bool = True) -> list[pm.Frame]:
        payload = self.committed(self.file("confirmation"), FILES["confirmation"]) if require_committed else _json(self.file("confirmation"))
        return [frame_from_entry(entry) for entry in payload["frames"]]

    def check_c3(self, frames: Sequence[pm.Frame], error: type[Exception] = PhaseError) -> None:
        """C₃'s structure (N5): the setup's count of distinct frames, ``p_t = p_c + 1``, the cue ids 581 and 767."""
        ids = [frame.frame_id for frame in frames]
        if len(ids) != self.setup.n_frames or len(set(ids)) != len(ids):
            raise error(f"C₃ must hold {self.setup.n_frames} distinct frames, not {len(set(ids))} of {len(ids)}")
        for frame in frames:
            if frame.p_t != frame.p_c + 1 or dict(frame.cue_ids) != {"sg": rt.REF[1], "pl": rt.PLURAL[1]}:
                raise error(f"{frame.frame_id}: not a coordinated one/two frame with p_t = p_c + 1")

    def guarded(self, *, c3: bool = True) -> dict[tuple[int, ...], str]:
        """The sequences a phase may never run: 102's C and reserve always (except C₃'s reserve frames in ``confirm``),
        and C₃ before ``confirm``."""
        out = self.guarded_102()
        if self.file("confirmation").exists():
            c3_sequences = all_cue_sequences(self.c3_frames(require_committed=False))
            if c3:
                out.update({sequence: f"C3 {name}" for sequence, name in c3_sequences.items()})
            else:
                for sequence in c3_sequences:
                    out.pop(sequence, None)
        return out

    # -- validate ---------------------------------------------------------------

    def validate(self) -> int:
        inputs = self.inputs()
        for config in self.setup.models.values():
            self.snapshot_verifier(config)
        md1_record = self.committed(self.file102("md1"), "102's md1-record.json")
        discovery = self.committed(self.file102("discovery"), "102's discovery-160m.json")
        for tag, section in (("p70", md1_record["retrodiction"]["md1"]), ("p160", discovery["md1"])):
            path = Path(self.root) / ARCHIVES[tag]
            if not path.exists() or rc.file_sha256(path) != section["measurements"]["sha256"]:
                raise PhaseError(f"{tag}: the archived measurements are missing or are not the committed record's ({path})")
        self.committed(self.file102("diagnostic"), "102's post-closure chain_diagnostic.json")
        statuses, _ = self.candidate_frames(self.tokenizer(), inputs)
        reserve = self.reserve_frames()
        executed = self.g7_sequences(inputs)
        authentication = self.ledgers_102_authentication()
        check = ""
        if self.file("human_check").exists():
            path = self.file("human_check")
            decisions = self.validate_human_check(_json(path))
            committed = "committed" if self.tracked(path) and self.clean(path) else "NOT committed"
            check = (f"; the human check ({committed}): {sum(1 for d in decisions.values() if d == 'keep')} kept, "
                     f"{sum(1 for d in decisions.values() if d == 'flag')} flagged")
        self.log(f"pins verified ({', '.join(self.setup.models)}); 102's records and archives verified; candidates eligible "
                 f"{sum(s['eligible'] for s in statuses)}/{len(CANDIDATES)}; reserve frames {sorted(reserve)}; G7: {len(executed)} executed sequences; "
                 f"102's ledgers authenticated {len(authentication['authenticated'])}, unauthenticated {authentication['unauthenticated']}{check}")
        return 0

    # -- freeze -----------------------------------------------------------------

    @staticmethod
    def validate_human_check(record: Mapping[str, Any]) -> dict[int, str]:
        if record.get("experiment") != EXPERIMENT or record.get("kind") != "human linguistic check":
            raise PhaseError("not Experiment 103's human linguistic check")
        if not str(record.get("checker", "")).strip() or not str(record.get("date", "")).strip():
            raise PhaseError("the human check names no checker or no date")
        decisions = record.get("decisions", {})
        texts = {**RESERVE_TEXTS, **dict(CANDIDATES)}
        if {int(key) for key in decisions} != set(texts):
            raise PhaseError(f"the human check must cover exactly the {len(RESERVE)} reserve frames and the {len(CANDIDATES)} candidates")
        out = {}
        for key, entry in decisions.items():
            if entry.get("decision") not in ("keep", "flag"):
                raise PhaseError(f"row {key}: the decision must be keep or flag")
            if entry["decision"] == "flag" and not str(entry.get("reason", "")).strip():
                raise PhaseError(f"row {key}: a flag needs a reason")
            if "text" in entry and entry["text"] != texts[int(key)]:
                raise PhaseError(f"row {key}: the checked text is not the runner's")
            out[int(key)] = entry["decision"]
        return out

    @staticmethod
    def select_c3(decisions: Mapping[int, str], kept102: set[int], candidates: Mapping[int, pm.Frame], reserve: Mapping[int, pm.Frame],
                  executed: set[tuple[int, ...]], n_frames: int) -> tuple[list[tuple[int, pm.Frame]], dict[int, str]]:
        """Design §3's fill rule: the reserve frames kept in both checks and fresh under G7, in number order; then the
        kept, eligible, fresh candidates in number order, until C₃ holds ``n_frames``."""
        chosen: list[tuple[int, pm.Frame]] = []
        rejected: dict[int, str] = {}
        for number in RESERVE:
            fresh = not (set(rt.prompt_sequences([reserve[number]])) & executed)
            if number in kept102 and decisions[number] == "keep" and fresh:
                chosen.append((number, reserve[number]))
            else:
                rejected[number] = "not kept in both checks" if fresh else "not fresh (G7)"
        for number, _ in CANDIDATES:
            if len(chosen) == n_frames:
                break
            if number not in candidates:
                rejected[number] = "not eligible"
                continue
            if decisions[number] != "keep":
                rejected[number] = "flagged in the human check"
                continue
            if set(rt.prompt_sequences([candidates[number]])) & executed:
                rejected[number] = "not fresh (G7)"
                continue
            chosen.append((number, candidates[number]))
        return chosen, rejected

    @one_at_a_time
    def freeze(self) -> int:
        if self.file("confirmation").exists():
            raise PhaseError(f"{FILES['confirmation']} already exists; the freeze never overwrites it")
        self.require_committed_code()
        state = self.load_state()
        if [phase for phase in state["phases"] if phase != "freeze"]:
            raise PhaseError("C₃ is never replaced after the freeze: later phases exist")
        check = self.committed(self.file("human_check"), FILES["human_check"])
        decisions = self.validate_human_check(check)
        check102 = self.committed(self.file102("human_check"), "102's human check")
        kept102 = {int(key) for key, entry in check102["decisions"].items() if entry["decision"] == "keep"}
        inputs = self.inputs()
        statuses, candidates = self.candidate_frames(self.tokenizer(), inputs)
        reserve = self.reserve_frames()
        executed = self.g7_sequences(inputs, state)
        authentication = self.ledgers_102_authentication()
        chosen, rejected = self.select_c3(decisions, kept102, candidates, reserve, executed, self.setup.n_frames)
        if len(chosen) < self.setup.n_frames:
            self.log(f"freeze shortfall: {len(chosen)} selectable frames of the {self.setup.n_frames} C₃ needs; nothing was written")
            return 3
        frames = [frame for _, frame in chosen]
        self.check_c3(frames)
        payload = {"kind": "Experiment 103's confirmation frames C₃, frozen from the tokenizer, the text rules and the committed human checks alone; no model output",
                   "selected": [number for number, _ in chosen], "frames": [{**frame.to_dict(), "number": number} for number, frame in chosen],
                   "candidates": statuses, "rejected": {str(key): value for key, value in rejected.items()}, "ai_flag_rounds": {k: list(v) for k, v in FLAG_ROUNDS.items()},
                   "human_check_sha256": rc.file_sha256(self.file("human_check")), "human_check_102_sha256": rc.file_sha256(self.file102("human_check")),
                   "g7_executed_sequences": len(executed), "ledgers_102": authentication, **self.provenance()}
        written = self.write_file("confirmation", payload)
        state["confirmation_sha256"] = rc.file_sha256(written)
        state["phases"]["freeze"] = {"status": "complete", "commit": payload["protocol_commit"], "confirmation_sha256": state["confirmation_sha256"]}
        self.write_state(state)
        self.log(f"froze C₃: {len(chosen)} frames ({[number for number, _ in chosen]}); wrote {written.name} for review and commit")
        return 0

    def require_frozen(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """C₃ is the file the freeze recorded (never replaced)."""
        payload = self.committed(self.file("confirmation"), FILES["confirmation"])
        if state.get("confirmation_sha256") != rc.file_sha256(self.file("confirmation")):
            raise PhaseError("the confirmation file is not the one the freeze wrote")
        return payload

    # -- contract ---------------------------------------------------------------

    @one_at_a_time
    def contract(self, *, fix_review: str | None = None) -> int:
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        self.require_frozen(state)
        if "discover" in state["phases"] or self.file("discovery").exists():
            raise PhaseError("the contract may not re-run once discover has started or the 410M part has ended")
        block = state["phases"].get("contract", {})
        attempts = list(block.get("attempts", []))
        if block.get("status") == "complete":
            path = self.file("contract")
            if not (path.exists() and self.tracked(path) and self.clean(path)):
                raise PhaseError("the written 410M contract awaits its review and commit")
            changed = self.changed_paths(str(_json(path).get("protocol_commit", "")))
            if changed is not None and not scientific_changes(changed):
                raise PhaseError("the committed 410M contract stands: no scientific path changed since its commit")
            kind = "rebind"
        elif attempts:
            last = attempts[-1]
            if fix_review is None:
                raise PhaseError("a contract re-run after a stop, an incident or an interruption names --fix-review")
            self.require_review(fix_review, last["commit"])
            if last["outcome"] != "interrupted":
                changed = self.changed_paths(last["commit"])
                if changed is None or not scientific_changes(changed):
                    raise PhaseError("a contract re-run after a stop or an incident needs a committed fix since that attempt")
            kind = "fix"
        else:
            kind = "first"
        inputs = self.inputs()
        config = self.setup.models["p410"]
        prompts = dict(self.raw_prompt_builder(self.tokenizer()))
        run_prompts = {name: prompts[name] for name in prompts if name.startswith(("neutral-", "l0-"))}
        forbidden = {**self.guarded(), **{sequence: f"D {name}" for sequence, name in rt.prompt_sequences(inputs.d_frames).items()}}
        for name, prompt in run_prompts.items():
            if tuple(prompt.token_ids) in forbidden:
                raise PhaseError(f"the contract prompt {name} is a guarded prompt")
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        attempt = len(attempts) + 1
        state["raw_frames"].update({prompt.frame.frame_id: prompt.frame.to_dict() for prompt in run_prompts.values()})
        run_id = self._begin(state, "contract", {"attempt": attempt, "kind": kind, "review": fix_review})
        try:
            self.write_ledger(state, f"contract|p410|a{attempt}", sorted({cr.tagged_key(prompt, "CONTRACT") for prompt in run_prompts.values()}))
        except PhaseError:
            self._withdraw(state, "contract")
            raise
        block = state["phases"]["contract"]
        provenance = {**self.provenance(), "runtime": runtime}
        summary = {"attempt": attempt, "kind": kind, "commit": provenance["protocol_commit"], "review": fix_review, "run": run_id}
        try:
            record = rt.contract_measure(model, config, run_prompts, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - after the ledger, an incident (an interruption included)
            outcome = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "incident"
            block["attempts"] = attempts + [{**summary, "outcome": outcome}]
            self._maybe_end_410(state, block)
            return self.record_incident(state, "contract", error, attempt=attempt)
        if record["stops"]:
            block["attempts"] = attempts + [{**summary, "outcome": "stopped", "stops": record["stops"]}]
            block["status"] = "stopped"
            block["record"] = rc.json_safe(jsonable(record))
            self._maybe_end_410(state, block)
            self._end(state, "contract")
            self.write_state(state)
            self.log(f"the 410M contract stopped for review: {record['stops']}; nothing was written")
            return 3
        written = self.write_file("contract", {"kind": "the 410M contract: neutral prompts and the L0 pair only", "model": config.to_json(), "record": record,
                                               "raw_prompts": {name: list(prompt.token_ids) for name, prompt in run_prompts.items()}, **provenance,
                                               "attempt": attempt, "run": run_id})  # the record first, then the state
        block["attempts"] = attempts + [{**summary, "outcome": "held"}]
        block["status"] = "complete"
        self._end(state, "contract")
        self.write_state(state)
        self.log(f"the 410M contract held; tolerances {record['tolerances']}; wrote {written.name} for review and commit")
        return 0

    def _maybe_end_410(self, state: dict[str, Any], block: dict[str, Any]) -> None:
        """The third contract attempt that ends without a contract ends the 410M part (design §5, revision 4): an incident
        discovery record (written before the state), so the 410M answer is row 1 and H3 and H4 go on."""
        failed = [attempt for attempt in block.get("attempts", []) if attempt["outcome"] != "held"]
        if len(failed) < CONTRACT_CAP or self.file("discovery").exists():
            return
        entry = {"phase": "contract", "type": "IncidentError", "message": f"the 410M contract did not hold in {CONTRACT_CAP} attempts", "at": pm.utc_now(),
                 "attempts": failed}
        self.write_file("discovery", {"kind": "the 410M discovery record: the 410M part ended before discover", "status": "incident", "stop": None,
                                      "incidents": [entry], **self.provenance(), "protocol_commit": failed[-1].get("commit") or self.head()})
        block["status"] = "ended"
        block["ended"] = entry["message"]
        self.log(f"the 410M part has ended ({entry['message']}); the 410M answer is NOT_EVALUABLE_INCIDENT; H3 and H4 go on")

    # -- MD-1's tables (102's `_md1_tables` and `_dla`, ported) -------------------

    @staticmethod
    def tables(saved: Mapping[str, Any], ids: Sequence[str], d1: Sequence[str], frame_of: Mapping[str, pm.Frame], n_layers: int,
               n_heads: int, behavior_min: int = md1.BEHAVIOR_MIN) -> dict[str, Any]:
        """Shifts, behavior, the profiles, the attention medians (D1) and the singletons (D1) from saved measurements
        (102's ``_md1_tables``)."""
        c = {f: {tag: float(value.mean()) for tag, value in saved["contrasts"][f].items()} for f in ids}
        ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
        shift = {f: {tag: value - c[f][ref_tag] for tag, value in c[f].items()} for f in ids}
        full = {f: md1.full_shift(shift, f) for f in ids}
        behavior = md1.behavior(full, ids, minimum=behavior_min)
        out: dict[str, Any] = {"c": c, "shift": shift, "full": full, "behavior": behavior}
        if not any(tag.startswith(f"MD1|{md1.ROUND_SCAN}|") for tag in shift[ids[0]]):
            return out
        profiles = md1.profiles(shift, ids, n_layers)
        attention_by_frame: dict[str, dict[str, float]] = {}
        for f in ids:
            frame = frame_of[f]
            attention_by_frame[f] = {}
            for layer in range(n_layers):
                rows = [saved["plain"][f][cue]["slices"][f"ATTN_PATTERN.L{layer}@{frame.p_t}"].double().squeeze(0).squeeze(1) for cue in ("ref", "two")]
                for h in range(n_heads):
                    attention_by_frame[f][md1.head_label(layer, h)] = 0.5 * float(rows[0][h, frame.p_c] + rows[1][h, frame.p_c])
        heads = md1.all_heads(n_layers, n_heads)
        out.update({"profiles": profiles, "attention": md1.head_medians(attention_by_frame, full, d1),
                    "singleton_d1": md1.head_recoveries(shift, d1, heads)})
        return out

    @staticmethod
    def dla(saved: Mapping[str, Any], d1: Sequence[str], frame_of: Mapping[str, pm.Frame], heads: Sequence[str], weights: pm.Weights,
            nouns: rd.NounSet, scorable: Sequence[int], full: Mapping[str, float], n_layers: int) -> dict[str, float | None]:
        """Each head's D1 median DLA, signed toward the shift (102's ``_dla``, computation 5)."""
        u_bar = nouns.dw[list(scorable)].double().mean(dim=0)
        gamma = weights.ln_final_w.double().reshape(-1)
        per_frame: dict[str, dict[str, float]] = {}
        for f in d1:
            frame = frame_of[f]
            sigma = run102.layer_norm_scale(saved["plain"][f]["ref"]["slices"][f"RESID_POST.L{n_layers - 1}@{frame.p_t}"], weights.eps)
            per_frame[f] = {}
            for label in heads:
                change = (saved["plain"][f]["two"]["slices"][f"{label}@{frame.p_t}"].double()
                          - saved["plain"][f]["ref"]["slices"][f"{label}@{frame.p_t}"].double()).reshape(-1)
                per_frame[f][label] = md1.signed_by_shift(float((gamma * rt.centre(change)) @ u_bar) / sigma, full[f])
        return md1.head_medians(per_frame, full, d1)

    # -- MD-2: the joint plan, the analysis and the rounds -------------------------

    def joint_plan(self, tables: Mapping[str, Any], config: rt.ModelConfig) -> dict[str, Any]:
        """The stage records (first and second pass), the first pass's greedy sets, the second pass's, and MD-1's 2- and
        3-head prefixes on the largest stage (design §4.3–4.5), from the tables alone."""
        th = self.setup.thresholds
        r_c = tables["profiles"]["r_c"]
        common = dict(floor=float(th["stage_floor"]), attention_min=float(th["attention_min"]), coverage=float(th["coverage"]),
                      per_stage=int(th["heads_per_stage"]))
        records = md2.stage_records(r_c, config.n_layers, tables["attention"], tables["singleton_d1"], config.n_heads, **common)
        filled = md2.stage_records(r_c, config.n_layers, tables["attention"], tables["singleton_d1"], config.n_heads, **common, fill=True)
        caps = dict(max_stages=int(th["max_stages"]), max_heads=int(th["max_heads"]))
        first = md2.greedy_sets(records, **caps)
        second = [heads for heads in md2.greedy_sets(filled, **caps) if heads not in first]
        prefixes: list[tuple[int, tuple[str, ...]]] = []
        if records:
            layer = int(records[0]["layer"])
            for k in (2, 3):
                prefix = md2.md1_prefix(layer, k, tables["attention"], tables["singleton_d1"], config.n_heads, float(th["attention_min"]))
                if prefix is not None:
                    prefixes.append((k, prefix))
        return {"records": records, "filled": filled, "first": first, "second": second, "md1_prefixes": prefixes, "caps": caps}

    @staticmethod
    def joint_detail(kind: str, heads: Sequence[str]) -> str:
        return {"J1": "", "J2": "P2:", "JM": "MD1P:"}[kind] + "+".join(heads)

    @staticmethod
    def joint_per_frame(saved: Mapping[str, Any], detail: str, ids: Sequence[str], tables: Mapping[str, Any]) -> dict[str, float] | None:
        """A measured joint set's per-frame recovery (its install and block shifts against the frame's ``ref`` ``c̄``), or
        ``None`` if it was not measured."""
        joint = saved.get("joint", {})
        tags = {direction: md1.tag(md1.ROUND_JOINT, "JOINT", detail, direction) for direction in (md1.INSTALL, md1.BLOCK)}
        if not ids or any(tags[md1.INSTALL] not in joint.get(f, {}) for f in ids):
            return None
        ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
        out = {}
        for f in ids:
            ref = tables["c"][f][ref_tag]
            out[f] = md1.recovery(float(joint[f][tags[md1.INSTALL]].mean()) - ref, float(joint[f][tags[md1.BLOCK]].mean()) - ref, tables["full"][f])
        return out

    def analyse(self, saved: Mapping[str, Any], *, config: rt.ModelConfig, frames: Sequence[pm.Frame], weights: pm.Weights, nouns: rd.NounSet,
                scorable: Sequence[int]) -> dict[str, Any]:
        """Every number of MD-2's record from saved measurements and the weights alone (G0): behavior, the profiles, the
        tables, the stages, the greedy curve, MD-1's prefixes, the decision, the robustness map and, for a found read, its
        comparison sets and confirmation arms."""
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, d2 = md1.split_d(ids, self.setup.d_split)
        n_layers, n_heads = config.n_layers, config.n_heads
        th = self.setup.thresholds
        tables = self.tables(saved, ids, d1, frame_of, n_layers, n_heads, self.setup.behavior_min)
        record: dict[str, Any] = {"behavior": tables["behavior"], "full_shift": tables["full"]}
        if not tables["behavior"]["passes"]:
            record["chain"] = md2.Chain(md2.STOP_BEHAVIOR, None, None, {"behavior": tables["behavior"]}).to_json()
            return record
        if "profiles" not in tables:
            raise IncidentError("round 1 is missing from the saved measurements")
        dla = self.dla(saved, d1, frame_of, md1.all_heads(n_layers, n_heads), weights, nouns, scorable, tables["full"], n_layers)
        r_c = tables["profiles"]["r_c"]
        record.update({"profiles": tables["profiles"], "attention": tables["attention"], "singleton_d1": tables["singleton_d1"], "dla": dla,
                       "drops": md2.drops(r_c, n_layers)})
        if record["drops"] is None:
            record["chain"] = md2.Chain(md2.STOP_PROFILE, None, None, {"r_c": [r_c.get(layer) for layer in range(n_layers)]}).to_json()
            return record
        plan = self.joint_plan(tables, config)
        measured: dict[tuple[str, ...], dict[str, float]] = {}
        curve = []
        for kind, sets in (("J1", plan["first"]), ("J2", plan["second"])):
            for heads in sets:
                values = self.joint_per_frame(saved, self.joint_detail(kind, heads), ids, tables)
                if values is None:
                    continue
                measured[heads] = values
                curve.append({"set": list(heads), "pass": 1 if kind == "J1" else 2, "joint_d1": md1.median_over(values, tables["full"], d1),
                              "joint_d2": md1.median_over(values, tables["full"], d2)})
        joint_d1 = {heads: md1.median_over(values, tables["full"], d1) for heads, values in measured.items()}
        joint_d2 = {heads: md1.median_over(values, tables["full"], d2) for heads, values in measured.items()}
        prefixes = []
        for k, prefix in plan["md1_prefixes"]:
            values = self.joint_per_frame(saved, self.joint_detail("JM", prefix), ids, tables)
            entry = {"k": k, "layer": md1.label_parts(prefix[0])[0], "set": list(prefix), "measured": values is not None}
            if values is not None:
                entry.update({"joint_d1": md1.median_over(values, tables["full"], d1), "joint_d2": md1.median_over(values, tables["full"], d2),
                              "per_frame": values})
            prefixes.append(entry)
        chain = md2.decide(behavior_record=tables["behavior"], r_c=r_c, n_layers=n_layers, records=plan["records"], joint_d1=joint_d1, joint_d2=joint_d2,
                           filled=plan["filled"], threshold_d1=float(th["joint_d1"]), threshold_d2=float(th["joint_d2"]), **plan["caps"])
        mapped_d1 = dict(joint_d1)
        mapped_d2 = dict(joint_d2)
        for entry in prefixes:
            if entry["measured"]:
                key = tuple(sorted(entry["set"], key=md1.label_parts))
                mapped_d1.setdefault(key, entry["joint_d1"])
                mapped_d2.setdefault(key, entry["joint_d2"])
        record.update({"stages": plan["records"], "filled": plan["filled"], "first_pass": [list(h) for h in plan["first"]],
                       "second_pass": [list(h) for h in plan["second"] if h in measured], "greedy_curve": curve, "md1_prefixes": prefixes,
                       "per_frame": {"+".join(heads): values for heads, values in measured.items()}, "chain": chain.to_json(),
                       "robustness": md2.robustness_map(behavior_record=tables["behavior"], r_c=r_c, n_layers=n_layers, attention=tables["attention"],
                                                        singleton_d1=tables["singleton_d1"], n_heads=n_heads, joint_d1=mapped_d1, joint_d2=mapped_d2)})
        if chain.found:
            stage_of = {label: (record_["layer"], record_["delta"]) for record_ in (*plan["records"], *plan["filled"]) if record_["skipped"] is None
                        for label in record_["heads"]}
            layers = sorted({stage_of[label] for label in chain.read_set}, key=lambda item: (-item[1], item[0]))
            sets = md2.comparison_sets(chain.read_set, layers, attention=tables["attention"], singleton_d1=tables["singleton_d1"], dla=dla, n_heads=n_heads)
            record["comparison_sets"] = sets
            record["stage_layers"] = [list(item) for item in layers]
            if len(layers) == 1:
                record["md1_accepts_layer"] = md2.md1_accepts(r_c, n_layers, layers[0][0])
            record["arms"] = self.arms(sets, [layer for layer, _ in layers], tables["attention"], tables["singleton_d1"], n_heads)
        return record

    @staticmethod
    def arms(sets: Mapping[str, Any], layers: Sequence[int], attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None],
             n_heads: int) -> dict[str, list[str]]:
        """Every head set confirm patches for one model (design §6.3, §6.6): T; the 10 random sets; the baselines that do
        not coincide; for a multi-stage T, each leave-one-stage-out set; MD-1's own 3-head prefix on B-1L's layer (or a
        single-stage T's layer) when that layer has 3 candidates; all heads of T's layers."""
        t = list(sets["T"])
        out: dict[str, list[str]] = {"T": t}
        for index, heads in enumerate(sets["random"]):
            out[f"R{index}"] = list(heads)
        for name, heads in sets["baselines"].items():
            if not sets["coincides"][name]:
                out[name] = list(heads)
        if len(layers) >= 2:
            for layer in layers:
                out[f"LOO-L{layer:02d}"] = [label for label in t if md1.label_parts(label)[0] != layer]
        prefix_layer = sets["one_layer"] if len(layers) >= 2 else layers[0]
        prefix = md2.md1_prefix(int(prefix_layer), 3, attention, singleton_d1, n_heads)
        if prefix is not None:
            out["MD1-3"] = sorted(prefix, key=md1.label_parts)
        out["ALL-LAYERS"] = [label for layer in sorted(set(layers)) for label in md1.heads_of_layer(layer, n_heads)]
        return out

    def run_joint(self, state: dict[str, Any], ledger: str, kind: str, sets: Sequence[tuple[str, ...]], *, saved: dict[str, Any],
                  frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]], model: Any, config: rt.ModelConfig,
                  forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int], persist: Callable[[], None]) -> None:
        """One joint round: install (on ``one``, from ``two``'s captured head results) and block (on ``two``, from ``one``'s)
        every head of each set at ``p_t``, on every frame (MD-1's joint patch); each run's contrast is saved, then the
        file."""
        specs = []
        for frame in frames:
            for heads in sets:
                for direction in (md1.INSTALL, md1.BLOCK):
                    spec = md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two",
                                         md1.tag(md1.ROUND_JOINT, "JOINT", self.joint_detail(kind, heads), direction), tuple((label, "p_t") for label in heads))
                    specs.append((frame, heads, direction, spec, prompts[frame.frame_id][spec.prompt]))
        ex = self.executor(state, ledger, [cr.tagged_key(prompt, spec.tag) for *_, spec, prompt in specs], model=model, config=config,
                           forbidden=forbidden, nouns=nouns, scorable=scorable)
        for frame, heads, direction, spec, prompt in specs:
            source = "two" if direction == md1.INSTALL else "ref"
            replacements = {(label, frame.p_t): saved["plain"][frame.frame_id][source]["slices"][f"{label}@{frame.p_t}"].clone() for label in heads}
            run = ex.patch(prompt, spec, replacements=replacements)
            saved["joint"].setdefault(frame.frame_id, {})[spec.tag] = ex.contrasts(run)
        saved["accounting"][ledger] = ex.finish()
        persist()

    def md2_rounds(self, state: dict[str, Any], prefix: str, *, model: Any, config: rt.ModelConfig, frames: Sequence[pm.Frame],
                   prompts: Mapping[str, Mapping[str, pm.Prompt]], saved: dict[str, Any], measure01: bool, tolerances: Mapping[str, float] | None,
                   forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int], weights: pm.Weights,
                   persist: Callable[[], None]) -> None:
        """MD-2's rounds (design §4.6): with ``measure01``, round 0 (the plain runs) and round 1 (the profiles and the D1
        singletons, with G3 and the L0 check); then the first pass's joint round, the second pass's only if the first
        finds no ``j*`` on D1, and MD-1's prefixes. Every round's ledger is written first and the measurements are saved
        after it."""
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, _ = md1.split_d(ids, self.setup.d_split)
        n_layers, n_heads = config.n_layers, config.n_heads
        common = dict(saved=saved, frames=frames, prompts=prompts, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable,
                      persist=persist)
        if measure01:
            specs0 = md1.round0_specs(ids)
            ex = self.executor(state, f"{prefix}|R0", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs0], model=model, config=config,
                               forbidden=forbidden, nouns=nouns, scorable=scorable)
            for spec in specs0:
                prompt = prompts[spec.frame_id][spec.prompt]
                frame = frame_of[spec.frame_id]
                # the patches' sources capture what MD-2 reads; three and many (for the report) one site, so that every plain run takes the
                # same hooked forward as 102's round 0 (a capture is passive: it never changes a logit)
                sites = (rt.plain_capture_sites(frame, n_layers=n_layers, n_heads=n_heads, layer=None, all_patterns=True)
                         if spec.prompt in ("ref", "two") else [(f"RESID_POST.L{n_layers - 1}", frame.p_t)])
                run = ex.patch(prompt, spec, capture_sites=sites)
                entry = {"slices": {key: value.clone() for key, value in run.slices.items()}}
                if spec.prompt in ("ref", "two"):  # the L0 check's sources (the other prompts' logits are not needed)
                    entry["logits"] = run.logits.clone()
                saved["plain"][spec.frame_id][spec.prompt] = entry
                saved["contrasts"][spec.frame_id][spec.tag] = ex.contrasts(run)
                saved["logits_digests"][cr.tagged_key(prompt, spec.tag)] = rc.tensor_digest(run.logits.double())
            saved["accounting"][f"{prefix}|R0"] = ex.finish()
            persist()
            tables = self.tables(saved, ids, d1, frame_of, n_layers, n_heads, self.setup.behavior_min)
            if not tables["behavior"]["passes"]:
                return
            d1_set = set(d1)
            specs1 = [spec for spec in md1.round1_specs(ids, d1, n_layers, n_heads)
                      if md1.parse_tag(spec.tag)["kind"] in ("PROFc", "PROFt") or (md1.parse_tag(spec.tag)["kind"] == "HEAD" and spec.frame_id in d1_set)]
            ex = self.executor(state, f"{prefix}|R1", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs1], model=model, config=config,
                               forbidden=forbidden, nouns=nouns, scorable=scorable)
            for spec in specs1:
                frame = frame_of[spec.frame_id]
                parsed = md1.parse_tag(spec.tag)
                source = "two" if parsed["direction"] == md1.INSTALL else "ref"
                replacements = {}
                for key, position in spec.sites:
                    index = frame.p_c if position == "p_c" else frame.p_t
                    replacements[(key, index)] = saved["plain"][spec.frame_id][source]["slices"][f"{key}@{index}"].clone()
                site = next(iter(replacements))
                capture: list[tuple[str, int]] = []
                if parsed["kind"] in ("PROFc", "PROFt"):
                    layer = int(site[0].rsplit("L", 1)[1])
                    capture = [site, (f"RESID_POST.L{layer}", site[1]), (f"L{layer:02d}.MLP", site[1])]
                    capture += [(md1.head_label(layer, h), site[1]) for h in range(n_heads)]
                prompt = prompts[spec.frame_id][spec.prompt]
                run = ex.patch(prompt, spec, replacements=replacements, capture_sites=capture)
                saved["contrasts"][spec.frame_id][spec.tag] = ex.contrasts(run)
                saved["logits_digests"][cr.tagged_key(prompt, spec.tag)] = rc.tensor_digest(run.logits.double())
                if parsed["kind"] in ("PROFc", "PROFt"):
                    value = rt.g3_value(run, run102._SiteOnly(site), weights, n_heads=n_heads)
                    saved["g3"][cr.tagged_key(prompt, spec.tag)] = value
                    if value is not None and tolerances is not None and value > tolerances["G3"]:
                        raise IncidentError(f"G3: {spec.tag} in {spec.frame_id}: {value:.3g} > {tolerances['G3']:.3g}")
                    if parsed["kind"] == "PROFc" and parsed["detail"] == "L00" and not torch.equal(run.logits, saved["plain"][spec.frame_id][source]["logits"]):
                        raise IncidentError(f"G0: the L0 patch at p_c does not reproduce the {source} prompt in {spec.frame_id} bit for bit")
            saved["accounting"][f"{prefix}|R1"] = ex.finish()
            persist()
        tables = self.tables(saved, ids, d1, frame_of, n_layers, n_heads, self.setup.behavior_min)
        if not tables["behavior"]["passes"] or "profiles" not in tables or md2.drops(tables["profiles"]["r_c"], n_layers) is None:
            return
        plan = self.joint_plan(tables, config)
        if plan["first"]:
            self.run_joint(state, f"{prefix}|J1", "J1", plan["first"], **common)
            joint_d1 = {}
            for heads in plan["first"]:
                values = self.joint_per_frame(saved, self.joint_detail("J1", heads), ids, tables)
                joint_d1[heads] = md1.median_over(values, tables["full"], d1)
            if md2._first_reaching(plan["first"], joint_d1, float(self.setup.thresholds["joint_d1"])) is None and plan["second"]:
                self.run_joint(state, f"{prefix}|J2", "J2", plan["second"], **common)
        if plan["md1_prefixes"]:
            self.run_joint(state, f"{prefix}|JM", "JM", [prefix_ for _, prefix_ in plan["md1_prefixes"]], **common)

    # -- retrodict --------------------------------------------------------------

    @staticmethod
    def _attempt_summary(written: Mapping[str, Any]) -> dict[str, Any]:
        return {key: written[key] for key in ("attempt", "kind", "version", "thresholds", "review", "commit", "outcome", "run") if key in written}

    @staticmethod
    def _retrodict_status(attempts: Sequence[Mapping[str, Any]]) -> str:
        mismatches = sum(1 for attempt in attempts if attempt["outcome"] in ("mismatch", "MD2_RETRODICTION_FAILED"))
        if mismatches >= MISMATCH_CAP:
            return "ended"
        last = attempts[-1]["outcome"]
        return {"passed": "passed", "MD2_RETRODICTION_FAILED": "failed"}.get(last, "incident")

    def retrodict_kind(self, block: Mapping[str, Any], defect_review: str | None) -> str:
        """Design §5 (revision 4): the first attempt, or a reviewed re-run before ``discover``; after a mismatch, another
        incident, a failure or a pass, a committed scientific fix since that attempt as well; MD-2's version and thresholds
        never change; a second mismatch or failure ends 103."""
        attempts = list(block.get("attempts", []))
        if not attempts:
            return "first"
        if block.get("status") == "ended" or self._retrodict_status(attempts) == "ended":  # counted from the attempts (re-check N-1)
            raise PhaseError("103 has ended: a second retrodiction mismatch or failure (design §4.7); no 410M answer")
        last = attempts[-1]
        if defect_review is None:
            raise PhaseError("a retrodiction re-run names --defect-review (a committed review written after the last attempt)")
        self.require_review(defect_review, last["commit"])
        if last["outcome"] != "interrupted":
            changed = self.changed_paths(last["commit"])
            if changed is None or not scientific_changes(changed):
                raise PhaseError("a retrodiction re-run after a mismatch, an incident, a failure or a pass needs a committed fix since that attempt")
        if last.get("version") != md2.VERSION or pm.canonical_json(last.get("thresholds")) != pm.canonical_json(dict(self.setup.thresholds)):
            raise PhaseError("a defect fix may not change MD-2's version or thresholds (that is a new protocol version)")
        return "defect" if last["outcome"] != "interrupted" else "after-interruption"

    @one_at_a_time
    def retrodict(self, *, defect_review: str | None = None) -> int:
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        self.require_frozen(state)
        ended_410 = state["phases"].get("contract", {}).get("status") == "ended"  # the 410M part ended: H3 and H4 still need MD-2's record
        if "discover" in state["phases"] or (self.file("discovery").exists() and not ended_410):
            raise PhaseError("the retrodiction may not re-run once discover has started")
        kind = self.retrodict_kind(state["phases"].get("retrodict", {}), defect_review)
        attempts = list(state["phases"].get("retrodict", {}).get("attempts", []))
        inputs = self.inputs()
        frames = list(inputs.d_frames)
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, _ = md1.split_d(ids, self.setup.d_split)
        prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}
        forbidden = self.guarded()
        md1_record = self.committed(self.file102("md1"), "102's md1-record.json")
        discovery102 = self.committed(self.file102("discovery"), "102's discovery-160m.json")
        diagnostic = self.committed(self.file102("diagnostic"), "102's post-closure diagnostic")["results"]
        sections = {"p70": md1_record["retrodiction"]["md1"], "p160": discovery102["md1"]}
        runtimes = {tag: self.check_runtime(inputs, self.setup.models[tag]) for tag in ("p70", "p160")}
        for tag in ("p70", "p160"):  # refusals before the mark (re-check N-9)
            self.snapshot_verifier(self.setup.models[tag])
            if rc.file_sha256(Path(self.root) / ARCHIVES[tag]) != sections[tag]["measurements"]["sha256"]:
                raise PhaseError(f"{tag}: the archive is not the committed record's")
        attempt = len(attempts) + 1
        entry = {"attempt": attempt, "kind": kind, "version": md2.VERSION, "thresholds": dict(self.setup.thresholds), "review": defect_review}
        run_id = self._begin(state, "retrodict", entry)
        provenance = self.provenance()
        entry["commit"] = provenance["protocol_commit"]
        results: dict[str, Any] = {}
        try:
            for tag in ("p70", "p160"):
                config = self.setup.models[tag]
                path = Path(self.root) / ARCHIVES[tag]
                if rc.file_sha256(path) != sections[tag]["measurements"]["sha256"]:
                    raise IncidentError(f"{tag}: the archive is not the committed record's")
                archive = torch.load(path, weights_only=False)
                tables = self.tables(archive, ids, d1, frame_of, config.n_layers, config.n_heads, self.setup.behavior_min)
                for key in ("attention", "singleton_d1"):
                    self._match_table(tag, key, tables[key], sections[tag][key])
                model = self.load(config)
                nouns, scorable = self.nouns_for(model, inputs)
                weights = self.weights_loader(model)
                dla = self.dla(archive, d1, frame_of, md1.all_heads(config.n_layers, config.n_heads), weights, nouns, scorable, tables["full"], config.n_layers)
                self._match_table(tag, "dla", dla, sections[tag]["dla"])
                saved = {"plain": archive["plain"], "contrasts": archive["contrasts"], "joint": {}, "accounting": {}}
                new_path = self.output_dir / "measurements" / f"retrodict-{tag}-a{attempt}.pt"

                def persist(saved: dict[str, Any] = saved, new_path: Path = new_path) -> None:
                    _save_durably({"joint": saved["joint"], "accounting": saved["accounting"]}, new_path)

                self.md2_rounds(state, f"retrodict|{tag}|a{attempt}", model=model, config=config, frames=frames, prompts=prompts, saved=saved,
                                measure01=False, tolerances=None, forbidden=forbidden, nouns=nouns, scorable=scorable, weights=weights, persist=persist)
                persist()
                record = self.analyse(saved, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
                reloaded = torch.load(new_path, weights_only=False)
                again = self.analyse({**saved, "joint": reloaded["joint"]}, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
                if canonical(record) != canonical(again):
                    raise IncidentError(f"G0: {tag}'s MD-2 record does not recompute from its saved measurements bit for bit")
                record["checks"] = self.match_committed(tag, record, archive, diagnostic, ids, tables)
                record["measurements"] = {"file": str(new_path.relative_to(Path(self.root))), "sha256": rc.file_sha256(new_path),
                                          "archive": {"path": ARCHIVES[tag], "sha256": sections[tag]["measurements"]["sha256"]}}
                record["accounting"] = dict(saved["accounting"])
                record["runtime"] = runtimes[tag]
                results[tag] = record
                model = weights = archive = saved = reloaded = None  # free 70M's model and archive before 160M's (re-check N-8)
                gc.collect()
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident (an interruption included)
            if not self._ran(state, "retrodict", entry) and not isinstance(error, MismatchError):
                self._withdraw(state, "retrodict")  # nothing ran; a table mismatch before a ledger is still counted (re-check S-1)
                raise
            outcome = "mismatch" if isinstance(error, MismatchError) else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "incident"
            self.write_file(None, {"experiment": EXPERIMENT, "kind": "a retrodiction attempt", **entry, "outcome": outcome,
                                   "error": f"{type(error).__name__}: {error}", **provenance, "run": run_id}, path=self.attempt_file(attempt))
            block = state["phases"]["retrodict"]
            block["attempts"] = attempts + [{**entry, "outcome": outcome, "run": run_id}]
            block["status"] = self._retrodict_status(block["attempts"])  # before the state that clears the mark (re-check N-1)
            return self.record_incident(state, "retrodict", error, attempt=attempt)
        p70 = results["p70"]["chain"]
        passed = p70["stop"] is None and tuple(p70["read_set"] or ()) == tuple(self.setup.expected_t["p70"])
        outcome = "passed" if passed else "MD2_RETRODICTION_FAILED"
        block = state["phases"]["retrodict"]
        block["attempts"] = attempts + [{**entry, "outcome": outcome, "run": run_id}]
        if passed:  # the MD-2 record first, then the attempt file, then the state (a kill in between is settled by _recover)
            self.write_file("md2", {"kind": "the MD-2 record: MD-2's code and its retrodictions on 70M and 160M (committed before discover)",
                                    "version": md2.VERSION, "thresholds": dict(self.setup.thresholds), "code_sha256": code_digests(),
                                    "archives": {tag: {"path": ARCHIVES[tag], "sha256": sections[tag]["measurements"]["sha256"]} for tag in ARCHIVES},
                                    "inputs_sha256": run102.inputs_digest(inputs), "confirmation_sha256": rc.file_sha256(self.file("confirmation")),
                                    "models": results, "status": "passed", "attempt": attempt, "attempts": block["attempts"], **provenance,
                                    "setup": self.setup_record(), "run": run_id})
        self.write_file(None, {"experiment": EXPERIMENT, "kind": "a retrodiction attempt", **entry, "outcome": outcome,
                               "summary": {tag: {"chain": results[tag]["chain"], "checks": results[tag]["checks"]} for tag in results}, **provenance,
                               "run": run_id}, path=self.attempt_file(attempt))
        block["status"] = self._retrodict_status(block["attempts"])
        self._end(state, "retrodict")
        self.write_state(state)
        if not passed:
            self.log(f"MD2_RETRODICTION_FAILED: 70M's MD-2 read is {p70['stop'] or p70['read_set']}, not {list(self.setup.expected_t['p70'])}; "
                     "103 ends unless a reviewed defect fix explains it (design §5)")
            return 3
        self.log(f"the retrodiction passed: T70 {results['p70']['chain']['read_set']}, T160 {results['p160']['chain']['read_set']}; wrote "
                 f"{FILES['md2']}; THE MD-2 RECORD IS COMMITTED (after an AI integrity review) before discover")
        return 0

    @staticmethod
    def _match_table(tag: str, key: str, found: Mapping[str, Any], committed: Mapping[str, Any]) -> None:
        if set(found) != set(committed):
            raise MismatchError(f"{tag}: the recomputed {key} table has other heads than the committed one")
        for label, value in committed.items():
            a, b = found[label], value
            if (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > MATCH_TOLERANCE):
                raise MismatchError(f"{tag}: the recomputed {key} of {label} ({a}) does not match the committed record ({b})")

    def match_committed(self, tag: str, record: Mapping[str, Any], archive: Mapping[str, Any], diagnostic: Mapping[str, Any], ids: Sequence[str],
                        tables: Mapping[str, Any]) -> dict[str, Any]:
        """Design §4.7 (N-d; revision 4, S3): the output must be the predicted set; the re-measured joints repeat committed
        patches and must match within 1e-9 — 70M's predicted set against its committed singleton, 160M's four sets
        against the post-closure diagnostic (all required), MD-1's prefixes against 102's round 2 where 102 measured them;
        otherwise a mismatch (a code defect)."""
        chain = record["chain"]
        found = tuple(chain["read_set"] or ())
        if tag != "p70" and (chain["stop"] is not None or found != tuple(self.setup.expected_t[tag])):
            raise MismatchError(f"{tag}: MD-2 returned {chain['stop'] or list(found)}, not the predicted {list(self.setup.expected_t[tag])} (a code defect)")
        per_frame = record.get("per_frame", {})
        checks: dict[str, Any] = {"joints": {}, "md1_prefixes": {}}
        ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
        if tag == "p70":
            first = [tuple(heads) for heads in record.get("first_pass", [])]
            if not first:
                raise MismatchError("p70: MD-2 measured no greedy set")
            for heads in first[:1]:  # 70M's T_1 (design §4.7)
                key = "+".join(heads)
                if key not in per_frame:
                    raise MismatchError(f"p70: T_1 = {key} was not measured")
                if len(heads) > 1:
                    checks["joints"][key] = "no committed counterpart (T_1 has more than one head)"
                    continue
                if len(heads) == 1:
                    label = heads[0]
                    tags = {direction: md1.tag(md1.ROUND_SCAN, "HEAD", label, direction) for direction in (md1.INSTALL, md1.BLOCK)}
                    compared = [f for f in ids if tags[md1.INSTALL] in tables["c"][f] and tags[md1.BLOCK] in tables["c"][f]]
                    d1, _ = md1.split_d(ids, self.setup.d_split)
                    if not set(d1) <= set(compared):
                        raise MismatchError(f"p70: the committed singleton of {label} is missing on D1 frames")
                    for f in compared:
                        c = tables["c"][f]
                        singleton = md1.recovery(c[tags[md1.INSTALL]] - c[ref_tag], c[tags[md1.BLOCK]] - c[ref_tag], tables["full"][f])
                        if abs(per_frame[key][f] - singleton) > MATCH_TOLERANCE:
                            raise MismatchError(f"p70: the joint of {key} in {f} does not match its committed singleton")
                    checks["joints"][key] = f"matched the committed singleton on {len(compared)} of {len(ids)} frames"
        else:
            for heads, name in self.setup.diagnostic_sets.items():
                key = "+".join(heads)
                if key not in per_frame:
                    raise MismatchError(f"{tag}: the diagnostic set {key} was not measured")
                for f, value in diagnostic[name]["per_frame"].items():
                    if abs(per_frame[key][f] - float(value)) > MATCH_TOLERANCE:
                        raise MismatchError(f"{tag}: the joint of {key} in {f} does not match the post-closure diagnostic")
                checks["joints"][key] = f"matched the post-closure diagnostic's {name} on every frame"
        for entry in record.get("md1_prefixes", []):
            detail = "+".join(entry["set"])
            tags = {direction: md1.tag(md1.ROUND_JOINT, "JOINT", detail, direction) for direction in (md1.INSTALL, md1.BLOCK)}
            if not entry["measured"] or any(tags[md1.INSTALL] not in archive["contrasts"][f] for f in ids):
                checks["md1_prefixes"][detail] = "no archived counterpart"
                continue
            for f in ids:
                c = tables["c"][f]
                committed_value = md1.recovery(c[tags[md1.INSTALL]] - c[ref_tag], c[tags[md1.BLOCK]] - c[ref_tag], tables["full"][f])
                if abs(entry["per_frame"][f] - committed_value) > MATCH_TOLERANCE:
                    raise MismatchError(f"{tag}: MD-1's prefix {detail} in {f} does not match 102's round 2")
            checks["md1_prefixes"][detail] = "matched 102's round 2 on every frame"
        return checks

    # -- discover ---------------------------------------------------------------

    @one_at_a_time
    def discover(self) -> int:
        contract = self.committed(self.file("contract"), FILES["contract"])
        md2_record = self.committed(self.file("md2"), FILES["md2"])
        self.require_committed_code()
        self.require_unchanged_since(md2_record, FILES["md2"])
        self.require_unchanged_since(contract, FILES["contract"])
        if md2_record["status"] != "passed":
            raise PhaseError("the MD-2 record is not a passed retrodiction")
        if md2_record["version"] != md2.VERSION or pm.canonical_json(md2_record["thresholds"]) != pm.canonical_json(dict(self.setup.thresholds)):
            raise PhaseError("MD-2's version or thresholds differ from the committed MD-2 record")
        if md2_record["code_sha256"] != code_digests():
            raise PhaseError("the scientific code differs from the MD-2 record's code digests")
        state = self.load_state()
        self._recover(state)
        self.require_frozen(state)
        if "discover" in state["phases"] or self.file("discovery").exists():
            raise PhaseError("the 410M discovery runs once and is never re-run")
        retro = state["phases"].get("retrodict", {})
        attempts = retro.get("attempts", [])
        if retro.get("status") != "passed" or not attempts or md2_record["attempt"] != attempts[-1]["attempt"] or md2_record.get("run") != attempts[-1].get("run"):
            raise PhaseError("the committed MD-2 record is not the last retrodiction attempt's pass")
        if state["phases"].get("contract", {}).get("status") != "complete" or contract.get("run") != state["phases"]["contract"]["attempts"][-1].get("run"):
            raise PhaseError("the committed contract is not the last contract attempt's")
        inputs = self.inputs()
        if md2_record["inputs_sha256"] != run102.inputs_digest(inputs):
            raise PhaseError("D's frames, labels or nouns differ from the MD-2 record's (inputs_sha256)")
        config = self.setup.models["p410"]
        frames = list(inputs.d_frames)
        prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}
        d_sequences = set(rt.prompt_sequences(frames))
        for name, keys in state["ledgers"].items():
            if "|p410|" in name and rt.executed_sequences(keys, {**inputs.frames_by_id, **{k: frame_from_entry(v) for k, v in state["raw_frames"].items()}},
                                                         what=name) & d_sequences:
                raise PhaseError(f"a 410M D prompt is already in the 103 ledger {name}")
        forbidden = self.guarded()
        tolerances = dict(contract["record"]["tolerances"])
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        weights = self.weights_loader(model)
        prefix = f"discover|{config.tag}"
        base = {"kind": "the 410M discovery record (blind)", "contract_sha256": rc.file_sha256(self.file("contract")),
                "md2_record_sha256": rc.file_sha256(self.file("md2")), "confirmation_sha256": rc.file_sha256(self.file("confirmation")),
                "inputs_sha256": run102.inputs_digest(inputs), "code_sha256": code_digests(), "tolerances": tolerances, "runtime": runtime,
                **self.provenance(), "setup": self.setup_record()}
        ids = [frame.frame_id for frame in frames]
        saved: dict[str, Any] = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {},
                                 "dla_inputs": {"u_bar": nouns.dw[list(scorable)].double().mean(dim=0), "gamma": weights.ln_final_w.double().reshape(-1),
                                                "eps": float(weights.eps)}}  # an integrity review recomputes DLA without the weights (re-check N-13)
        path = self.output_dir / "measurements" / f"discover-{config.tag}.pt"

        def persist() -> None:
            _save_durably(saved, path)

        run_id = self._begin(state, "discover", {"base": base})  # every step before the mark is a refusal that writes nothing
        try:
            self.md2_rounds(state, prefix, model=model, config=config, frames=frames, prompts=prompts, saved=saved, measure01=True, tolerances=tolerances,
                            forbidden=forbidden, nouns=nouns, scorable=scorable, weights=weights, persist=persist)
            persist()
            record = self.analyse(saved, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
            again = self.analyse(torch.load(path, weights_only=False), config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
            if canonical(record) != canonical(again):
                raise IncidentError("G0: the discovery does not recompute from its saved measurements bit for bit")
            g3 = [value for value in saved["g3"].values() if value is not None]
            record.update({"measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                           "ledgers": {name: ledger_digest(keys) for name, keys in state["ledgers"].items() if name.startswith(prefix)},
                           "accounting": dict(saved["accounting"]), "g3_max": max(g3) if g3 else None})
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident; 410M is NOT_EVALUABLE_INCIDENT
            if not self._ran(state, "discover", {}):
                self._withdraw(state, "discover")
                raise
            entry = {"phase": "discover", "type": type(error).__name__, "message": str(error) or type(error).__name__, "at": pm.utc_now(),
                     "commit": base["protocol_commit"], "run": run_id}
            self._write_discovery_incident(state, base, [entry], run_id)  # the record first, then the state
            block = state["phases"]["discover"]
            block.update({"status": "incident", "incidents": [entry], "run": run_id})
            block.pop("running", None)
            self.write_state(state)
            self.log(f"INCIDENT (discover): {entry['message']}; the 410M answer is NOT_EVALUABLE_INCIDENT")
            return 2
        chain = record["chain"]
        status = "result" if chain["stop"] is None else "stop"
        written = self.write_file("discovery", {**base, "status": status, "stop": chain["stop"], "md2": record, "run": run_id})  # the record first
        state["phases"]["discover"].update({"status": status, "stop": chain["stop"], "run": run_id})
        self._end(state, "discover")
        self.write_state(state)
        self.log(f"the 410M discovery: {status} ({chain['stop'] or chain['read_set']}); wrote {written.name}; an integrity review follows")
        return 0

    def _write_discovery_incident(self, state: Mapping[str, Any], base: Mapping[str, Any], incidents: Sequence[Mapping[str, Any]], run: str | None) -> None:
        ledgers = {name: ledger_digest(keys) for name, keys in state["ledgers"].items() if name.startswith("discover|")}
        self.write_file("discovery", {**dict(base), "status": "incident", "stop": None, "incidents": list(incidents), "ledgers": ledgers, "run": run})

    def check_bindings(self, state: Mapping[str, Any], inputs: Any, md2_record: Mapping[str, Any], discovery: Mapping[str, Any]) -> None:
        """The records' cross-bindings (re-check S-3), in ``lock`` and in confirm's preflight: the MD-2 record is the last
        retrodiction attempt's pass, under the frozen C₃ and the current inputs; a discovery record that ``discover``
        wrote names the committed MD-2 record, contract, C₃ and inputs, and the state's run (the end of the 410M part writes
        none of these)."""
        frozen = state.get("confirmation_sha256")
        retro = state["phases"].get("retrodict", {})
        attempts = retro.get("attempts", [])
        if retro.get("status") != "passed" or not attempts or md2_record.get("attempt") != attempts[-1]["attempt"] or md2_record.get("run") != attempts[-1].get("run"):
            raise PhaseError("the MD-2 record is not the last retrodiction attempt's pass")
        digest = run102.inputs_digest(inputs)
        if md2_record.get("confirmation_sha256") != frozen or md2_record.get("inputs_sha256") != digest:
            raise PhaseError("the MD-2 record names another C₃ or other inputs")
        if "md2_record_sha256" in discovery:
            expected = {"md2_record_sha256": rc.file_sha256(self.file("md2")), "contract_sha256": rc.file_sha256(self.file("contract")),
                        "confirmation_sha256": frozen, "inputs_sha256": digest}
            differing = sorted(key for key, value in expected.items() if discovery.get(key) != value)
            if differing:
                raise PhaseError(f"the discovery record's bindings differ from the files: {differing}")
            if discovery.get("run") != state["phases"].get("discover", {}).get("run"):
                raise PhaseError("the discovery record is not the state's discover run")

    # -- lock -------------------------------------------------------------------

    def lock_models(self, confirmation: Mapping[str, Any], md2_record: Mapping[str, Any], discovery: Mapping[str, Any]) -> dict[str, Any]:
        """Every locked model, from the committed records alone (so ``confirm`` re-derives the lock; N5): its read set,
        stage layers, comparison sets, arms and manifest."""
        frames = [frame_from_entry(entry) for entry in confirmation["frames"]]
        sources = {"p70": md2_record["models"]["p70"], "p160": md2_record["models"]["p160"]}
        if discovery["status"] == "result":
            sources["p410"] = discovery["md2"]
        models: dict[str, Any] = {}
        for tag, outcome in sources.items():
            if outcome["chain"]["stop"] is not None:
                continue
            arms = outcome["arms"]
            manifest = sorted({key for frame in frames for key in self.arm_keys(frame, arms)})
            models[tag] = {"read_set": outcome["chain"]["read_set"], "stage_layers": outcome["stage_layers"], "comparison_sets": outcome["comparison_sets"],
                           "arms": arms, "md1_accepts_layer": outcome.get("md1_accepts_layer"), "manifest": manifest,
                           "manifest_sha256": pm.sha256_text(pm.canonical_json(manifest))}
        return models

    @one_at_a_time
    def lock(self) -> int:
        state = self.load_state()
        self._recover(state)  # a killed discover is settled before its record is required (verification V-7)
        confirmation = self.committed(self.file("confirmation"), FILES["confirmation"])
        md2_record = self.committed(self.file("md2"), FILES["md2"])
        discovery = self.committed(self.file("discovery"), FILES["discovery"])
        self.require_committed_code()
        self.require_unchanged_since(md2_record, FILES["md2"])
        self.require_frozen(state)
        if self.file("lock").exists() and self.tracked(self.file("lock")):
            raise PhaseError("the lock is committed; it is never rewritten")
        if state["phases"].get("retrodict", {}).get("status") != "passed":
            raise PhaseError("the lock needs a passed retrodiction")
        if discovery["status"] not in ("result", "stop", "incident"):
            raise PhaseError("the discovery record has no status")
        self.check_bindings(state, self.inputs(), md2_record, discovery)
        frames = [frame_from_entry(entry) for entry in confirmation["frames"]]
        self.check_c3(frames)
        models = self.lock_models(confirmation, md2_record, discovery)
        payload = {"kind": "Experiment 103's preregistration lock", "files": {name: rc.file_sha256(self.file(name)) for name in ("confirmation", "md2", "discovery")},
                   "discovery_410m": {"status": discovery["status"], "stop": discovery.get("stop"),
                                      "read_set": (discovery.get("md2") or {}).get("chain", {}).get("read_set")},
                   "models": models, "predictions": PREDICTIONS,
                   "statistics": {"alpha": str(md2.ALPHA), "carries_median": md2.CARRIES_MEDIAN, "carries_frame": md2.CARRIES_FRAME,
                                  "carries_count": md2.CARRIES_COUNT, "share_median": md2.SHARE_MEDIAN, "margin": md2.MARGIN,
                                  "precondition": self.setup.precondition, "bootstrap_seed": md2.BOOTSTRAP_SEED, "bootstrap_resamples": md2.BOOTSTRAP_RESAMPLES,
                                  "random_sets": 10, "random_seed": 20261017},
                   "frames": [frame.frame_id for frame in frames], **self.provenance()}
        written = self.write_file("lock", payload)
        _write_atomic(self.file("preregistration"), self.render_preregistration(_json(written)))
        state["phases"]["lock"] = {"status": "written", "commit": payload["protocol_commit"], "models": sorted(models)}
        self.write_state(state)
        self.log(f"wrote the lock for {sorted(models)}; it is committed (after an AI integrity review) before confirm")
        return 0

    @staticmethod
    def arm_specs(frame: pm.Frame, arms: Mapping[str, Sequence[str]]) -> list[tuple[str | None, str, md1.PatchSpec]]:
        """A C₃ frame's runs, in order, through MD-1's tag grammar (``rt.run_patch``): the plain ``one`` and ``two`` runs,
        then each arm's install (on ``one``) and block (on ``two``) of every head of the arm at ``p_t``."""
        out: list[tuple[str | None, str, md1.PatchSpec]] = []
        for cue in ("ref", "two"):
            out.append((None, md1.NO_DIRECTION, md1.PatchSpec(frame.frame_id, cue, md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION))))
        for name, heads in arms.items():
            for direction in (md1.INSTALL, md1.BLOCK):
                out.append((name, direction, md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two",
                                                           md1.tag(md1.ROUND_JOINT, "JOINT", f"C3-{name}", direction),
                                                           tuple((label, "p_t") for label in heads))))
        return out

    @classmethod
    def arm_keys(cls, frame: pm.Frame, arms: Mapping[str, Sequence[str]]) -> list[str]:
        prompts = one_two_prompts(frame)
        return [cr.tagged_key(prompts[spec.prompt], spec.tag) for _, _, spec in cls.arm_specs(frame, arms)]

    @staticmethod
    def render_preregistration(lock: Mapping[str, Any]) -> str:
        discovery = lock["discovery_410m"]
        found = f"found T = {discovery['read_set']}" if discovery["status"] == "result" else (discovery["stop"] or "an incident")
        lines = ["# Experiment 103: preregistration (rendered from the lock)", "",
                 f"Lock content sha256: `{lock['content_sha256']}`; protocol commit `{lock['protocol_commit']}`.", "", f"Scope: {lock['scope']}", "",
                 f"410M discovery: {discovery['status']} ({found}).", ""]
        for tag, model in lock["models"].items():
            lines += [f"## {tag}", "", f"- T = {model['read_set']} (stage layers {model['stage_layers']}).",
                      f"- Arms: {sorted(model['arms'])}; manifest {len(model['manifest'])} keys (sha256 `{model['manifest_sha256']}`).", ""]
        lines += [f"Statistics: design revision {lock['design']['revision']} §6, bound by the lock's digest.", ""]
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
        # The preflight (design §5, revision 4): refusals before the mark write nothing.
        confirmation = self.require_frozen(state)
        prereg = self.file("preregistration")
        if not prereg.exists() or not self.tracked(prereg) or not self.clean(prereg) or prereg.read_text(encoding="utf-8") != self.render_preregistration(lock):
            raise PhaseError("preregistration.md must be the lock's rendering, committed and unchanged")
        for name, digest in lock["files"].items():
            if rc.file_sha256(self.file(name)) != digest:
                raise PhaseError(f"{FILES[name]} is not the file the lock binds")
        md2_record = self.committed(self.file("md2"), FILES["md2"])
        discovery = self.committed(self.file("discovery"), FILES["discovery"])
        if canonical(lock["models"]) != canonical(self.lock_models(confirmation, md2_record, discovery)):
            raise PhaseError("the lock's models are not the ones its records give")
        inputs = self.inputs()
        self.check_bindings(state, inputs, md2_record, discovery)
        frames = self.c3_frames()
        self.check_c3(frames)
        order = [tag for tag in MODEL_ORDER if tag in lock["models"]]
        runtimes = {}
        for tag in order:
            self.snapshot_verifier(self.setup.models[tag])
            runtimes[tag] = self.check_runtime(inputs, self.setup.models[tag])
        rt.assert_fresh(all_cue_sequences(frames), self.g7_sequences(inputs, state, exclude=("confirm|",)), what="the confirm barrier")
        forbidden = self.guarded(c3=False)
        base = {"kind": "Experiment 103's result (written once; the report recomputes it)", "lock_sha256": rc.file_sha256(self.file("lock")),
                "runtimes": runtimes, **self.provenance()}
        run_id = self._begin(state, "confirm", {"base": base})
        block = state["phases"]["confirm"]
        block["models"] = {}
        interrupted: BaseException | None = None
        for index, tag in enumerate(order):
            model_lock = lock["models"][tag]
            config = self.setup.models[tag]
            model = ex = None
            try:
                model = self.load(config)
                nouns, scorable = self.nouns_for(model, inputs)
                keys = sorted({key for frame in frames for key in self.arm_keys(frame, model_lock["arms"])})
                if keys != model_lock["manifest"]:
                    raise IncidentError(f"{tag}: the confirm keys are not the lock's manifest")
                ordered = [key for frame in frames for key in self.arm_keys(frame, model_lock["arms"])]
                if len(ordered) != len(set(ordered)):
                    raise IncidentError(f"{tag}: two arms share a key")
                ex = self.executor(state, f"confirm|{tag}", ordered, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                measured = self.measure_c3(ex, frames, model_lock["arms"], config)
                accounting = ex.finish()
                path = self.output_dir / "confirm" / f"{tag}.pt"
                _save_durably(measured, path)
                score = self.score(measured, model_lock, self.setup.precondition)
                block["models"][tag] = {"status": "complete", "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                        "accounting": accounting, "score": normalized(score)}
                self.write_state(state)  # each model persisted as it completes
            except BaseException as error:  # noqa: BLE001 - an incident voids this model's labels (design §5)
                if not any(name.startswith("confirm|") for name in state["ledgers"]):
                    self._withdraw(state, "confirm")  # nothing ran yet: withdrawn, never spent (re-check S-2)
                    raise
                block["models"][tag] = {"status": "incident", "message": f"{type(error).__name__}: {error}", "at": pm.utc_now()}
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    for later in order[index + 1:]:
                        block["models"][later] = {"status": "incident", "message": "not run: the confirm run was interrupted", "at": pm.utc_now()}
                    interrupted = error
                self.write_state(state)
                if interrupted is not None:
                    break
            finally:
                model = ex = None  # free this model before the next loads (re-check N-8)
                gc.collect()
        written = self._write_confirm_result(lock, discovery, block["models"], base, run_id)  # the record first, then the state
        block["status"] = "complete"
        self._end(state, "confirm")
        self.write_state(state)
        result = _json(written)
        self.log(f"confirm complete; the 410M answer: {result['answer']['p410']}; H3 {result['answer']['H3']}; H4 {result['answer']['H4']}; wrote {written.name}")
        return 2 if interrupted is not None or any(entry["status"] != "complete" for entry in block["models"].values()) else 0

    def _write_confirm_result(self, lock: Mapping[str, Any], discovery: Mapping[str, Any], models: Mapping[str, Any], base: Mapping[str, Any],
                              run: str | None) -> Path:
        results = {tag: {key: entry[key] for key in ("measurements", "accounting", "score")} for tag, entry in models.items() if entry["status"] == "complete"}
        incidents = {tag: entry["message"] for tag, entry in models.items() if entry["status"] != "complete"}
        answer = self.answer(lock, discovery, results, incidents)
        return self.write_file("confirm", {**dict(base), "results": results, "incidents": incidents, "answer": answer, "run": run})

    def measure_c3(self, ex: Any, frames: Sequence[pm.Frame], arms: Mapping[str, Sequence[str]], config: rt.ModelConfig) -> dict[str, Any]:
        """Each frame's plain one/two runs (the sources: every head's result at ``p_t``), then every arm's install and
        block, each once through the Executor (its ledger and guards); every run's contrast is saved (G0 for the report)."""
        out: dict[str, Any] = {"full": {}, "shifts": {}, "contrasts": {}}
        for frame in frames:
            prompts = one_two_prompts(frame)
            sites = [(md1.head_label(layer, head), frame.p_t) for layer in range(config.n_layers) for head in range(config.n_heads)]
            plain: dict[str, pm.PromptRun] = {}
            c: dict[str, float] = {}
            shifts: dict[str, dict[str, float]] = {}
            contrasts: dict[str, torch.Tensor] = {}
            for name, direction, spec in self.arm_specs(frame, arms):
                prompt = prompts[spec.prompt]
                if name is None:
                    plain[spec.prompt] = ex.patch(prompt, spec, capture_sites=sites)
                    contrasts[spec.tag] = ex.contrasts(plain[spec.prompt])
                    c[spec.prompt] = float(contrasts[spec.tag].mean())
                    continue
                source = "two" if direction == md1.INSTALL else "ref"
                replacements = {(label, frame.p_t): plain[source].slices[f"{label}@{frame.p_t}"].clone() for label in arms[name]}
                run = ex.patch(prompt, spec, replacements=replacements)
                contrasts[spec.tag] = ex.contrasts(run)
                shifts.setdefault(name, {})["ins" if direction == md1.INSTALL else "blk"] = float(contrasts[spec.tag].mean()) - c["ref"]
            out["full"][frame.frame_id] = c["two"] - c["ref"]
            out["shifts"][frame.frame_id] = shifts
            out["contrasts"][frame.frame_id] = contrasts
        return out

    @staticmethod
    def measured_from_contrasts(contrasts: Mapping[str, Mapping[str, torch.Tensor]], arms: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        """``full`` and ``shifts`` recomputed from the saved contrast vectors alone (the report's G0)."""
        out: dict[str, Any] = {"full": {}, "shifts": {}}
        plain = {cue: md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION) for cue in ("ref", "two")}
        for f, values in contrasts.items():
            ref = float(values[plain["ref"]].mean())
            out["full"][f] = float(values[plain["two"]].mean()) - ref
            out["shifts"][f] = {name: {"ins": float(values[md1.tag(md1.ROUND_JOINT, "JOINT", f"C3-{name}", md1.INSTALL)].mean()) - ref,
                                       "blk": float(values[md1.tag(md1.ROUND_JOINT, "JOINT", f"C3-{name}", md1.BLOCK)].mean()) - ref} for name in arms}
        return out

    @staticmethod
    def score(measured: Mapping[str, Any], model_lock: Mapping[str, Any], precondition: int = md2.PRECONDITION) -> dict[str, Any]:
        """Design §6: per arm the shares; CARRIES; R (the median over the 10 random sets per frame), B-1L and the
        baselines by the margin sign test; Holm within the decisive and the baseline families."""
        frames = sorted(measured["full"])
        weak = {f: md1.weak(measured["full"][f]) for f in frames}
        per_arm: dict[str, dict[str, dict[str, float]]] = {}
        for name in model_lock["arms"]:
            per_arm[name] = {"ins": {}, "blk": {}, "rec": {}}
            for f in frames:
                values = md2.shares(measured["shifts"][f][name]["ins"], measured["shifts"][f][name]["blk"], measured["full"][f])
                for key in ("ins", "blk", "rec"):
                    per_arm[name][key][f] = values[key]
        count = sum(1 for f in frames if not weak[f])
        out: dict[str, Any] = {"precondition": {"count": count, "threshold": int(precondition), "met": count >= int(precondition)},
                               "weak": [f for f in frames if weak[f]],
                               "arms": {name: {"median_rec": md2.median(md2.guarded(v["rec"], weak, frames)), "median_ins": md2.median(md2.guarded(v["ins"], weak, frames)),
                                               "median_blk": md2.median(md2.guarded(v["blk"], weak, frames))} for name, v in per_arm.items()},
                               "per_frame": per_arm, "coincides": dict(model_lock["comparison_sets"]["coincides"])}
        if not out["precondition"]["met"]:
            out["carries"] = None
            return out
        t = per_arm["T"]
        out["carries"] = md2.carries(t["rec"], t["ins"], t["blk"], weak, frames)
        random_names = [name for name in per_arm if name.startswith("R") and name[1:].isdigit()]
        random_rec = {f: md2.median([per_arm[name]["rec"][f] for name in random_names]) for f in frames}
        decisive = {"R": md2.beats(t["rec"], random_rec, weak, frames)}
        if "B-1L" in per_arm:
            decisive["B-1L"] = md2.beats(t["rec"], per_arm["B-1L"]["rec"], weak, frames)
        baseline = {name: md2.beats(t["rec"], per_arm[name]["rec"], weak, frames) for name in ("B-DLA", "B-ATTN", "B-TOP") if name in per_arm}
        carried = out["carries"]["label"] == "CARRIES"
        out["random_rec"] = random_rec
        out["decisive"] = {name: {**value, "p": str(value["p"])} for name, value in decisive.items()}
        out["baseline"] = {name: {**value, "p": str(value["p"])} for name, value in baseline.items()}
        out["decisive_holm"] = md2.holm({name: value["p"] for name, value in decisive.items()}) if carried else {}
        out["baseline_holm"] = md2.holm({name: value["p"] for name, value in baseline.items()}) if carried and baseline else {}
        return out

    @staticmethod
    def model_label(score: Mapping[str, Any] | None, model_lock: Mapping[str, Any], incident: str | None) -> str:
        """Rows 4–9 for one model's read, without the ``MD2_`` prefix (design §6.7, revision 4)."""
        if incident is not None or score is None:
            return "NOT_EVALUABLE_INCIDENT"
        if not score["precondition"]["met"]:
            return "FOUND_CONFIRMATION_NOT_EVALUABLE"
        if score["carries"]["label"] != "CARRIES":
            return "READ_NOT_CONFIRMED"
        if not score["decisive_holm"].get("R"):
            return "READ_NOT_SPECIFIC"
        if len(model_lock["stage_layers"]) < 2:
            return "SINGLE_STAGE_READ_TRANSFERS"
        if not score["decisive_holm"].get("B-1L"):
            return "MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER"
        return "MULTI_STAGE_READ_TRANSFERS"

    def answer(self, lock: Mapping[str, Any], discovery: Mapping[str, Any], results: Mapping[str, Any], incidents: Mapping[str, str]) -> dict[str, Any]:
        """Design §6.7 (revision 4): H4 (the positive control: CARRIES only), H3 (rows 4–9 for 160M), the 410M answer by
        the ordered table, and the baseline family's outcomes."""
        def score_of(tag: str) -> Mapping[str, Any] | None:
            return (results.get(tag) or {}).get("score")

        p70 = score_of("p70")
        if "p70" not in lock["models"] or "p70" in incidents or p70 is None:
            positive, h4 = "NOT_EVALUABLE", "T70_NOT_EVALUABLE_INCIDENT"
        elif not p70["precondition"]["met"]:
            positive, h4 = "NOT_EVALUABLE", "T70_NOT_EVALUABLE_PRECONDITION"
        elif p70["carries"]["label"] == "CARRIES":
            positive, h4 = "CARRIES", "T70_CARRIES"
        else:
            positive, h4 = "NOT_CARRIES", "T70_NOT_CARRIES"
        suffix = {"CARRIES": "", "NOT_CARRIES": "_POSITIVE_CONTROL_FAILED", "NOT_EVALUABLE": "_POSITIVE_CONTROL_NOT_EVALUABLE"}[positive]
        out: dict[str, Any] = {"H4": h4}
        if "p160" in lock["models"]:
            label = self.model_label(score_of("p160"), lock["models"]["p160"], incidents.get("p160"))
            scoped = label not in ("NOT_EVALUABLE_INCIDENT", "FOUND_CONFIRMATION_NOT_EVALUABLE")
            out["H3"] = "T160_" + label + (suffix if scoped else "")
        else:
            out["H3"] = "T160_NOT_EVALUABLE_INCIDENT"
        chain = None
        if discovery["status"] in ("result", "stop"):
            found = discovery["md2"]["chain"]["read_set"]
            chain = md2.Chain(discovery["stop"], tuple(found) if found else None, discovery["md2"]["chain"]["stages"], {})
        p410 = score_of("p410")
        precondition = carries_label = beats_random = beats_1l = multi = None
        if p410 is not None:
            precondition = p410["precondition"]["met"]
            multi = len(lock["models"]["p410"]["stage_layers"]) >= 2
            if precondition:
                carries_label = p410["carries"]["label"]
                beats_random = bool(p410["decisive_holm"].get("R"))
                beats_1l = bool(p410["decisive_holm"].get("B-1L"))
        incident_410 = discovery["status"] == "incident" or "p410" in incidents or (chain is not None and chain.found and p410 is None)
        out["p410"] = md2.answer_410(incident=incident_410, chain=chain, precondition_met=precondition, carries_label=carries_label, beats_random=beats_random,
                                     multi_stage=multi, beats_one_layer=beats_1l, positive_control=positive)
        out["baselines"] = {}
        for tag in [tag for tag in MODEL_ORDER if tag in lock["models"] and tag not in incidents]:
            score = score_of(tag)
            if score is None:
                continue
            tested = bool(score["precondition"]["met"]) and score["carries"]["label"] == "CARRIES"
            holm = score["baseline_holm"] if tested else {}
            out["baselines"][tag] = {name: "COINCIDES" if score["coincides"].get(name) else
                                     ("NOT_TESTED" if name not in holm else ("BEATS" if holm[name] else "NOT_BEATS")) for name in ("B-DLA", "B-ATTN", "B-TOP")}
        return out

    # -- report -----------------------------------------------------------------

    @one_at_a_time
    def report(self) -> int:
        """Recompute every score from the saved confirmation measurements (G0; a mismatch is a refusal) and render
        ``report.md`` with §6.6's descriptive quantities; no forward pass."""
        state = self.load_state()
        self._recover(state)  # an interrupted run is settled first (re-check N-2)
        result = self._verified(self.file("confirm")) if self.file("confirm").exists() else None
        if self.file("confirm").exists() and result is None:
            raise PhaseError(f"{FILES['confirm']}'s content digest does not verify")
        lines = ["# Experiment 103: report", "", f"Scope: {md2.SCOPE}", ""]
        if result is None:
            lines += ["No confirmation result exists yet.", ""]
        else:
            lock = self.committed(self.file("lock"), FILES["lock"])
            discovery = self.committed(self.file("discovery"), FILES["discovery"])
            if rc.file_sha256(self.file("lock")) != result["lock_sha256"]:
                raise PhaseError("the result was not written under the committed lock")
            recomputed = {}
            for tag, entry in result["results"].items():
                path = Path(self.root) / entry["measurements"]["file"]
                if rc.file_sha256(path) != entry["measurements"]["sha256"]:
                    raise PhaseError(f"{tag}: the saved confirmation measurements are not the result's")
                saved = torch.load(path, weights_only=False)
                arms = lock["models"][tag]["arms"]
                measured = self.measured_from_contrasts(saved["contrasts"], arms)
                score = self.score(measured, lock["models"][tag], int(lock["statistics"]["precondition"]))
                if canonical(score) != canonical(entry["score"]):
                    raise PhaseError(f"G0: {tag}'s score does not recompute from its saved contrasts")
                recomputed[tag] = score
            answer = self.answer(lock, discovery, {tag: {"score": score} for tag, score in recomputed.items()}, result["incidents"])
            if canonical(answer) != canonical(result["answer"]):
                raise PhaseError("G0: the answer does not recompute from the saved measurements")
            lines += self.render_result(result, lock, discovery, recomputed)
        lines += ["No label says that a head has no causal role. \"Read\" means a head that attends from the target to the cue: correlational evidence "
                  "of reading, with no position test. Every review of this run is an AI review unless a human is named.", ""]
        _write_atomic(self.file("report"), "\n".join(lines))
        self.log("rendered report.md")
        return 0

    def render_result(self, result: Mapping[str, Any], lock: Mapping[str, Any], discovery: Mapping[str, Any], scores: Mapping[str, Any]) -> list[str]:
        answer = result["answer"]

        def num(value: Any) -> str:
            return "—" if value is None else (f"{value:.3f}" if isinstance(value, float) and math.isfinite(value) else str(value))

        lines = [f"**The 410M answer:** `{answer['p410']}`", "", f"- H3 (160M, prospective replication): `{answer['H3']}`",
                 f"- H4 (70M, the positive control): `{answer['H4']}`", f"- Baseline family (no force): {answer['baselines']}", ""]
        if discovery["status"] in ("result", "stop"):
            md = discovery["md2"]
            lines += ["## The 410M discovery (blind)", "", f"- Outcome: {discovery['status']} ({discovery.get('stop') or md['chain']['read_set']}); "
                      f"behavior {md['behavior']['count']}/{md['behavior']['frames']} non-weak D frames."]
            for stage in md.get("stages", []):
                lines.append(f"- Stage L{stage['layer']:02d}: Δ {num(stage['delta'])}, heads {stage['heads']}, coverage {num(stage.get('coverage'))}"
                             f"{', skipped: ' + stage['skipped'] if stage['skipped'] else ''}.")
            for point in md.get("greedy_curve", []):
                lines.append(f"- Greedy (pass {point['pass']}) {point['set']}: D1 {num(point['joint_d1'])}, D2 {num(point['joint_d2'])}.")
            for entry in md.get("md1_prefixes", []):
                lines.append(f"- MD-1's {entry['k']}-head prefix {entry['set']}: D1 {num(entry.get('joint_d1'))}, D2 {num(entry.get('joint_d2'))}.")
            lines.append(f"- Robustness map: " + "; ".join(f"{cell['rule']} {cell['value']}: "
                                                         f"{(cell['decision'] or {}).get('stop') or (cell['decision'] or {}).get('read_set') or 'needs unmeasured joints'}"
                                                         for cell in md.get("robustness", [])))
            lines.append("")
        elif discovery["status"] == "incident":
            lines += ["## The 410M discovery", "", f"- An incident: {[entry.get('message') for entry in discovery.get('incidents', [])]}.", ""]
        for tag in [tag for tag in MODEL_ORDER if tag in scores]:
            score = scores[tag]
            model_lock = lock["models"][tag]
            saved = torch.load(Path(self.root) / result["results"][tag]["measurements"]["file"], weights_only=False)
            frames = sorted(saved["full"])
            weak = {f: md1.weak(saved["full"][f]) for f in frames}
            lines += [f"## {tag}: T = {model_lock['read_set']} (stage layers {model_lock['stage_layers']})", "",
                      f"- Precondition: {score['precondition']['count']}/{len(frames)} non-weak frames (threshold {score['precondition']['threshold']}).", ""]
            carries = score.get("carries")
            if carries:
                lines += [f"- CARRIES: `{carries['label']}`; median rec {num(carries['median_rec'])}, ins {num(carries['median_ins'])}, "
                          f"blk {num(carries['median_blk'])}; frames with rec ≥ 0.5: {carries['count']}/{carries['n']}.",
                          f"- Decisive comparisons: {({name: {'wins': value['wins'], 'p': value['p']} for name, value in score['decisive'].items()})}; "
                          f"Holm: {score['decisive_holm']}.",
                          f"- Baselines (no force): {({name: {'wins': value['wins'], 'p': value['p']} for name, value in score['baseline'].items()})}; "
                          f"Holm: {score['baseline_holm']}; coincides: {score['coincides']}.", ""]
            if tag in PREDICTIONS:
                kept = [score["per_frame"]["T"]["rec"][f] for f in frames if not weak[f]]
                lines.append(f"- Predictions (no force): {PREDICTIONS[tag]}; measured minimum rec over the non-weak frames {num(min(kept) if kept else None)}.")
            if model_lock.get("md1_accepts_layer") is not None:
                lines.append(f"- MD-1's own rule on T's layer: {'accepts' if model_lock['md1_accepts_layer'] else 'does not accept'} it.")
            lines += ["", "| arm | heads | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |", "|---|---|---|---|---|"]
            for name in model_lock["arms"]:
                cells = []
                for key in ("rec", "ins", "blk"):
                    values = md2.guarded(score["per_frame"][name][key], weak, frames)
                    low, high = md2.bootstrap_interval(values, seed=md2.BOOTSTRAP_SEED)
                    cells.append(f"{num(md2.median(values))} [{num(low)}, {num(high)}]")
                lines.append(f"| {name} | {', '.join(model_lock['arms'][name])} | {cells[0]} | {cells[1]} | {cells[2]} |")
            if "ALL-LAYERS" in model_lock["arms"]:
                difference = [md2.WORST if weak[f] else score["per_frame"]["T"]["rec"][f] - score["per_frame"]["ALL-LAYERS"]["rec"][f] for f in frames]
                lines += ["", f"- rec(T) against all heads of T's layers: medians {num(score['arms']['T']['median_rec'])} and "
                          f"{num(score['arms']['ALL-LAYERS']['median_rec'])}; median per-frame difference {num(md2.median(difference))}."]
            lines.append("")
        if result.get("incidents"):
            lines += ["## Incidents", "", *[f"- {tag}: {message}" for tag, message in result["incidents"].items()], ""]
        return lines


def main(argv: Sequence[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--defect-review", default=None, help="retrodict: the committed review of a re-run (design §5)")
    parser.add_argument("--fix-review", default=None, help="contract: the committed review of a re-run's fix (design §5)")
    args = parser.parse_args(argv)
    runner = runner or Runner()
    try:
        if args.phase == "retrodict":
            return runner.retrodict(defect_review=args.defect_review)
        if args.phase == "contract":
            return runner.contract(fix_review=args.fix_review)
        if args.defect_review or args.fix_review:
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
