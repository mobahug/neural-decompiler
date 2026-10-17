#!/usr/bin/env python3
"""Run Experiment 103 through isolated phases (design revision 3, ``98ee67a``:
``docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md``).

- **``validate``** checks the pins (70M, 160M, 410M), 102's committed records and the archived measurements 103
  reuses, the 53 candidates' tokenizer eligibility and the reserve frames; it writes nothing.
- **``freeze``** builds C₃ (tokenizer only) from the committed human check: the reserve frames kept in both checks, then
  the kept new candidates, in number order, each fresh under G7; ``confirmation-103.json``.
- **``contract``** runs 410M on the neutral prompts only (102's contract measure): ``contract-410m.json``.
- **``retrodict``** runs MD-2's joint rounds on 70M's and 160M's spent D (rounds 0 and 1 from 102's archives);
  70M must give {L03.H04}, 160M {L03.H01, L07.H07, L11.H00}, and every re-measured joint must match the committed
  one within 1e-9: ``md2-record.json`` (with MD-2's code digests).
- **``discover``** runs MD-2 once, blind, on 410M's D: ``discovery-410m.json``.
- **``lock``** binds every read set, comparison set, manifest and §6 rule: ``preregistration-lock.json`` and
  ``preregistration.md``.
- **``confirm``** runs every C₃ patch once: ``confirm-result.json``.
- **``report``** renders ``report.md`` from the result, without a forward pass.

Integrity (102's machinery, reused from its runner): a ledger on disk before any prompt of a round; exact-once
accounting; the guarded token sequences (C₃ and 102's reserve before ``confirm``); atomic, durable records and
measurements; the run lock taken by every phase method. Interruptions are conservative (design §5): a run that left
its mark after a ledger is an incident at the next call, and ``discover`` never re-runs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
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
DESIGN = {"path": "docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md", "revision": 3, "commit": "98ee67a"}
P410 = rt.ModelConfig("p410", ModelSpec("EleutherAI/pythia-410m-deduped", "c4fc8d586d62df497f1f9b69d66d3ca419992d3e", "cpu", "float32", False),
                      24, 16, 1024, 64)
MODELS = {"p70": rt.P70, "p160": rt.P160, "p410": P410}
SNAPSHOT_410 = {"config.json": "d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6",
                "model.safetensors": "e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae",
                "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
                "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
                "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f"}
FILES = {"human_check": "human-linguistic-check.json", "confirmation": "confirmation-103.json", "contract": "contract-410m.json",
         "md2": "md2-record.json", "discovery": "discovery-410m.json", "lock": "preregistration-lock.json",
         "preregistration": "preregistration.md", "confirm": "confirm-result.json", "report": "report.md"}
PHASES = ("validate", "freeze", "contract", "retrodict", "discover", "lock", "confirm", "report")
MODEL_PHASES = ("contract", "retrodict", "discover", "confirm")
RECORDS_102 = {"md1": "md1-record.json", "discovery": "discovery-160m.json", "confirmation": "confirmation-v1.json",
               "human_check": "human-linguistic-check.json", "diagnostic": "post-closure-2026-10-17/chain_diagnostic.json"}
ARCHIVES = {"p70": "outputs/experiment-102/measurements/retrodict-p70-a1.pt", "p160": "outputs/experiment-102/measurements/discover-p160.pt"}
RESERVE = (100, 101, 105, 107, 109, 110, 112)
CANDIDATES = (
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
)
AI_FLAGS = {
    119: "arguable: 'idle' with 'repaired' reads oddly", 123: "reciprocal-capable verb ('comforted one another'); arguable noun reading ('the sad')",
    126: "reciprocal-capable verb ('followed one another')", 127: "arguable reciprocal reading ('answered one another')",
    137: "reciprocal-capable verb ('questioned one another')", 138: "arguable: a noun reading ('the gifted')",
    144: "reciprocal-capable verb ('avoided one another')", 147: "reciprocal-capable verb ('scolded one another')",
    162: "reciprocal-capable verb ('questioned one another'); a noun reading ('the guilty')", 163: "reciprocal-capable verb ('punished one another')",
    164: "reciprocal-capable verb ('entertained one another')", 165: "arguable: an adverb or verb reading ('clean … clear')",
}
FRAME_ID_FORMAT = "coordinated-adjective-103-{number}"
N_FRAMES = 36
MATCH_TOLERANCE = 1e-9
THREADS = 4
EXPECTED_T = {"p70": ("L03.H04",), "p160": ("L03.H01", "L07.H07", "L11.H00")}
DIAGNOSTIC_SETS = {("L03.H01",): "L3", ("L03.H01", "L07.H07"): "L3+L7", ("L03.H01", "L07.H07", "L11.H00"): "L3+L7+L11",
                   ("L03.H01", "L07.H07", "L10.H09", "L11.H00"): "chain4"}
_json = run102._json
_write_atomic = run102._write_atomic
_save_durably = run102._save_durably
jsonable = run102.jsonable
normalized = run102.normalized
one_at_a_time = run102.one_at_a_time
Executor = run102.Executor
round0_sites = run102.round0_sites


def scientific_changes(paths: Sequence[str]) -> list[str]:
    """103's scientific paths: ``src/``, this runner and 102's runner (which it imports)."""
    return sorted(path for path in paths if path.startswith("src/") or path in (RUNNER_PATH, f"{EXP102}/run.py"))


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
    return {sequence: name for sequence, name in rt.prompt_sequences(frames).items()}


@dataclass
class Runner:
    root: Path = ROOT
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

    def file102(self, name: str) -> Path:
        return Path(self.root) / EXP102 / RECORDS_102[name]

    def committed(self, path: Path, what: str) -> dict[str, Any]:
        if not path.exists() or not self.tracked(path) or not self.clean(path):
            raise PhaseError(f"{what} must be committed, unchanged, before this phase")
        payload = _json(path)
        if "content_sha256" in payload and payload["content_sha256"] != rc.content_digest(payload):
            raise PhaseError(f"{what}'s content digest does not verify")
        return payload

    def write_file(self, name: str, payload: dict[str, Any]) -> Path:
        encoded = ri.encode_nonfinite(jsonable(payload))
        encoded["content_sha256"] = rc.content_digest(encoded)
        path = self.file(name)
        _write_atomic(path, pm.canonical_json(encoded) + "\n")
        return path

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                return rd.load_results_state(self.state_path)
            except (json.JSONDecodeError, UnicodeDecodeError, rd.PhaseError) as error:
                raise PhaseError(f"{self.state_path.name} is unreadable or does not verify ({error})") from error
        records = [name for name in ("confirmation", "contract", "md2", "discovery", "lock", "confirm") if self.file(name).exists()]
        if records:
            raise PhaseError(f"the results state is missing while 103's records exist ({records}); a phase never starts afresh")
        return {"experiment": EXPERIMENT, "phases": {}, "ledgers": {}}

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
        changed = self.changed_paths(str(record.get("protocol_commit", "")))
        if changed is None:
            raise PhaseError(f"{what}'s commit is not an ancestor of HEAD")
        scientific = scientific_changes(changed)
        if scientific:
            raise PhaseError(f"scientific paths changed since {what}'s commit: {scientific[:5]}")

    def provenance(self) -> dict[str, Any]:
        return {"experiment": EXPERIMENT, "protocol_commit": self.head(), "versions": dict(self.versions()), "design": dict(DESIGN),
                "scope": md2.SCOPE, "at": pm.utc_now()}

    def inputs(self) -> Any:
        loader = self.inputs_loader or run102.load_production_inputs
        inputs = loader(Path(self.root), self.tracked)
        if tuple(frame.frame_id for frame in inputs.d_frames) != tuple(run102.PRODUCTION.d_ids):
            raise PhaseError("D's frames are not 102's 36 in pool order")
        return inputs

    def check_runtime(self, inputs: Any, config: rt.ModelConfig) -> dict[str, Any]:
        """The runtime and versions of 020's explore, as 101 and 102 checked (a refusal otherwise)."""
        info = validate_runtime(config.spec)
        runtime = {"device": info.device, "backend": info.backend, "dtype": info.dtype_name, "deterministic_algorithms": config.spec.deterministic_algorithms,
                   "torch_num_threads": int(torch.get_num_threads())}
        reference = inputs.runtime_reference
        if reference is not None:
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

    def _begin(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> None:
        state["phases"].setdefault(phase, {})["running"] = {**dict(info), "at": pm.utc_now()}
        self.write_state(state)

    def _end(self, state: dict[str, Any], phase: str) -> None:
        state["phases"].get(phase, {}).pop("running", None)

    def _recover(self, state: dict[str, Any]) -> None:
        """Design §5: a model phase that left its running mark after a ledger is an incident; before a ledger it is
        withdrawn (nothing ran)."""
        for phase in MODEL_PHASES:
            block = state["phases"].get(phase, {})
            info = block.get("running")
            if not info:
                continue
            prefix = f"{phase}|"
            if any(name.startswith(prefix) for name in state["ledgers"]):
                block.pop("running", None)
                block["status"] = "incident"
                block.setdefault("incidents", []).append({"type": "IncidentError", "message": f"interrupted: the {phase} run that started at "
                                                          f"{info.get('at')} never recorded an outcome", "at": pm.utc_now(), "interrupted": True})
                if phase == "discover" and not self.file("discovery").exists():
                    self.write_file("discovery", {"kind": "the 410M discovery record", "status": "incident", "incidents": block["incidents"],
                                                  **self.provenance()})  # written before the state that clears the mark
            else:
                state["phases"].pop(phase, None)
            self.write_state(state)

    def record_incident(self, state: dict[str, Any], phase: str, error: BaseException, **extra: Any) -> int:
        block = state["phases"].setdefault(phase, {})
        block.setdefault("incidents", []).append({"type": type(error).__name__, "message": str(error) or type(error).__name__, "at": pm.utc_now(),
                                                  "commit": self.head(), **extra})
        block["status"] = "incident"
        block.pop("running", None)
        self.write_state(state)
        self.log(f"INCIDENT ({phase}): {error}")
        return 2

    # -- the frames and the guards ----------------------------------------------

    def tokenizer(self) -> Any:
        return self.tokenizer_loader(rt.P70.spec)  # byte-identical for 70M, 160M and 410M (authorization record)

    def candidate_frames(self, tokenizer: Any, inputs: Any) -> tuple[list[dict[str, Any]], dict[int, pm.Frame]]:
        """The 53 new candidates through 101's eligibility rules, continuing 102's taken map; every earlier candidate's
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
        return {number: by_number[number] for number in RESERVE}

    def guarded_102(self) -> dict[tuple[int, ...], str]:
        """102's C and reserve frames, by token sequence: guarded everywhere except where 103 chose a reserve frame for
        C₃ (then only in ``confirm``)."""
        payload = _json(self.file102("confirmation"))
        out = {sequence: f"102 reserve {name}" for sequence, name in all_cue_sequences([frame_from_entry(e) for e in payload["reserve"]]).items()}
        out.update({sequence: f"102 C {name}" for sequence, name in all_cue_sequences([frame_from_entry(e) for e in payload["frames"]]).items()})
        return out

    def g7_sequences(self, inputs: Any) -> set[tuple[int, ...]]:
        """Every token sequence executed before 103 (design §3): the earlier ledgers (005–025, 101) through the frame
        sources; every 102 ledger (D, C, the raw contract prompts); 102's post-closure diagnostic ran D's sequences only."""
        payload = _json(self.file102("confirmation"))
        frames_by_id = dict(inputs.frames_by_id)
        state102 = rd.load_results_state(Path(self.root) / "outputs/experiment-102/results.json")
        frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state102.get("raw_frames", {}).items()})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in payload["frames"]})
        executed: set[tuple[int, ...]] = set()
        for name, keys in inputs.executed.items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"ledger {name}")
        for name, keys in state102.get("ledgers", {}).items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"102 ledger {name}")
        return executed

    def c3_frames(self) -> list[pm.Frame]:
        payload = self.committed(self.file("confirmation"), FILES["confirmation"])
        return [frame_from_entry(entry) for entry in payload["frames"]]

    def guarded(self, *, c3: bool = True) -> dict[tuple[int, ...], str]:
        """The sequences a phase may never run: 102's C and reserve always (except C₃'s reserve frames in ``confirm``),
        and C₃ before ``confirm``."""
        out = self.guarded_102()
        if self.file("confirmation").exists():
            frames = self.c3_frames()
            c3_sequences = all_cue_sequences(frames)
            if c3:
                out.update({sequence: f"C3 {name}" for sequence, name in c3_sequences.items()})
            else:
                for sequence in c3_sequences:
                    out.pop(sequence, None)
        return out

    # -- validate ---------------------------------------------------------------

    def validate(self) -> int:
        inputs = self.inputs()
        for config in MODELS.values():
            self.snapshot_verifier(config)
        md1_record = self.committed(self.file102("md1"), "102's md1-record.json")
        discovery = self.committed(self.file102("discovery"), "102's discovery-160m.json")
        for tag, record_section in (("p70", md1_record["retrodiction"]["md1"]), ("p160", discovery["md1"])):
            path = Path(self.root) / ARCHIVES[tag]
            if not path.exists() or rc.file_sha256(path) != record_section["measurements"]["sha256"]:
                raise PhaseError(f"{tag}: the archived measurements are missing or are not the committed record's ({path})")
        self.committed(self.file102("diagnostic"), "102's post-closure chain_diagnostic.json")
        statuses, frames = self.candidate_frames(self.tokenizer(), inputs)
        reserve = self.reserve_frames()
        self.log(f"pins verified (p70, p160, p410); 102's records and archives verified; candidates eligible {sum(s['eligible'] for s in statuses)}/53; "
                 f"reserve frames {sorted(reserve)}")
        return 0

    # -- freeze -----------------------------------------------------------------

    @staticmethod
    def validate_human_check(record: Mapping[str, Any]) -> dict[int, str]:
        if record.get("experiment") != EXPERIMENT or record.get("kind") != "human linguistic check":
            raise PhaseError("not Experiment 103's human linguistic check")
        if not str(record.get("checker", "")).strip() or not str(record.get("date", "")).strip():
            raise PhaseError("the human check names no checker or no date")
        decisions = record.get("decisions", {})
        expected = set(RESERVE) | {number for number, _ in CANDIDATES}
        if {int(key) for key in decisions} != expected:
            raise PhaseError("the human check must cover exactly the 7 reserve frames and the 53 candidates")
        out = {}
        for key, entry in decisions.items():
            if entry.get("decision") not in ("keep", "flag"):
                raise PhaseError(f"row {key}: the decision must be keep or flag")
            if entry["decision"] == "flag" and not str(entry.get("reason", "")).strip():
                raise PhaseError(f"row {key}: a flag needs a reason")
            out[int(key)] = entry["decision"]
        return out

    @one_at_a_time
    def freeze(self) -> int:
        if self.file("confirmation").exists():
            raise PhaseError(f"{FILES['confirmation']} already exists; the freeze never overwrites it")
        self.require_committed_code()
        state = self.load_state()
        if [phase for phase in state["phases"] if phase not in ("freeze",)]:
            raise PhaseError("C₃ is never replaced after the freeze: later phases exist")
        check = self.committed(self.file("human_check"), FILES["human_check"])
        decisions = self.validate_human_check(check)
        check102 = self.committed(self.file102("human_check"), "102's human check")
        kept102 = {int(key) for key, entry in check102["decisions"].items() if entry["decision"] == "keep"}
        inputs = self.inputs()
        statuses, candidates = self.candidate_frames(self.tokenizer(), inputs)
        reserve = self.reserve_frames()
        executed = self.g7_sequences(inputs)
        chosen: list[tuple[int, pm.Frame]] = []
        rejected: dict[int, str] = {}
        for number in RESERVE:
            fresh = not (set(rt.prompt_sequences([reserve[number]])) & executed)
            if number in kept102 and decisions[number] == "keep" and fresh:
                chosen.append((number, reserve[number]))
            else:
                rejected[number] = "not kept in both checks" if fresh else "not fresh (G7)"
        for number, _ in CANDIDATES:
            if len(chosen) == N_FRAMES:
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
        if len(chosen) < N_FRAMES:
            raise PhaseError(f"freeze shortfall: {len(chosen)} selectable frames of the {N_FRAMES} C₃ needs")
        payload = {"kind": "Experiment 103's confirmation frames C₃, frozen from the tokenizer, the text rules and the committed human checks alone; no model output",
                   "selected": [number for number, _ in chosen], "frames": [{**frame.to_dict(), "number": number} for number, frame in chosen],
                   "candidates": statuses, "rejected": {str(key): value for key, value in rejected.items()},
                   "human_check_sha256": rc.file_sha256(self.file("human_check")), "human_check_102_sha256": rc.file_sha256(self.file102("human_check")),
                   "g7_executed_sequences": len(executed), **self.provenance()}
        written = self.write_file("confirmation", payload)
        state["phases"]["freeze"] = {"status": "complete", "commit": payload["protocol_commit"], "confirmation_sha256": rc.file_sha256(written)}
        self.write_state(state)
        self.log(f"froze C₃: {len(chosen)} frames ({[number for number, _ in chosen]}); wrote {written.name} for review and commit")
        return 0

    # -- contract ---------------------------------------------------------------

    @one_at_a_time
    def contract(self) -> int:
        self.committed(self.file("confirmation"), FILES["confirmation"])
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        if "discover" in state["phases"]:
            raise PhaseError("the contract may not re-run once discover has started")
        path = self.file("contract")
        if path.exists() and self.tracked(path) and self.clean(path):
            raise PhaseError("the committed 410M contract stands")
        inputs = self.inputs()
        config = P410
        prompts = dict(rt.raw_prompts(self.tokenizer()))
        run_prompts = {name: prompts[name] for name in prompts if name.startswith(("neutral-", "l0-"))}
        forbidden = {**self.guarded(), **{sequence: f"D {name}" for sequence, name in rt.prompt_sequences(inputs.d_frames).items()}}
        for name, prompt in run_prompts.items():
            if tuple(prompt.token_ids) in forbidden:
                raise PhaseError(f"the contract prompt {name} is a guarded prompt")
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        block = state["phases"].setdefault("contract", {})
        attempt = len(block.get("attempts", [])) + 1
        self._begin(state, "contract", {"attempt": attempt})
        self.write_ledger(state, f"contract|p410|a{attempt}", sorted({cr.tagged_key(prompt, "CONTRACT") for prompt in run_prompts.values()}))
        try:
            record = rt.contract_measure(model, config, run_prompts, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - after the ledger, an incident
            block["attempts"] = list(block.get("attempts", [])) + [{"attempt": attempt, "outcome": "incident"}]
            return self.record_incident(state, "contract", error, attempt=attempt)
        block["attempts"] = list(block.get("attempts", [])) + [{"attempt": attempt, "outcome": "stopped" if record["stops"] else "held"}]
        if record["stops"]:
            block["status"] = "stopped"
            self._end(state, "contract")
            self.write_state(state)
            self.log(f"the 410M contract stopped for review: {record['stops']}; nothing was written")
            return 3
        written = self.write_file("contract", {"kind": "the 410M contract: neutral prompts and the L0 pair only", "model": config.to_json(),
                                               "record": record, "runtime": runtime, **self.provenance()})
        block["status"] = "complete"
        self._end(state, "contract")
        self.write_state(state)
        self.log(f"the 410M contract held; tolerances {record['tolerances']}; wrote {written.name} for review and commit")
        return 0

    # -- MD-1's tables (102's `_md1_tables` and `_dla`, ported) -------------------

    @staticmethod
    def tables(saved: Mapping[str, Any], ids: Sequence[str], d1: Sequence[str], frame_of: Mapping[str, pm.Frame], n_layers: int,
               n_heads: int) -> dict[str, Any]:
        """Shifts, behavior, the profiles, the attention medians (D1) and the singletons (D1) from saved measurements
        (102's ``_md1_tables``)."""
        c = {f: {tag: float(value.mean()) for tag, value in saved["contrasts"][f].items()} for f in ids}
        ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
        shift = {f: {tag: value - c[f][ref_tag] for tag, value in c[f].items()} for f in ids}
        full = {f: md1.full_shift(shift, f) for f in ids}
        behavior = md1.behavior(full, ids)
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

    # -- the joint rounds (shared by retrodict and discover) -------------------------

    def joint_round(self, state: dict[str, Any], ledger: str, sets: Sequence[tuple[str, ...]], *, saved: Mapping[str, Any], frames: Sequence[pm.Frame],
                    model: Any, config: rt.ModelConfig, forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet,
                    scorable: Sequence[int], name_of: Callable[[tuple[str, ...]], str]) -> dict[tuple[str, ...], dict[str, dict[str, float]]]:
        """Install and block every head of each set at ``p_t``, on every frame, with the saved plain slices as sources
        (MD-1's joint patch); returns each set's per-frame shifts (``c̄`` minus the frame's ``ref`` ``c̄``)."""
        specs = []
        for frame in frames:
            prompts = one_two_prompts(frame)
            for heads in sets:
                for direction in (md1.INSTALL, md1.BLOCK):
                    spec = md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two",
                                         md1.tag(md1.ROUND_JOINT, "JOINT", name_of(heads), direction), tuple((label, "p_t") for label in heads))
                    specs.append((frame, heads, direction, spec, prompts[spec.prompt]))
        ex = self.executor(state, ledger, [cr.tagged_key(prompt, spec.tag) for *_, spec, prompt in specs], model=model, config=config,
                           forbidden=forbidden, nouns=nouns, scorable=scorable)
        ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
        out: dict[tuple[str, ...], dict[str, dict[str, float]]] = {heads: {} for heads in sets}
        for frame, heads, direction, spec, prompt in specs:
            source = "two" if direction == md1.INSTALL else "ref"
            replacements = {(label, frame.p_t): saved["plain"][frame.frame_id][source]["slices"][f"{label}@{frame.p_t}"].clone() for label in heads}
            run = ex.patch(prompt, spec, replacements=replacements)
            ref_c = float(saved["contrasts"][frame.frame_id][ref_tag].mean())
            out[heads].setdefault(frame.frame_id, {})[direction] = ex.c_bar(run) - ref_c
        state["phases"].setdefault("accounting", {})[ledger] = ex.finish()
        return out

    @staticmethod
    def joint_medians(shifts: Mapping[str, Mapping[str, float]], full: Mapping[str, float], frames: Sequence[str]) -> float | None:
        values = {f: md1.recovery(shifts[f][md1.INSTALL], shifts[f][md1.BLOCK], full[f]) for f in frames}
        return md1.median_over(values, full, frames)

    def run_md2(self, state: dict[str, Any], prefix: str, *, saved: Mapping[str, Any], tables: Mapping[str, Any], frames: Sequence[pm.Frame],
                model: Any, config: rt.ModelConfig, forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int],
                d1: Sequence[str], d2: Sequence[str]) -> dict[str, Any]:
        """MD-2's stage records, its greedy joint rounds (the first pass to min(6, stages); the second only if needed),
        and its decision (design §4)."""
        n_layers, n_heads = config.n_layers, config.n_heads
        r_c = tables["profiles"]["r_c"]
        records = md2.stage_records(r_c, n_layers, tables["attention"], tables["singleton_d1"], n_heads)
        filled = md2.stage_records(r_c, n_layers, tables["attention"], tables["singleton_d1"], n_heads, fill=True)
        first = md2.greedy_sets(records)
        names = {heads: "+".join(heads) for heads in first}
        shifts = self.joint_round(state, f"{prefix}|J1", first, saved=saved, frames=frames, model=model, config=config, forbidden=forbidden,
                                  nouns=nouns, scorable=scorable, name_of=lambda heads: names[heads]) if first else {}
        full = tables["full"]
        joint_d1 = {heads: self.joint_medians(shifts[heads], full, d1) for heads in first}
        joint_d2 = {heads: self.joint_medians(shifts[heads], full, d2) for heads in first}
        second: list[tuple[str, ...]] = []
        if first and md2._first_reaching(first, joint_d1, md2.JOINT_D1) is None:
            second = [heads for heads in md2.greedy_sets(filled) if heads not in joint_d1]
            if second:
                more = self.joint_round(state, f"{prefix}|J2", second, saved=saved, frames=frames, model=model, config=config, forbidden=forbidden,
                                        nouns=nouns, scorable=scorable, name_of=lambda heads: "P2:" + "+".join(heads))
                shifts.update(more)
                joint_d1.update({heads: self.joint_medians(more[heads], full, d1) for heads in second})
                joint_d2.update({heads: self.joint_medians(more[heads], full, d2) for heads in second})
        chain = md2.decide(behavior_record=tables["behavior"], r_c=r_c, n_layers=n_layers, records=records, joint_d1=joint_d1, joint_d2=joint_d2,
                           filled=filled)
        stage_of = {label: (record["layer"], record["delta"]) for record in (*records, *filled) if record["skipped"] is None for label in record["heads"]}
        out: dict[str, Any] = {"stages": records, "filled": filled, "first_pass": [list(heads) for heads in first],
                               "second_pass": [list(heads) for heads in second], "chain": chain.to_json(),
                               "greedy_curve": [{"set": list(heads), "joint_d1": joint_d1[heads], "joint_d2": joint_d2[heads]} for heads in [*first, *second]],
                               "per_frame": {"+".join(heads): {f: md1.recovery(shifts[heads][f][md1.INSTALL], shifts[heads][f][md1.BLOCK], full[f])
                                                               for f in shifts[heads]} for heads in shifts}}
        if chain.found:
            layers = sorted({stage_of[label] for label in chain.read_set}, key=lambda item: (-item[1], item[0]))
            sets = md2.comparison_sets(chain.read_set, layers, attention=tables["attention"], singleton_d1=tables["singleton_d1"], dla=tables["dla"],
                                       n_heads=n_heads)
            out["comparison_sets"] = sets
            out["stage_layers"] = [list(item) for item in layers]
            if len(layers) == 1:
                out["md1_accepts_layer"] = md2.md1_accepts(r_c, n_layers, layers[0][0])
            out["arms"] = self.arms(sets, [layer for layer, _ in layers], tables["attention"], tables["singleton_d1"], n_heads)
        return out

    @staticmethod
    def arms(sets: Mapping[str, Any], layers: Sequence[int], attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None],
             n_heads: int) -> dict[str, list[str]]:
        """Every head set confirm patches for one model (design §6.3, §6.6): T; the 10 random sets; the baselines that do
        not coincide; for a multi-stage T, each leave-one-stage-out set and the 3-head B-1L; all heads of T's layers."""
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
            out["B-1L-3"] = list(md2.layer_set(sets["one_layer"], 3, attention, singleton_d1, n_heads))
        out["ALL-LAYERS"] = [label for layer in sorted(set(layers)) for label in md1.heads_of_layer(layer, n_heads)]
        return out

    # -- retrodict --------------------------------------------------------------

    @one_at_a_time
    def retrodict(self) -> int:
        self.committed(self.file("confirmation"), FILES["confirmation"])
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        if "retrodict" in state["phases"] and state["phases"]["retrodict"].get("status") != "incident":
            raise PhaseError("the retrodiction has run; a defect re-run needs a reviewed fix (design §5)")
        if "discover" in state["phases"]:
            raise PhaseError("the retrodiction may not re-run once discover has started")
        inputs = self.inputs()
        frames = list(inputs.d_frames)
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, d2 = md1.split_d(ids, run102.PRODUCTION.d_split)
        forbidden = self.guarded()
        md1_record = self.committed(self.file102("md1"), "102's md1-record.json")
        discovery102 = self.committed(self.file102("discovery"), "102's discovery-160m.json")
        diagnostic = self.committed(self.file102("diagnostic"), "102's post-closure diagnostic")["results"]
        sections = {"p70": md1_record["retrodiction"]["md1"], "p160": discovery102["md1"]}
        attempt = len(state["phases"].get("retrodict", {}).get("attempts", [])) + 1
        self._begin(state, "retrodict", {"attempt": attempt})
        results: dict[str, Any] = {}
        try:
            for tag in ("p70", "p160"):
                config = MODELS[tag]
                path = Path(self.root) / ARCHIVES[tag]
                if rc.file_sha256(path) != sections[tag]["measurements"]["sha256"]:
                    raise IncidentError(f"{tag}: the archive is not the committed record's")
                saved = torch.load(path, weights_only=False)
                tables = self.tables(saved, ids, d1, frame_of, config.n_layers, config.n_heads)
                for key in ("attention", "singleton_d1"):
                    committed = sections[tag][key]
                    if any(abs(float(tables[key][label]) - float(committed[label])) > MATCH_TOLERANCE for label in committed):
                        raise IncidentError(f"{tag}: the recomputed {key} does not match the committed record")
                tables["dla"] = dict(sections[tag]["dla"])  # weights-derived; reproduced by 102's verify
                self.check_runtime(inputs, config)
                model = self.load(config)
                nouns, scorable = self.nouns_for(model, inputs)
                outcome = self.run_md2(state, f"retrodict|{tag}|a{attempt}", saved=saved, tables=tables, frames=frames, model=model, config=config,
                                       forbidden=forbidden, nouns=nouns, scorable=scorable, d1=d1, d2=d2)
                self.match_committed(tag, outcome, saved, sections[tag], diagnostic, ids)
                results[tag] = outcome
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident
            if not any(name.startswith("retrodict|") and f"|a{attempt}|" in name for name in state["ledgers"]):
                self._end(state, "retrodict")
                self.write_state(state)
                raise
            state["phases"]["retrodict"].setdefault("attempts", []).append({"attempt": attempt, "outcome": "incident"})
            return self.record_incident(state, "retrodict", error, attempt=attempt)
        failed = tuple(results["p70"]["chain"]["read_set"] or ()) != EXPECTED_T["p70"]
        payload = {"kind": "the MD-2 record: MD-2's code and its retrodictions on 70M and 160M (committed before discover)", "version": md2.VERSION,
                   "thresholds": dict(md2.THRESHOLDS), "code_sha256": {name: rc.file_sha256(Path(self.root) / name) for name in
                                                                       ("src/neural_decompiler/read_chain.py", "src/neural_decompiler/read_discovery.py", RUNNER_PATH,
                                                                        f"{EXP102}/run.py")},
                   "archives": {tag: {"path": ARCHIVES[tag], "sha256": sections[tag]["measurements"]["sha256"]} for tag in ARCHIVES},
                   "models": results, "status": "MD2_RETRODICTION_FAILED" if failed else "passed", **self.provenance()}
        written = self.write_file("md2", payload)
        block = state["phases"]["retrodict"]
        block.setdefault("attempts", []).append({"attempt": attempt, "outcome": payload["status"]})
        block["status"] = "failed" if failed else "passed"
        self._end(state, "retrodict")
        self.write_state(state)
        if failed:
            self.log("MD2_RETRODICTION_FAILED: 70M's MD-2 read is not {L03.H04}; 103 ends (design §6.7)")
            return 3
        self.log(f"the retrodiction passed: T70 {results['p70']['chain']['read_set']}, T160 {results['p160']['chain']['read_set']}; wrote "
                 f"{written.name}; THE MD-2 RECORD IS COMMITTED (after an AI integrity review) before discover")
        return 0

    @staticmethod
    def match_committed(tag: str, outcome: Mapping[str, Any], saved: Mapping[str, Any], section: Mapping[str, Any],
                        diagnostic: Mapping[str, Any], ids: Sequence[str]) -> None:
        """Design §4.7 (N-d): the re-measured joints repeat committed patches and must match within 1e-9, and the output
        must be the predicted set; otherwise an incident (a code defect)."""
        found = tuple(outcome["chain"]["read_set"] or ())
        if tag == "p160" and found != EXPECTED_T["p160"]:
            raise IncidentError(f"p160: MD-2 returned {found}, not the predicted {EXPECTED_T['p160']} (a code defect)")
        per_frame = outcome["per_frame"]
        if tag == "p70":
            c = {f: {t: float(v.mean()) for t, v in saved["contrasts"][f].items()} for f in ids}
            ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
            two_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "two", md1.NO_DIRECTION)
            for f in ids:
                full = c[f][two_tag] - c[f][ref_tag]
                singleton = md1.recovery(c[f][md1.tag(md1.ROUND_SCAN, "HEAD", "L03.H04", md1.INSTALL)] - c[f][ref_tag],
                                         c[f][md1.tag(md1.ROUND_SCAN, "HEAD", "L03.H04", md1.BLOCK)] - c[f][ref_tag], full)
                if abs(per_frame["L03.H04"][f] - singleton) > MATCH_TOLERANCE:
                    raise IncidentError(f"p70: the joint of L03.H04 in {f} does not match its committed singleton")
        else:
            for heads, name in DIAGNOSTIC_SETS.items():
                key = "+".join(heads)
                if key not in per_frame:
                    continue
                for f, value in diagnostic[name]["per_frame"].items():
                    if abs(per_frame[key][f] - float(value)) > MATCH_TOLERANCE:
                        raise IncidentError(f"p160: the joint of {key} in {f} does not match the post-closure diagnostic")

    # -- discover ---------------------------------------------------------------

    @one_at_a_time
    def discover(self) -> int:
        self.committed(self.file("confirmation"), FILES["confirmation"])
        contract = self.committed(self.file("contract"), FILES["contract"])
        md2_record = self.committed(self.file("md2"), FILES["md2"])
        self.require_committed_code()
        self.require_unchanged_since(md2_record, FILES["md2"])
        if md2_record["status"] != "passed":
            raise PhaseError("the MD-2 record is not a passed retrodiction")
        for name, digest in md2_record["code_sha256"].items():
            if rc.file_sha256(Path(self.root) / name) != digest:
                raise PhaseError(f"{name} differs from the MD-2 record's code digest")
        state = self.load_state()
        self._recover(state)
        if "discover" in state["phases"] or self.file("discovery").exists():
            raise PhaseError("the 410M discovery runs once and is never re-run")
        inputs = self.inputs()
        frames = list(inputs.d_frames)
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, d2 = md1.split_d(ids, run102.PRODUCTION.d_split)
        config = P410
        forbidden = self.guarded()
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        tolerances = dict(contract["record"]["tolerances"])
        state["phases"]["discover"] = {"status": "running", "commit": self.head()}
        self._begin(state, "discover", {"commit": self.head()})
        prefix = "discover|p410"
        n_layers, n_heads = config.n_layers, config.n_heads
        saved: dict[str, Any] = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "g3": {}, "accounting": {}}
        try:
            weights = self.weights_loader(model)
            prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}
            specs0 = md1.round0_specs(ids)
            ex = self.executor(state, f"{prefix}|R0", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs0], model=model, config=config,
                               forbidden=forbidden, nouns=nouns, scorable=scorable)
            for spec in specs0:
                run = ex.patch(prompts[spec.frame_id][spec.prompt], spec, capture_sites=round0_sites(frame_of[spec.frame_id], n_layers, n_heads))
                saved["plain"][spec.frame_id][spec.prompt] = {"slices": {key: value.clone() for key, value in run.slices.items()}}
                saved["contrasts"][spec.frame_id][spec.tag] = ex.contrasts(run)
            saved["accounting"]["R0"] = ex.finish()
            tables = self.tables(saved, ids, d1, frame_of, n_layers, n_heads)
            record: dict[str, Any] = {"behavior": tables["behavior"], "full_shift": tables["full"]}
            if tables["behavior"]["passes"]:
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
                    run = ex.patch(prompts[spec.frame_id][spec.prompt], spec, replacements=replacements, capture_sites=capture)
                    saved["contrasts"][spec.frame_id][spec.tag] = ex.contrasts(run)
                    if parsed["kind"] in ("PROFc", "PROFt"):
                        value = rt.g3_value(run, run102._SiteOnly(site), weights, n_heads=n_heads)
                        saved["g3"][cr.tagged_key(prompts[spec.frame_id][spec.prompt], spec.tag)] = value
                        if value is not None and value > tolerances["G3"]:
                            raise IncidentError(f"G3: {spec.tag} in {spec.frame_id}: {value:.3g} > {tolerances['G3']:.3g}")
                saved["accounting"]["R1"] = ex.finish()
                tables = self.tables(saved, ids, d1, frame_of, n_layers, n_heads)
                tables["dla"] = self.dla(saved, d1, frame_of, md1.all_heads(n_layers, n_heads), weights, nouns, scorable, tables["full"], n_layers)
                record.update({"profiles": tables["profiles"], "attention": tables["attention"], "singleton_d1": tables["singleton_d1"], "dla": tables["dla"],
                               "drops": md2.drops(tables["profiles"]["r_c"], n_layers)})
                if record["drops"] is not None:
                    outcome = self.run_md2(state, prefix, saved=saved, tables=tables, frames=frames, model=model, config=config, forbidden=forbidden,
                                           nouns=nouns, scorable=scorable, d1=d1, d2=d2)
                    record.update(outcome)
                else:
                    record["chain"] = md2.Chain(md2.STOP_PROFILE, None, None, {}).to_json()
            else:
                record["chain"] = md2.Chain(md2.STOP_BEHAVIOR, None, None, {"behavior": tables["behavior"]}).to_json()
            path = self.output_dir / "measurements" / "discover-p410.pt"
            _save_durably(saved, path)
            record["measurements"] = {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)}
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident; 410M is NOT_EVALUABLE_INCIDENT
            if not any(name.startswith(prefix) for name in state["ledgers"]):
                del state["phases"]["discover"]
                self.write_state(state)
                raise
            code = self.record_incident(state, "discover", error)
            self.write_file("discovery", {"kind": "the 410M discovery record", "status": "incident", "incidents": state["phases"]["discover"]["incidents"],
                                          "runtime": runtime, **self.provenance()})
            return code
        chain = record["chain"]
        status = "result" if chain["stop"] is None else "stop"
        written = self.write_file("discovery", {"kind": "the 410M discovery record (blind)", "status": status, "stop": chain["stop"], "md2": record,
                                                "md2_record_sha256": rc.file_sha256(self.file("md2")), "runtime": runtime, **self.provenance()})
        state["phases"]["discover"].update({"status": status, "stop": chain["stop"]})
        self._end(state, "discover")
        self.write_state(state)
        self.log(f"the 410M discovery: {status} ({chain['stop'] or chain['read_set']}); wrote {written.name}; an integrity review follows")
        return 0

    # -- lock -------------------------------------------------------------------

    @one_at_a_time
    def lock(self) -> int:
        confirmation = self.committed(self.file("confirmation"), FILES["confirmation"])
        md2_record = self.committed(self.file("md2"), FILES["md2"])
        discovery = self.committed(self.file("discovery"), FILES["discovery"])
        self.require_committed_code()
        self.require_unchanged_since(md2_record, FILES["md2"])
        state = self.load_state()
        self._recover(state)
        if self.file("lock").exists() and self.tracked(self.file("lock")):
            raise PhaseError("the lock is committed; it is never rewritten")
        frames = [frame_from_entry(entry) for entry in confirmation["frames"]]
        models: dict[str, Any] = {}
        sources = {"p70": md2_record["models"]["p70"], "p160": md2_record["models"]["p160"]}
        if discovery["status"] == "result":
            sources["p410"] = discovery["md2"]
        for tag, outcome in sources.items():
            if outcome["chain"]["stop"] is not None:
                continue
            sets = outcome["comparison_sets"]
            arms = outcome["arms"]
            manifest = sorted({key for frame in frames for key in self.arm_keys(frame, arms)})
            models[tag] = {"read_set": outcome["chain"]["read_set"], "stage_layers": outcome["stage_layers"], "comparison_sets": sets, "arms": arms,
                           "manifest": manifest, "manifest_sha256": pm.sha256_text(pm.canonical_json(manifest))}
        payload = {"kind": "Experiment 103's preregistration lock", "files": {name: rc.file_sha256(self.file(name)) for name in ("confirmation", "md2", "discovery")},
                   "discovery_410m": {"status": discovery["status"], "stop": discovery.get("stop")}, "models": models,
                   "statistics": {"alpha": str(md2.ALPHA), "carries_median": md2.CARRIES_MEDIAN, "carries_frame": md2.CARRIES_FRAME,
                                  "carries_count": md2.CARRIES_COUNT, "share_median": md2.SHARE_MEDIAN, "margin": md2.MARGIN,
                                  "precondition": md2.PRECONDITION, "bootstrap_seed": md2.BOOTSTRAP_SEED, "random_sets": 10, "random_seed": 20261017},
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
        lines = ["# Experiment 103: preregistration (rendered from the lock)", "",
                 f"Lock content sha256: `{lock['content_sha256']}`; protocol commit `{lock['protocol_commit']}`.", "", f"Scope: {lock['scope']}", "",
                 f"410M discovery: {lock['discovery_410m']['status']} ({lock['discovery_410m']['stop'] or 'found'}).", ""]
        for tag, model in lock["models"].items():
            lines += [f"## {tag}", "", f"- T = {model['read_set']} (stage layers {model['stage_layers']}).",
                      f"- Arms: {sorted(model['arms'])}; manifest {len(model['manifest'])} keys.", ""]
        lines += ["Statistics: design revision 3 §6, bound by the lock's digest.", ""]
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
        prereg = self.file("preregistration")
        if not prereg.exists() or not self.tracked(prereg) or not self.clean(prereg) or prereg.read_text(encoding="utf-8") != self.render_preregistration(lock):
            raise PhaseError("preregistration.md must be the lock's rendering, committed and unchanged")
        for name, digest in lock["files"].items():
            if rc.file_sha256(self.file(name)) != digest:
                raise PhaseError(f"{FILES[name]} is not the file the lock binds")
        inputs = self.inputs()
        frames = self.c3_frames()
        forbidden = self.guarded(c3=False)
        state["phases"]["confirm"] = {"status": "running", "commit": self.head()}
        self._begin(state, "confirm", {"commit": self.head()})
        results: dict[str, Any] = {}
        incidents: dict[str, str] = {}
        for tag in ("p70", "p160", "p410"):
            if tag not in lock["models"]:
                continue
            model_lock = lock["models"][tag]
            config = MODELS[tag]
            try:
                self.check_runtime(inputs, config)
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
                state["phases"].setdefault("accounting", {})[f"confirm|{tag}"] = ex.finish()
                path = self.output_dir / "confirm" / f"{tag}.pt"
                _save_durably(measured, path)
                results[tag] = {"measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                "score": self.score(measured, model_lock)}
            except BaseException as error:  # noqa: BLE001 - an incident voids this model's labels (design §5)
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    return self.record_incident(state, "confirm", error, model=tag)
                incidents[tag] = f"{type(error).__name__}: {error}"
                state["phases"]["confirm"].setdefault("incidents", []).append({"model": tag, "message": incidents[tag], "at": pm.utc_now()})
                self.write_state(state)
        discovery = self.committed(self.file("discovery"), FILES["discovery"])
        answer = self.answer(lock, discovery, results, incidents)
        written = self.write_file("confirm", {"kind": "Experiment 103's result (written once; the report renders it)", "results": normalized(results),
                                              "incidents": incidents, "answer": answer, "lock_sha256": rc.file_sha256(self.file("lock")), **self.provenance()})
        state["phases"]["confirm"].update({"status": "complete"})
        self._end(state, "confirm")
        self.write_state(state)
        self.log(f"confirm complete; the 410M answer: {answer['p410']}; wrote {written.name}")
        return 0

    def measure_c3(self, ex: Any, frames: Sequence[pm.Frame], arms: Mapping[str, Sequence[str]], config: rt.ModelConfig) -> dict[str, Any]:
        """Each frame's plain one/two runs (the sources: every head's result at ``p_t``), then every arm's install and
        block, each once through the Executor (its ledger and guards)."""
        out: dict[str, Any] = {"full": {}, "shifts": {}}
        for frame in frames:
            prompts = one_two_prompts(frame)
            sites = [(md1.head_label(layer, head), frame.p_t) for layer in range(config.n_layers) for head in range(config.n_heads)]
            plain: dict[str, pm.PromptRun] = {}
            c: dict[str, float] = {}
            shifts: dict[str, dict[str, float]] = {}
            for name, direction, spec in self.arm_specs(frame, arms):
                prompt = prompts[spec.prompt]
                if name is None:
                    plain[spec.prompt] = ex.patch(prompt, spec, capture_sites=sites)
                    c[spec.prompt] = ex.c_bar(plain[spec.prompt])
                    continue
                source = "two" if direction == md1.INSTALL else "ref"
                replacements = {(label, frame.p_t): plain[source].slices[f"{label}@{frame.p_t}"].clone() for label in arms[name]}
                run = ex.patch(prompt, spec, replacements=replacements)
                shifts.setdefault(name, {})["ins" if direction == md1.INSTALL else "blk"] = ex.c_bar(run) - c["ref"]
            out["full"][frame.frame_id] = c["two"] - c["ref"]
            out["shifts"][frame.frame_id] = shifts
        return out

    @staticmethod
    def score(measured: Mapping[str, Any], model_lock: Mapping[str, Any]) -> dict[str, Any]:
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
        precondition = sum(1 for f in frames if not weak[f])
        out: dict[str, Any] = {"precondition": {"count": precondition, "threshold": md2.PRECONDITION, "met": precondition >= md2.PRECONDITION},
                               "arms": {name: {"median_rec": md2.median(md2.guarded(v["rec"], weak, frames)), "median_ins": md2.median(md2.guarded(v["ins"], weak, frames)),
                                               "median_blk": md2.median(md2.guarded(v["blk"], weak, frames))} for name, v in per_arm.items()},
                               "per_frame": per_arm}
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
        out["decisive"] = {name: {**value, "p": str(value["p"])} for name, value in decisive.items()}
        out["baseline"] = {name: {**value, "p": str(value["p"])} for name, value in baseline.items()}
        out["decisive_holm"] = md2.holm({name: value["p"] for name, value in decisive.items()}) if carried else {}
        out["baseline_holm"] = md2.holm({name: value["p"] for name, value in baseline.items()}) if carried and baseline else {}
        out["coincides"] = model_lock["comparison_sets"]["coincides"]
        return out

    @staticmethod
    def model_label(score: Mapping[str, Any] | None, model_lock: Mapping[str, Any], incident: str | None) -> dict[str, Any]:
        """Rows 4–9 for one model's read (H2, H3; H4 needs CARRIES only)."""
        if incident is not None:
            return {"label": "NOT_EVALUABLE_INCIDENT"}
        if score is None or not score["precondition"]["met"]:
            return {"label": "CONFIRMATION_NOT_EVALUABLE"}
        carries = score["carries"]["label"]
        if carries != "CARRIES":
            return {"label": "READ_NOT_CONFIRMED", "carries": carries}
        if not score["decisive_holm"].get("R"):
            return {"label": "READ_NOT_SPECIFIC", "carries": carries}
        multi = len(model_lock["stage_layers"]) >= 2
        if not multi:
            return {"label": "SINGLE_STAGE_READ_TRANSFERS", "carries": carries}
        if not score["decisive_holm"].get("B-1L"):
            return {"label": "MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER", "carries": carries}
        return {"label": "MULTI_STAGE_READ_TRANSFERS", "carries": carries}

    def answer(self, lock: Mapping[str, Any], discovery: Mapping[str, Any], results: Mapping[str, Any], incidents: Mapping[str, str]) -> dict[str, Any]:
        """Design §6.7: H4 (the positive control: CARRIES only), H3 (rows 4–9 for 160M), the 410M answer by the ordered
        table, and the baseline family's outcomes."""
        def score_of(tag: str) -> Mapping[str, Any] | None:
            return results.get(tag, {}).get("score")

        # H4
        p70 = score_of("p70")
        if "p70" not in lock["models"] or "p70" in incidents or p70 is None or not p70["precondition"]["met"]:
            positive = "NOT_EVALUABLE"
        else:
            positive = "CARRIES" if p70["carries"]["label"] == "CARRIES" else "NOT_CARRIES"
        out: dict[str, Any] = {"H4": {"CARRIES": "T70_CARRIES", "NOT_CARRIES": "T70_NOT_CARRIES", "NOT_EVALUABLE": "T70_NOT_EVALUABLE"}[positive]}
        suffix = {"CARRIES": "", "NOT_CARRIES": "_POSITIVE_CONTROL_FAILED", "NOT_EVALUABLE": "_POSITIVE_CONTROL_NOT_EVALUABLE"}[positive]
        # H3
        if "p160" in lock["models"]:
            label = self.model_label(score_of("p160"), lock["models"]["p160"], incidents.get("p160"))["label"]
            scoped = label not in ("NOT_EVALUABLE_INCIDENT", "CONFIRMATION_NOT_EVALUABLE")
            out["H3"] = "T160_" + label + (suffix if scoped else "")
        else:
            out["H3"] = "T160_NOT_LOCKED"
        # the 410M answer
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
        out["p410"] = md2.answer_410(incident=discovery["status"] == "incident" or "p410" in incidents, chain=chain, precondition_met=precondition,
                                     carries_label=carries_label, beats_random=beats_random, multi_stage=multi, beats_one_layer=beats_1l,
                                     positive_control=positive)
        out["baselines"] = {}
        for tag, entry in results.items():
            score = entry.get("score") or {}
            if not score.get("carries"):
                continue
            out["baselines"][tag] = {name: "COINCIDES" if score["coincides"].get(name) else ("BEATS" if score["baseline_holm"].get(name) else "NOT_BEATS")
                                     for name in ("B-DLA", "B-ATTN", "B-TOP")}
        return out

    # -- report -----------------------------------------------------------------

    @one_at_a_time
    def report(self) -> int:
        result = _json(self.file("confirm")) if self.file("confirm").exists() else None
        if result is not None and result.get("content_sha256") != rc.content_digest(result):
            raise PhaseError(f"{FILES['confirm']}'s content digest does not verify")
        lines = ["# Experiment 103: report", "", f"Scope: {md2.SCOPE}", ""]
        if result is None:
            lines += ["No confirmation result exists yet."]
        else:
            answer = result["answer"]
            lines += [f"**The 410M answer:** `{answer['p410']}`", "", f"- H3 (160M): `{answer.get('H3')}`", f"- H4 (70M, the positive control): `{answer['H4']}`", ""]
            for tag, entry in result["results"].items():
                score = entry["score"]
                carries = score.get("carries") or {}
                lines += [f"## {tag}", "", f"- precondition {score['precondition']['count']}/36; CARRIES: `{carries.get('label')}` (median rec "
                          f"{carries.get('median_rec')}, ins {carries.get('median_ins')}, blk {carries.get('median_blk')}, frames ≥ 0.5: {carries.get('count')})",
                          f"- decisive: {score.get('decisive_holm')}; baselines: {score.get('baseline_holm')}", ""]
            if result.get("incidents"):
                lines += ["## Incidents", "", *[f"- {tag}: {message}" for tag, message in result["incidents"].items()], ""]
        lines += ["No label says that a head has no causal role. Every review of this run is an AI review unless a human is named.", ""]
        _write_atomic(self.file("report"), "\n".join(lines))
        self.log("rendered report.md")
        return 0


def main(argv: Sequence[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args(argv)
    runner = runner or Runner()
    try:
        return getattr(runner, args.phase)()
    except PhaseError as error:
        runner.log(f"refused: {error}")
        return 1
    except IncidentError as error:
        runner.log(f"INCIDENT: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
