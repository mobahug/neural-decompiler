#!/usr/bin/env python3
"""Run Experiment 102 through isolated phases (design revision 5, ``6f22c20``; plan revision 4, ``ceede84``).

- **``validate``** checks the pins and the real inputs (D's ids and order, the split, 011's lock, 101's record, the earlier
  ledgers' committed digests, G7's reconstruction) without a model.
- **``freeze``** (tokenizer only) applies the committed human linguistic check and writes ``confirmation-v1.json``.
- **``contract``** (authorization 0) runs 160M on the neutral prompts and the L0 pair only and writes ``contract-v1.json``.
- **``retrodict``** (authorization 1) runs MD-1 on 70M's D and its read check; on a pass it writes the candidate
  ``md1-record.json`` for the user to commit.
- **``discover``** (authorization 2) runs MD-1 once on 160M's D and writes ``discovery-160m.json`` (a result, a stop or an
  incident) for the user to commit.
- **``calibrate``** (authorization 3) runs every arm on D for each model and writes ``calibration-<model>.json``.
- **``lock``** binds everything and writes the candidate lock and preregistration for the user to commit.
- **``stage1``** (authorization 4) runs the plain prompts of C and writes the PT table for the user to commit.
- **``confirm``** (authorization 5) passes the barrier, runs every stage-2 arm once and scores.
- **``report``** recomputes every label from the saved measurements and renders the report; it may re-render.

Every phase that runs a model is run only under its authorization (design §10); the guards here refuse any key outside
the phase's ledger and any C, reserve or (before ``discover``) 160M D prompt by token sequence. The production
configuration is fixed; a test world passes another one explicitly, and it is refused against the real repository.
Exit codes follow 101: 0 done, 1 refusal (nothing recorded), 2 incident (recorded), 3 stop for review.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from neural_decompiler import attention_patterns as atp
from neural_decompiler import block0_completion as b0c
from neural_decompiler import cue_rotation as cr
from neural_decompiler import head_transport as ht
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_discovery as md1
from neural_decompiler import read_intervention as ri
from neural_decompiler import read_transfer as rt
from neural_decompiler import readout_calibration as rc
from neural_decompiler import readout_decompilation as rd
from neural_decompiler import readout_routing as rr
from neural_decompiler import upstream_localization as ul
from neural_decompiler.models import ModelSpec, load_model, seed_runtime, validate_runtime
from neural_decompiler.provenance import collect_versions

ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = f"{rt.EXPERIMENT_DIR}/run.py"
PHASES = ("validate", "freeze", "contract", "retrodict", "discover", "calibrate", "lock", "stage1", "confirm", "report")
FILES = {"confirmation": "confirmation-v1.json", "human_check": "human-linguistic-check.json", "contract": "contract-v1.json",
         "md1": "md1-record.json", "discovery": "discovery-160m.json", "lock": "preregistration-lock.json",
         "preregistration": "preregistration.md", "stage1": "stage1-table.json", "report": "report.md"}
LEDGER_RECORDS = {"020": "experiments/020-readout-decompilation/evidence/exploration-record-2026-09-22.json",
                  "021": "experiments/021-corrected-readout-confirmation/evidence/confirmation-record-2026-09-23.json",
                  "022": "experiments/022-upstream-error-localization/evidence/confirmation-record-2026-09-24.json",
                  "023": "experiments/023-block0-completion/evidence/confirmation-record-2026-09-24.json",
                  "024": "experiments/024-readout-routing-nounness/evidence/confirmation-record-2026-09-25.json",
                  "025": "experiments/025-nounness-direction-intervention/evidence/confirmation-record-2026-09-26.json"}
RECORD_101 = "experiments/101-read-component-intervention/evidence/confirmation-record-2026-10-14.json"
EARLIER = tuple(f"{n:03d}" for n in range(5, 26)) + ("101",)
MODEL_ORDER = ("p70", "p160")
G2_KEYS = ("read_error", "length_error", "direction_error")  # G2's criteria (design §9); landing is checked by pm
PhaseError = rt.PhaseError
IncidentError = rt.IncidentError


class StopForReview(RuntimeError):
    """A stop for review (exit 3): the phase's product is not written, or is written with its stop."""


# ---------------------------------------------------------------------------
# The configuration (production is literal; a test world passes another one, refused against the real repository).


@dataclass(frozen=True)
class Configuration:
    name: str
    d_ids: tuple[str, ...]
    d_split: int
    n_frames: int
    behavior_min: int
    read_check_min: int
    precondition: int
    retrodiction_expected: Mapping[str, Any]
    models: tuple[rt.ModelConfig, ...]
    read_check_median: float = md1.READ_CHECK_MEDIAN
    md1_thresholds: Mapping[str, float] = field(default_factory=lambda: {
        "concentration_delta": md1.CONCENTRATION_DELTA, "concentration_level": md1.CONCENTRATION_LEVEL, "attention_min": md1.ATTENTION_MIN,
        "joint_d1": md1.JOINT_D1, "joint_d2": md1.JOINT_D2})
    md1_thresholds_160m: Mapping[str, float] | None = None  # a test world's own 160M thresholds (production: None, the same)

    def thresholds_for(self, tag: str) -> Mapping[str, float]:
        return self.md1_thresholds_160m if (tag == "p160" and self.md1_thresholds_160m is not None) else self.md1_thresholds

    def model(self, tag: str) -> rt.ModelConfig:
        for config in self.models:
            if config.tag == tag:
                return config
        raise PhaseError(f"no model {tag!r} in the {self.name} configuration")

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "d_ids": list(self.d_ids), "d_split": self.d_split, "n_frames": self.n_frames,
                "behavior_min": self.behavior_min, "read_check_min": self.read_check_min, "read_check_median": self.read_check_median,
                "precondition": self.precondition,
                "retrodiction_expected": {"layer": self.retrodiction_expected["layer"], "read_set": list(self.retrodiction_expected["read_set"])},
                "models": [config.to_json() for config in self.models], "md1_thresholds": dict(self.md1_thresholds),
                "md1_thresholds_160m": None if self.md1_thresholds_160m is None else dict(self.md1_thresholds_160m)}


PRODUCTION = Configuration("production", tuple(rt.D_IDS), md1.D_SPLIT_SIZE, rt.N_FRAMES, md1.BEHAVIOR_MIN, md1.READ_CHECK_COUNT, rt.PRECONDITION,
                           md1.RETRODICTION_EXPECTED, (rt.P70, rt.P160))


# ---------------------------------------------------------------------------
# The inputs (production: the committed records and the local ledgers; a test world injects its own).


@dataclass(frozen=True)
class Inputs:
    d_frames: tuple[pm.Frame, ...]  # D in pool order
    labels: Mapping[str, str]  # D's prompt labels per cue (020's pool names): ref, two, three, many
    exclusions: Any
    record_101: Mapping[str, Any]  # 101's committed confirmation-v1.json (the freeze's reproduction target)
    lock_011: Mapping[str, Any]
    executed: Mapping[str, Sequence[str]]  # earlier experiments' executed prompt keys, by ledger name
    frames_by_id: Mapping[str, pm.Frame]  # every frame source, for G7
    nouns: Sequence[pm.Noun]  # the exposed nouns, in pool order
    digests: Mapping[str, Any] = field(default_factory=dict)

    def d_prompts(self, frame: pm.Frame) -> dict[str, pm.Prompt]:
        """D's four prompts of a frame with 020's labels (so 70M's untagged keys are 101's spent calibration keys)."""
        return {cue: pm.Prompt(frame, rt.CUE_TOKENS[cue], self.labels[cue]) for cue in ("ref", "two", "three", "many")}

    def spent_70m(self) -> frozenset[str]:
        return frozenset(cr.untagged(key) for key in self.executed.get("101-calibration", ()))


def _json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _frame_from_entry(entry: Mapping[str, Any]) -> pm.Frame:
    return pm.Frame(entry["template_id"], entry["frame_id"], tuple(entry["prefix_ids"]), tuple(entry["suffix_ids"]), dict(entry["cue_ids"]),
                    entry["text_template"], origin=entry.get("origin", "extension"))


def load_production_inputs(root: Path, tracked: Callable[[Path], bool]) -> Inputs:
    """The real inputs: 020's pool through ``ul.load_frozen_inputs`` (it needs the restored 020 results file), the freeze's
    exclusion sources, 101's record, 011's lock, and the local ledgers, authenticated against their committed digests
    where those exist (020–025, 101)."""
    rt.assert_frozen_blobs()
    inputs = ul.load_frozen_inputs(root, tracked=tracked)
    pool = inputs.pool
    d_frames = tuple(frame for frame in pool.frames if frame.template_id == rt.TEMPLATE)
    names: dict[int, list[str]] = {}
    for name, token_id in pool.tokens:
        names.setdefault(int(token_id), []).append(name)
    labels = {"ref": "ref"}
    for cue in ("two", "three", "many"):
        matches = names.get(rt.CUE_TOKENS[cue], [])
        if len(matches) != 1:
            raise PhaseError(f"020's pool names the cue id {rt.CUE_TOKENS[cue]} {len(matches)} times")
        labels[cue] = matches[0]
    if int(pool.reference_ids[rt.TEMPLATE]) != rt.REF[1]:
        raise PhaseError("020's coordinated reference cue is not 102's reference cue")
    exclusions = ri.exclusions_from_committed(confirmation_023=_json(root / b0c.CONFIRMATION_RELATIVE_PATH),
                                              confirmation_024=cr.load_024(root)["confirmation"], confirmation_025=ri.load_025(root),
                                              prior=cr.prior_nouns(root))
    record_101_path = root / ri.CONFIRMATION_RELATIVE_PATH
    if rc.file_sha256(record_101_path) != rt.CONFIRMATION_101_FILE_SHA256:
        raise PhaseError("101's confirmation file is not the pinned one")
    executed: dict[str, list[str]] = {}
    for experiment in EARLIER:
        path = root / f"outputs/experiment-{experiment}/results.json"
        if not path.exists():
            raise PhaseError(f"the local ledger of Experiment {experiment} is missing ({path})")
        state = _json(path)
        executed[experiment] = list(state.get("executed_prompt_keys", []))
        if experiment == "101":
            executed["101-calibration"] = list(state.get("calibration_executed", []))
    authenticated: list[str] = []
    for experiment, record_path in LEDGER_RECORDS.items():
        recorded = _json(root / record_path)["ledger"]["executed_prompt_keys_sha256"]
        if pm.sha256_text(pm.canonical_json(sorted(executed[experiment]))) != recorded:
            raise PhaseError(f"Experiment {experiment}'s local ledger does not reproduce its committed digest")
        authenticated.append(experiment)
    record_101 = _json(root / RECORD_101)
    for name, key in (("101", "executed_prompt_keys"), ("101-calibration", "calibration_executed")):
        if pm.sha256_text(pm.canonical_json(sorted(executed[name]))) != record_101[key]["sha256"]:
            raise PhaseError(f"101's local {key} does not reproduce its committed digest")
        authenticated.append(name)
    unauthenticated = [experiment for experiment in EARLIER if experiment not in authenticated]
    frames_by_id: dict[str, pm.Frame] = {frame.frame_id: frame for frame in pool.frames}
    for source in (*inputs.confirmations.values(), inputs.confirmation_020):
        for attribute in ("frames", "exposed_frames"):
            for frame in getattr(source, attribute, ()) or ():
                if isinstance(frame, pm.Frame):
                    frames_by_id.setdefault(frame.frame_id, frame)
    for frame in pm.derive_frames(inputs.manifest):
        frames_by_id.setdefault(frame.frame_id, frame)
    for relative in (ul.CONFIRMATION_RELATIVE_PATH, b0c.CONFIRMATION_RELATIVE_PATH, ri.CONFIRMATION_RELATIVE_PATH):
        for entry in _json(root / relative).get("frames", []):
            frames_by_id.setdefault(entry["frame_id"], _frame_from_entry(entry))
    digests = {"authenticated": authenticated, "unauthenticated": unauthenticated}
    return Inputs(d_frames, labels, exclusions, _json(record_101_path), inputs.lock_011, executed, frames_by_id, tuple(pool.nouns), digests)


# ---------------------------------------------------------------------------
# git helpers (injectable).


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, text=True)


def _git_tracked(path: Path) -> bool:
    return _git("ls-files", "--error-unmatch", str(path)).returncode == 0


def _git_clean(path: Path) -> bool:
    return _git("diff", "--quiet", "HEAD", "--", str(path)).returncode == 0


def _git_head() -> str:
    return _git("rev-parse", "HEAD").stdout.strip()


def _git_changed_paths(commit: str) -> list[str] | None:
    if not commit or _git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return None
    committed = _git("diff", "--no-renames", "--name-only", commit, "HEAD").stdout.splitlines()
    working = _git("diff", "--no-renames", "--name-only", "HEAD").stdout.splitlines()
    return sorted({line.strip() for line in (*committed, *working) if line.strip()})


def _load_tokenizer(spec: ModelSpec) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)


def scientific_changes(paths: Sequence[str]) -> list[str]:
    """The changed paths that are scientific (plan § Global constraints): ``src/`` and the runner; every other file of the
    experiment (the phase files, the human check, the README, ``evidence/``) is not."""
    return sorted(path for path in paths if path.startswith("src/") or path == RUNNER_PATH)


def calibration_name(tag: str, revision: int) -> str:
    return f"calibration-{tag}.json" if int(revision) == 1 else f"calibration-{tag}-r{int(revision)}.json"


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _median(values: Sequence[float]) -> float | None:
    return ri.median([float(value) for value in values])


def jsonable(value: Any) -> Any:
    """A record fit for canonical JSON's structure: string keys, lists for tuples, plain lists for tensors (non-finite
    numbers are encoded separately)."""
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().double().tolist()
    if isinstance(value, Fraction):
        return float(value)
    return value


def normalized(value: Any) -> Any:
    """``jsonable`` with non-finite numbers encoded: the form results are stored and compared in."""
    return rc.json_safe(ri.encode_nonfinite(jsonable(value)))


# ---------------------------------------------------------------------------
# Guarded measurement: every run's key must be in the ledger written before the round and runs exactly once; every
# prompt's token sequence passes the phase's guard.


class Executor:
    """One round's measurement on one model."""

    def __init__(self, *, model: Any, config: rt.ModelConfig, keys: Sequence[str], forbidden: Mapping[tuple[int, ...], str],
                 nouns: rd.NounSet, scorable: Sequence[int]) -> None:
        self.model, self.config, self.nouns, self.scorable = model, config, nouns, tuple(scorable)
        self.allowed = list(keys)
        self._allowed = frozenset(keys)
        self.forbidden = forbidden
        self.done: list[str] = []
        self.void: list[str] = []
        self._claimed: set[str] = set()

    def _claim(self, prompt: pm.Prompt, tag: str) -> str:
        key = cr.tagged_key(prompt, tag)
        if key not in self._allowed:
            raise IncidentError(f"{key} is not in the round's ledger")
        if key in self._claimed:
            raise IncidentError(f"{key} would run twice")
        sequence = tuple(int(token) for token in prompt.token_ids)
        if sequence in self.forbidden:
            raise IncidentError(f"G7: {key} is a guarded prompt ({self.forbidden[sequence]})")
        self._claimed.add(key)
        return key

    def arm(self, prompt: pm.Prompt, tag: str, *, replacements: Mapping[tuple[str, int], torch.Tensor] | None = None,
            capture_sites: Sequence[tuple[str, int]] = (), key_tag: str | None = None, landing_voids: bool = False) -> pm.PromptRun | None:
        """One arm; its ledger key is ``prompt.key|key_tag`` (``tag`` by default; stage 1 and stage 2 prefix theirs). With
        ``landing_voids`` a failed landing (``pm``'s exact-replacement check) voids the run instead of raising: in
        calibrate and confirm it is a G2 gate failure (plan § Statistics, the gate map)."""
        key = self._claim(prompt, key_tag or tag)
        try:
            run = rt.run_arm(self.model, prompt, tag, replacements=replacements, capture_sites=capture_sites)
        except pm.IncidentError as error:
            if not landing_voids:
                raise
            self.void.append(f"{key}: landing: {error}")
            return None
        self.done.append(key)
        return run

    def patch(self, prompt: pm.Prompt, spec: md1.PatchSpec, *, replacements: Mapping[tuple[str, int], torch.Tensor] | None = None,
              capture_sites: Sequence[tuple[str, int]] = ()) -> pm.PromptRun:
        key = self._claim(prompt, spec.tag)
        run = rt.run_patch(self.model, prompt, spec, replacements=replacements, capture_sites=capture_sites)
        self.done.append(key)
        return run

    def grad(self, prompt: pm.Prompt, tag: str, sites: Sequence[tuple[str, int]]) -> dict[str, Any]:
        key = self._claim(prompt, tag)
        result = rt.grad_at_sites(self.model, prompt, sites, self.nouns, scorable=self.scorable)
        self.done.append(key)
        return result

    def skip(self, prompt: pm.Prompt, tag: str, reason: str, *, key_tag: str | None = None) -> None:
        """A planned run that is void before it runs (DX-FP without a positive root): accounted, never run."""
        key = self._claim(prompt, key_tag or tag)
        self.void.append(f"{key}: {reason}")

    def finish(self) -> dict[str, Any]:
        """Exact-once accounting: every planned key ran (or was void) once."""
        accounted = set(self.done) | {entry.split(": ", 1)[0] for entry in self.void}
        if accounted != self._allowed or len(self.done) + len(self.void) != len(self.allowed):
            missing = sorted(self._allowed - accounted)
            raise IncidentError(f"exact-once accounting failed: {len(missing)} planned keys did not run (e.g. {missing[:2]})")
        return {"planned": len(self.allowed), "executed": len(self.done), "void": list(self.void),
                "sha256": pm.sha256_text(pm.canonical_json(sorted(self.done)))}

    def contrasts(self, run: pm.PromptRun) -> torch.Tensor:
        return self.nouns.contrasts(run.logits)[list(self.scorable)].double()

    def c_bar(self, run: pm.PromptRun) -> float:
        return float(self.contrasts(run).mean())


@dataclass(frozen=True)
class _SiteOnly:
    """What ``rt.g3_value`` reads of an edit: its site."""

    site: tuple[str, int]


def round0_sites(frame: pm.Frame, n_layers: int, n_heads: int) -> list[tuple[str, int]]:
    """MD-1's round-0 captures (plan § MD-1's execution): every layer's input at every position ``0…p_t`` (the profile
    patches' sources, G5 and P1 at any ``L*``), every head's result at ``p_t``, every layer's attention at ``p_t`` and the
    last layer's output at ``p_t`` (DLA)."""
    sites = [(f"RESID_PRE.L{layer}", position) for layer in range(int(n_layers)) for position in range(frame.p_t + 1)]
    sites += rt.plain_capture_sites(frame, n_layers=n_layers, n_heads=n_heads, layer=None, all_patterns=True)
    return list(dict.fromkeys(sites))


def layer_norm_scale(x: torch.Tensor, eps: float) -> float:
    centred = x.double().reshape(-1) - x.double().reshape(-1).mean()
    return float(torch.sqrt((centred * centred).mean() + float(eps)))


def footprint(edit: torch.Tensor, x_after: torch.Tensor, gamma: torch.Tensor, eps: float) -> float:
    """``‖γ ⊙ Ce‖/σ(x′)`` (plan computation 10), LayerNorm's population variance plus ``eps``."""
    return float(torch.linalg.vector_norm(gamma.double().reshape(-1) * rt.centre(edit))) / layer_norm_scale(x_after, eps)


# ---------------------------------------------------------------------------
# The runner.


@dataclass
class Runner:
    root: Path = ROOT
    config: Configuration = PRODUCTION
    model_loader: Callable[[ModelSpec], Any] = load_model
    tokenizer_loader: Callable[[ModelSpec], Any] = _load_tokenizer
    inputs_loader: Callable[[Path, Callable[[Path], bool]], Inputs] | None = None
    freeze_builder: Callable[..., dict[str, Any]] | None = None
    raw_prompt_builder: Callable[[Any], Mapping[str, pm.Prompt]] = rt.raw_prompts
    snapshot_verifier: Callable[[rt.ModelConfig], Any] = rt.verify_snapshot
    weights_loader: Callable[[Any], pm.Weights] = pm.Weights.from_model
    tracked: Callable[[Path], bool] = _git_tracked
    clean: Callable[[Path], bool] = _git_clean
    head: Callable[[], str] = _git_head
    changed_paths: Callable[[str], list[str] | None] = _git_changed_paths
    versions: Callable[[], Mapping[str, Any]] = collect_versions
    log: Callable[[str], None] = field(default_factory=lambda: lambda message: print(message, flush=True))

    def __post_init__(self) -> None:
        if Path(self.root).resolve() == ROOT.resolve():
            injected = [name for name, value, default in (
                ("configuration", self.config, PRODUCTION), ("raw_prompt_builder", self.raw_prompt_builder, rt.raw_prompts),
                ("snapshot_verifier", self.snapshot_verifier, rt.verify_snapshot), ("weights_loader", self.weights_loader, pm.Weights.from_model))
                if value != default]
            if self.inputs_loader is not None:
                injected.append("inputs_loader")
            if self.freeze_builder is not None:
                injected.append("freeze_builder")
            if injected:
                raise PhaseError(f"a test world's {injected} may never run against the real repository")

    @property
    def production(self) -> bool:
        return self.config is PRODUCTION

    # -- paths ----------------------------------------------------------------

    @property
    def experiment_dir(self) -> Path:
        return Path(self.root) / rt.EXPERIMENT_DIR

    @property
    def output_dir(self) -> Path:
        return Path(self.root) / "outputs/experiment-102"

    @property
    def state_path(self) -> Path:
        return self.output_dir / "results.json"

    def file(self, name: str) -> Path:
        return self.experiment_dir / FILES[name]

    # -- inputs and state -----------------------------------------------------

    def inputs(self) -> Inputs:
        loader = self.inputs_loader or load_production_inputs
        inputs = loader(Path(self.root), self.tracked)
        ids = tuple(frame.frame_id for frame in inputs.d_frames)
        if ids != tuple(self.config.d_ids):
            raise PhaseError(f"D's frames are not the configuration's {len(self.config.d_ids)} in pool order: {ids[:3]}…")
        return inputs

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            state = rd.load_results_state(self.state_path)
            if pm.canonical_json(state.get("configuration")) != pm.canonical_json(self.configuration_record()):
                raise PhaseError("the results state was written under another configuration")
            return state
        return {"experiment": rt.EXPERIMENT, "configuration": self.configuration_record(), "phases": {}, "ledgers": {}, "raw_frames": {}}

    def configuration_record(self) -> dict[str, Any]:
        return ri.encode_nonfinite(self.config.to_json())

    def write_state(self, state: Mapping[str, Any]) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return rr.write_state_atomic(self.state_path, rc.json_safe(jsonable(dict(state))))

    def committed_path(self, path: Path, what: str) -> dict[str, Any]:
        """A phase file that must be committed and unchanged (a refusal otherwise), with its content digest verified."""
        if not path.exists() or not self.tracked(path) or not self.clean(path):
            raise PhaseError(f"{what} must be committed, unchanged, before this phase")
        payload = _json(path)
        if "content_sha256" in payload and payload["content_sha256"] != rc.content_digest(payload):
            raise PhaseError(f"{what}'s content digest does not verify")
        return payload

    def committed(self, name: str) -> dict[str, Any]:
        return self.committed_path(self.file(name), FILES[name])

    def require_unchanged_since(self, record: Mapping[str, Any], what: str) -> None:
        """The binding table (plan § Global constraints): no scientific path changed since a record's protocol commit."""
        commit = str(record.get("protocol_commit", ""))
        changed = self.changed_paths(commit) if commit else None
        if changed is None:
            raise PhaseError(f"{what}'s protocol commit {commit!r} is not an ancestor of HEAD")
        scientific = scientific_changes(changed)
        if scientific:
            raise PhaseError(f"scientific paths changed since {what}'s commit {commit[:12]}: {scientific[:5]}")

    def write_ledger(self, state: dict[str, Any], name: str, keys: Sequence[str]) -> None:
        """A ledger on disk before any prompt of a round runs (exact-once accounting by name)."""
        if name in state["ledgers"]:
            raise PhaseError(f"the ledger {name} already exists: a round runs once")
        if len(set(keys)) != len(keys):
            raise PhaseError(f"the ledger {name} repeats a key")
        state["ledgers"][name] = list(keys)
        self.write_state(state)

    def record_incident(self, state: dict[str, Any], phase: str, error: BaseException, **extra: Any) -> int:
        entry = {"phase": phase, "type": type(error).__name__, "message": str(error) or type(error).__name__, "at": pm.utc_now(),
                 "commit": self.head(), **extra}
        block = state["phases"].setdefault(phase, {})
        block["incidents"] = list(block.get("incidents", [])) + [entry]
        block["status"] = "incident"
        self.write_state(state)
        self.log(f"INCIDENT ({phase}): {error}")
        return 2

    def write_file(self, name: str, payload: dict[str, Any], *, filename: str | None = None) -> Path:
        """A phase file in canonical JSON with its content digest (non-finite numbers encoded)."""
        encoded = ri.encode_nonfinite(jsonable(payload))
        encoded["content_sha256"] = rc.content_digest(encoded)
        path = self.experiment_dir / (filename or FILES[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(pm.canonical_json(encoded) + "\n", encoding="utf-8")
        return path

    def provenance(self) -> dict[str, Any]:
        return {"protocol_commit": self.head(), "versions": dict(self.versions()), "design": dict(rt.DESIGN), "plan": dict(rt.PLAN),
                "configuration": self.configuration_record(), "at": pm.utc_now()}

    def load(self, config: rt.ModelConfig) -> Any:
        """A counted load of one pinned model: snapshot digests first, then the runtime, then the sizes (refusals)."""
        self.snapshot_verifier(config)
        validate_runtime(config.spec)
        seed_runtime(rd.RUNTIME_SEED, config.spec.deterministic_algorithms)
        model = self.model_loader(config.spec)
        config.check(model)
        if hasattr(model, "eval"):
            model.eval()
        return model

    def nouns_for(self, model: Any, inputs: Inputs) -> tuple[rd.NounSet, tuple[int, ...]]:
        nouns = rd.NounSet.build(self.weights_loader(model), tuple(inputs.nouns), ())
        return nouns, tuple(nouns.exposed_scorable)

    # -- guards ---------------------------------------------------------------

    def confirmation_frames(self, payload: Mapping[str, Any]) -> tuple[tuple[pm.Frame, ...], tuple[pm.Frame, ...]]:
        return rt.frames_from_payload(payload, n_frames=self.config.n_frames), rt.reserve_from_payload(payload)

    def guarded(self, inputs: Inputs, payload: Mapping[str, Any], *, c: bool = True, d160: bool = False) -> dict[tuple[int, ...], str]:
        """The token sequences a phase may never run: the reserve always; C before ``stage1``; 160M's D before ``discover``."""
        frames_c, reserve = self.confirmation_frames(payload)
        out = {sequence: f"reserve {name}" for sequence, name in rt.prompt_sequences(reserve).items()}
        if c:
            out.update({sequence: f"C {name}" for sequence, name in rt.prompt_sequences(frames_c).items()})
        if d160:
            out.update({sequence: f"160M D {name}" for sequence, name in rt.prompt_sequences(inputs.d_frames).items()})
        return out

    def g7_sequences(self, inputs: Inputs, state: Mapping[str, Any] | None = None, *, exclude: Sequence[str] = ()) -> set[tuple[int, ...]]:
        """Every prompt executed before (the earlier ledgers through the frame sources, and 102's own ledgers except those
        named in ``exclude``), by token sequence; a key whose frame is in no source fails closed."""
        frames_by_id = dict(inputs.frames_by_id)
        if state is not None:
            frames_by_id.update({frame_id: _frame_from_entry(entry) for frame_id, entry in state.get("raw_frames", {}).items()})
        executed: set[tuple[int, ...]] = set()
        for name, keys in inputs.executed.items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"ledger {name}")
        for name, keys in (state or {}).get("ledgers", {}).items():
            if not any(name.startswith(prefix) for prefix in exclude):
                executed |= rt.executed_sequences(keys, frames_by_id, what=f"102 ledger {name}")
        return executed

    # -- validate -------------------------------------------------------------

    def validate(self) -> int:
        try:
            blobs = rt.assert_frozen_blobs()
            inputs = self.inputs()
            ids = [frame.frame_id for frame in inputs.d_frames]
            d1, d2 = md1.split_d(ids, self.config.d_split)
            if self.production and rc.tensor_digest(rt.space_from_lock_011(inputs.lock_011).w_c) != rt.W_C_101_SHA256:
                raise PhaseError("011's read does not reproduce 101's w_c")
            executed = self.g7_sequences(inputs)
            spent = inputs.spent_70m()
            unspent = [prompt.key for frame in inputs.d_frames for prompt in inputs.d_prompts(frame).values() if prompt.key not in spent]
            if self.production and unspent:
                raise PhaseError(f"70M's D prompts must be spent in 101's calibration: {unspent[:3]}")
        except (PhaseError, IncidentError, ValueError, KeyError) as error:
            self.log(f"validation failed: {error}")
            return 1
        self.log(f"pins {len(blobs)} verified; D {len(ids)} frames (D1 {len(d1)}, D2 {len(d2)}); 70M's D spent in 101's calibration; "
                 f"{len(executed)} executed sequences reconstructed; ledgers authenticated {inputs.digests.get('authenticated')}, "
                 f"unauthenticated {inputs.digests.get('unauthenticated')}")
        return 0

    # -- freeze ---------------------------------------------------------------

    def freeze(self) -> int:
        path = self.file("confirmation")
        if path.exists():
            raise PhaseError(f"{FILES['confirmation']} already exists; the freeze never overwrites it")
        human = self.committed("human_check")
        inputs = self.inputs()
        tokenizer = self.tokenizer_loader(self.config.models[0].spec)
        builder = self.freeze_builder or rt.freeze_payload_102
        try:
            payload = builder(tokenizer, exclusions=inputs.exclusions, human_check=human, record_101=inputs.record_101,
                              n_frames=self.config.n_frames)
        except rt.FreezeShortfall as error:
            self.log(f"freeze stopped for review: {error}; nothing was written")
            return 3
        payload = {key: value for key, value in payload.items() if key != "content_sha256"}
        frames, reserve = rt.frames_from_payload({**payload, "content_sha256": rc.content_digest(payload)}, n_frames=self.config.n_frames), \
            rt.reserve_from_payload(payload)
        rt.assert_fresh({**rt.prompt_sequences(frames), **rt.prompt_sequences(reserve)}, self.g7_sequences(inputs), what="the freeze")
        payload["protocol_commit"] = self.head()
        written = self.write_file("confirmation", payload)
        self.log(f"froze {len(frames)} frames (reserve {len(reserve)}) into {written.name}; commit it after review")
        return 0

    # -- contract -------------------------------------------------------------

    def contract(self) -> int:
        payload = self.committed("confirmation")
        state = self.load_state()
        if "discover" in state["phases"]:
            raise PhaseError("the contract may not re-run once discover has started")
        path = self.file("contract")
        if path.exists() and self.tracked(path) and self.clean(path):
            changed = self.changed_paths(str(_json(path).get("protocol_commit", "")))
            if changed is not None and not scientific_changes(changed):
                raise PhaseError("the committed contract stands: no scientific path changed since its commit")
        inputs = self.inputs()
        config = self.config.model("p160")
        prompts = dict(self.raw_prompt_builder(self.tokenizer_loader(config.spec)))
        run_prompts = {name: prompts[name] for name in prompts if name.startswith(("neutral-", "l0-"))}
        forbidden = self.guarded(inputs, payload, d160=True)
        for name, prompt in run_prompts.items():
            if tuple(prompt.token_ids) in forbidden:
                raise PhaseError(f"the contract prompt {name} is a guarded prompt")
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        block = state["phases"].setdefault("contract", {})
        attempt = len(block.get("attempts", [])) + 1
        state["raw_frames"].update({prompt.frame.frame_id: prompt.frame.to_dict() for prompt in run_prompts.values()})
        self.write_ledger(state, f"contract|{config.tag}|a{attempt}", sorted({cr.tagged_key(prompt, "CONTRACT") for prompt in run_prompts.values()}))
        provenance = self.provenance()
        try:
            record = rt.contract_measure(model, config, run_prompts, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - an exception or an interruption after the ledger is an incident
            block["attempts"] = list(block.get("attempts", [])) + [{"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": "incident"}]
            return self.record_incident(state, "contract", error, attempt=attempt)
        block["attempts"] = list(block.get("attempts", [])) + [{"attempt": attempt, "commit": provenance["protocol_commit"],
                                                                 "outcome": "stopped" if record["stops"] else "held", "stops": record["stops"]}]
        if record["stops"]:
            block["status"] = "stopped"
            block["record"] = rc.json_safe(record)
            self.write_state(state)
            self.log(f"contract stopped for review: {record['stops']}; nothing was written")
            return 3
        block["status"] = "complete"
        self.write_state(state)
        written = self.write_file("contract", {"experiment": rt.EXPERIMENT, "kind": "the 160M contract: neutral prompts and the L0 pair only",
                                               "model": config.to_json(), "record": record, **provenance,
                                               "raw_prompts": {name: list(prompt.token_ids) for name, prompt in run_prompts.items()}})
        self.log(f"contract held ({len(run_prompts)} raw prompts); tolerances {record['tolerances']}; wrote {written.name} for review and commit")
        return 0

    # -- MD-1 (shared by retrodict and discover) ------------------------------

    def _executor(self, state: dict[str, Any], ledger: str, keys: Sequence[str], *, model: Any, config: rt.ModelConfig,
                  forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int]) -> Executor:
        self.write_ledger(state, ledger, keys)
        return Executor(model=model, config=config, keys=keys, forbidden=forbidden, nouns=nouns, scorable=scorable)

    def _md1(self, state: dict[str, Any], prefix: str, *, model: Any, config: rt.ModelConfig, frames: Sequence[pm.Frame],
             prompts: Mapping[str, Mapping[str, pm.Prompt]], tolerances: Mapping[str, float], forbidden: Mapping[tuple[int, ...], str],
             nouns: rd.NounSet, scorable: Sequence[int]) -> tuple[dict[str, Any], dict[str, Any]]:
        """MD-1 in its fixed rounds (plan § MD-1's execution; design §4): round 0 (plain), round 1 (profile, singletons,
        attribution; run to completion), round 2 (joints at the profile's argmax), then the decision, the robustness map,
        the naive selections and, when ``T`` is found, the read (e)–(e‴). Returns the record and the in-memory context."""
        thresholds = self.config.thresholds_for(config.tag)
        n_layers, n_heads = config.n_layers, config.n_heads
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, d2 = md1.split_d(ids, self.config.d_split)
        heads = md1.all_heads(n_layers, n_heads)
        weights = self.weights_loader(model)
        accounting: dict[str, Any] = {}
        record: dict[str, Any] = {"model": config.to_json(), "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
                                  "configuration_thresholds": dict(thresholds), "d1": list(d1), "d2": list(d2)}

        # Round 0: the plain runs.
        specs0 = md1.round0_specs(ids)
        ex = self._executor(state, f"{prefix}|R0", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs0], model=model,
                            config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        plain: dict[str, dict[str, pm.PromptRun]] = {frame_id: {} for frame_id in ids}
        for spec in specs0:
            plain[spec.frame_id][spec.prompt] = ex.patch(prompts[spec.frame_id][spec.prompt], spec,
                                                         capture_sites=round0_sites(frame_of[spec.frame_id], n_layers, n_heads))
        accounting["R0"] = ex.finish()
        c_ref = {frame_id: ex.c_bar(plain[frame_id]["ref"]) for frame_id in ids}
        shift: dict[str, dict[str, float]] = {frame_id: {} for frame_id in ids}
        for spec in specs0:
            shift[spec.frame_id][spec.tag] = ex.c_bar(plain[spec.frame_id][spec.prompt]) - c_ref[spec.frame_id]
        full = {frame_id: md1.full_shift(shift, frame_id) for frame_id in ids}
        behavior = md1.behavior(full, ids, minimum=self.config.behavior_min)
        record.update({"behavior": behavior, "full_shift": full})
        context: dict[str, Any] = {"plain": plain, "full": full, "c_ref": c_ref, "ids": ids, "frame_of": frame_of}
        if not behavior["passes"]:
            record.update({"stop": md1.STOP_BEHAVIOR, "found": False, "accounting": accounting})
            return record, context

        # Round 1: the profile patches, every head's singleton, the attribution passes (to completion).
        specs1 = md1.round1_specs(ids, d1, n_layers, n_heads)
        ex = self._executor(state, f"{prefix}|R1", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs1], model=model,
                            config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        attribution: dict[str, dict[str, float]] = {}
        gradient_gaps: dict[str, float] = {}
        g3_max = 0.0
        for spec in specs1:
            frame = frame_of[spec.frame_id]
            prompt = prompts[spec.frame_id][spec.prompt]
            parsed = md1.parse_tag(spec.tag)
            if parsed["kind"] == "GRAD":
                result = ex.grad(prompt, spec.tag, [(label, frame.p_t) for label in heads])
                gradient_gaps[spec.frame_id] = abs(result["c_bar"] - c_ref[spec.frame_id])
                attribution[spec.frame_id] = {}
                for label in heads:
                    change = (plain[spec.frame_id]["two"].slice((label, frame.p_t)).double() - plain[spec.frame_id]["ref"].slice((label, frame.p_t)).double()).reshape(-1)
                    contribution = float(change @ result["gradients"][(label, frame.p_t)].double())
                    attribution[spec.frame_id][label] = md1.signed_by_shift(contribution, full[spec.frame_id])
                continue
            source = "two" if parsed["direction"] == md1.INSTALL else "ref"
            replacements = {}
            for key, position in spec.sites:
                index = frame.p_c if position == "p_c" else frame.p_t
                replacements[(key, index)] = plain[spec.frame_id][source].slice((key, index)).clone()
            capture: list[tuple[str, int]] = []
            site = next(iter(replacements))
            if parsed["kind"] in ("PROFc", "PROFt"):
                layer = int(site[0].rsplit("L", 1)[1])
                capture = [site, (f"RESID_POST.L{layer}", site[1]), (f"L{layer:02d}.MLP", site[1])]
                capture += [(md1.head_label(layer, h), site[1]) for h in range(n_heads)]
            run = ex.patch(prompt, spec, replacements=replacements, capture_sites=capture)
            shift[spec.frame_id][spec.tag] = ex.c_bar(run) - c_ref[spec.frame_id]
            if parsed["kind"] in ("PROFc", "PROFt"):
                value = rt.g3_value(run, _SiteOnly(site), weights, n_heads=n_heads)
                if value is not None:
                    g3_max = max(g3_max, value)
                    if value > tolerances["G3"]:
                        raise IncidentError(f"G3: {spec.tag} in {spec.frame_id} passes through with error {value:.3g} > {tolerances['G3']:.3g}")
                if parsed["kind"] == "PROFc" and parsed["detail"] == "L00" and not torch.equal(run.logits, plain[spec.frame_id][source].logits):
                    raise IncidentError(f"G0: the L0 patch at p_c does not reproduce the {source} prompt in {spec.frame_id} bit for bit")
        accounting["R1"] = ex.finish()
        profiles = md1.profiles(shift, ids, n_layers)
        profile = md1.layer_profile(profiles["r_c"], n_layers, delta=thresholds["concentration_delta"], level=thresholds["concentration_level"])
        attention_by_frame: dict[str, dict[str, float]] = {}
        for frame_id in ids:
            frame = frame_of[frame_id]
            attention_by_frame[frame_id] = {}
            for layer in range(n_layers):
                rows = [plain[frame_id][cue].vector((f"ATTN_PATTERN.L{layer}", frame.p_t)).double() for cue in ("ref", "two")]
                for h in range(n_heads):
                    attention_by_frame[frame_id][md1.head_label(layer, h)] = 0.5 * float(rows[0][h, frame.p_c] + rows[1][h, frame.p_c])
        attention_all = md1.head_medians(attention_by_frame, full, d1)
        singleton_d1 = md1.head_recoveries(shift, d1, heads)
        singleton_d2 = md1.head_recoveries(shift, d2, heads)
        dla_by_frame = self._dla(plain, d1, frame_of, heads, weights, nouns, scorable, full, n_layers)
        dla = md1.head_medians(dla_by_frame, full, d1)
        attribution_medians = md1.head_medians(attribution, full, d1)

        # Round 2: the joint patches at the profile's argmax (run even after a (c) stop, for the map).
        needed: tuple[tuple[str, ...], ...] = ()
        joint_d1: dict[tuple[str, ...], float | None] = {}
        joint_d2: dict[tuple[str, ...], float | None] = {}
        if profile["layer"] is not None:
            attention_levels = tuple(sorted(set(md1.ROBUSTNESS_ATTENTION) | {float(thresholds["attention_min"])}))
            needed = md1.required_prefixes(attention_all, singleton_d1, int(profile["layer"]), n_heads, thresholds=attention_levels)
            specs2 = md1.round2_specs(ids, needed)
            ex = self._executor(state, f"{prefix}|R2", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs2], model=model,
                                config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
            for spec in specs2:
                frame = frame_of[spec.frame_id]
                source = "two" if md1.parse_tag(spec.tag)["direction"] == md1.INSTALL else "ref"
                replacements = {(label, frame.p_t): plain[spec.frame_id][source].slice((label, frame.p_t)).clone() for label, _ in spec.sites}
                run = ex.patch(prompts[spec.frame_id][spec.prompt], spec, replacements=replacements)
                shift[spec.frame_id][spec.tag] = ex.c_bar(run) - c_ref[spec.frame_id]
            accounting["R2"] = ex.finish()
            joint_d1 = md1.joint_recoveries(shift, d1, needed)
            joint_d2 = md1.joint_recoveries(shift, d2, needed)

        discovery = md1.decide(behavior_record=behavior, profile=profile, attention=attention_all, singleton_d1=singleton_d1, joint_d1=joint_d1,
                               joint_d2=joint_d2, n_heads=n_heads, attention_min=thresholds["attention_min"],
                               joint_threshold_d1=thresholds["joint_d1"], joint_threshold_d2=thresholds["joint_d2"])
        robustness = md1.robustness_map(behavior_record=behavior, r_c=profiles["r_c"], n_layers=n_layers, attention=attention_all,
                                        singleton_d1=singleton_d1, joint_d1=joint_d1, joint_d2=joint_d2, n_heads=n_heads)
        naive = md1.naive_selections(attention_all=attention_all, dla=dla, singleton_all=singleton_d1)
        record.update({
            "stop": discovery.stop, "found": discovery.found, "layer": discovery.layer,
            "read_set": None if discovery.read_set is None else list(discovery.read_set), "discovery": discovery.to_json(),
            "profile": profile, "r_t": profiles["r_t"], "attention": attention_all, "singleton_d1": singleton_d1, "singleton_d2": singleton_d2,
            "joint_d1": {"+".join(prefix): value for prefix, value in joint_d1.items()},
            "joint_d2": {"+".join(prefix): value for prefix, value in joint_d2.items()}, "required_prefixes": ["+".join(p) for p in needed],
            "robustness_map": robustness, "naive": naive, "dla": dla, "attribution": attribution_medians,
            "gates": {"G3_max": g3_max, "GG_gaps_max": max(gradient_gaps.values(), default=0.0), "GG_note": "recorded only"},
            "accounting": accounting})
        context.update({"shift": shift, "discovery": discovery})
        if discovery.found:
            record["read"], context["read"] = self._md1_read(model, discovery, plain, ids, frame_of, full, n_heads)
        return record, context

    def _dla(self, plain: Mapping[str, Mapping[str, pm.PromptRun]], frames: Sequence[str], frame_of: Mapping[str, pm.Frame], heads: Sequence[str],
             weights: pm.Weights, nouns: rd.NounSet, scorable: Sequence[int], full: Mapping[str, float], n_layers: int) -> dict[str, dict[str, float]]:
        """DLA per D1 frame (plan computation 5): ``⟨γ_f ⊙ C(ΔT_h), ū⟩/σ_ref`` with ``ū`` the mean scorable ``Δw`` row and
        ``σ_ref`` the final LayerNorm's scale of the ``ref`` run at ``p_t``, signed in the direction of the shift."""
        u_bar = nouns.dw[list(scorable)].double().mean(dim=0)
        gamma = weights.ln_final_w.double().reshape(-1)
        out: dict[str, dict[str, float]] = {}
        for frame_id in frames:
            frame = frame_of[frame_id]
            sigma = layer_norm_scale(plain[frame_id]["ref"].slice((f"RESID_POST.L{n_layers - 1}", frame.p_t)), weights.eps)
            out[frame_id] = {}
            for label in heads:
                change = (plain[frame_id]["two"].slice((label, frame.p_t)).double() - plain[frame_id]["ref"].slice((label, frame.p_t)).double()).reshape(-1)
                out[frame_id][label] = md1.signed_by_shift(float((gamma * rt.centre(change)) @ u_bar) / sigma, full[frame_id])
        return out

    def _md1_read(self, model: Any, discovery: md1.Discovery, plain: Mapping[str, Mapping[str, pm.PromptRun]], ids: Sequence[str],
                  frame_of: Mapping[str, pm.Frame], full: Mapping[str, float], n_heads: int) -> tuple[dict[str, Any], dict[str, Any]]:
        """Steps (e)–(e‴) (design §4): the read, the held-out axis, P1 (k = 1), the position geometry, the value-path share,
        and G1 (an incident on failure)."""
        layer, read_set = int(discovery.layer), tuple(discovery.read_set)
        weights_by_head: dict[str, ht.HeadWeights] = {}
        axes, covectors, held_axes, held_covectors = [], [], [], []
        for label in read_set:
            head_layer, head = md1.label_parts(label)
            weights_by_head[label] = ht.HeadWeights.from_model(model, head_layer, head)
            w = weights_by_head[label]

            def change(frame_id: str, cue: str) -> torch.Tensor:
                p_t = frame_of[frame_id].p_t
                return (plain[frame_id][cue].slice((label, p_t)).double() - plain[frame_id]["ref"].slice((label, p_t)).double()).reshape(-1)

            axis = md1.output_axis([change(frame_id, "two") for frame_id in ids])
            held = md1.output_axis([change(frame_id, cue) for frame_id in ids for cue in ("three", "many")])
            axes.append(axis)
            covectors.append(md1.read_covector(w.ln_w, w.W_V, w.W_O, axis))
            held_axes.append(held)
            held_covectors.append(md1.read_covector(w.ln_w, w.W_V, w.W_O, held))
        space = rt.ReadSpace.from_covectors(covectors, axes)
        held_space = rt.ReadSpace.from_covectors(held_covectors, held_axes)
        g1 = {"primary": rt.g1_space(model, space, layer, read_set), "held_out": rt.g1_space(model, held_space, layer, read_set)}
        if not (g1["primary"]["passes"] and g1["held_out"]["passes"]):
            raise IncidentError(f"G1: MD-1's read does not recompute from the weights ({g1})")
        x_key = f"RESID_PRE.L{layer}"

        def x(frame_id: str, cue: str, position: str = "p_c") -> torch.Tensor:
            frame = frame_of[frame_id]
            return plain[frame_id][cue].slice((x_key, frame.p_c if position == "p_c" else frame.p_t)).double().reshape(-1)

        def attention(frame_id: str, cue: str, head: int, key: str) -> float:
            frame = frame_of[frame_id]
            row = plain[frame_id][cue].vector((f"ATTN_PATTERN.L{layer}", frame.p_t)).double()
            return float(row[head, frame.p_c if key == "p_c" else frame.p_t])

        p1: dict[str, Any] = {"label": "NOT_TESTED_MULTI_HEAD"}
        if len(read_set) == 1:
            label = read_set[0]
            _, head = md1.label_parts(label)
            w = weights_by_head[label]
            measured, predicted = [], []
            for frame_id in ids:
                p_t = frame_of[frame_id].p_t
                a_c, sigma_c = attention(frame_id, "ref", head, "p_c"), w.scale(x(frame_id, "ref"))
                for cue in ("two", "three", "many"):
                    d_t = (plain[frame_id][cue].slice((label, p_t)).double() - plain[frame_id]["ref"].slice((label, p_t)).double()).reshape(-1)
                    measured.append(float(d_t @ axes[0]))
                    predicted.append((a_c / sigma_c) * float((x(frame_id, cue) - x(frame_id, "ref")) @ covectors[0]))
            r2 = md1.r_squared(measured, predicted)
            p1 = {"r2": r2, "label": md1.p1_label(r2), "pairs": len(measured)}
        geometry = {}
        for index, label in enumerate(read_set):
            _, head = md1.label_parts(label)
            w = weights_by_head[label]
            geometry[label] = md1.position_geometry(
                w_c=covectors[index], axis=axes[index],
                attention_c=_median([attention(f, "ref", head, "p_c") for f in ids]), sigma_c=_median([w.scale(x(f, "ref")) for f in ids]),
                attention_t=_median([attention(f, "ref", head, "p_t") for f in ids]), sigma_t=_median([w.scale(x(f, "ref", "p_t")) for f in ids]))
        pairs = {frame_id: rt.pair_geometry(x(frame_id, "ref"), x(frame_id, "two"), space) for frame_id in ids}
        evaluable = md1.position_evaluable([pair.perp_ratio for pair in pairs.values()])
        shares = []
        for frame_id in ids:
            if md1.weak(full[frame_id]):
                continue
            p_t = frame_of[frame_id].p_t
            e = x(frame_id, "two") - x(frame_id, "ref")
            delta_v, delta_t = torch.zeros_like(e), torch.zeros_like(e)
            for label in read_set:
                _, head = md1.label_parts(label)
                w = weights_by_head[label]
                delta_v = delta_v + attention(frame_id, "ref", head, "p_c") * ((w.normalize(x(frame_id, "ref") + e) - w.normalize(x(frame_id, "ref"))) @ w.W_V @ w.W_O)
                delta_t = delta_t + (plain[frame_id]["two"].slice((label, p_t)).double() - plain[frame_id]["ref"].slice((label, p_t)).double()).reshape(-1)
            shares.append(ri.ratio(float(delta_v @ delta_t), float(delta_t @ delta_t)))
        read = {"layer": layer, "read_set": list(read_set), "k": len(read_set), "space": rt.space_to_json(space), "held_out": rt.space_to_json(held_space),
                "g1": g1, "p1": p1, "position_geometry": geometry, "position_evaluable": evaluable,
                "value_path_share": {"median": _median(shares), "frames": len(shares)},
                "principal_cosine_held_out": rt.principal_cosine(space, held_space)}
        return read, {"space": space, "held_out": held_space, "layer": layer, "read_set": read_set, "weights": weights_by_head, "pairs": pairs}

    def discovery_functions(self) -> dict[str, Any]:
        """The runner's own discovery-path functions, digested into the MD-1 and discovery records (review 3 S-2)."""
        return {"run.round0_sites": round0_sites, "run.layer_norm_scale": layer_norm_scale, "run.Executor": Executor,
                "run.Runner._md1": Runner._md1, "run.Runner._dla": Runner._dla, "run.Runner._md1_read": Runner._md1_read,
                "run.Runner._read_check": Runner._read_check}

    def _read_check(self, state: dict[str, Any], prefix: str, *, model: Any, config: rt.ModelConfig, context: Mapping[str, Any],
                    prompts: Mapping[str, Mapping[str, pm.Prompt]], tolerances: Mapping[str, float], forbidden: Mapping[tuple[int, ...], str],
                    nouns: rd.NounSet, scorable: Sequence[int]) -> dict[str, Any]:
        """The retrodiction's read check (design §4.4): MD-1's own 70M read with its matched off-read control (BREAD, BOFF)
        on D, with G2 and G3 (incidents); ``N_f`` and ``S_f`` against 30 of 36 with medians ≥ 0.5."""
        read = context["read"]
        reads = rt.ModelReads(config.tag, read["layer"], read["read_set"], read["space"], read["held_out"], read["space"], "md1")
        names = ("NEC-BREAD", "SUF-BREAD", "NEC-BOFF", "SUF-BOFF")
        arms = [rt.Arm(name, "two", rt.definition_of(name)) for name in names]
        ids, frame_of, plain, full, c_ref = context["ids"], context["frame_of"], context["plain"], context["full"], context["c_ref"]
        keys = [cr.tagged_key(prompts[f]["ref" if arm.prompt == "ref" else "two"], arm.tag) for f in ids for arm in arms]
        ex = self._executor(state, f"{prefix}|RC", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        weights = self.weights_loader(model)
        empty = rt.FrozenDirections({}, {}, {})
        fractions: dict[str, dict[str, float]] = {}
        worst_g2 = 0.0
        for frame_id in ids:
            frame = frame_of[frame_id]
            plain_state = rt.PlainState(frame, {cue: plain[frame_id][cue].slices for cue in ("ref", "two")})
            pair = rt.pair_geometry(plain_state.vector("ref", f"RESID_PRE.L{reads.layer}", "p_c"), plain_state.vector("two", f"RESID_PRE.L{reads.layer}", "p_c"),
                                    reads.positive_control)
            fractions[frame_id] = {}
            for arm in arms:
                plan = rt.arm_edit(arm, plain_state, reads, empty, model_tag=config.tag)
                sites = rt.arm_capture_sites(plan, frame, layer=reads.layer, n_layers=config.n_layers, n_heads=config.n_heads, read_set=reads.read_set)
                run = ex.arm(prompts[frame_id]["ref" if arm.prompt == "ref" else "two"], arm.tag, replacements=plan.replacements, capture_sites=sites)
                g2 = rt.g2_values_102(plan, run.slice(plan.site), reads, pair)
                worst = max((g2.get(key, 0.0) for key in G2_KEYS), default=0.0)
                worst_g2 = max(worst_g2, worst)
                if worst > tolerances["G2"]:
                    raise IncidentError(f"G2: {arm.tag} in {frame_id}: {g2}")
                g3 = rt.g3_value(run, plan, weights, n_heads=config.n_heads)
                if g3 is not None and g3 > tolerances["G3"]:
                    raise IncidentError(f"G3: {arm.tag} in {frame_id}: {g3:.3g}")
                fractions[frame_id][arm.name] = ri.ratio(ex.c_bar(run) - c_ref[frame_id], full[frame_id])
        accounting = ex.finish()
        n_values, s_values = [], []
        for frame_id in ids:
            f = fractions[frame_id]
            if md1.weak(full[frame_id]):
                n_values.append(-math.inf)
                s_values.append(-math.inf)
            else:
                n_values.append(f["NEC-BOFF"] - f["NEC-BREAD"])
                s_values.append(f["SUF-BREAD"] - f["SUF-BOFF"])
        check = md1.read_check(n_values, s_values, minimum=self.config.read_check_min, median_floor=self.config.read_check_median)
        return {**check, "fractions": fractions, "G2_max": worst_g2, "accounting": accounting}

    def primary_70m(self, inputs: Inputs) -> tuple[rt.ReadSpace, int, tuple[str, ...]]:
        """70M's primary read: C004's variable, 011's ``w_c`` at ``RESID_PRE.L3`` with ``L03.H04`` (a test world puts its own
        read in its injected lock)."""
        if self.production:
            return rt.space_from_lock_011(inputs.lock_011), md1.RETRODICTION_EXPECTED["layer"], tuple(md1.RETRODICTION_EXPECTED["read_set"])
        lock = inputs.lock_011
        return rt.space_from_json(lock["test_space"]), int(lock["test_layer"]), tuple(lock["test_read_set"])

    # -- retrodict ------------------------------------------------------------

    def retrodict(self, *, defect_review: str | None = None, revision_review: str | None = None) -> int:
        payload = self.committed("confirmation")
        self.committed("contract")
        state = self.load_state()
        if "discover" in state["phases"]:
            raise PhaseError("the retrodiction may not re-run once discover has started")
        block = state["phases"].setdefault("retrodict", {})
        attempts = list(block.get("attempts", []))
        kind = "first"
        if attempts:
            last = attempts[-1]
            if last["outcome"] == "passed":
                raise PhaseError("the retrodiction passed; it is not re-run")
            if (defect_review is None) == (revision_review is None):
                raise PhaseError("a retrodiction re-run names exactly one of --defect-review or --revision-review")
            review = Path(self.root) / (defect_review or revision_review)
            if not review.exists() or not self.tracked(review) or not self.clean(review):
                raise PhaseError("the re-run's review file must be committed")
            changed = self.changed_paths(last["commit"])
            if defect_review is not None:
                kind = "defect"
                if changed is None or not scientific_changes(changed):
                    raise PhaseError("a defect re-run needs a committed code fix since the last attempt")
                if md1.VERSION != last["version"] or pm.canonical_json(md1.THRESHOLDS) != pm.canonical_json(last["thresholds"]):
                    raise PhaseError("a defect fix may not change MD-1's version or thresholds (that is a revision)")
            else:
                kind = "revision"
                revisions = sum(1 for attempt in attempts if attempt["kind"] == "revision")
                if last["outcome"] != "RETRODICTION_FAILED" or revisions >= md1.REVISION_CAP:
                    raise PhaseError("a revision follows a recorded RETRODICTION_FAILED, once")
                if md1.VERSION in {attempt["version"] for attempt in attempts} or md1.VERSION != "MD-1 v2":
                    raise PhaseError("a revision runs MD-1 v2")
        inputs = self.inputs()
        config = self.config.model("p70")
        prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in inputs.d_frames}
        if self.production:
            spent = inputs.spent_70m()
            unspent = [prompt.key for group in prompts.values() for prompt in group.values() if prompt.key not in spent]
            if unspent:
                raise PhaseError(f"70M's D prompts must be spent in 101's calibration: {unspent[:3]}")
        forbidden = self.guarded(inputs, payload)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        attempt = len(attempts) + 1
        prefix = f"retrodict|{config.tag}|a{attempt}"
        provenance = self.provenance()
        entry = {"attempt": attempt, "kind": kind, "commit": provenance["protocol_commit"], "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
                 "review": defect_review or revision_review}
        try:
            record, context = self._md1(state, prefix, model=model, config=config, frames=inputs.d_frames, prompts=prompts,
                                        tolerances=rt.TOLERANCES_70M, forbidden=forbidden, nouns=nouns, scorable=scorable)
            check = None
            if record["found"]:
                check = self._read_check(state, prefix, model=model, config=config, context=context, prompts=prompts,
                                         tolerances=rt.TOLERANCES_70M, forbidden=forbidden, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - after a ledger, any exception or interruption is an incident
            if not any(name.startswith(prefix) for name in state["ledgers"]):
                raise
            block["attempts"] = attempts + [{**entry, "outcome": "incident"}]
            return self.record_incident(state, "retrodict", error, attempt=attempt)
        discovery = context["discovery"] if "discovery" in context else md1.Discovery(record["stop"], None, None, {})
        verdict = md1.retrodiction_passes(discovery, read_check_record=check or {"passes": False},
                                          expected=self.config.retrodiction_expected)
        if record["found"] and len(record["read"]["read_set"]) == 1 and self.production:
            w_011 = rt.space_from_lock_011(inputs.lock_011).w_c
            w_md1 = context["read"]["space"].w_c
            verdict["cos_w_c_md1_011"] = float(w_md1 @ w_011) / float(torch.linalg.vector_norm(w_md1) * torch.linalg.vector_norm(w_011))
        outcome = "passed" if verdict["passes"] else "RETRODICTION_FAILED"
        block["attempts"] = attempts + [{**entry, "outcome": outcome}]
        block["record"] = normalized({"md1": record, "read_check": check, "retrodiction": verdict})
        block["status"] = "passed" if verdict["passes"] else "failed"
        self.write_state(state)
        if not verdict["passes"]:
            self.log(f"RETRODICTION_FAILED (attempt {attempt}, {kind}): structural {verdict['structural']}, read check {verdict['read_check']}; "
                     "no MD-1 record was written (design §4.4: a revision once, or a reviewed defect fix)")
            return 3
        written = self.write_file("md1", {"experiment": rt.EXPERIMENT, "kind": "the MD-1 record (the user commits it before discover)",
                                          "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
                                          "md1_source_sha256": rc.file_sha256(Path(md1.__file__)),
                                          "discovery_path": rt.discovery_path_digests(self.discovery_functions()),
                                          "retrodiction": {"attempt": attempt, "kind": kind, "md1": record, "read_check": check, "verdict": verdict},
                                          **provenance})
        self.log(f"the retrodiction passed (L*={record['layer']}, T={record['read_set']}); wrote {written.name} for review; THE USER COMMITS IT")
        return 0

    # -- discover -------------------------------------------------------------

    def discover(self) -> int:
        payload = self.committed("confirmation")
        md1_record = self.committed("md1")
        contract = self.committed("contract")
        self.require_unchanged_since(md1_record, FILES["md1"])
        self.require_unchanged_since(contract, FILES["contract"])
        if md1_record["discovery_path"] != rt.discovery_path_digests(self.discovery_functions()):
            raise PhaseError("the discovery path's functions differ from the MD-1 record's digests")
        if md1_record["version"] != md1.VERSION or pm.canonical_json(md1_record["thresholds"]) != pm.canonical_json(md1.THRESHOLDS):
            raise PhaseError("MD-1's version or thresholds differ from the committed MD-1 record")
        state = self.load_state()
        if "discover" in state["phases"]:
            raise PhaseError("the 160M discovery runs once and is never re-run")
        inputs = self.inputs()
        config = self.config.model("p160")
        prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in inputs.d_frames}
        d_keys = {cr.untagged(cr.tagged_key(prompt, "x")) for group in prompts.values() for prompt in group.values()}
        for name, keys in state["ledgers"].items():
            if f"|{config.tag}|" in name and d_keys & {cr.untagged(key) for key in keys}:
                raise PhaseError(f"a 160M D prompt is already in the 102 ledger {name}")
        forbidden = self.guarded(inputs, payload)
        tolerances = dict(contract["record"]["tolerances"])
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        prefix = f"discover|{config.tag}"
        provenance = self.provenance()
        state["phases"]["discover"] = {"status": "running", "commit": provenance["protocol_commit"], "started": pm.utc_now()}
        self.write_state(state)
        base = {"experiment": rt.EXPERIMENT, "kind": "the 160M discovery record (the user commits it after the integrity review)",
                "md1_record_sha256": rc.file_sha256(self.file("md1")), "contract_sha256": rc.file_sha256(self.file("contract")),
                "discovery_path": rt.discovery_path_digests(self.discovery_functions()), **provenance}
        try:
            record, _ = self._md1(state, prefix, model=model, config=config, frames=inputs.d_frames, prompts=prompts, tolerances=tolerances,
                                  forbidden=forbidden, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
            if not any(name.startswith(prefix) for name in state["ledgers"]):
                del state["phases"]["discover"]
                self.write_state(state)
                raise
            code = self.record_incident(state, "discover", error)
            ledgers = {name: pm.sha256_text(pm.canonical_json(sorted(keys))) for name, keys in state["ledgers"].items() if name.startswith(prefix)}
            self.write_file("discovery", {**base, "status": "incident", "verdict": "NOT_INTERPRETABLE", "incidents": state["phases"]["discover"]["incidents"],
                                          "ledgers": ledgers})
            return code
        status = "result" if record["found"] else "stop"
        state["phases"]["discover"].update({"status": status, "stop": record["stop"]})
        self.write_state(state)
        written = self.write_file("discovery", {**base, "status": status, "stop": record["stop"], "md1": record})
        self.log(f"the 160M discovery: {status} ({record['stop'] or 'L*=' + str(record['layer']) + ', T=' + str(record['read_set'])}); wrote "
                 f"{written.name}; an integrity-only review follows; THE USER COMMITS IT")
        return 0

    # -- the battery (calibrate and confirm) ------------------------------------

    def _reads(self, tag: str, inputs: Inputs, md1_record: Mapping[str, Any], discovery: Mapping[str, Any]) -> tuple[rt.ModelReads, dict[str, Any]]:
        """Each model's reads (plan § Each model's reads): 70M's primary is C004's variable, its held-out axis and positive
        control MD-1's 70M read; 160M's primary and held-out axis are MD-1's 160M read."""
        if tag == "p70":
            primary, layer, read_set = self.primary_70m(inputs)
            retro = md1_record["retrodiction"]["md1"]
            read = retro["read"]
            if int(read["layer"]) != layer or tuple(read["read_set"]) != read_set:
                raise PhaseError("the MD-1 record's 70M read is not at C004's layer and head")
            reads = rt.ModelReads("p70", layer, read_set, primary, rt.space_from_json(read["held_out"]), rt.space_from_json(read["space"]), "lock_011")
            return reads, dict(retro["naive"])
        record = discovery["md1"]
        read = record["read"]
        reads = rt.ModelReads("p160", int(read["layer"]), tuple(read["read_set"]), rt.space_from_json(read["space"]),
                              rt.space_from_json(read["held_out"]), None, "md1")
        return reads, dict(record["naive"])

    def _schedule(self, tag: str, reads: rt.ModelReads, naive: Mapping[str, Any]) -> tuple[rt.Arm, ...]:
        config = self.config.model(tag)
        return rt.arm_schedule(model=tag, k=reads.k, layer=reads.layer, n_layers=config.n_layers, n_heads=config.n_heads,
                               read_set=reads.read_set, naive=naive)

    @staticmethod
    def _label_of(arm: rt.Arm) -> str:
        return "ref" if arm.prompt == "ref" else arm.cue

    def _plain_keys(self, frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]], schedule: Sequence[rt.Arm],
                    key_prefix: str = "") -> list[str]:
        plain = [arm for arm in schedule if arm.name in rt.PLAIN_TAGS]
        return [cr.tagged_key(prompts[frame.frame_id][self._label_of(arm)], key_prefix + arm.tag) for frame in frames for arm in plain]

    def _arm_keys(self, frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]], schedule: Sequence[rt.Arm],
                  key_prefix: str = "") -> list[str]:
        edited = [arm for arm in schedule if arm.name not in rt.PLAIN_TAGS]
        return [cr.tagged_key(prompts[frame.frame_id][self._label_of(arm)], key_prefix + arm.tag) for frame in frames for arm in edited]

    def _plain_runs(self, ex: Executor, frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]], schedule: Sequence[rt.Arm],
                    config: rt.ModelConfig, layer: int, *, key_prefix: str = "") -> dict[str, dict[str, pm.PromptRun]]:
        plain_arms = [arm for arm in schedule if arm.name in rt.PLAIN_TAGS]
        runs: dict[str, dict[str, pm.PromptRun]] = {}
        for frame in frames:
            sites = rt.plain_capture_sites(frame, n_layers=config.n_layers, n_heads=config.n_heads, layer=layer)
            runs[frame.frame_id] = {}
            for arm in plain_arms:
                label = self._label_of(arm)
                runs[frame.frame_id][label] = ex.arm(prompts[frame.frame_id][label], arm.tag, capture_sites=sites, key_tag=key_prefix + arm.tag)
        return runs

    def _gamma_eps(self, model: Any, weights: pm.Weights, config: rt.ModelConfig, site_key: str) -> tuple[torch.Tensor, float]:
        """The attention LayerNorm gain and eps of the block whose input an edit changes (plan computation 10): block ``l``
        for ``RESID_PRE.l``, block ``l + 1`` for ``RESID_POST.l``, the final LayerNorm after the last layer."""
        layer = int(site_key.rsplit("L", 1)[1]) + (1 if site_key.startswith("RESID_POST.") else 0)
        if layer >= config.n_layers:
            return weights.ln_final_w.double().reshape(-1), float(weights.eps)
        block = ht.HeadWeights.from_model(model, layer, 0)
        return block.ln_w.double().reshape(-1), float(block.eps)

    def _g5_plain(self, model: Any, run: pm.PromptRun, frame: pm.Frame, reads: rt.ModelReads) -> dict[str, float]:
        """G5 for the -V head arms (plan § The capture set): ``T``'s rows and outputs (along each head's write axis)
        recomputed from the plain run's inputs ``RESID_PRE.L*@0…p_t``, against the captures."""
        layer, p_t = reads.layer, frame.p_t
        program = atp.LayerProgram.from_model(model, layer)
        reference = atp.ReferenceRow(program, [run.slice((f"RESID_PRE.L{layer}", k)).double().reshape(-1) for k in range(p_t + 1)])
        rows = run.vector((f"ATTN_PATTERN.L{layer}", p_t)).double()[:, : p_t + 1]
        outputs = torch.einsum("hk,hkd->hd", reference.A_ref, program.output(reference.values))
        row_error = output_error = 0.0
        for index, label in enumerate(reads.read_set):
            _, head = md1.label_parts(label)
            row_error = max(row_error, float((reference.A_ref[head] - rows[head]).abs().max()))
            axis = reads.primary.write_axes[index].double()
            output_error = max(output_error, abs(float((outputs[head] - run.slice((label, p_t)).double().reshape(-1)) @ axis)))
        return {"row": row_error, "output": output_error}

    def _arm_runs(self, ex: Executor, frames: Sequence[pm.Frame], prompts: Mapping[str, Mapping[str, pm.Prompt]], schedule: Sequence[rt.Arm],
                  reads: rt.ModelReads, directions: rt.FrozenDirections, plain: Mapping[str, Mapping[str, pm.PromptRun]], *, model: Any,
                  config: rt.ModelConfig, weights: pm.Weights, tolerances: Mapping[str, float], key_prefix: str = "",
                  precision: torch.Tensor | None = None) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
        """Every edited arm of the schedule, frame by frame in schedule order (plan computations 6–10), with G2, G3, NOOP
        and G5 checked per arm; returns the measurements per frame and tag and the gate failures per tag."""
        layer, read_set = reads.layer, reads.read_set
        head_weights: dict[str, ht.HeadWeights] = {}
        for label in read_set:
            head_layer, head = md1.label_parts(label)
            head_weights[label] = ht.HeadWeights.from_model(model, head_layer, head)
        spaces = {"primary": reads.primary, "held_out": reads.held_out, "positive_control": reads.positive_control}
        gamma_cache: dict[str, tuple[torch.Tensor, float]] = {}
        edited = [arm for arm in schedule if arm.name not in rt.PLAIN_TAGS]
        measurements: dict[str, dict[str, dict[str, Any]]] = {}
        failures: dict[str, list[dict[str, Any]]] = {}

        def fail(tag: str, frame_id: str, gate: str, detail: Any) -> None:
            failures.setdefault(tag, []).append({"frame": frame_id, "gate": gate, "detail": detail})

        for frame in frames:
            frame_id = frame.frame_id
            state = rt.PlainState(frame, {label: run.slices for label, run in plain[frame_id].items()})
            log_probs = {label: run.logits.double().log_softmax(dim=-1) for label, run in plain[frame_id].items()}
            pairs: dict[tuple[str, str], rt.PairGeometry] = {}

            def pair(space_name: str, cue: str) -> rt.PairGeometry:
                if (space_name, cue) not in pairs:
                    pairs[(space_name, cue)] = rt.pair_geometry(state.vector("ref", f"RESID_PRE.L{layer}", "p_c"),
                                                                state.vector(cue, f"RESID_PRE.L{layer}", "p_c"), spaces[space_name])
                return pairs[(space_name, cue)]

            g5 = {label: self._g5_plain(model, plain[frame_id][label], frame, reads) for label in ("ref", "two")}
            g5_ok = all(value["row"] <= tolerances["G5_row"] and value["output"] <= tolerances["G5_output"] for value in g5.values())
            dependencies: dict[str, Mapping[str, torch.Tensor]] = {}
            fp_targets: dict[tuple[str, str], float] = {}
            measurements[frame_id] = {}
            for arm in edited:
                label = self._label_of(arm)
                prompt = prompts[frame_id][label]
                side = "NEC" if arm.name.startswith(("NEC-", "HEAD-NEC", "ABH-NEC")) else "SUF"
                site_key = f"RESID_PRE.L{layer}"
                if arm.definition.edit.startswith(("-fp:", "+fp:")):
                    gamma_cache.setdefault(site_key, self._gamma_eps(model, weights, config, site_key))
                try:
                    plan = rt.arm_edit(arm, state, reads, directions, model_tag=config.tag, head_weights=head_weights, dependencies=dependencies,
                                       gamma_eps=gamma_cache.get(site_key), fp_target=fp_targets.get((side, arm.cue)))
                except ValueError as error:
                    ex.skip(prompt, arm.tag, str(error), key_tag=key_prefix + arm.tag)
                    measurements[frame_id][arm.tag] = {"void": str(error)}
                    continue
                sites = rt.arm_capture_sites(plan, frame, layer=layer, n_layers=config.n_layers, n_heads=config.n_heads, read_set=read_set)
                run = ex.arm(prompt, arm.tag, replacements=plan.replacements, capture_sites=sites, key_tag=key_prefix + arm.tag, landing_voids=True)
                if run is None:
                    fail(arm.tag, frame_id, "G2", "landing")
                    measurements[frame_id][arm.tag] = {"void": "landing"}
                    continue
                record = rt.run_record(run, ex.nouns, ex.scorable, log_probs[label])
                entry: dict[str, Any] = {"c_bar": float(record["contrast_mean"]), "contrasts": record["contrasts"].double(),
                                         "kl": record["kl_from_plain"], "noun_mass_change": record["noun_mass_change"],
                                         "logits_digest": record["logits_digest"]}
                if plan.site is not None and plan.kind not in ("identity", "head") and plan.edit is not None:
                    at_read_site = plan.site == (f"RESID_PRE.L{layer}", frame.p_c)
                    g2 = rt.g2_values_102(plan, run.slice(plan.site), reads, pair(plan.space_name, arm.cue) if at_read_site else None)
                    entry["g2"] = g2
                    worst = max((g2.get(key, 0.0) for key in G2_KEYS), default=0.0)
                    if not math.isfinite(worst) or worst > tolerances["G2"]:
                        fail(arm.tag, frame_id, "G2", g2)
                    gamma_cache.setdefault(plan.site[0], self._gamma_eps(model, weights, config, plan.site[0]))
                    gamma, eps = gamma_cache[plan.site[0]]
                    entry["footprint"] = footprint(plan.edit, run.slice(plan.site), gamma, eps)
                    entry["edit_length"] = float(torch.linalg.vector_norm(rt.centre(plan.edit)))
                    if precision is not None and plan.site[0] == f"RESID_PRE.L{layer}":
                        centred = rt.centre(plan.edit)
                        entry["mahalanobis"] = float(torch.sqrt(centred @ precision @ centred))
                    if arm.name in ("NEC-READ", "SUF-READ"):
                        fp_targets[(side, arm.cue)] = entry["footprint"]
                g3 = rt.g3_value(run, plan, weights, n_heads=config.n_heads)
                entry["g3"] = g3
                if g3 is not None and g3 > tolerances["G3"]:
                    fail(arm.tag, frame_id, "G3", g3)
                if arm.name == "NOOP" and not torch.equal(run.logits, plain[frame_id]["two"].logits):
                    fail(arm.tag, frame_id, "G3", "NOOP is not bit for bit")
                if arm.name in ("HEAD-NEC-V", "HEAD-SUF-V") and not g5_ok:
                    fail(arm.tag, frame_id, "G5", g5)
                if arm.name in ("NEC-READ", "SUF-READ"):
                    dependencies[arm.tag] = run.slices
                rows = run.vector((f"ATTN_PATTERN.L{layer}", frame.p_t)).double()
                entry["attention_pc"] = [float(rows[md1.label_parts(label_t)[1], frame.p_c]) for label_t in read_set]
                entry["dT_projection"] = [float((run.slice((label_t, frame.p_t)).double() - plain[frame_id][label].slice((label_t, frame.p_t)).double()).reshape(-1)
                                                @ reads.primary.write_axes[index].double()) for index, label_t in enumerate(read_set)]
                measurements[frame_id][arm.tag] = entry
            measurements[frame_id]["_g5"] = g5
        return measurements, failures

    @staticmethod
    def _shifts(plain: Mapping[str, Mapping[str, pm.PromptRun]], ex: Executor) -> dict[str, dict[str, float]]:
        """Per frame, ``c̄`` of the plain runs and ``Δc_full`` per cue."""
        out = {}
        for frame_id, runs in plain.items():
            c = {label: ex.c_bar(run) for label, run in runs.items()}
            out[frame_id] = {"c": c, **{f"full_{cue}": c[cue] - c["ref"] for cue in ("two", "three", "many") if cue in c}}
        return out

    @staticmethod
    def _fractions(measurements: Mapping[str, Mapping[str, Mapping[str, Any]]], shifts: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        """``F(arm) = Δc(arm)/Δc_full`` per frame and tag (the cue's own shift; NaN for a void run)."""
        out: dict[str, dict[str, float]] = {}
        for frame_id, by_tag in measurements.items():
            c_ref = shifts[frame_id]["c"]["ref"]
            out[frame_id] = {}
            for tag, entry in by_tag.items():
                if tag.startswith("_"):
                    continue
                cue = tag.rsplit("@", 1)[1]
                out[frame_id][tag] = math.nan if "void" in entry else ri.ratio(entry["c_bar"] - c_ref, shifts[frame_id][f"full_{cue}"])
        return out

    @staticmethod
    def _by_name(fractions: Mapping[str, float], cue: str = "two") -> dict[str, float]:
        return {tag.rsplit("@", 1)[0]: value for tag, value in fractions.items() if tag.endswith(f"@{cue}")}

    def _noun_cells(self, ex: Executor, plain: Mapping[str, Mapping[str, pm.PromptRun]], measurements: Mapping[str, Mapping[str, Mapping[str, Any]]],
                    shifts: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> list[dict[str, Any]]:
        """Per (frame, noun) cells with the noun's PL shift ≤ −1 in a non-weak frame: the noun-level fractions of ``names``."""
        cells = []
        for frame_id, runs in plain.items():
            if md1.weak(shifts[frame_id]["full_two"]):
                continue
            ref, two = ex.contrasts(runs["ref"]), ex.contrasts(runs["two"])
            full = two - ref
            for index in range(len(full)):
                if not float(full[index]) <= md1.WEAK_SHIFT:
                    continue
                fractions = {}
                for name in names:
                    entry = measurements[frame_id].get(f"{name}@two", {})
                    fractions[name] = math.nan if "void" in entry or "contrasts" not in entry else \
                        ri.ratio(float(entry["contrasts"][index] - ref[index]), float(full[index]))
                cells.append({"frame": frame_id, "noun": index, "fractions": fractions})
        return cells

    # -- calibrate ------------------------------------------------------------

    def calibrate(self, *, models: Sequence[str] | None = None, fix_review: str | None = None) -> int:
        payload = self.committed("confirmation")
        contract = self.committed("contract")
        md1_record = self.committed("md1")
        discovery = self.committed("discovery")
        state = self.load_state()
        if "lock" in state["phases"]:
            raise PhaseError("calibration may not run once the lock exists")
        battery = ["p70"] + (["p160"] if discovery["status"] == "result" else [])
        block = state["phases"].setdefault("calibrate", {"models": {}})
        to_run: list[tuple[str, str]] = []
        for tag in battery:
            if models is not None and tag not in models:
                continue
            previous = block["models"].get(tag)
            if previous is None:
                to_run.append((tag, "first"))
            elif previous["status"] == "incident":
                to_run.append((tag, "incident"))
            elif previous["status"] == "stopped" and previous.get("clearable") and fix_review is not None:
                to_run.append((tag, "fix"))
        if not to_run:
            raise PhaseError("no model to calibrate: every model is calibrated, terminally stopped, or awaits a reviewed fix")
        for tag, kind in to_run:
            previous = block["models"].get(tag)
            if kind == "first":
                self.require_unchanged_since(discovery, FILES["discovery"])
            elif kind == "incident":
                changed = self.changed_paths(previous["commit"])
                if self.head() == previous["commit"] or changed is None or scientific_changes(changed):
                    raise PhaseError(f"{tag}: a re-run after a calibrate incident needs a new commit with no scientific path changed (101's rule)")
            else:
                review = Path(self.root) / fix_review
                if not review.exists() or not self.tracked(review) or not self.clean(review):
                    raise PhaseError("the calibration fix's independent review must be committed")
                changed = self.changed_paths(previous["commit"])
                if changed is None or not scientific_changes(changed):
                    raise PhaseError("a gate stop is cleared only by a committed code fix")
                if rt.discovery_path_digests(self.discovery_functions()) != md1_record["discovery_path"]:
                    raise PhaseError("the fix touches the discovery path (its function digests differ from the MD-1 record's)")
                if md1_record["version"] != md1.VERSION or pm.canonical_json(md1_record["thresholds"]) != pm.canonical_json(md1.THRESHOLDS):
                    raise PhaseError("the fix may not change MD-1's version or thresholds")
        inputs = self.inputs()
        stopped = False
        for tag, kind in sorted(to_run, key=lambda item: MODEL_ORDER.index(item[0])):
            previous = block["models"].get(tag)
            revision = int(previous["revision"]) + 1 if previous else 1
            config = self.config.model(tag)
            model = self.load(config)
            prefix = f"calibrate|{tag}|r{revision}"
            provenance = self.provenance()
            try:
                record = self._calibrate_model(state, prefix, tag=tag, model=model, inputs=inputs, payload=payload, contract=contract,
                                               md1_record=md1_record, discovery=discovery)
            except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
                if not any(name.startswith(prefix) for name in state["ledgers"]):
                    raise
                block["models"][tag] = {"status": "incident", "revision": revision, "commit": provenance["protocol_commit"], "kind": kind}
                return self.record_incident(state, "calibrate", error, model=tag, revision=revision)
            name = calibration_name(tag, revision)
            self.write_file("calibration", {"experiment": rt.EXPERIMENT, "kind": f"calibration on D ({tag}, revision {revision})", "model": tag,
                                            "revision": revision, "rerun": kind, "fix_review": fix_review if kind == "fix" else None,
                                            **record, **provenance}, filename=name)
            block["models"][tag] = {"status": record["status"], "revision": revision, "file": name, "commit": provenance["protocol_commit"],
                                    "clearable": bool(record.get("stop", {}) and record["stop"]["clearable"]), "kind": kind}
            self.write_state(state)
            stopped = stopped or record["status"] == "stopped"
            self.log(f"{tag}: calibration {record['status']}{' (' + record['stop']['trigger'] + ')' if record['status'] == 'stopped' else ''}; wrote {name}")
        return 3 if stopped else 0

    def _calibrate_model(self, state: dict[str, Any], prefix: str, *, tag: str, model: Any, inputs: Inputs, payload: Mapping[str, Any],
                         contract: Mapping[str, Any], md1_record: Mapping[str, Any], discovery: Mapping[str, Any]) -> dict[str, Any]:
        """One model's calibration on D (design §7): the plain runs, GRAD's backward passes, the frozen directions, every arm,
        the gates, the triggers and, without a stop, the frozen quantities and the reports."""
        config = self.config.model(tag)
        reads, naive = self._reads(tag, inputs, md1_record, discovery)
        schedule = self._schedule(tag, reads, naive)
        frames = list(inputs.d_frames)
        ids = [frame.frame_id for frame in frames]
        prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}
        forbidden = self.guarded(inputs, payload)
        nouns, scorable = self.nouns_for(model, inputs)
        weights = self.weights_loader(model)
        tolerances = dict(rt.TOLERANCES_70M) if tag == "p70" else dict(contract["record"]["tolerances"])
        layer, read_set = reads.layer, reads.read_set
        x_key = f"RESID_PRE.L{layer}"

        ex = self._executor(state, f"{prefix}|plain", self._plain_keys(frames, prompts, schedule), model=model, config=config,
                            forbidden=forbidden, nouns=nouns, scorable=scorable)
        plain = self._plain_runs(ex, frames, prompts, schedule, config, layer)
        accounting = {"plain": ex.finish()}
        shifts = self._shifts(plain, ex)

        grad_keys = [cr.tagged_key(prompts[frame_id][label], "GRAD") for frame_id in ids for label in ("ref", "two")]
        ex = self._executor(state, f"{prefix}|grad", grad_keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        gradients, gaps = [], []
        for frame in frames:
            for label in ("ref", "two"):
                result = ex.grad(prompts[frame.frame_id][label], "GRAD", [(x_key, frame.p_c)])
                gradients.append(result["gradients"][(x_key, frame.p_c)])
                gaps.append(abs(result["c_bar"] - shifts[frame.frame_id]["c"][label]))
        accounting["grad"] = ex.finish()

        def x(frame_id: str, label: str, key: str = x_key, position: str = "p_c") -> torch.Tensor:
            frame = plain[frame_id][label].prompt.frame
            index = {"p_c": frame.p_c, "p_t": frame.p_t}[position]
            return plain[frame_id][label].slice((key, index)).double().reshape(-1)

        def head_changes(label_h: str) -> list[torch.Tensor]:
            return [(plain[f]["two"].slice((label_h, plain[f]["two"].prompt.frame.p_t)).double()
                     - plain[f]["ref"].slice((label_h, plain[f]["ref"].prompt.frame.p_t)).double()).reshape(-1) for f in ids]

        other_heads = {}
        for label_h in md1.heads_of_layer(layer, config.n_heads):
            if label_h in read_set:
                continue
            head_layer, head = md1.label_parts(label_h)
            other_heads[label_h] = (ht.HeadWeights.from_model(model, head_layer, head), head_changes(label_h))
        naive_heads = {}
        seen = set(read_set)
        for name in rt.NAIVE_NAMES:
            label_h = naive.get(name)
            if label_h is None or label_h in seen:
                continue
            seen.add(label_h)
            head_layer, head = md1.label_parts(label_h)
            naive_heads[name] = (head_layer, ht.HeadWeights.from_model(model, head_layer, head), head_changes(label_h))
        x_ref = [x(f, "ref") for f in ids]
        x_cues = {cue: [x(f, cue) for f in ids] for cue in ("two", "three", "many")}
        directions, direction_report = rt.freeze_directions(x_ref=x_ref, x_cues=x_cues, gradients=gradients,
                                                            w_hat=reads.primary.w_hat if reads.k == 1 else None, other_heads=other_heads,
                                                            naive_heads=naive_heads)
        singular = torch.stack([rt.centre(v) for v in x_ref])
        plural = torch.stack([rt.centre(v) for cue in ("two", "three", "many") for v in x_cues[cue]])
        scatter = (singular - singular.mean(0)).T @ (singular - singular.mean(0)) + (plural - plural.mean(0)).T @ (plural - plural.mean(0))
        sigma_w = scatter / float(singular.shape[0] + plural.shape[0] - 2)
        precision = torch.linalg.inv(sigma_w + float(torch.trace(sigma_w)) / sigma_w.shape[0] * torch.eye(sigma_w.shape[0], dtype=torch.float64))

        ex = self._executor(state, f"{prefix}|arms", self._arm_keys(frames, prompts, schedule), model=model, config=config,
                            forbidden=forbidden, nouns=nouns, scorable=scorable)
        measurements, failures = self._arm_runs(ex, frames, prompts, schedule, reads, directions, plain, model=model, config=config,
                                                weights=weights, tolerances=tolerances, precision=precision)
        accounting["arms"] = ex.finish()
        fractions = self._fractions(measurements, shifts)
        pairs = {f: rt.pair_geometry(x(f, "ref"), x(f, "two"), reads.primary) for f in ids}
        overshoot = sum(1 for pair in pairs.values() if pair.overshoot)
        gate_names = sorted({failure["gate"] for entries in failures.values() for failure in entries})
        triggers = rt.calibration_triggers(overshoot_frames=overshoot, fractions_by_frame=fractions, gate_failures=gate_names, gradient_gaps=gaps)
        stop = rt.calibration_stop(triggers)
        rr.save_durably({"shifts": shifts, "fractions": fractions, "measurements": measurements}, self.output_dir / "calibrate" / f"{prefix.replace('|', '-')}.pt")
        weak = [f for f in ids if md1.weak(shifts[f]["full_two"])]
        frame_values = [rt.frame_values(self._by_name(fractions[f]), measurements[f].get("SUF-NEG@two", {}).get("c_bar", math.nan) - shifts[f]["c"]["ref"],
                                        weak=f in weak) for f in ids]
        floors_u = rt.g2_floor_direction(config.d_model, layer)
        floors = [abs(float((x(f, "ref").to(torch.float32).double() + floors_u).to(torch.float32).double() @ floors_u
                            - x(f, "ref").to(torch.float32).double() @ floors_u) - 1.0) for f in ids]
        report = {
            "per_frame": {f: {"s": pairs[f].s, "dr": pairs[f].dr, "off_norm": float(torch.linalg.vector_norm(pairs[f].off_c)), "overshoot": pairs[f].overshoot,
                              "perp_ratio": pairs[f].perp_ratio, "full_two": shifts[f]["full_two"], "weak": f in weak} for f in ids},
            "families_on_D": self._family_report(frame_values, ids, md1.split_d(ids, self.config.d_split) if tag == "p160" else None),
            "directions": direction_report,
            "arms": self._arm_report(measurements, fractions, schedule),
            "natural_ranges": {cue: [min(float(v @ c) for v in vectors), max(float(v @ c) for v in vectors)]
                               for cue, vectors in (("ref", x_ref), *x_cues.items()) for c in [reads.primary.covectors[0]]},
            "g2_floor": {"max": max(floors), "median_over_s": _median([floor / pairs[f].s for floor, f in zip(floors, ids)])},
            "gradient_gaps_max": max(gaps), "weak_frames": weak, "overshoot_frames": overshoot,
        }
        common = {"reads": {"layer": layer, "read_set": list(read_set), "k": reads.k, "primary": rt.space_to_json(reads.primary),
                            "held_out": rt.space_to_json(reads.held_out),
                            "positive_control": rt.space_to_json(reads.positive_control) if reads.positive_control is not None else None,
                            "primary_source": reads.primary_source},
                  "naive": naive, "schedule": [{"tag": arm.tag, "class": arm.cls, "families": list(arm.definition.families)} for arm in schedule],
                  "tolerances": tolerances, "accounting": accounting, "gate_failures": failures, "triggers": triggers, "report": report}
        if stop is not None:
            return {"status": "stopped", "stop": stop, "label": rt.stopped_label(stop["trigger"]), **common}
        out: dict[str, Any] = {"status": "calibrated", **common,
                               "directions": {name: {"vector": vector.tolist(), "sha256": rc.tensor_digest(vector)} for name, vector in sorted(directions.directions.items())},
                               "covectors": {name: {"vector": vector.tolist(), "sha256": rc.tensor_digest(vector)} for name, vector in sorted(directions.covectors.items())},
                               "naive_reads": {name: {"layer": layer_n, "vector": vector.tolist(), "sha256": rc.tensor_digest(vector)}
                                               for name, (layer_n, vector) in sorted(directions.naive_reads.items())},
                               "collinearity": rt.collinearity([pairs[f] for f in ids if f not in weak], reads.primary),
                               "principal_cosine": rt.principal_cosine(reads.primary, reads.held_out)}
        if tag == "p70":
            out["position_evaluable"] = md1.position_evaluable([pairs[f].perp_ratio for f in ids])
        else:
            out["position_evaluable"] = dict(discovery["md1"]["read"]["position_evaluable"])
        if reads.k == 1:
            calibration = rt.calibrate_model({f: self._by_name(fractions[f]) for f in ids}, {f: shifts[f]["full_two"] for f in ids}, ids)
            ladder_names = [name for name, _ in (*rt.REMOVAL_RUNGS, *rt.INSTALL_RUNGS) if name] + ["NEC-OFF", "SUF-OFF"]
            out["calibration"] = calibration.to_json()
            out["epsilon_noun"] = rt.epsilon_noun([cell["fractions"] for cell in self._noun_cells(ex, plain, measurements, shifts, ladder_names)])
            out["pooled"] = {"removal": [list(point) for point in calibration.pooled(True)], "installation": [list(point) for point in calibration.pooled(False)]}
        else:
            out["calibration"] = None
            out["epsilon_noun"] = None
        return out

    @staticmethod
    def _family_report(values: Sequence[Mapping[str, float]], ids: Sequence[str], split: tuple[Sequence[str], Sequence[str]] | None) -> dict[str, Any]:
        """Every family's exposed distribution on D with its sign-test power at the observed share (no force); for 160M also
        by D1 and D2."""
        def summarize(subset: Sequence[int]) -> dict[str, Any]:
            out = {}
            for family, statistic in rt.FAMILY_STATISTIC.items():
                column = [values[i].get(statistic, math.nan) for i in subset]
                summary = rt.family_summary(family, column)
                summary["power_26"] = ri.binomial_power(rt.N, summary["count"] / max(1, len(column)), 26)
                out[family] = summary
            return out
        report = {"D": summarize(range(len(ids)))}
        if split is not None:
            index = {frame_id: i for i, frame_id in enumerate(ids)}
            report["D1"] = summarize([index[f] for f in split[0]])
            report["D2"] = summarize([index[f] for f in split[1]])
        return report

    @staticmethod
    def _arm_report(measurements: Mapping[str, Mapping[str, Mapping[str, Any]]], fractions: Mapping[str, Mapping[str, float]],
                    schedule: Sequence[rt.Arm]) -> dict[str, Any]:
        """Per arm, the medians over D of ``F``, the realized ``ρ``, the footprint, the Mahalanobis length, the KL and the
        noun-mass change (reported, no force)."""
        out = {}
        for arm in schedule:
            if arm.name in rt.PLAIN_TAGS:
                continue
            entries = [measurements[f].get(arm.tag, {}) for f in measurements]
            def med(key: str) -> float | None:
                return _median([entry[key] for entry in entries if _finite(entry.get(key))])
            out[arm.tag] = {"F": _median([fractions[f][arm.tag] for f in fractions if _finite(fractions[f].get(arm.tag))]),
                            "rho": _median([entry["g2"]["rho"] for entry in entries if _finite(entry.get("g2", {}).get("rho"))]),
                            "footprint": med("footprint"), "mahalanobis": med("mahalanobis"), "kl": med("kl"),
                            "noun_mass_change": med("noun_mass_change"), "edit_length": med("edit_length"),
                            "void": sum(1 for entry in entries if "void" in entry)}
        return out

    # -- lock -----------------------------------------------------------------

    @staticmethod
    def c_prompts(frame: pm.Frame) -> dict[str, pm.Prompt]:
        """C's four prompts of a frame, with 102's own labels."""
        return {cue: pm.Prompt(frame, rt.CUE_TOKENS[cue], cue) for cue in ("ref", "two", "three", "many")}

    def _calibration_records(self, state: Mapping[str, Any], discovery: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Each battery model's latest calibration record, committed and verified (a refusal otherwise)."""
        battery = ["p70"] + (["p160"] if discovery["status"] == "result" else [])
        models = state["phases"].get("calibrate", {}).get("models", {})
        out = {}
        for tag in battery:
            entry = models.get(tag)
            if entry is None or entry["status"] not in ("calibrated", "stopped"):
                raise PhaseError(f"{tag} has no calibration record")
            record = self.committed_path(self.experiment_dir / entry["file"], entry["file"])
            out[tag] = {**record, "_file": entry["file"], "_sha256": rc.file_sha256(self.experiment_dir / entry["file"])}
        return out

    @staticmethod
    def _reads_from(record: Mapping[str, Any], tag: str) -> rt.ModelReads:
        reads = record["reads"]
        positive = rt.space_from_json(reads["positive_control"]) if reads.get("positive_control") else None
        return rt.ModelReads(tag, int(reads["layer"]), tuple(reads["read_set"]), rt.space_from_json(reads["primary"]),
                             rt.space_from_json(reads["held_out"]), positive, reads["primary_source"])

    @staticmethod
    def _directions_from(record: Mapping[str, Any]) -> rt.FrozenDirections:
        """The frozen directions of a calibration record, each reproducing its digest (a refusal otherwise)."""
        def vector(entry: Mapping[str, Any]) -> torch.Tensor:
            value = torch.tensor(entry["vector"], dtype=torch.float64)
            if rc.tensor_digest(value) != entry["sha256"]:
                raise PhaseError("a frozen direction does not reproduce its digest")
            return value
        return rt.FrozenDirections({name: vector(entry) for name, entry in record["directions"].items()},
                                   {name: vector(entry) for name, entry in record["covectors"].items()},
                                   {name: (int(entry["layer"]), vector(entry)) for name, entry in record["naive_reads"].items()})

    def lock(self) -> int:
        payload = self.committed("confirmation")
        self.committed("contract")
        self.committed("md1")
        discovery = self.committed("discovery")
        state = self.load_state()
        path = self.file("lock")
        if path.exists() and self.tracked(path):
            raise PhaseError("the lock is committed; it is never rewritten")
        calibrations = self._calibration_records(state, discovery)
        for record in calibrations.values():
            self.require_unchanged_since(record, record["_file"])
        surviving = [tag for tag in MODEL_ORDER if tag in calibrations and calibrations[tag]["status"] == "calibrated"]
        if not surviving:
            raise PhaseError("every model's calibration stopped: there is nothing to lock (the report renders the stops)")
        frames_c, _ = self.confirmation_frames(payload)
        prompts = {frame.frame_id: self.c_prompts(frame) for frame in frames_c}
        models: dict[str, Any] = {}
        for tag in surviving:
            record = calibrations[tag]
            reads = self._reads_from(record, tag)
            schedule = self._schedule(tag, reads, record["naive"])
            if [arm.tag for arm in schedule] != [entry["tag"] for entry in record["schedule"]]:
                raise PhaseError(f"{tag}: the schedule does not reproduce the calibration's")
            self._directions_from(record)
            s1 = self._plain_keys(frames_c, prompts, schedule, "S1:")
            s2 = self._plain_keys(frames_c, prompts, schedule, "S2:") + self._arm_keys(frames_c, prompts, schedule, "S2:")
            models[tag] = {"calibration_file": record["_file"], "calibration_sha256": record["_sha256"], "reads": record["reads"],
                           "naive": record["naive"], "schedule": record["schedule"],
                           "direction_digests": {name: entry["sha256"] for name, entry in record["directions"].items()},
                           "calibration": record["calibration"], "pooled": record.get("pooled"), "epsilon_noun": record["epsilon_noun"],
                           "position_evaluable": record["position_evaluable"], "collinearity": record["collinearity"],
                           "principal_cosine": record["principal_cosine"], "tolerances": record["tolerances"],
                           "gatekeeping": "serial (R, I; position, direction; B, H)" if tag == "p160" else "stage 1, then one Holm stage over position, direction, B and H",
                           "manifests": {"S1": sorted(s1), "S2": sorted(s2)},
                           "manifest_sha256": {"S1": pm.sha256_text(pm.canonical_json(sorted(s1))), "S2": pm.sha256_text(pm.canonical_json(sorted(s2)))}}
        provenance = self.provenance()
        lock = {"experiment": rt.EXPERIMENT, "kind": "the preregistration lock (the user commits it before stage 1)",
                "files": {name: rc.file_sha256(self.file(name)) for name in ("confirmation", "contract", "md1", "discovery")},
                "discovery": {"status": discovery["status"], "stop": discovery.get("stop")},
                "stopped": {tag: record["stop"] for tag, record in calibrations.items() if record["status"] == "stopped"},
                "models": models, "precondition": self.config.precondition, "n_frames": self.config.n_frames,
                "statistics": {"holm_alpha": str(rt.HOLM_ALPHA), "floors": dict(rt.FAMILY_FLOORS), "magnitude": rt.MAGNITUDE,
                               "h_noninferiority": rt.H_NONINFERIORITY, "ps_count": rt.PS_COUNT, "pt_count": rt.PT_COUNT, "ps_band": rt.PS_BAND,
                               "bootstrap": rt.BOOTSTRAP, "seed": rt.BOOTSTRAP_SEED, "worst": {key: str(value) for key, value in rt.WORST.items()}},
                "scope": rt.SCOPE_STRING.format(version=md1.VERSION.split(" ")[-1].lstrip("v")), **provenance}
        written = self.write_file("lock", lock)
        self.file("preregistration").write_text(self.render_preregistration(_json(written)), encoding="utf-8")
        state["phases"]["lock"] = {"status": "written", "commit": provenance["protocol_commit"], "models": surviving}
        self.write_state(state)
        self.log(f"wrote {written.name} and {FILES['preregistration']} for {surviving}; THE USER COMMITS BOTH before stage 1")
        return 0

    @staticmethod
    def render_preregistration(lock: Mapping[str, Any]) -> str:
        lines = ["# Experiment 102: preregistration (rendered from the lock)", "",
                 f"Lock content sha256: `{lock['content_sha256']}`; protocol commit `{lock['protocol_commit']}`.", "",
                 f"Scope: {lock['scope']}.", "", f"Discovery: {lock['discovery']['status']} ({lock['discovery'].get('stop')}).", ""]
        for tag, stop in lock.get("stopped", {}).items():
            lines.append(f"- {tag}: calibration stopped, `CALIBRATION_STOPPED_{stop['trigger']}` (terminal).")
        for tag, model in lock["models"].items():
            reads = model["reads"]
            lines += ["", f"## {tag}", "", f"- Read: layer {reads['layer']}, T = {reads['read_set']} (k = {reads['k']}; source {reads['primary_source']}).",
                      f"- Gatekeeping: {model['gatekeeping']}.", f"- Position evaluable: {model['position_evaluable']}.",
                      f"- Collinearity: {model['collinearity']}; principal cosine: {model['principal_cosine']}.",
                      f"- Margins and ε_noun: {(model['calibration'] or {}).get('margins')}; {model['epsilon_noun']}.",
                      f"- Arms per frame: {len(model['schedule'])}; S1 {len(model['manifests']['S1'])} keys, S2 {len(model['manifests']['S2'])} keys.",
                      f"- Tolerances: {model['tolerances']}."]
        lines += ["", "Labels, thresholds and orders: design revision 5 §8 and plan revision 4 § Statistics, bound by the lock's digest.", ""]
        return "\n".join(lines)

    def _check_lock(self, lock: Mapping[str, Any]) -> None:
        """The lock's files and rendered preregistration still verify (refusals)."""
        for name, digest in lock["files"].items():
            if rc.file_sha256(self.file(name)) != digest:
                raise PhaseError(f"{FILES[name]} changed since the lock")
        for tag, model in lock["models"].items():
            if rc.file_sha256(self.experiment_dir / model["calibration_file"]) != model["calibration_sha256"]:
                raise PhaseError(f"{tag}'s calibration record changed since the lock")
        if not self.tracked(self.file("preregistration")) or not self.clean(self.file("preregistration")):
            raise PhaseError(f"{FILES['preregistration']} must be committed with the lock")
        if self.file("preregistration").read_text(encoding="utf-8") != self.render_preregistration(lock):
            raise PhaseError(f"{FILES['preregistration']} is not the lock's rendering")

    def _load_battery_model(self, tag: str, lock: Mapping[str, Any]) -> tuple[Any, rt.ModelConfig, rt.ModelReads, rt.FrozenDirections, tuple[rt.Arm, ...], dict[str, Any]]:
        """Load one locked model and re-derive its reads, directions and schedule; G1 on every read (an incident)."""
        model_lock = lock["models"][tag]
        config = self.config.model(tag)
        record = self.committed_path(self.experiment_dir / model_lock["calibration_file"], model_lock["calibration_file"])
        reads = self._reads_from(record, tag)
        directions = self._directions_from(record)
        if {name: rc.tensor_digest(vector) for name, vector in directions.directions.items()} != model_lock["direction_digests"]:
            raise IncidentError(f"{tag}: the frozen directions do not reproduce the lock's digests")
        schedule = self._schedule(tag, reads, model_lock["naive"])
        model = self.load(config)
        for name, space in (("primary", reads.primary), ("held_out", reads.held_out), ("positive_control", reads.positive_control)):
            if space is None:
                continue
            g1 = rt.g1_space(model, space, reads.layer, reads.read_set)
            if not g1["passes"]:
                raise IncidentError(f"G1: {tag}'s {name} read does not recompute from the weights ({g1})")
        return model, config, reads, directions, schedule, record

    # -- stage 1 --------------------------------------------------------------

    def stage1(self) -> int:
        lock = self.committed("lock")
        self._check_lock(lock)
        self.require_unchanged_since(lock, FILES["lock"])
        payload = self.committed("confirmation")
        state = self.load_state()
        if "stage1" in state["phases"]:
            raise PhaseError("stage 1 runs once")
        inputs = self.inputs()
        frames_c, reserve = self.confirmation_frames(payload)
        prompts = {frame.frame_id: self.c_prompts(frame) for frame in frames_c}
        rt.assert_fresh({**rt.prompt_sequences(frames_c), **rt.prompt_sequences(reserve)}, self.g7_sequences(inputs, state), what="stage 1")
        forbidden = self.guarded(inputs, payload, c=False)
        provenance = self.provenance()
        state["phases"]["stage1"] = {"status": "running", "commit": provenance["protocol_commit"]}
        self.write_state(state)
        table: dict[str, Any] = {}
        try:
            for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
                model, config, reads, directions, schedule, record = self._load_battery_model(tag, lock)
                nouns, scorable = self.nouns_for(model, inputs)
                keys = lock["models"][tag]["manifests"]["S1"]
                ex = self._executor(state, f"stage1|{tag}", self._plain_keys(frames_c, prompts, schedule, "S1:"), model=model, config=config,
                                    forbidden=forbidden, nouns=nouns, scorable=scorable)
                if sorted(ex.allowed) != keys:
                    raise IncidentError(f"{tag}: the stage-1 keys are not the lock's S1 manifest")
                plain = self._plain_runs(ex, frames_c, prompts, schedule, config, reads.layer, key_prefix="S1:")
                accounting = ex.finish()
                shifts = self._shifts(plain, ex)
                rr.save_durably({frame_id: {label: dict(run.slices) for label, run in runs.items()} for frame_id, runs in plain.items()},
                                self.output_dir / "stage1" / f"{tag}.pt")
                precondition = sum(1 for frame in frames_c if not md1.weak(shifts[frame.frame_id]["full_two"]))
                table[tag] = {"precondition": {"count": precondition, "threshold": self.config.precondition, "met": precondition >= self.config.precondition},
                              "shifts": {frame_id: dict(values) for frame_id, values in shifts.items()},
                              "logits_digests": {cr.tagged_key(run.prompt, "S1:" + ("REF@two" if label == "ref" else f"PL@{label}")): rc.tensor_digest(run.logits.double())
                                                 for runs in plain.values() for label, run in runs.items()},
                              "accounting": accounting,
                              "pt": self._pt_table(record, reads, directions, plain, frames_c) if reads.k == 1 else "NOT_TESTED_MULTI_HEAD"}
        except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
            if not any(name.startswith("stage1|") for name in state["ledgers"]):
                del state["phases"]["stage1"]
                self.write_state(state)
                raise
            return self.record_incident(state, "stage1", error)
        written = self.write_file("stage1", {"experiment": rt.EXPERIMENT, "kind": "the stage-1 table (the user commits it before stage 2)",
                                             "lock_sha256": rc.file_sha256(self.file("lock")), "models": table, **provenance})
        state["phases"]["stage1"]["status"] = "complete"
        self.write_state(state)
        self.log(f"stage 1 complete; wrote {written.name}; THE USER COMMITS IT before confirm")
        return 0

    def _pt_table(self, record: Mapping[str, Any], reads: rt.ModelReads, directions: rt.FrozenDirections,
                  plain: Mapping[str, Mapping[str, pm.PromptRun]], frames: Sequence[pm.Frame]) -> dict[str, Any]:
        """PT's per-frame predictions (design §8.4), before any edit: each predicted arm's planned ``ρ`` and ``λ`` from C's
        plain captures, the pooled curve plus ``λ`` times D's median OFF effect, and ``τ(ρ)``."""
        calibration = record["calibration"]
        cal = rt.Calibration(tuple(tuple((float(a), float(b)) for a, b in points) for points in calibration["removal_ladders"]),
                             tuple(tuple((float(a), float(b)) for a, b in points) for points in calibration["install_ladders"]),
                             calibration["margins"], float(calibration["off_median_rem"]), float(calibration["off_median_ins"]),
                             tuple(calibration["weak_frames"]))
        rows: dict[str, list[dict[str, Any]]] = {name: [] for name in rt.PT_ARMS}
        for frame in frames:
            state = rt.PlainState(frame, {label: run.slices for label, run in plain[frame.frame_id].items()})
            pair = rt.pair_geometry(state.vector("ref", f"RESID_PRE.L{reads.layer}", "p_c"), state.vector("two", f"RESID_PRE.L{reads.layer}", "p_c"), reads.primary)
            for name in rt.PT_ARMS:
                arm = rt.Arm(name, "two", rt.definition_of(name))
                plan = rt.arm_edit(arm, state, reads, directions, model_tag=reads.model)
                rho = rt.realized_rho(plan.edit, pair.dr, removal=name.startswith("NEC-"), w_c=reads.primary.w_c)
                lam = 0.0 if name.endswith("READ") else rt.off_read_coefficient(plan.direction, pair)
                rows[name].append({"frame": frame.frame_id, **rt.pt_prediction(cal, arm=name, rho=rho, lam=lam)})
        for name in ("NEC-DX", "SUF-DX"):  # DX: uninformative if the median over C of τ(ρ_f) exceeds 0.20
            informative = (_median([row["tau"] for row in rows[name]]) or math.inf) <= rt.TAU_CAP
            for row in rows[name]:
                row["informative"] = informative and math.isfinite(row["prediction"])
        return rows

    # -- confirm --------------------------------------------------------------

    def confirm(self) -> int:
        lock = self.committed("lock")
        table = self.committed("stage1")
        payload = self.committed("confirmation")
        if table["lock_sha256"] != rc.file_sha256(self.file("lock")):
            raise PhaseError("the stage-1 table was not written under the committed lock")
        self._check_lock(lock)
        self.require_unchanged_since(lock, FILES["lock"])
        rt.assert_frozen_blobs()
        state = self.load_state()
        if "confirm" in state["phases"]:
            raise PhaseError("stage 2 runs once")
        inputs = self.inputs()
        frames_c, reserve = self.confirmation_frames(payload)
        prompts = {frame.frame_id: self.c_prompts(frame) for frame in frames_c}
        executed_keys = {key for keys in inputs.executed.values() for key in keys} | {key for keys in state["ledgers"].values() for key in keys}
        for tag, model_lock in lock["models"].items():
            if executed_keys & set(model_lock["manifests"]["S2"]):
                raise PhaseError(f"{tag}: a stage-2 key is already in a ledger")
        rt.assert_fresh({**rt.prompt_sequences(frames_c), **rt.prompt_sequences(reserve)}, self.g7_sequences(inputs, state, exclude=("stage1|",)),
                        what="the barrier")
        forbidden = self.guarded(inputs, payload, c=False)
        provenance = self.provenance()
        state["phases"]["confirm"] = {"status": "running", "commit": provenance["protocol_commit"]}
        self.write_state(state)
        results: dict[str, Any] = {}
        try:
            for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
                model, config, reads, directions, schedule, record = self._load_battery_model(tag, lock)
                nouns, scorable = self.nouns_for(model, inputs)
                keys = self._plain_keys(frames_c, prompts, schedule, "S2:") + self._arm_keys(frames_c, prompts, schedule, "S2:")
                if sorted(keys) != lock["models"][tag]["manifests"]["S2"]:
                    raise IncidentError(f"{tag}: the stage-2 keys are not the lock's S2 manifest")
                ex = self._executor(state, f"confirm|{tag}", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                plain = self._plain_runs(ex, frames_c, prompts, schedule, config, reads.layer, key_prefix="S2:")
                stage1_digests = table["models"][tag]["logits_digests"]
                for runs in plain.values():
                    for label, run in runs.items():
                        key = cr.tagged_key(run.prompt, "S1:" + ("REF@two" if label == "ref" else f"PL@{label}"))
                        if rc.tensor_digest(run.logits.double()) != stage1_digests[key]:
                            raise IncidentError(f"G6: {key} does not reproduce stage 1 bit for bit")
                weights = self.weights_loader(model)
                measurements, failures = self._arm_runs(ex, frames_c, prompts, schedule, reads, directions, plain, model=model, config=config,
                                                        weights=weights, tolerances=lock["models"][tag]["tolerances"], key_prefix="S2:")
                accounting = ex.finish()
                shifts = self._shifts(plain, ex)
                pairs = {frame.frame_id: rt.pair_geometry(plain[frame.frame_id]["ref"].slice((f"RESID_PRE.L{reads.layer}", frame.p_c)).double().reshape(-1),
                                                          plain[frame.frame_id]["two"].slice((f"RESID_PRE.L{reads.layer}", frame.p_c)).double().reshape(-1), reads.primary)
                         for frame in frames_c}
                saved = {"shifts": shifts, "measurements": measurements, "failures": failures,
                         "contrasts": {f: {label: ex.contrasts(run) for label, run in runs.items()} for f, runs in plain.items()},
                         "lambda": {f: {"DX": rt.off_read_coefficient(pairs[f].dx_hat, pairs[f]),
                                        **{u: rt.off_read_coefficient(directions.directions[u], pairs[f]) for u in ("MD", "GRAD") if u in directions.directions}}
                                    for f in pairs}}
                rr.save_durably(saved, self.output_dir / "confirm" / f"{tag}.pt")
                results[tag] = {"accounting": accounting, "score": self._score(tag, lock, table, saved, schedule)}
        except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
            if not any(name.startswith("confirm|") for name in state["ledgers"]):
                del state["phases"]["confirm"]
                self.write_state(state)
                raise
            return self.record_incident(state, "confirm", error)
        verdict = self._verdict(lock, results)
        state["phases"]["confirm"].update({"status": "complete", "results": normalized(results), "verdict": normalized(verdict)})
        self.write_state(state)
        self.log(f"stage 2 complete; the 160M verdict: {verdict['verdict']}{' + ' + verdict['appended'] if 'appended' in verdict else ''}")
        return 0

    def _verdict(self, lock: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
        """The 160M verdict from the locked outcomes (design §8.6; plan revision 4)."""
        discovery = lock["discovery"]
        stopped = lock.get("stopped", {})
        pc = None
        if "p70" in results:
            pc = results["p70"]["score"]["label"].get("PC")
        elif "p70" in stopped:
            pc = "PC_NOT_EVALUABLE"
        if discovery["status"] == "incident":
            return rt.verdict_160m(None, discovery_stop=None, behavior_absent=False, incident=True, pc=pc)
        if discovery["status"] == "stop":
            return rt.verdict_160m(None, discovery_stop=None if discovery["stop"] == md1.STOP_BEHAVIOR else discovery["stop"],
                                   behavior_absent=discovery["stop"] == md1.STOP_BEHAVIOR, incident=False, pc=pc)
        if "p160" in stopped:
            return rt.verdict_160m(None, discovery_stop=None, behavior_absent=False, incident=False, pc=pc, calibration_stop=stopped["p160"]["trigger"])
        return rt.verdict_160m(results["p160"]["score"]["label"], discovery_stop=None, behavior_absent=False, incident=False, pc=pc)

    # -- scoring (confirm and report) -----------------------------------------

    def _score(self, tag: str, lock: Mapping[str, Any], table: Mapping[str, Any], saved: Mapping[str, Any], schedule: Sequence[rt.Arm]) -> dict[str, Any]:
        """One model's statistics, labels and reported outputs from the saved stage-2 measurements (design §8; plan §
        Statistics). Recomputed bit for bit by the report (G6)."""
        model_lock = lock["models"][tag]
        shifts, measurements, failures = saved["shifts"], saved["measurements"], saved["failures"]
        contrasts, lambdas = saved["contrasts"], saved["lambda"]
        ids = list(shifts)
        fractions = self._fractions(measurements, shifts)
        weak = {f: md1.weak(shifts[f]["full_two"]) for f in ids}
        precondition_count = sum(1 for f in ids if not weak[f])
        classes = {entry["tag"]: entry["class"] for entry in model_lock["schedule"]}
        voided = sorted(failures)
        verdict_voided = any(classes.get(name) == "verdict" for name in voided)
        voided_qualifiers = rt.voided_families([name for name in voided if classes.get(name) == "qualifier"])
        k = int(model_lock["reads"]["k"])

        def entry(f: str, name: str) -> Mapping[str, Any]:
            return measurements[f].get(name, {"void": "absent"})

        def a_neg(f: str) -> float:
            value = entry(f, "SUF-NEG@two")
            return math.nan if "void" in value else value["c_bar"] - shifts[f]["c"]["ref"]

        values = [rt.frame_values(self._by_name(fractions[f]), a_neg(f), weak=weak[f]) for f in ids]
        ps = pt = None
        if k == 1:
            rows = []
            for f in ids:
                by = self._by_name(fractions[f])
                row = {}
                for u in ("DX", "MD", "GRAD"):
                    nec, suf = entry(f, f"NEC-{u}@two"), entry(f, f"SUF-{u}@two")
                    if weak[f] or "void" in nec or "void" in suf:
                        row[u] = {"deviation_rem": None, "deviation_ins": None}
                        continue
                    row[u] = {"deviation_rem": by[f"NEC-{u}"] - rt.ps_prediction(by, arm=f"NEC-{u}", rho=nec["g2"]["rho"], lam=lambdas[f][u]),
                              "deviation_ins": by[f"SUF-{u}"] - rt.ps_prediction(by, arm=f"SUF-{u}", rho=suf["g2"]["rho"], lam=lambdas[f][u])}
                rows.append(row)
            ps = rt.projection_sufficiency(rows, model_lock["calibration"]["margins"])
            pt_table = {}
            for name, predictions in table["models"][tag]["pt"].items():
                pt_table[name] = []
                for prediction in predictions:
                    measured = None if weak[prediction["frame"]] else fractions[prediction["frame"]].get(f"{name}@two")
                    pt_table[name].append({**prediction, "measured": measured if _finite(measured) else None})
            pt = rt.frames_within_spread(pt_table)
        cells, by_noun, ps_cells = [], {}, []
        ladder_names = [name for name, _ in (*rt.REMOVAL_RUNGS, *rt.INSTALL_RUNGS) if name] + ["NEC-OFF", "SUF-OFF", "NEC-DX", "SUF-DX"]
        for f in ids:
            ref = contrasts[f]["ref"]
            full = contrasts[f]["two"] - ref
            nec, suf = entry(f, "NEC-READ@two"), entry(f, "SUF-READ@two")
            if "void" in nec or "void" in suf:
                continue
            for n in range(len(full)):
                if not float(full[n]) <= md1.WEAK_SHIFT:
                    continue
                f_ins = float((suf["contrasts"][n] - ref[n]) / full[n])
                cells.append({"frame": f, "noun": n, "F_rem": float((nec["contrasts"][n] - ref[n]) / full[n]), "F_ins": f_ins})
                by_noun.setdefault(n, []).append(f_ins)
                if k == 1 and all("void" not in entry(f, f"{name}@two") for name in ladder_names):
                    ps_cells.append({"fractions": {name: float((entry(f, f"{name}@two")["contrasts"][n] - ref[n]) / full[n]) for name in ladder_names},
                                     "rho": {arm: entry(f, f"{arm}@two")["g2"]["rho"] for arm in ("NEC-DX", "SUF-DX")},
                                     "lambda": {arm: lambdas[f]["DX"] for arm in ("NEC-DX", "SUF-DX")}})
        noun_medians = {}
        for n, f_ins in by_noun.items():
            interval = ri.median_with_interval(f_ins, ri.bootstrap_index(len(f_ins)))
            noun_medians[str(n)] = {"median_F_ins": interval["median"], "upper": interval["interval"][1], "cells": len(f_ins)}
        epsilon = model_lock["epsilon_noun"]
        noun_share = rt.noun_ps_share(ps_cells, epsilon["epsilon"]) if (k == 1 and epsilon and epsilon["informative"]) else None
        per_item = rt.per_item(cells, noun_medians, noun_share)
        pc = None
        if tag == "p70":
            bread = ("NEC-BREAD@two", "SUF-BREAD@two", "NEC-BOFF@two", "SUF-BOFF@two")
            pc_values = []
            for f in ids:
                if weak[f]:
                    pc_values.append({"N": -math.inf, "S": -math.inf})
                else:
                    by = self._by_name(fractions[f])
                    pc_values.append({"N": by["NEC-BOFF"] - by["NEC-BREAD"], "S": by["SUF-BREAD"] - by["SUF-BOFF"]})
            pc = rt.positive_control(pc_values, voided=verdict_voided or any(name in voided for name in bread),
                                     precondition_met=precondition_count >= self.config.precondition)
        label = rt.model_label(model=tag, values=values, precondition_count=precondition_count, verdict_voided=verdict_voided,
                               voided_qualifiers=voided_qualifiers, k=k, position_evaluable=bool(model_lock["position_evaluable"]["evaluable"]),
                               ps=ps, pt=pt, per_item=per_item, collinear=bool(model_lock["collinearity"]["collinear"]),
                               near_redundant=bool(model_lock["principal_cosine"]["near_redundant"]), pc=pc, precondition=self.config.precondition)
        return {"label": label, "precondition": {"count": precondition_count, "threshold": self.config.precondition},
                "voided": {name: classes.get(name) for name in voided}, "failures": failures, "ps": ps, "pt": pt,
                "per_item": {"label": per_item, "cells": len(cells), "noun_ps_share": noun_share,
                             "third_criterion": "tested" if noun_share is not None else "not tested"},
                "values": values, "reported": self._reported(ids, fractions, measurements, weak, schedule, values, table, tag)}

    def _reported(self, ids: Sequence[str], fractions: Mapping[str, Mapping[str, float]], measurements: Mapping[str, Mapping[str, Mapping[str, Any]]],
                  weak: Mapping[str, bool], schedule: Sequence[rt.Arm], values: Sequence[Mapping[str, float]], table: Mapping[str, Any], tag: str) -> dict[str, Any]:
        """Design §8.7–§8.9's reported outputs (no force): medians with bootstrap intervals, the stratum, the baselines'
        ``B^u``, the interchange arms, the selectivity of the head choice, the naive heads, the ``p_t`` routes, the head
        and other-reader shares, and the Spearman of ``F(NEC-DX)`` against PT's prediction."""
        index = ri.bootstrap_index(len(ids))
        tags = {arm.tag for arm in schedule}

        def column(name: str, cue: str = "two") -> list[float]:
            return [fractions[f].get(f"{name}@{cue}", math.nan) for f in ids]

        def worst_if_weak(series: Sequence[float]) -> list[float]:
            return [-math.inf if weak[f] else value for f, value in zip(ids, series)]

        f_rem, f_ins = column("NEC-READ"), column("SUF-READ")
        out: dict[str, Any] = {"medians": {name: ri.median_with_interval([value[name] if _finite(value.get(name)) else None for value in values], index)
                                           for name in ("N", "S", "Z", "A_neg", "B", "H", "F_rem", "F_ins") if any(name in value for value in values)}}
        stratum = {}
        for cue in ("three", "many"):
            full = [fractions[f].get(f"PL@{cue}") for f in ids]
            n_values = [a - b for a, b in zip(column("NEC-OFF", cue), column("NEC-READ", cue))]
            s_values = [a - b for a, b in zip(column("SUF-READ", cue), column("SUF-OFF", cue))]
            stratum[cue] = {"R": rt.family_summary("R", n_values), "I": rt.family_summary("I", s_values), "frames": len(full)}
        out["stratum"] = stratum
        baselines = {}
        for u in ("MD", "PC1", "LDA", "GRAD", "DX-FP"):
            if f"NEC-{u}@two" in tags:
                series = worst_if_weak([min(a - b, c - d) for a, b, c, d in zip(column(f"NEC-{u}"), f_rem, f_ins, column(f"SUF-{u}"))])
                baselines[u] = rt.family_summary("B", series)
        out["baselines_B_u"] = baselines
        interchange = {}
        for u in ("MD", "PC1", "LDA", "GRAD"):
            if f"NEC-IX-{u}@two" in tags:
                interchange[u] = {"removal": rt.family_summary("R", [a - b for a, b in zip(column("NEC-OFF"), column(f"NEC-IX-{u}"))]),
                                  "installation": rt.family_summary("I", [a - b for a, b in zip(column(f"SUF-IX-{u}"), column("SUF-OFF"))]),
                                  "length_over_s": _median([measurements[f].get(f"NEC-IX-{u}@two", {}).get("edit_length", math.nan)
                                                            / max(measurements[f].get("NEC-READ@two", {}).get("edit_length", math.nan), 1e-300) for f in ids])}
        out["interchange"] = interchange
        others = sorted({arm.name[len("NEC-W-"):] for arm in schedule if arm.name.startswith("NEC-W-")})
        beats = 0
        for i, f in enumerate(ids):
            if weak[f] or not others:
                continue
            rem_med = _median([fractions[f].get(f"NEC-W-{h}@two", math.nan) for h in others])
            ins_med = _median([fractions[f].get(f"SUF-W-{h}@two", math.nan) for h in others])
            if rem_med is not None and ins_med is not None and f_rem[i] < rem_med and f_ins[i] > ins_med:
                beats += 1
        out["selectivity"] = {"frames_read_beats_other_heads": beats, "against": 26, "other_heads": len(others)}
        naive = {}
        for name in rt.NAIVE_NAMES:
            if f"NEC-{name}@two" in tags:
                rem, ins = column(f"NEC-{name}"), column(f"SUF-{name}")
                naive[name] = {"median_F_rem": _median([v for v in rem if _finite(v)]), "median_F_ins": _median([v for v in ins if _finite(v)]),
                               "frames_T_beats": sum(1 for i, f in enumerate(ids) if not weak[f] and f_rem[i] < rem[i] and f_ins[i] > ins[i])}
        out["naive"] = naive
        routes = {}
        for pair_name in ("PT", "ABH-PT"):
            if f"NEC-{pair_name}@two" in tags:
                series = [min((1 - a) - 2 * (1 - b), c - 2 * d) for a, b, c, d in zip(f_rem, column(f"NEC-{pair_name}"), f_ins, column(f"SUF-{pair_name}"))]
                routes[pair_name] = rt.family_summary("position", worst_if_weak(series))
        for name in ("NEC-WPT", "SUF-WPT", "HEAD-NEC", "HEAD-SUF", "HEAD-NEC-V", "HEAD-SUF-V", "ABH-NEC", "ABH-SUF", "NEC-SITE", "SUF-SITE",
                     "NEC-PREV", "SUF-PREV", "NEC-UP"):
            if f"{name}@two" in tags:
                routes[name] = {"median_F": _median([v for v in column(name) if _finite(v)])}
        out["routes_and_shares"] = routes
        if isinstance(table["models"][tag].get("pt"), Mapping):
            predictions = {row["frame"]: row["prediction"] for row in table["models"][tag]["pt"]["NEC-DX"]}
            pairs = [(fractions[f]["NEC-DX@two"], predictions[f]) for f in ids if _finite(fractions[f].get("NEC-DX@two")) and _finite(predictions.get(f))]
            out["spearman_F_NEC_DX_vs_PT"] = rr.spearman([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) > 2 else None
        out["kl_and_noun_mass"] = {arm.tag: {"kl": _median([measurements[f].get(arm.tag, {}).get("kl", math.nan) for f in ids
                                                             if _finite(measurements[f].get(arm.tag, {}).get("kl"))]),
                                             "noun_mass_change": _median([measurements[f][arm.tag]["noun_mass_change"] for f in ids
                                                                          if _finite(measurements[f].get(arm.tag, {}).get("noun_mass_change"))])}
                                   for arm in schedule if arm.name not in rt.PLAIN_TAGS}
        return out

    # -- report ---------------------------------------------------------------

    def report(self) -> int:
        """Recompute every label from the saved measurements (G6; an incident on any difference) and render the report."""
        state = self.load_state()
        confirm = state["phases"].get("confirm")
        lines = ["# Experiment 102: report", "", f"Rendered {pm.utc_now()} from `outputs/experiment-102/results.json` (state digest in the file).", ""]
        if confirm is None or confirm.get("status") not in ("complete", "incident"):
            calibrate = state["phases"].get("calibrate", {}).get("models", {})
            if calibrate and all(entry["status"] == "stopped" for entry in calibrate.values()):
                lines += [f"- {tag}: calibration stopped ({entry['file']}); no confirmation ran." for tag, entry in calibrate.items()]
                self.file("report").write_text("\n".join(lines) + "\n", encoding="utf-8")
                return 0
            raise PhaseError("the report needs a completed or interrupted confirm (or two calibration stops)")
        lock = self.committed("lock")
        table = self.committed("stage1")
        if confirm["status"] == "incident":
            lines += ["**The confirmation had an incident; every label is `NOT_INTERPRETABLE`.**", "",
                      *[f"- {entry['type']}: {entry['message']}" for entry in confirm.get("incidents", [])]]
            self.file("report").write_text("\n".join(lines) + "\n", encoding="utf-8")
            return 0
        recomputed: dict[str, Any] = {}
        for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
            saved = torch.load(self.output_dir / "confirm" / f"{tag}.pt", weights_only=False)
            reads = self._reads_from(self.committed_path(self.experiment_dir / lock["models"][tag]["calibration_file"], lock["models"][tag]["calibration_file"]), tag)
            schedule = self._schedule(tag, reads, lock["models"][tag]["naive"])
            score = self._score(tag, lock, table, saved, schedule)
            recomputed[tag] = normalized(score)
            if pm.canonical_json(recomputed[tag]) != pm.canonical_json(confirm["results"][tag]["score"]):
                return self.record_incident(state, "report", IncidentError(f"G6: {tag}'s results do not recompute from the saved measurements"))
        verdict = self._verdict(lock, {tag: {"score": score} for tag, score in recomputed.items()})
        if pm.canonical_json(normalized(verdict)) != pm.canonical_json(confirm["verdict"]):
            return self.record_incident(state, "report", IncidentError("G6: the verdict does not recompute"))
        lines += [f"**160M verdict:** `{verdict['verdict']}`" + (f" + `{verdict['appended']}`" if "appended" in verdict else ""), "",
                  f"Scope: {verdict['scope']}.", ""]
        for tag, score in recomputed.items():
            label = score["label"]
            lines += [f"## {tag}", "", "| component | value |", "|---|---|"]
            lines += [f"| {name} | `{label[name]}` |" for name in ("PRIMARY", "MAGNITUDE", "POSITION", "DIRECTION", "B", "H", "PS", "PT", "PER_ITEM", "PC") if name in label]
            lines += ["", f"Precondition {score['precondition']['count']}/{len(score['values'])}; voided arms: {score['voided'] or 'none'}.", ""]
            medians = score["reported"]["medians"]
            lines += [f"- median {name}: {value['median']} (95 % bootstrap {value['interval']})" for name, value in medians.items()]
            lines.append("")
        lines += ["No label says that a variable has no causal role. Every review of this run is an AI review unless a human is named.", ""]
        self.file("report").write_text("\n".join(lines), encoding="utf-8")
        state["phases"]["report"] = {"status": "rendered", "at": pm.utc_now()}
        self.write_state(state)
        self.log(f"rendered {FILES['report']}")
        return 0


# ---------------------------------------------------------------------------
# The command line.


def main(argv: Sequence[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--defect-review", default=None, help="retrodict: the committed review of a defect fix")
    parser.add_argument("--revision-review", default=None, help="retrodict: the committed review of the MD-1 v2 revision")
    parser.add_argument("--fix-review", default=None, help="calibrate: the committed independent review of a gate-stop fix")
    parser.add_argument("--model", action="append", default=None, help="calibrate: limit to these models")
    args = parser.parse_args(argv)
    runner = runner or Runner()
    try:
        if args.phase == "retrodict":
            return runner.retrodict(defect_review=args.defect_review, revision_review=args.revision_review)
        if args.phase == "calibrate":
            return runner.calibrate(models=args.model, fix_review=args.fix_review)
        return getattr(runner, args.phase)()
    except PhaseError as error:
        runner.log(f"refused: {error}")
        return 1
    except StopForReview as error:
        runner.log(f"stopped for review: {error}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
