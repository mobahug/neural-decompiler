#!/usr/bin/env python3
"""Run Experiment 102 through isolated phases (design revision 5, ``6f22c20``; plan revision 10, ``dbc7364``).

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
import fcntl
import functools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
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
from neural_decompiler.behavior import validate_json_safe
from neural_decompiler.models import ModelSpec, load_model, seed_runtime, validate_runtime
from neural_decompiler.provenance import collect_versions

ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = f"{rt.EXPERIMENT_DIR}/run.py"
PHASES = ("validate", "freeze", "contract", "retrodict", "discover", "verify", "calibrate", "lock", "stage1", "confirm", "report")
MODEL_PHASES = ("contract", "retrodict", "discover", "calibrate", "stage1", "confirm")
FILES = {"confirmation": "confirmation-v1.json", "human_check": "human-linguistic-check.json", "contract": "contract-v1.json",
         "md1": "md1-record.json", "discovery": "discovery-160m.json", "lock": "preregistration-lock.json",
         "preregistration": "preregistration.md", "stage1": "stage1-table.json", "confirm": "confirm-result.json", "report": "report.md"}
LEDGER_RECORDS = {"020": "experiments/020-readout-decompilation/evidence/exploration-record-2026-09-22.json",
                  "021": "experiments/021-corrected-readout-confirmation/evidence/confirmation-record-2026-09-23.json",
                  "022": "experiments/022-upstream-error-localization/evidence/confirmation-record-2026-09-24.json",
                  "023": "experiments/023-block0-completion/evidence/confirmation-record-2026-09-24.json",
                  "024": "experiments/024-readout-routing-nounness/evidence/confirmation-record-2026-09-25.json",
                  "025": "experiments/025-nounness-direction-intervention/evidence/confirmation-record-2026-09-26.json"}
RECORD_101 = "experiments/101-read-component-intervention/evidence/confirmation-record-2026-10-14.json"
EARLIER = tuple(f"{n:03d}" for n in range(5, 26)) + ("101",)
MODEL_ORDER = ("p70", "p160")
# Records whose presence means a model phase has run: with any of them, a missing results state is a refusal, never a
# fresh start (implementation review 3, S3); each phase's attempts and incidents leave one of these files.
DURABLE_PATTERNS = ("contract-v1.json", "md1-record.json", "discovery-160m.json", "calibration-*.json", "preregistration-lock.json",
                    "stage1-table.json", "confirm-result.json", "retrodiction-a*.json", "incident-*.json")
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
    runtime_reference: Mapping[str, Any] | None = None  # 020's explore runtime and versions (101's check; plan § Global constraints)

    def d_prompts(self, frame: pm.Frame) -> dict[str, pm.Prompt]:
        """D's four prompts of a frame with 020's labels (so 70M's untagged keys are 101's spent calibration keys)."""
        return {cue: pm.Prompt(frame, rt.CUE_TOKENS[cue], self.labels[cue]) for cue in ("ref", "two", "three", "many")}

    def spent_70m(self) -> frozenset[str]:
        return frozenset(cr.untagged(key) for key in self.executed.get("101-calibration", ()))


def inputs_digest(inputs: Inputs) -> str:
    """D's frames, their labels and the exposed nouns — the data MD-1 measures — as one sha256, bound in the MD-1 and
    discovery records (re-check of ``7984872``, NOTE-A)."""
    return pm.sha256_text(pm.canonical_json(jsonable({"frames": [frame.to_dict() for frame in inputs.d_frames], "labels": dict(inputs.labels),
                                                       "nouns": [noun.to_dict() for noun in inputs.nouns]})))


def _json(path: Path) -> dict[str, Any]:
    """A JSON file; a damaged one is a refusal naming the file, never a traceback (re-check of ``7984872``, SHOULD-A)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise PhaseError(f"{Path(path).name} is not readable JSON: a damaged file (restore it from its commit, or review it)") from error


def _full_fsync(descriptor: int) -> None:
    """``fsync``, then the drive's own cache where the platform can flush it (macOS ``F_FULLFSYNC``; re-check of
    ``a19a00f``, NOTE-4)."""
    os.fsync(descriptor)
    if hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
        except OSError:
            pass


def _fsync_directory(path: Path) -> None:
    """Make a rename or a removal in ``path`` durable (best effort where the platform refuses a directory fsync)."""
    try:
        descriptor = os.open(Path(path), os.O_RDONLY)
    except OSError:
        return
    try:
        _full_fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _replace_durably(path: Path, write: Callable[[Any], None], *, binary: bool = False) -> None:
    """Write ``path`` atomically and durably: ``write`` fills a temporary file in the same directory, which is fsynced,
    moved into place by ``os.replace``, and the directory fsynced; a reader sees the old file or the new one, never a
    part (re-check of ``7984872``, SHOULD-A)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(handle, "wb" if binary else "w", **({} if binary else {"encoding": "utf-8"})) as stream:
            write(stream)
            stream.flush()
            _full_fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    _fsync_directory(path.parent)


def _write_atomic(path: Path, text: str) -> None:
    _replace_durably(path, lambda stream: stream.write(text))


def _save_durably(value: Any, path: Path) -> None:
    """A measurement file (``torch.save``) written atomically and durably, before anything that depends on it is
    recorded (re-check of ``a19a00f``, NOTE-4)."""
    _replace_durably(path, lambda stream: torch.save(value, stream), binary=True)


def _remove_durably(path: Path) -> None:
    Path(path).unlink()
    _fsync_directory(Path(path).parent)


@contextmanager
def exclusive(directory: Path):
    """One Experiment 102 command at a time (re-check of ``a19a00f``, NOTE-1): an exclusive ``flock`` on
    ``<outputs>/.run.lock`` for the whole phase, which the system releases when the process dies; a second command, or a
    nested call in the same process, refuses, so no recovery ever takes a live run for an interrupted one. Any ``flock``
    failure (a volume without locks too) is a refusal (re-check of ``5d3ba13``, NOTE-A)."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    handle = open(Path(directory) / ".run.lock", "a+", encoding="utf-8")  # noqa: SIM115 - held for the phase's lifetime
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise PhaseError(f"another Experiment 102 command is running on this checkout, or {Path(directory) / '.run.lock'} cannot be "
                             f"locked ({error}); one command at a time") from error
        yield
    finally:
        handle.close()  # closing the descriptor releases the lock


def one_at_a_time(method: Callable[..., int]) -> Callable[..., int]:
    """A phase method that holds the run lock itself, so a launcher that calls the method directly holds it too
    (re-check of ``5d3ba13``, NOTE-A)."""
    @functools.wraps(method)
    def phase(self: Any, *args: Any, **kwargs: Any) -> int:
        with exclusive(self.output_dir):
            return method(self, *args, **kwargs)
    return phase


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
    closure_state = inputs.closure["state"]
    reference = {"runtime": dict(closure_state["phases"]["explore"].get("runtime") or {}), "versions": dict(closure_state["versions"])}
    return Inputs(d_frames, labels, exclusions, _json(record_101_path), inputs.lock_011, executed, frames_by_id, tuple(pool.nouns), digests,
                  reference)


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


def _git_uncommitted() -> list[str]:
    """Every uncommitted path, staged, unstaged or untracked, with both sides of a rename or copy (``-z``: unquoted paths;
    re-review B, NOTE d)."""
    entries = _git("status", "--porcelain", "-z", "--untracked-files=all").stdout.split("\0")
    paths: set[str] = set()
    index = 0
    while index < len(entries):
        entry = entries[index]
        if len(entry) > 3:
            paths.add(entry[3:])
            if "R" in entry[:2] or "C" in entry[:2]:
                index += 1
                if index < len(entries) and entries[index]:
                    paths.add(entries[index])
        index += 1
    return sorted(paths)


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


class no_forward:
    """No forward pass may run inside the block (101's ``pytest_free_guard``): the sanctioned runners, ``pm``'s capture and
    intervention entries and the model's own ``run_with_hooks`` raise. The lock and ``verify`` read the weights only."""

    _RT = ("run_arm", "run_patch", "grad_at_sites", "run_tokens")
    _PM = ("capture_prompt", "run_patched")

    def __init__(self, model: Any = None) -> None:
        self.model = model

    def __enter__(self) -> "no_forward":
        def refuse(*args: Any, **kwargs: Any) -> Any:
            raise IncidentError("a forward pass inside a no-forward block")
        self._saved = [(rt, name, getattr(rt, name)) for name in self._RT] + [(pm, name, getattr(pm, name)) for name in self._PM]
        for module, name, _ in self._saved:
            setattr(module, name, refuse)
        self._own: dict[str, Any] = {}
        if self.model is not None:  # the model's own entries too: run_with_hooks, forward (model(...)), a fake's _forward
            for name in ("run_with_hooks", "forward", "_forward"):
                if hasattr(self.model, name):
                    if name in vars(self.model):
                        self._own[name] = vars(self.model)[name]
                    vars(self.model)[name] = refuse
        return self

    def __exit__(self, *exc: Any) -> None:
        for module, name, value in self._saved:
            setattr(module, name, value)
        if self.model is not None:
            for name in ("run_with_hooks", "forward", "_forward"):
                if name in self._own:
                    vars(self.model)[name] = self._own[name]
                else:
                    vars(self.model).pop(name, None)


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
    uncommitted: Callable[[], list[str]] = _git_uncommitted
    versions: Callable[[], Mapping[str, Any]] = collect_versions
    log: Callable[[str], None] = field(default_factory=lambda: lambda message: print(message, flush=True))

    def __post_init__(self) -> None:
        if Path(self.root).resolve() == ROOT.resolve():  # every knob but the log is the production one (implementation reviews 1 N8, 3 S6)
            injected = ["configuration"] if self.config is not PRODUCTION else []  # by identity (re-review B, NOTE c)
            injected += [name for name, value, default in (
                ("raw_prompt_builder", self.raw_prompt_builder, rt.raw_prompts),
                ("snapshot_verifier", self.snapshot_verifier, rt.verify_snapshot), ("weights_loader", self.weights_loader, pm.Weights.from_model),
                ("model_loader", self.model_loader, load_model), ("tokenizer_loader", self.tokenizer_loader, _load_tokenizer),
                ("tracked", self.tracked, _git_tracked), ("clean", self.clean, _git_clean), ("head", self.head, _git_head),
                ("changed_paths", self.changed_paths, _git_changed_paths), ("uncommitted", self.uncommitted, _git_uncommitted),
                ("versions", self.versions, collect_versions))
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

    def durable_records(self) -> list[str]:
        return sorted(path.name for pattern in DURABLE_PATTERNS for path in self.experiment_dir.glob(pattern))

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                state = rd.load_results_state(self.state_path)
            except (json.JSONDecodeError, UnicodeDecodeError, rd.PhaseError) as error:  # re-check of a19a00f, NOTE-4
                raise PhaseError(f"{self.state_path.name} is unreadable or does not verify ({error}); restore it — a phase never starts afresh") from error
            if pm.canonical_json(state.get("configuration")) != pm.canonical_json(self.configuration_record()):
                raise PhaseError("the results state was written under another configuration")
            return state
        durable = self.durable_records()
        if durable:
            raise PhaseError(f"the results state is missing while phase records exist ({durable[:4]}); restore it — a phase never starts afresh")
        return {"experiment": rt.EXPERIMENT, "configuration": self.configuration_record(), "phases": {}, "ledgers": {}, "raw_frames": {}}

    def require_committed_code(self) -> None:
        """The recorded protocol commit holds the code that runs: no uncommitted scientific path (implementation reviews 1 S2,
        3 N2)."""
        dirty = scientific_changes(self.uncommitted())
        if dirty:
            raise PhaseError(f"commit the scientific paths first; uncommitted: {dirty[:5]}")

    def confirmation_sha256(self) -> str | None:
        path = self.file("confirmation")
        return rc.file_sha256(path) if path.exists() else None

    def check_confirmation(self, state: Mapping[str, Any], *records: Mapping[str, Any], error: type[Exception] = PhaseError) -> None:
        """C is never replaced after the freeze (design §10; implementation review 3, S8): the confirmation file is the one the
        freeze recorded, and the one every earlier record names; a record's cross-digests verify."""
        current = self.confirmation_sha256()
        frozen = state.get("confirmation_sha256")
        if frozen is not None and current != frozen:
            raise error("the confirmation file is not the one the freeze wrote")
        for record in records:
            named = record.get("confirmation_sha256")
            if named is not None and named != current:
                raise error(f"a record ({record.get('kind', '?')}) names another confirmation file")
            for key, name in (("md1_record_sha256", "md1"), ("contract_sha256", "contract"), ("discovery_sha256", "discovery")):
                if key in record and record[key] != rc.file_sha256(self.file(name)):
                    raise error(f"{FILES[name]} is not the file the {record.get('kind', 'record')} was written against")

    def check_runtime(self, inputs: Inputs, config: rt.ModelConfig) -> dict[str, Any]:
        """The runtime and the dependency versions are 020's explore's, as 101 checked (a refusal otherwise); a test world
        without a reference skips it."""
        runtime = {"device": validate_runtime(config.spec).device, "backend": validate_runtime(config.spec).backend,
                   "dtype": validate_runtime(config.spec).dtype_name, "deterministic_algorithms": config.spec.deterministic_algorithms,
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

    def configuration_record(self) -> dict[str, Any]:
        return ri.encode_nonfinite(self.config.to_json())

    def write_state(self, state: Mapping[str, Any]) -> str:
        """``rr.write_state_atomic``'s format (canonical JSON with its ``state_sha256``), written atomically and durably
        (with ``F_FULLFSYNC`` where available; re-check of ``a19a00f``, NOTE-4)."""
        payload = {key: value for key, value in rc.json_safe(jsonable(dict(state))).items() if key != "state_sha256"}
        validate_json_safe(payload)
        digest = pm.sha256_text(pm.canonical_json(payload))
        _write_atomic(self.state_path, pm.canonical_json({**payload, "state_sha256": digest}) + "\n")
        return digest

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

    def record_incident(self, state: dict[str, Any], phase: str, error: BaseException, *,
                        record: Callable[[Mapping[str, Any]], Any] | None = None, **extra: Any) -> int:
        entry = {"phase": phase, "type": type(error).__name__, "message": str(error) or type(error).__name__, "at": pm.utc_now(),
                 "commit": self.head(), **extra}
        run = (state["phases"].get(phase, {}).get("running") or {}).get("run")
        if run is not None:
            entry["run"] = run
        return self._commit_incident(state, phase, entry, record=record)

    def _commit_incident(self, state: dict[str, Any], phase: str, entry: Mapping[str, Any], *,
                         record: Callable[[Mapping[str, Any]], Any] | None = None, file: bool = True) -> int:
        """An incident's records first — the phase's own record of it (``record``: the attempt file, the incident discovery
        record), then the incident file — and only then the state that clears the run's mark: a kill in between leaves the
        mark, and the next invocation restores this entry from the files (re-check of ``7984872``, SHOULD-A)."""
        block = state["phases"].setdefault(phase, {})
        block["incidents"] = list(block.get("incidents", [])) + [dict(entry)]
        block["status"] = "incident"
        if record is not None:
            record(entry)
        if file:
            number = len(list(self.experiment_dir.glob(f"incident-{phase}-*.json"))) + 1
            self.write_file("incident", {"experiment": rt.EXPERIMENT, "kind": f"an incident in {phase}", **entry}, filename=f"incident-{phase}-{number}.json")
        block.pop("running", None)
        self.write_state(state)
        self.log(f"INCIDENT ({phase}): {entry['message']}")
        return 2

    def _begin(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> str:
        """Mark a model phase as running before its first ledger, with a fresh run id that every record and incident file of
        the run carries: a process that dies without recording an outcome leaves the mark, and the next invocation
        withdraws, restores or records the run (re-review B, NOTE b; re-check of ``7984872``, SHOULD-A)."""
        run_id = uuid.uuid4().hex
        state["phases"].setdefault(phase, {})["running"] = {**dict(info), "at": pm.utc_now(), "run": run_id}
        self.write_state(state)
        return run_id

    @staticmethod
    def _end(state: dict[str, Any], phase: str) -> None:
        state["phases"].get(phase, {}).pop("running", None)

    @staticmethod
    def _ran(state: Mapping[str, Any], phase: str, info: Mapping[str, Any]) -> bool:
        """Whether an interrupted run wrote its first ledger (before it, nothing ran: a refusal, not an incident)."""
        names = list(state["ledgers"])
        if phase == "contract":
            return any(name == f"contract|p160|a{info.get('attempt')}" for name in names)
        prefix = {"retrodict": f"retrodict|p70|a{info.get('attempt')}|", "discover": "discover|",
                  "calibrate": f"calibrate|{info.get('model')}|r{info.get('revision')}|", "stage1": "stage1|", "confirm": "confirm|"}[phase]
        return any(name.startswith(prefix) for name in names)

    @staticmethod
    def _verified(path: Path) -> dict[str, Any] | None:
        """A record that exists, parses and whose content digest verifies; otherwise ``None``: a partly written or damaged
        record is never trusted (re-check of ``7984872``, SHOULD-A)."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(payload, dict) or payload.get("content_sha256") != rc.content_digest(payload):
            return None
        return payload

    ATTEMPT_KEYS = ("attempt", "kind", "commit", "version", "thresholds", "review", "runtime")

    @staticmethod
    def _discovery_consistent(discovery: Mapping[str, Any]) -> bool:
        """A discovery record's status and stop agree with its MD-1 section (an incident record has none; re-check of
        ``7984872``, NOTE-D)."""
        section = discovery.get("md1")
        if discovery.get("status") == "incident":
            return section is None
        if not isinstance(section, Mapping):
            return False
        return discovery.get("status") == ("result" if section.get("found") else "stop") and discovery.get("stop") == section.get("stop")

    def _fresh_review(self, review: str, since: str) -> bool:
        """A review file committed after ``since`` (re-check of ``7984872``, NOTE-B: not any committed file)."""
        path = Path(review)
        if path.is_absolute():
            try:
                path = path.resolve().relative_to(Path(self.root).resolve())
            except ValueError:
                return False
        changed = self.changed_paths(since)
        return changed is not None and path.as_posix() in changed

    def _restored(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> bool:
        """A run killed after writing its record, before the state that clears its mark, completed: restore its outcome from
        that record — only from one whose content digest verifies and that carries the run's id (final re-check, NOTE-1;
        re-check of ``7984872``, SHOULD-A and NOTE-C). Incidents are restored by ``_incident_written``."""
        run = info.get("run")
        if run is None:
            return False
        block = state["phases"][phase]
        if phase == "contract":
            record = self._verified(self.file("contract"))
            if record is None or record.get("run") != run:
                return False
            block["attempts"] = list(block.get("attempts", [])) + [{"attempt": info["attempt"], "commit": record["protocol_commit"], "outcome": "held",
                                                                     "stops": record["record"]["stops"]}]
            block["status"] = "complete"
            return True
        if phase == "retrodict":
            attempt = self._verified(self.experiment_dir / f"retrodiction-a{info.get('attempt')}.json")
            if attempt is None or attempt.get("run") != run or attempt.get("outcome") not in ("passed", "RETRODICTION_FAILED"):
                return False
            if attempt["outcome"] == "passed":
                candidate = self._verified(self.file("md1"))
                if candidate is None or candidate.get("run") != run:
                    return False  # a pass stands only beside its own MD-1 record
            elif self.file("md1").exists():
                _remove_durably(self.file("md1"))  # the step the kill interrupted: a failing attempt leaves no candidate
            block["attempts"] = list(block.get("attempts", [])) + [{**{key: attempt[key] for key in self.ATTEMPT_KEYS if key in attempt},
                                                                     "outcome": attempt["outcome"]}]
            block["status"] = "passed" if attempt["outcome"] == "passed" else "failed"
            return True
        if phase == "discover":
            record = self._verified(self.file("discovery"))
            if record is None or record.get("run") != run or record.get("status") not in ("result", "stop"):
                return False
            block.update({"status": record["status"], "stop": record.get("stop")})
            return True
        if phase == "calibrate":
            name = calibration_name(info["model"], info["revision"])
            record = self._verified(self.experiment_dir / name)
            if record is None or record.get("run") != run:
                return False
            block.setdefault("models", {})[info["model"]] = {"status": record["status"], "revision": info["revision"], "file": name,
                                                             "commit": record["protocol_commit"], "kind": info["kind"],
                                                             "clearable": bool(record.get("stop") and record["stop"]["clearable"])}
            return True
        if phase in ("stage1", "confirm"):
            record = self._verified(self.file(phase))
            if record is None or record.get("run") != run:
                return False
            block["status"] = "complete"
            if phase == "confirm":
                block.update({"results": record["results"], "verdict": record["verdict"]})
            return True
        return False

    def _incident_written(self, phase: str, info: Mapping[str, Any]) -> tuple[dict[str, Any] | None, bool]:
        """The incident a killed run recorded before its state: ``(entry, True)`` from its incident file, ``(entry, False)``
        from the phase's own record of it (its incident file still to write), else ``(None, False)``."""
        run = info.get("run")
        if run is None:
            return None, False
        for path in sorted(self.experiment_dir.glob(f"incident-{phase}-*.json")):
            payload = self._verified(path)
            if payload is not None and payload.get("run") == run:
                return {key: value for key, value in payload.items() if key not in ("experiment", "kind", "content_sha256")}, True
        if phase == "retrodict":
            attempt = self._verified(self.experiment_dir / f"retrodiction-a{info.get('attempt')}.json")
            if attempt is not None and attempt.get("run") == run and attempt.get("outcome") == "incident" and attempt.get("incident"):
                return dict(attempt["incident"]), False
        if phase == "discover":
            record = self._verified(self.file("discovery"))
            if record is not None and record.get("run") == run and record.get("status") == "incident":
                written = [entry for entry in record.get("incidents", []) if entry.get("run") == run]
                if written:
                    return dict(written[-1]), False
        return None, False

    def _retrodiction_incident(self, info: Mapping[str, Any], entry: Mapping[str, Any], provenance: Mapping[str, Any] | None = None,
                               earlier: Mapping[str, Any] | None = None) -> None:
        """A retrodiction attempt's file for an incident (written before the incident file and the state). An earlier
        verified file of the same run (a pass without its MD-1 record) keeps its fields — its summary and provenance —
        under the incident (re-check of ``5d3ba13``, NOTE-B)."""
        fields = {key: info[key] for key in self.ATTEMPT_KEYS if key in info}
        kept = {key: value for key, value in (earlier or {}).items() if key not in ("content_sha256", "outcome", "error", "incident", "run")}
        self.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "a retrodiction attempt", **kept, **fields, "outcome": "incident",
                                    "error": f"{entry['type']}: {entry['message']}", "incident": dict(entry), "run": info.get("run"),
                                    **dict(provenance or {})}, filename=f"retrodiction-a{info['attempt']}.json")

    def _discovery_incident(self, state: Mapping[str, Any], base: Mapping[str, Any], run: str | None) -> None:
        """The incident discovery record (``NOT_INTERPRETABLE``), written before the incident file and the state."""
        ledgers = {name: pm.sha256_text(pm.canonical_json(sorted(keys))) for name, keys in state["ledgers"].items() if name.startswith("discover|")}
        self.write_file("discovery", {**base, "status": "incident", "verdict": "NOT_INTERPRETABLE", "incidents": state["phases"]["discover"]["incidents"],
                                      "ledgers": ledgers, "run": run})

    def _recover_interrupted(self, state: dict[str, Any]) -> None:
        """Every model phase whose run died after its mark (a kill, a power loss): a run whose incident was written is
        restored as that incident, ledger or not (stage 1's and the barrier's can precede the first ledger; re-check of
        ``a19a00f``, SHOULD-1); otherwise a run that never wrote a ledger is withdrawn; a run whose record verifies and
        carries its id is restored from it; any other becomes an interrupted incident, with the consequences a recorded
        incident has (a failed attempt, an incident discovery record, an incident calibration)."""
        for phase in MODEL_PHASES:
            info = state["phases"].get(phase, {}).get("running")
            if not info:
                continue
            block = state["phases"][phase]
            entry, filed = self._incident_written(phase, info)
            if entry is None:
                if not self._ran(state, phase, info):
                    block.pop("running", None)
                    if block.get("status") == "running":
                        del state["phases"][phase]
                    self.write_state(state)
                    continue
                if self._restored(state, phase, info):
                    block.pop("running", None)
                    self.write_state(state)
                    continue
                entry = {"phase": phase, "type": "IncidentError",
                         "message": f"interrupted: the {phase} run that started at {info.get('at')} never recorded an outcome", "at": pm.utc_now(),
                         "commit": info.get("commit"), "interrupted": True, "run": info.get("run"),
                         **{key: info[key] for key in ("attempt", "model", "revision") if key in info}}
            record: Callable[[Mapping[str, Any]], Any] | None = None
            if phase in ("contract", "retrodict"):
                block["attempts"] = list(block.get("attempts", [])) + [{**{k: v for k, v in info.items() if k not in ("at", "run")}, "outcome": "incident"}]
                if phase == "retrodict":
                    written = self._verified(self.experiment_dir / f"retrodiction-a{info.get('attempt')}.json")
                    own = written if written and written.get("run") == info.get("run") else None
                    if not (own and own.get("incident") == entry):  # kept when it verifies (NOTE-2); a pass keeps its fields (NOTE-B)
                        record = lambda incident, info=info, own=own: self._retrodiction_incident(info, incident, earlier=own)  # noqa: E731
            elif phase == "calibrate":
                block.setdefault("models", {})[info["model"]] = {"status": "incident", "revision": info["revision"], "commit": info["commit"],
                                                                 "kind": info["kind"]}
            elif phase == "discover":
                written = self._verified(self.file("discovery"))
                if not (written and written.get("run") == info.get("run") and written.get("status") == "incident"
                        and entry in written.get("incidents", [])):  # kept when it verifies (NOTE-2)
                    base = {"experiment": rt.EXPERIMENT, "kind": "the 160M discovery record (the user commits it after the integrity review)",
                            **dict(info.get("base", {}))}
                    base.setdefault("protocol_commit", info.get("commit"))  # the interrupted run's own commit, never HEAD's
                    record = lambda incident, base=base, run=info.get("run"): self._discovery_incident(state, base, run)  # noqa: E731
            self._commit_incident(state, phase, entry, record=record, file=not filed)  # a pending fix stays pending

    def write_file(self, name: str, payload: dict[str, Any], *, filename: str | None = None) -> Path:
        """A phase file in canonical JSON with its content digest (non-finite numbers encoded), written atomically and
        durably (re-check of ``7984872``, SHOULD-A)."""
        encoded = ri.encode_nonfinite(jsonable(payload))
        encoded["content_sha256"] = rc.content_digest(encoded)
        path = self.experiment_dir / (filename or FILES[name])
        _write_atomic(path, pm.canonical_json(encoded) + "\n")
        return path

    def provenance(self, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return {"protocol_commit": self.head(), "versions": dict(self.versions()), "design": dict(rt.DESIGN), "plan": dict(rt.PLAN),
                "configuration": self.configuration_record(), "confirmation_sha256": self.confirmation_sha256(), "at": pm.utc_now()}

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

    @one_at_a_time
    def freeze(self) -> int:
        path = self.file("confirmation")
        if path.exists():
            raise PhaseError(f"{FILES['confirmation']} already exists; the freeze never overwrites it")
        self.require_committed_code()
        state = self.load_state()
        later = [phase for phase in state["phases"] if phase not in ("freeze", "report")] + self.durable_records()  # report: NOTE-D
        if later:
            raise PhaseError(f"C is never replaced after the freeze: later phases exist ({later[:4]})")
        human = self.committed("human_check")
        inputs = self.inputs()
        self.check_runtime(inputs, self.config.models[0])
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
        state["confirmation_sha256"] = rc.file_sha256(written)
        state["phases"]["freeze"] = {"status": "complete", "commit": payload["protocol_commit"], "at": pm.utc_now()}
        self.write_state(state)
        self.log(f"froze {len(frames)} frames (reserve {len(reserve)}) into {written.name}; commit it after review")
        return 0

    # -- contract -------------------------------------------------------------

    @one_at_a_time
    def contract(self) -> int:
        payload = self.committed("confirmation")
        self.require_committed_code()
        state = self.load_state()
        self._recover_interrupted(state)
        self.check_confirmation(state)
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
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        block = state["phases"].setdefault("contract", {})
        attempt = len(block.get("attempts", [])) + 1
        state["raw_frames"].update({prompt.frame.frame_id: prompt.frame.to_dict() for prompt in run_prompts.values()})
        run_id = self._begin(state, "contract", {"attempt": attempt, "commit": self.head()})
        try:
            self.write_ledger(state, f"contract|{config.tag}|a{attempt}", sorted({cr.tagged_key(prompt, "CONTRACT") for prompt in run_prompts.values()}))
        except PhaseError:
            self._end(state, "contract")
            self.write_state(state)
            raise
        provenance = {**self.provenance(state), "runtime": runtime}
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
            self._end(state, "contract")
            self.write_state(state)
            self.log(f"contract stopped for review: {record['stops']}; nothing was written")
            return 3
        # The record first, then the state that clears the mark (re-check of 7984872, SHOULD-A).
        written = self.write_file("contract", {"experiment": rt.EXPERIMENT, "kind": "the 160M contract: neutral prompts and the L0 pair only",
                                               "model": config.to_json(), "record": record, **provenance, "run": run_id,
                                               "raw_prompts": {name: list(prompt.token_ids) for name, prompt in run_prompts.items()}})
        block["status"] = "complete"
        self._end(state, "contract")
        self.write_state(state)
        self.log(f"contract held ({len(run_prompts)} raw prompts); tolerances {record['tolerances']}; wrote {written.name} for review and commit")
        return 0

    # -- MD-1 (shared by retrodict and discover) ------------------------------

    def _executor(self, state: dict[str, Any], ledger: str, keys: Sequence[str], *, model: Any, config: rt.ModelConfig,
                  forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int]) -> Executor:
        self.write_ledger(state, ledger, keys)
        return Executor(model=model, config=config, keys=keys, forbidden=forbidden, nouns=nouns, scorable=scorable)

    def _save(self, saved: Mapping[str, Any], name: str) -> dict[str, str]:
        """A phase's measurements, durably (``_save_durably``), with the file's sha256 (implementation reviews 1 S1, 3 S4)."""
        path = self.output_dir / "measurements" / f"{name.replace('|', '-')}.pt"
        _save_durably(dict(saved), path)
        return {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)}

    def _md1(self, state: dict[str, Any], prefix: str, *, model: Any, config: rt.ModelConfig, frames: Sequence[pm.Frame],
             prompts: Mapping[str, Mapping[str, pm.Prompt]], tolerances: Mapping[str, float], forbidden: Mapping[tuple[int, ...], str],
             nouns: rd.NounSet, scorable: Sequence[int]) -> tuple[dict[str, Any], dict[str, Any]]:
        """MD-1 in its fixed rounds (plan § MD-1's execution; design §4): round 0 (plain), round 1 (profile, singletons,
        attribution; run to completion), round 2 (joints at the profile's argmax). The measurements are saved durably
        after every round; the analysis runs on them in memory and again on the saved file, and the two must agree bit for
        bit (G0: every discovery number recomputes from the saved measurements)."""
        thresholds = self.config.thresholds_for(config.tag)
        n_layers, n_heads = config.n_layers, config.n_heads
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, d2 = md1.split_d(ids, self.config.d_split)
        heads = md1.all_heads(n_layers, n_heads)
        weights = self.weights_loader(model)
        saved: dict[str, Any] = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "gradients": {}, "g3": {}, "logits_digests": {},
                                 "accounting": {}}

        def keep(ex: Executor, prompt: pm.Prompt, tag: str, frame_id: str, run: pm.PromptRun) -> None:
            saved["contrasts"][frame_id][tag] = ex.contrasts(run)
            saved["logits_digests"][cr.tagged_key(prompt, tag)] = rc.tensor_digest(run.logits.double())

        # Round 0: the plain runs.
        specs0 = md1.round0_specs(ids)
        ex = self._executor(state, f"{prefix}|R0", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs0], model=model,
                            config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        for spec in specs0:
            prompt = prompts[spec.frame_id][spec.prompt]
            run = ex.patch(prompt, spec, capture_sites=round0_sites(frame_of[spec.frame_id], n_layers, n_heads))
            saved["plain"][spec.frame_id][spec.prompt] = {"slices": {key: value.clone() for key, value in run.slices.items()}, "logits": run.logits.clone()}
            keep(ex, prompt, spec.tag, spec.frame_id, run)
        saved["accounting"]["R0"] = ex.finish()
        self._save(saved, prefix)
        tables = self._md1_tables(saved, ids, d1, d2, frame_of, n_layers, n_heads, thresholds)
        if tables["behavior"]["passes"]:
            # Round 1: the profile patches, every head's singleton, the attribution passes (to completion).
            specs1 = md1.round1_specs(ids, d1, n_layers, n_heads)
            ex = self._executor(state, f"{prefix}|R1", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs1], model=model,
                                config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
            for spec in specs1:
                frame = frame_of[spec.frame_id]
                prompt = prompts[spec.frame_id][spec.prompt]
                parsed = md1.parse_tag(spec.tag)
                if parsed["kind"] == "GRAD":
                    result = ex.grad(prompt, spec.tag, [(label, frame.p_t) for label in heads])
                    saved["gradients"][spec.frame_id] = {"c_bar": result["c_bar"],
                                                         "gradients": {label: result["gradients"][(label, frame.p_t)].clone() for label in heads}}
                    continue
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
                run = ex.patch(prompt, spec, replacements=replacements, capture_sites=capture)
                keep(ex, prompt, spec.tag, spec.frame_id, run)
                if parsed["kind"] in ("PROFc", "PROFt"):
                    value = rt.g3_value(run, _SiteOnly(site), weights, n_heads=n_heads)
                    saved["g3"][cr.tagged_key(prompt, spec.tag)] = value
                    if value is not None and value > tolerances["G3"]:
                        raise IncidentError(f"G3: {spec.tag} in {spec.frame_id} passes through with error {value:.3g} > {tolerances['G3']:.3g}")
                    if parsed["kind"] == "PROFc" and parsed["detail"] == "L00" and not torch.equal(run.logits, saved["plain"][spec.frame_id][source]["logits"]):
                        raise IncidentError(f"G0: the L0 patch at p_c does not reproduce the {source} prompt in {spec.frame_id} bit for bit")
            saved["accounting"]["R1"] = ex.finish()
            self._save(saved, prefix)
            tables = self._md1_tables(saved, ids, d1, d2, frame_of, n_layers, n_heads, thresholds)
            if tables["profile"]["layer"] is not None:
                # Round 2: the joint patches at the profile's argmax (run even after a (c) stop, for the map).
                specs2 = md1.round2_specs(ids, tables["needed"])
                ex = self._executor(state, f"{prefix}|R2", [cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in specs2], model=model,
                                    config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                for spec in specs2:
                    frame = frame_of[spec.frame_id]
                    source = "two" if md1.parse_tag(spec.tag)["direction"] == md1.INSTALL else "ref"
                    replacements = {(label, frame.p_t): saved["plain"][spec.frame_id][source]["slices"][f"{label}@{frame.p_t}"].clone()
                                    for label, _ in spec.sites}
                    prompt = prompts[spec.frame_id][spec.prompt]
                    run = ex.patch(prompt, spec, replacements=replacements)
                    keep(ex, prompt, spec.tag, spec.frame_id, run)
                saved["accounting"]["R2"] = ex.finish()
        measurements = self._save(saved, prefix)
        record, context = self._md1_analysis(saved, model, config=config, frames=frames, nouns=nouns, scorable=scorable, thresholds=thresholds)
        again, _ = self._md1_analysis(torch.load(Path(self.root) / measurements["file"], weights_only=False), model, config=config, frames=frames,
                                      nouns=nouns, scorable=scorable, thresholds=thresholds)
        if pm.canonical_json(normalized(record)) != pm.canonical_json(normalized(again)):
            raise IncidentError("G0: the discovery does not recompute from its saved measurements bit for bit")
        record["measurements"] = measurements
        return record, context

    def _md1_tables(self, saved: Mapping[str, Any], ids: Sequence[str], d1: Sequence[str], d2: Sequence[str], frame_of: Mapping[str, pm.Frame],
                    n_layers: int, n_heads: int, thresholds: Mapping[str, float]) -> dict[str, Any]:
        """MD-1's tables from the saved measurements: shifts, the behavior gate and, after round 1, the profile, the
        attention medians, the singletons and the joint prefixes round 2 needs."""
        c = {f: {tag: float(value.mean()) for tag, value in saved["contrasts"][f].items()} for f in ids}
        ref_tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
        shift = {f: {tag: value - c[f][ref_tag] for tag, value in c[f].items()} for f in ids}
        full = {f: md1.full_shift(shift, f) for f in ids}
        behavior = md1.behavior(full, ids, minimum=int(thresholds.get("behavior_min", self.config.behavior_min)))
        out: dict[str, Any] = {"c": c, "shift": shift, "full": full, "behavior": behavior}
        if not any(tag.startswith(f"MD1|{md1.ROUND_SCAN}|") for tag in shift[ids[0]]):
            return out
        profiles = md1.profiles(shift, ids, n_layers)
        profile = md1.layer_profile(profiles["r_c"], n_layers, delta=thresholds["concentration_delta"], level=thresholds["concentration_level"])
        attention_by_frame: dict[str, dict[str, float]] = {}
        for f in ids:
            frame = frame_of[f]
            attention_by_frame[f] = {}
            for layer in range(n_layers):
                rows = [saved["plain"][f][cue]["slices"][f"ATTN_PATTERN.L{layer}@{frame.p_t}"].double().squeeze(0).squeeze(1) for cue in ("ref", "two")]
                for h in range(n_heads):
                    attention_by_frame[f][md1.head_label(layer, h)] = 0.5 * float(rows[0][h, frame.p_c] + rows[1][h, frame.p_c])
        heads = md1.all_heads(n_layers, n_heads)
        attention_all = md1.head_medians(attention_by_frame, full, d1)
        singleton_d1 = md1.head_recoveries(shift, d1, heads)
        needed: tuple[tuple[str, ...], ...] = ()
        if profile["layer"] is not None:
            levels = tuple(sorted(set(md1.ROBUSTNESS_ATTENTION) | {float(thresholds["attention_min"])}))
            needed = md1.required_prefixes(attention_all, singleton_d1, int(profile["layer"]), n_heads, thresholds=levels)
        out.update({"profiles": profiles, "profile": profile, "attention_all": attention_all, "singleton_d1": singleton_d1,
                    "singleton_d2": md1.head_recoveries(shift, d2, heads), "needed": needed})
        return out

    def _md1_analysis(self, saved: Mapping[str, Any], model: Any, *, config: rt.ModelConfig, frames: Sequence[pm.Frame], nouns: rd.NounSet,
                      scorable: Sequence[int], thresholds: Mapping[str, float]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Every MD-1 number from the saved measurements and the weights alone (design §4, §9 G0)."""
        n_layers, n_heads = config.n_layers, config.n_heads
        ids = [frame.frame_id for frame in frames]
        frame_of = {frame.frame_id: frame for frame in frames}
        d1, d2 = md1.split_d(ids, self.config.d_split)
        tables = self._md1_tables(saved, ids, d1, d2, frame_of, n_layers, n_heads, thresholds)
        full, shift = tables["full"], tables["shift"]
        c_ref = {f: tables["c"][f][md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)] for f in ids}
        record: dict[str, Any] = {"model": config.to_json(), "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
                                  "configuration_thresholds": dict(thresholds), "d1": list(d1), "d2": list(d2), "behavior": tables["behavior"],
                                  "full_shift": full, "accounting": dict(saved["accounting"])}
        context: dict[str, Any] = {"saved": saved, "full": full, "c_ref": c_ref, "ids": ids, "frame_of": frame_of}
        if not tables["behavior"]["passes"]:
            record.update({"stop": md1.STOP_BEHAVIOR, "found": False})
            return record, context
        heads = md1.all_heads(n_layers, n_heads)
        needed = tables["needed"]
        joint_d1 = md1.joint_recoveries(shift, d1, needed) if needed else {}
        joint_d2 = md1.joint_recoveries(shift, d2, needed) if needed else {}
        discovery = md1.decide(behavior_record=tables["behavior"], profile=tables["profile"], attention=tables["attention_all"],
                               singleton_d1=tables["singleton_d1"], joint_d1=joint_d1, joint_d2=joint_d2, n_heads=n_heads,
                               attention_min=thresholds["attention_min"], joint_threshold_d1=thresholds["joint_d1"], joint_threshold_d2=thresholds["joint_d2"])
        robustness = md1.robustness_map(behavior_record=tables["behavior"], r_c=tables["profiles"]["r_c"], n_layers=n_layers,
                                        attention=tables["attention_all"], singleton_d1=tables["singleton_d1"], joint_d1=joint_d1, joint_d2=joint_d2,
                                        n_heads=n_heads)
        weights = self.weights_loader(model)
        dla = md1.head_medians(self._dla(saved, d1, frame_of, heads, weights, nouns, scorable, full, n_layers), full, d1)
        attribution: dict[str, dict[str, float]] = {}
        gaps = {}
        for f, entry in saved["gradients"].items():
            frame = frame_of[f]
            gaps[f] = abs(entry["c_bar"] - c_ref[f])
            attribution[f] = {}
            for label in heads:
                change = (saved["plain"][f]["two"]["slices"][f"{label}@{frame.p_t}"].double()
                          - saved["plain"][f]["ref"]["slices"][f"{label}@{frame.p_t}"].double()).reshape(-1)
                attribution[f][label] = md1.signed_by_shift(float(change @ entry["gradients"][label].double()), full[f])
        naive = md1.naive_selections(attention_all=tables["attention_all"], dla=dla, singleton_all=tables["singleton_d1"])
        read_set = None if discovery.read_set is None else sorted(discovery.read_set, key=md1.label_parts)
        record.update({
            "stop": discovery.stop, "found": discovery.found, "layer": discovery.layer, "read_set": read_set, "discovery": discovery.to_json(),
            "profile": tables["profile"], "r_t": tables["profiles"]["r_t"], "attention": tables["attention_all"], "singleton_d1": tables["singleton_d1"],
            "singleton_d2": tables["singleton_d2"], "joint_d1": {"+".join(p): v for p, v in joint_d1.items()},
            "joint_d2": {"+".join(p): v for p, v in joint_d2.items()}, "required_prefixes": ["+".join(p) for p in needed],
            "robustness_map": robustness, "naive": naive, "dla": dla, "attribution": md1.head_medians(attribution, full, d1) if attribution else {},
            "gates": {"G3_max": max((v for v in saved["g3"].values() if v is not None), default=0.0),
                      "GG_gaps_max": max(gaps.values(), default=0.0), "GG_note": "recorded only"}})
        context.update({"shift": shift, "discovery": discovery})
        if discovery.found:
            record["read"], context["read"] = self._md1_read(model, discovery, saved, ids, frame_of, full, n_heads)
        return record, context

    def _dla(self, saved: Mapping[str, Any], frames: Sequence[str], frame_of: Mapping[str, pm.Frame], heads: Sequence[str],
             weights: pm.Weights, nouns: rd.NounSet, scorable: Sequence[int], full: Mapping[str, float], n_layers: int) -> dict[str, dict[str, float]]:
        """DLA per D1 frame (plan computation 5): ``⟨γ_f ⊙ C(ΔT_h), ū⟩/σ_ref`` with ``ū`` the mean scorable ``Δw`` row and
        ``σ_ref`` the final LayerNorm's scale of the ``ref`` run at ``p_t``, signed in the direction of the shift."""
        u_bar = nouns.dw[list(scorable)].double().mean(dim=0)
        gamma = weights.ln_final_w.double().reshape(-1)
        out: dict[str, dict[str, float]] = {}
        for f in frames:
            frame = frame_of[f]
            sigma = layer_norm_scale(saved["plain"][f]["ref"]["slices"][f"RESID_POST.L{n_layers - 1}@{frame.p_t}"], weights.eps)
            out[f] = {}
            for label in heads:
                change = (saved["plain"][f]["two"]["slices"][f"{label}@{frame.p_t}"].double()
                          - saved["plain"][f]["ref"]["slices"][f"{label}@{frame.p_t}"].double()).reshape(-1)
                out[f][label] = md1.signed_by_shift(float((gamma * rt.centre(change)) @ u_bar) / sigma, full[f])
        return out

    def _md1_read(self, model: Any, discovery: md1.Discovery, saved: Mapping[str, Any], ids: Sequence[str],
                  frame_of: Mapping[str, pm.Frame], full: Mapping[str, float], n_heads: int) -> tuple[dict[str, Any], dict[str, Any]]:
        """Steps (e)–(e‴) (design §4) from the saved measurements: the read (Gram–Schmidt in canonical head order), the
        held-out axis, P1 (k = 1), the position geometry, the value-path share, and G1 (an incident on failure)."""
        layer = int(discovery.layer)
        read_set = tuple(sorted(discovery.read_set, key=md1.label_parts))

        def sl(frame_id: str, cue: str, key: str, position: str = "p_t") -> torch.Tensor:
            frame = frame_of[frame_id]
            index = frame.p_c if position == "p_c" else frame.p_t
            return saved["plain"][frame_id][cue]["slices"][f"{key}@{index}"].double()

        weights_by_head: dict[str, ht.HeadWeights] = {}
        axes, covectors, held_axes, held_covectors = [], [], [], []
        for label in read_set:
            head_layer, head = md1.label_parts(label)
            weights_by_head[label] = ht.HeadWeights.from_model(model, head_layer, head)
            w = weights_by_head[label]
            axis = md1.output_axis([(sl(f, "two", label) - sl(f, "ref", label)).reshape(-1) for f in ids])
            held = md1.output_axis([(sl(f, cue, label) - sl(f, "ref", label)).reshape(-1) for f in ids for cue in ("three", "many")])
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
            return sl(frame_id, cue, x_key, position).reshape(-1)

        def attention(frame_id: str, cue: str, head: int, key: str) -> float:
            frame = frame_of[frame_id]
            row = saved["plain"][frame_id][cue]["slices"][f"ATTN_PATTERN.L{layer}@{frame.p_t}"].double().squeeze(0).squeeze(1)
            return float(row[head, frame.p_c if key == "p_c" else frame.p_t])

        p1: dict[str, Any] = {"label": "NOT_TESTED_MULTI_HEAD"}
        if len(read_set) == 1:
            label = read_set[0]
            _, head = md1.label_parts(label)
            w = weights_by_head[label]
            measured, predicted = [], []
            for f in ids:
                a_c, sigma_c = attention(f, "ref", head, "p_c"), w.scale(x(f, "ref"))
                for cue in ("two", "three", "many"):
                    measured.append(float((sl(f, cue, label) - sl(f, "ref", label)).reshape(-1) @ axes[0]))
                    predicted.append((a_c / sigma_c) * float((x(f, cue) - x(f, "ref")) @ covectors[0]))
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
        pairs = {f: rt.pair_geometry(x(f, "ref"), x(f, "two"), space) for f in ids}
        evaluable = md1.position_evaluable([pair.perp_ratio for pair in pairs.values()])
        shares = []
        for f in ids:
            if md1.weak(full[f]):
                continue
            e = x(f, "two") - x(f, "ref")
            delta_v, delta_t = torch.zeros_like(e), torch.zeros_like(e)
            for label in read_set:
                _, head = md1.label_parts(label)
                w = weights_by_head[label]
                delta_v = delta_v + attention(f, "ref", head, "p_c") * ((w.normalize(x(f, "ref") + e) - w.normalize(x(f, "ref"))) @ w.W_V @ w.W_O)
                delta_t = delta_t + (sl(f, "two", label) - sl(f, "ref", label)).reshape(-1)
            shares.append(ri.ratio(float(delta_v @ delta_t), float(delta_t @ delta_t)))
        read = {"layer": layer, "read_set": list(read_set), "ranking": list(discovery.read_set), "k": len(read_set), "space": rt.space_to_json(space),
                "held_out": rt.space_to_json(held_space), "g1": g1, "p1": p1, "position_geometry": geometry, "position_evaluable": evaluable,
                "value_path_share": {"median": _median(shares), "frames": len(shares)}, "principal_cosine_held_out": rt.principal_cosine(space, held_space)}
        return read, {"space": space, "held_out": held_space, "layer": layer, "read_set": read_set, "weights": weights_by_head, "pairs": pairs}

    def discovery_roots(self) -> dict[str, Any]:
        """The runner's discovery functions, whose closure the MD-1 and discovery records digest (implementation reviews 1
        S3, 3 S5)."""
        return {"run.round0_sites": round0_sites, "run.Executor": Executor, "run.Configuration": Configuration, "run.PRODUCTION": PRODUCTION,
                "run.Runner._md1": Runner._md1, "run.Runner._md1_tables": Runner._md1_tables, "run.Runner._md1_analysis": Runner._md1_analysis,
                "run.Runner._dla": Runner._dla, "run.Runner._md1_read": Runner._md1_read, "run.Runner._read_check": Runner._read_check,
                "run.Runner._read_check_analysis": Runner._read_check_analysis, "run.Runner.nouns_for": Runner.nouns_for, "run.Inputs": Inputs,
                "run.load_production_inputs": load_production_inputs, "run.Runner.inputs": Runner.inputs, "run.Runner.load": Runner.load,
                "rt.verify_snapshot": rt.verify_snapshot,
                "run.Runner.retrodict": Runner.retrodict, "run.Runner.discover": Runner.discover}

    # The phase functions are pinned as written but not walked (final re-check, SHOULD-1: walking them pinned the whole
    # runner, so no calibration fix could ever pass); the closure's own bookkeeping is opaque.
    DISCOVERY_SHALLOW = ("run.Runner.retrodict", "run.Runner.discover")
    DISCOVERY_OPAQUE = ("discovery_roots", "discovery_digests")

    def discovery_digests(self) -> dict[str, str]:
        return rt.discovery_path_digests(self.discovery_roots(), runner_globals=globals(), runner_class=Runner, shallow=self.DISCOVERY_SHALLOW,
                                         opaque=self.DISCOVERY_OPAQUE)

    def _read_check(self, state: dict[str, Any], prefix: str, *, model: Any, config: rt.ModelConfig, context: Mapping[str, Any],
                    prompts: Mapping[str, Mapping[str, pm.Prompt]], tolerances: Mapping[str, float], forbidden: Mapping[tuple[int, ...], str],
                    nouns: rd.NounSet, scorable: Sequence[int]) -> dict[str, Any]:
        """The retrodiction's read check (design §4.4): MD-1's own 70M read with its matched off-read control (BREAD, BOFF)
        on D, with G2 and G3 (incidents); saved, and scored from the saved file (G0)."""
        read = context["read"]
        reads = rt.ModelReads(config.tag, read["layer"], read["read_set"], read["space"], read["held_out"], read["space"], "md1")
        names = ("NEC-BREAD", "SUF-BREAD", "NEC-BOFF", "SUF-BOFF")
        arms = [rt.Arm(name, "two", rt.definition_of(name)) for name in names]
        ids, frame_of, saved = context["ids"], context["frame_of"], context["saved"]
        keys = [cr.tagged_key(prompts[f]["ref" if arm.prompt == "ref" else "two"], arm.tag) for f in ids for arm in arms]
        ex = self._executor(state, f"{prefix}|RC", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
        weights = self.weights_loader(model)
        empty = rt.FrozenDirections({}, {}, {})
        measured: dict[str, dict[str, Any]] = {}
        for frame_id in ids:
            frame = frame_of[frame_id]
            plain_state = rt.PlainState(frame, {cue: saved["plain"][frame_id][cue]["slices"] for cue in ("ref", "two")})
            pair = rt.pair_geometry(plain_state.vector("ref", f"RESID_PRE.L{reads.layer}", "p_c"), plain_state.vector("two", f"RESID_PRE.L{reads.layer}", "p_c"),
                                    reads.positive_control)
            measured[frame_id] = {}
            for arm in arms:
                plan = rt.arm_edit(arm, plain_state, reads, empty, model_tag=config.tag)
                sites = rt.arm_capture_sites(plan, frame, layer=reads.layer, n_layers=config.n_layers, n_heads=config.n_heads, read_set=reads.read_set)
                run = ex.arm(prompts[frame_id]["ref" if arm.prompt == "ref" else "two"], arm.tag, replacements=plan.replacements, capture_sites=sites)
                g2 = rt.g2_values_102(plan, run.slice(plan.site), reads, pair, reference_length=pair.s)
                g3 = rt.g3_value(run, plan, weights, n_heads=config.n_heads)
                measured[frame_id][arm.name] = {"contrasts": ex.contrasts(run), "g2": g2, "g3": g3, "logits_digest": rc.tensor_digest(run.logits.double())}
                if max((g2.get(key, 0.0) for key in G2_KEYS), default=0.0) > tolerances["G2"]:
                    raise IncidentError(f"G2: {arm.tag} in {frame_id}: {g2}")
                if g3 is not None and g3 > tolerances["G3"]:
                    raise IncidentError(f"G3: {arm.tag} in {frame_id}: {g3:.3g}")
        accounting = ex.finish()
        file = self._save({"read_check": measured, "accounting": accounting}, f"{prefix}|RC")
        check = self._read_check_analysis(measured, context)
        again = self._read_check_analysis(torch.load(Path(self.root) / file["file"], weights_only=False)["read_check"], context)
        if pm.canonical_json(normalized(check)) != pm.canonical_json(normalized(again)):
            raise IncidentError("G0: the read check does not recompute from its saved measurements bit for bit")
        return {**check, "accounting": accounting, "measurements": file}

    def _read_check_analysis(self, measured: Mapping[str, Mapping[str, Any]], context: Mapping[str, Any]) -> dict[str, Any]:
        """N_f = F(NEC-BOFF) − F(NEC-BREAD) and S_f = F(SUF-BREAD) − F(SUF-BOFF) per D frame, weak frames at −∞; 30 of 36 with
        medians ≥ 0.5 (design §4.4)."""
        ids, full, c_ref = context["ids"], context["full"], context["c_ref"]
        fractions = {f: {name: ri.ratio(float(entry["contrasts"].mean()) - c_ref[f], full[f]) for name, entry in measured[f].items()} for f in ids}
        n_values, s_values = [], []
        for f in ids:
            if md1.weak(full[f]):
                n_values.append(-math.inf)
                s_values.append(-math.inf)
            else:
                n_values.append(fractions[f]["NEC-BOFF"] - fractions[f]["NEC-BREAD"])
                s_values.append(fractions[f]["SUF-BREAD"] - fractions[f]["SUF-BOFF"])
        check = md1.read_check(n_values, s_values, minimum=self.config.read_check_min, median_floor=self.config.read_check_median)
        g2_max = max((max((entry["g2"].get(key, 0.0) for key in G2_KEYS), default=0.0) for f in ids for entry in measured[f].values()), default=0.0)
        return {**check, "fractions": fractions, "G2_max": g2_max}

    def primary_70m(self, inputs: Inputs) -> tuple[rt.ReadSpace, int, tuple[str, ...]]:
        """70M's primary read: C004's variable, 011's ``w_c`` at ``RESID_PRE.L3`` with ``L03.H04`` (a test world puts its own
        read in its injected lock)."""
        if self.production:
            return rt.space_from_lock_011(inputs.lock_011), md1.RETRODICTION_EXPECTED["layer"], tuple(md1.RETRODICTION_EXPECTED["read_set"])
        lock = inputs.lock_011
        return rt.space_from_json(lock["test_space"]), int(lock["test_layer"]), tuple(lock["test_read_set"])

    # -- retrodict ------------------------------------------------------------

    @one_at_a_time
    def retrodict(self, *, defect_review: str | None = None, revision_review: str | None = None) -> int:
        payload = self.committed("confirmation")
        self.committed("contract")
        self.require_committed_code()
        state = self.load_state()
        self._recover_interrupted(state)
        self.check_confirmation(state)
        if "discover" in state["phases"] or self.file("discovery").exists():
            raise PhaseError("the retrodiction may not re-run once discover has started")
        block = state["phases"].setdefault("retrodict", {})
        attempts = list(block.get("attempts", []))
        kind = "first"
        if attempts:
            last = attempts[-1]
            if (defect_review is None) == (revision_review is None):
                raise PhaseError("a retrodiction re-run names exactly one of --defect-review or --revision-review")
            review = Path(self.root) / (defect_review or revision_review)
            if not review.exists() or not self.tracked(review) or not self.clean(review):
                raise PhaseError("the re-run's review file must be committed")
            if not self._fresh_review(defect_review or revision_review, last["commit"]):
                raise PhaseError("the re-run's review must be committed after the last attempt")
            changed = self.changed_paths(last["commit"])
            if defect_review is not None:
                # design §4.4: a defect fix may re-run the retrodiction, after a failure, an incident or a pass, before discover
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
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        attempt = len(attempts) + 1
        prefix = f"retrodict|{config.tag}|a{attempt}"
        provenance = self.provenance(state)
        entry = {"attempt": attempt, "kind": kind, "commit": provenance["protocol_commit"], "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
                 "review": defect_review or revision_review, "runtime": runtime}
        run_id = self._begin(state, "retrodict", entry)
        try:
            record, context = self._md1(state, prefix, model=model, config=config, frames=inputs.d_frames, prompts=prompts,
                                        tolerances=rt.TOLERANCES_70M, forbidden=forbidden, nouns=nouns, scorable=scorable)
            check = None
            if record["found"]:
                check = self._read_check(state, prefix, model=model, config=config, context=context, prompts=prompts,
                                         tolerances=rt.TOLERANCES_70M, forbidden=forbidden, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - after a ledger, any exception or interruption is an incident
            if not any(name.startswith(prefix) for name in state["ledgers"]):
                self._end(state, "retrodict")  # nothing ran: a refusal, not an interruption
                self.write_state(state)
                raise
            block["attempts"] = attempts + [{**entry, "outcome": "incident"}]
            return self.record_incident(state, "retrodict", error, attempt=attempt,
                                        record=lambda written: self._retrodiction_incident({**entry, "run": run_id}, written, provenance))
        discovery = context.get("discovery") or md1.Discovery(record["stop"], None, None, {})
        verdict = md1.retrodiction_passes(discovery, read_check_record=check or {"passes": False}, expected=self.config.retrodiction_expected)
        if record["found"] and len(record["read"]["read_set"]) == 1 and self.production:
            w_011 = rt.space_from_lock_011(inputs.lock_011).w_c
            w_md1 = context["read"]["space"].w_c
            verdict["cos_w_c_md1_011"] = float(w_md1 @ w_011) / float(torch.linalg.vector_norm(w_md1) * torch.linalg.vector_norm(w_011))
        outcome = "passed" if verdict["passes"] else "RETRODICTION_FAILED"
        attempts = attempts + [{**entry, "outcome": outcome}]
        # The attempt file first, then the MD-1 record (a pass) or the candidate's removal (a failure), then the state that
        # clears the mark (final re-check, NOTE-1; re-check of 7984872, NOTE-C): a kill in between is restored or recorded.
        self.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "a retrodiction attempt", **entry, "outcome": outcome,
                                    "summary": {"stop": record["stop"], "layer": record.get("layer"), "read_set": record.get("read_set"),
                                                "read_check": None if check is None else {"N": check["N"], "S": check["S"], "passes": check["passes"]},
                                                "verdict": verdict}, **provenance, "run": run_id}, filename=f"retrodiction-a{attempt}.json")
        if verdict["passes"]:
            written = self.write_file("md1", {"experiment": rt.EXPERIMENT, "kind": "the MD-1 record (the user commits it before discover)",
                                              "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
                                              "md1_source_sha256": rc.file_sha256(Path(md1.__file__)), "discovery_path": self.discovery_digests(),
                                              "inputs_sha256": inputs_digest(inputs), "attempts": attempts,
                                              "retrodiction": {"attempt": attempt, "kind": kind, "md1": record, "read_check": check, "verdict": verdict},
                                              **provenance, "run": run_id})
        elif self.file("md1").exists():
            _remove_durably(self.file("md1"))  # a superseded candidate record (design §4.4): the failing attempt stands
        block["attempts"] = attempts
        block["record"] = normalized({"md1": record, "read_check": check, "retrodiction": verdict})
        block["status"] = "passed" if verdict["passes"] else "failed"
        self._end(state, "retrodict")
        self.write_state(state)
        if not verdict["passes"]:
            self.log(f"RETRODICTION_FAILED (attempt {attempt}, {kind}): structural {verdict['structural']}, read check {verdict['read_check']}; "
                     "no MD-1 record stands (design §4.4: a revision once, or a reviewed defect fix)")
            return 3
        self.log(f"the retrodiction passed (L*={record['layer']}, T={record['read_set']}); wrote {written.name} for review; THE USER COMMITS IT")
        return 0

    # -- discover -------------------------------------------------------------

    @one_at_a_time
    def discover(self) -> int:
        payload = self.committed("confirmation")
        md1_record = self.committed("md1")
        contract = self.committed("contract")
        self.require_committed_code()
        self.require_unchanged_since(md1_record, FILES["md1"])
        self.require_unchanged_since(contract, FILES["contract"])
        if md1_record["discovery_path"] != self.discovery_digests():
            raise PhaseError("the discovery path's functions differ from the MD-1 record's digests")
        if md1_record["version"] != md1.VERSION or pm.canonical_json(md1_record["thresholds"]) != pm.canonical_json(md1.THRESHOLDS):
            raise PhaseError("MD-1's version or thresholds differ from the committed MD-1 record")
        state = self.load_state()
        self._recover_interrupted(state)
        self.check_confirmation(state, md1_record, contract)
        if "discover" in state["phases"] or self.file("discovery").exists():
            raise PhaseError("the 160M discovery runs once and is never re-run")
        attempts = state["phases"].get("retrodict", {}).get("attempts", [])
        if not attempts or attempts[-1]["outcome"] != "passed" or md1_record["retrodiction"]["attempt"] != attempts[-1]["attempt"]:
            raise PhaseError("the committed MD-1 record is not the last retrodiction attempt's pass")
        inputs = self.inputs()
        if md1_record.get("inputs_sha256") != inputs_digest(inputs):
            raise PhaseError("D's frames, labels or nouns differ from the MD-1 record's (inputs_sha256)")
        config = self.config.model("p160")
        prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in inputs.d_frames}
        d_keys = {prompt.key for group in prompts.values() for prompt in group.values()}
        for name, keys in state["ledgers"].items():
            if f"|{config.tag}|" in name and d_keys & {cr.untagged(key) for key in keys}:
                raise PhaseError(f"a 160M D prompt is already in the 102 ledger {name}")
        forbidden = self.guarded(inputs, payload)
        tolerances = dict(contract["record"]["tolerances"])
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        nouns, scorable = self.nouns_for(model, inputs)
        prefix = f"discover|{config.tag}"
        provenance = self.provenance(state)
        base = {"experiment": rt.EXPERIMENT, "kind": "the 160M discovery record (the user commits it after the integrity review)",
                "md1_record_sha256": rc.file_sha256(self.file("md1")), "contract_sha256": rc.file_sha256(self.file("contract")),
                "discovery_path": self.discovery_digests(), "inputs_sha256": inputs_digest(inputs), **provenance}
        state["phases"]["discover"] = {"status": "running", "commit": provenance["protocol_commit"], "started": pm.utc_now(), "runtime": runtime}
        run_id = self._begin(state, "discover", {"commit": provenance["protocol_commit"], "base": base})
        try:
            record, _ = self._md1(state, prefix, model=model, config=config, frames=inputs.d_frames, prompts=prompts, tolerances=tolerances,
                                  forbidden=forbidden, nouns=nouns, scorable=scorable)
        except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
            if not any(name.startswith(prefix) for name in state["ledgers"]):
                del state["phases"]["discover"]
                self.write_state(state)
                raise
            # The incident discovery record, then the incident file, then the state (re-check of 7984872, SHOULD-A).
            return self.record_incident(state, "discover", error, record=lambda written: self._discovery_incident(state, base, run_id))
        status = "result" if record["found"] else "stop"
        written = self.write_file("discovery", {**base, "status": status, "stop": record["stop"], "md1": record, "run": run_id})  # the record first
        state["phases"]["discover"].update({"status": status, "stop": record["stop"]})
        self._end(state, "discover")
        self.write_state(state)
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
        """Every edited arm of the schedule, frame by frame in schedule order (plan computations 6–10), with G2 (relative to
        ``max(‖e‖, s)``), G3, NOOP and G5 per arm; returns the measurements per frame and tag and the gate failures per tag.

        A void run is accounted and never run: DX-FP without a positive root is void without a gate failure (plan §
        Statistics); any other undefined edit, a missing dependency or a failed landing is void with a G2 failure of its arm
        (implementation reviews 2 S2 and N4, 3 S1). Every run records its realized change at ``RESID_PRE.L*``, ``p_c`` and
        the realized ``ρ`` and ``λ`` there (design §6's realized ρ for NEC-UP and the naive heads; §8.3's PS)."""
        layer, read_set = reads.layer, reads.read_set
        x_key = f"RESID_PRE.L{layer}"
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
                    pairs[(space_name, cue)] = rt.pair_geometry(state.vector("ref", x_key, "p_c"), state.vector(cue, x_key, "p_c"), spaces[space_name])
                return pairs[(space_name, cue)]

            g5 = {label: self._g5_plain(model, plain[frame_id][label], frame, reads) for label in ("ref", "two")}
            g5_ok = all(value["row"] <= tolerances["G5_row"] and value["output"] <= tolerances["G5_output"] for value in g5.values())
            dependencies: dict[str, Mapping[str, torch.Tensor]] = {}
            fp_targets: dict[tuple[str, str], float] = {}
            measurements[frame_id] = {}
            for arm in edited:
                label = self._label_of(arm)
                prompt = prompts[frame_id][label]
                removal = arm.prompt != "ref"
                side = "NEC" if removal else "SUF"
                key_tag = key_prefix + arm.tag

                def void(reason: str, gate: str | None) -> None:
                    ex.skip(prompt, arm.tag, reason, key_tag=key_tag)
                    measurements[frame_id][arm.tag] = {"void": reason}
                    if gate is not None:
                        fail(arm.tag, frame_id, gate, reason)

                if arm.definition.edit.startswith("head-from:"):
                    source = f"{arm.definition.edit.split(':', 1)[1]}@{arm.cue}"
                    if source not in dependencies:
                        void(f"its {source} run is void", "G2")
                        continue
                if arm.definition.edit.startswith(("-fp:", "+fp:")):
                    gamma_cache.setdefault(x_key, self._gamma_eps(model, weights, config, x_key))
                try:
                    plan = rt.arm_edit(arm, state, reads, directions, model_tag=config.tag, head_weights=head_weights, dependencies=dependencies,
                                       gamma_eps=gamma_cache.get(x_key), fp_target=fp_targets.get((side, arm.cue)))
                except (ValueError, KeyError) as error:
                    planned_void = arm.definition.edit.startswith(("-fp:", "+fp:")) and "no positive" in str(error)
                    void(str(error), None if planned_void else "G2")
                    continue
                sites = rt.arm_capture_sites(plan, frame, layer=layer, n_layers=config.n_layers, n_heads=config.n_heads, read_set=read_set)
                run = ex.arm(prompt, arm.tag, replacements=plan.replacements, capture_sites=sites, key_tag=key_tag, landing_voids=True)
                if run is None:
                    fail(arm.tag, frame_id, "G2", "landing")
                    measurements[frame_id][arm.tag] = {"void": "landing"}
                    continue
                record = rt.run_record(run, ex.nouns, ex.scorable, log_probs[label])
                entry: dict[str, Any] = {"c_bar": float(record["contrast_mean"]), "contrasts": record["contrasts"].double(),
                                         "kl": record["kl_from_plain"], "noun_mass_change": record["noun_mass_change"],
                                         "logits_digest": record["logits_digest"]}
                primary_pair = pair("primary", arm.cue)
                if plan.site is not None and plan.kind not in ("identity", "head") and plan.edit is not None:
                    space_pair = pair(plan.space_name, arm.cue)
                    at_read_site = plan.site == (x_key, frame.p_c)
                    g2 = rt.g2_values_102(plan, run.slice(plan.site), reads, space_pair if at_read_site else None, reference_length=space_pair.s)
                    entry["g2"] = g2
                    worst = max((g2.get(key, 0.0) for key in G2_KEYS), default=0.0)
                    if not math.isfinite(worst) or worst > tolerances["G2"]:
                        fail(arm.tag, frame_id, "G2", g2)
                    gamma_cache.setdefault(plan.site[0], self._gamma_eps(model, weights, config, plan.site[0]))
                    gamma, eps = gamma_cache[plan.site[0]]
                    entry["footprint"] = footprint(plan.edit, run.slice(plan.site), gamma, eps)
                    entry["edit_length"] = float(torch.linalg.vector_norm(rt.centre(plan.edit)))
                    if precision is not None and at_read_site:
                        centred = rt.centre(plan.edit)
                        entry["mahalanobis"] = float(torch.sqrt(centred @ precision @ centred))
                    if arm.name in ("NEC-READ", "SUF-READ"):
                        fp_targets[(side, arm.cue)] = entry["footprint"]
                delta = (run.slice((x_key, frame.p_c)).double() - plain[frame_id][label].slice((x_key, frame.p_c)).double()).reshape(-1)
                entry["delta_read"] = delta
                if reads.k == 1:
                    entry["rho_read"] = rt.realized_rho(delta, primary_pair.dr, removal=removal, w_c=reads.primary.w_c)
                else:
                    moved = float((rt.projector(reads.primary.basis) @ rt.centre(delta)) @ primary_pair.read) / (primary_pair.s ** 2)
                    entry["rho_read"] = -moved if removal else moved
                entry["lambda_read"] = (-1.0 if removal else 1.0) * float(rt.centre(delta) @ primary_pair.u_off) / primary_pair.s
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
                entry["attention_rows"] = {label_t: rows[md1.label_parts(label_t)[1], : frame.p_t + 1].tolist() for label_t in read_set}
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
        """``F(arm) = Δc(arm)/Δc_full`` per frame and tag (the cue's own shift; NaN for a void run, which is never a
        non-finite trigger)."""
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

    def _ps_rows(self, ids: Sequence[str], fractions: Mapping[str, Mapping[str, float]], measurements: Mapping[str, Mapping[str, Mapping[str, Any]]],
                 weak: Mapping[str, bool], names: Sequence[str] = ("DX", "MD", "GRAD")) -> list[dict[str, Any]]:
        """PS's per-frame deviations ``F − F̂`` (design §8.3): each edit's own frame ladder at its realized ``ρ`` plus ``λ``
        times the frame's own OFF effect, with ``ρ`` and ``λ`` from the realized change at ``RESID_PRE.L*``, ``p_c`` (for
        an equal-length edit ``λ = ⟨u, û_off⟩``); ``None`` for a weak frame or a void run."""
        rows = []
        for f in ids:
            by = self._by_name(fractions[f])
            row = {}
            for u in names:
                sides = {}
                for side in ("NEC", "SUF"):
                    entry = measurements[f].get(f"{side}-{u}@two")
                    if entry is None:
                        continue
                    if weak[f] or "void" in entry or not _finite(by.get(f"{side}-{u}")):
                        sides[side] = None
                    else:
                        sides[side] = by[f"{side}-{u}"] - rt.ps_prediction(by, arm=f"{side}-{u}", rho=entry["rho_read"], lam=entry["lambda_read"])
                row[u] = {"deviation_rem": sides.get("NEC"), "deviation_ins": sides.get("SUF")}
            rows.append(row)
        return rows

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

    @one_at_a_time
    def calibrate(self, *, models: Sequence[str] | None = None, fix_review: str | None = None) -> int:
        payload = self.committed("confirmation")
        contract = self.committed("contract")
        md1_record = self.committed("md1")
        discovery = self.committed("discovery")
        self.require_committed_code()
        state = self.load_state()
        self._recover_interrupted(state)
        self.check_confirmation(state, md1_record, discovery)
        if "lock" in state["phases"] or self.file("lock").exists():
            raise PhaseError("calibration may not run once the lock exists")
        if not self._discovery_consistent(discovery):
            raise PhaseError("the discovery record's status does not match its MD-1 section")
        battery = ["p70"] + (["p160"] if discovery["status"] == "result" else [])
        block = state["phases"].setdefault("calibrate", {"models": {}})
        pending = block.get("fix_pending")
        if pending is not None and fix_review is None:
            raise PhaseError("a reviewed fix run did not complete; re-run calibrate with --fix-review (every model that is not terminal re-runs)")
        to_run: list[tuple[str, str]] = []
        for tag in battery:
            previous = block["models"].get(tag)
            terminal = previous is not None and previous["status"] == "stopped" and not previous.get("clearable")
            if fix_review is not None:
                if not terminal:  # O8 (plan revision 6): every model that is not terminal, with a record or without one
                    to_run.append((tag, "fix"))
            elif previous is None:
                to_run.append((tag, "first"))
            elif previous["status"] == "incident":
                to_run.append((tag, "incident"))
        if models is not None:
            if fix_review is not None and any(tag not in models for tag, _ in to_run):
                raise PhaseError("a reviewed fix re-calibrates every model that is not terminal; --model may not narrow it")
            to_run = [(tag, kind) for tag, kind in to_run if tag in models]
        if not to_run:
            raise PhaseError("no model to calibrate: every model is calibrated, terminally stopped, or awaits a reviewed fix")
        if fix_review is not None:
            review = Path(self.root) / fix_review
            if not review.exists() or not self.tracked(review) or not self.clean(review):
                raise PhaseError("the calibration fix's independent review must be committed")
            if pending is None:  # a new fix: it must clear something, by a committed code change since what it clears
                fixed = [tag for tag, _ in to_run if block["models"].get(tag, {}).get("status") in ("stopped", "incident")]
                if not fixed:
                    raise PhaseError("a calibration fix clears a gate stop or an incident; there is none")
                for tag in fixed:
                    changed = self.changed_paths(block["models"][tag]["commit"])
                    if changed is None or not scientific_changes(changed):
                        raise PhaseError("a gate stop or a code-caused incident is cleared only by a committed code fix")
                    if not self._fresh_review(fix_review, block["models"][tag]["commit"]):
                        raise PhaseError("the fix's review must be committed after what it clears")
            elif fix_review == pending["review"]:  # the same fix continues: on its own code, after an incident at a new commit
                changed = self.changed_paths(pending["commit"])
                if changed is None or scientific_changes(changed):
                    raise PhaseError("the pending fix continues on its own code only; a further code change is a further fix with its own review")
                for tag in pending["models"]:
                    entry = block["models"].get(tag, {})
                    if entry.get("status") == "incident" and self.head() == entry.get("commit"):
                        raise PhaseError(f"{tag}: after an incident inside the fix run, it continues at a new commit (101's rule)")
            else:  # a further fix, layered on the pending one (re-check of 7984872, NOTE-B)
                changed = self.changed_paths(pending["commit"])
                if changed is None or not scientific_changes(changed):
                    raise PhaseError("a further fix needs a committed code change since the pending fix's commit")
                if not self._fresh_review(fix_review, pending["commit"]):
                    raise PhaseError("the further fix's review must be committed after the pending fix")
            if self.discovery_digests() != md1_record["discovery_path"]:
                raise PhaseError("the fix touches the discovery path (its digests differ from the MD-1 record's)")
            if md1_record["version"] != md1.VERSION or pm.canonical_json(md1_record["thresholds"]) != pm.canonical_json(md1.THRESHOLDS):
                raise PhaseError("the fix may not change MD-1's version or thresholds")
        for tag, kind in to_run:
            previous = block["models"].get(tag)
            if kind == "first":
                self.require_unchanged_since(discovery, FILES["discovery"])
            elif kind == "incident":
                changed = self.changed_paths(previous["commit"])
                if self.head() == previous["commit"] or changed is None or scientific_changes(changed):
                    raise PhaseError(f"{tag}: a re-run after a calibrate incident needs a new commit with no scientific path changed (101's "
                                     "rule), or a reviewed fix (--fix-review)")
        inputs = self.inputs()
        if md1_record.get("inputs_sha256") != inputs_digest(inputs):
            raise PhaseError("D's frames, labels or nouns differ from the MD-1 record's (inputs_sha256)")
        if fix_review is not None:  # the fix run is atomic: until every model it covers has a record, the lock refuses
            block["fix_pending"] = {"review": fix_review, "commit": self.head(), "models": [tag for tag, _ in to_run]}
            self.write_state(state)
        stopped = False
        for tag, kind in sorted(to_run, key=lambda item: MODEL_ORDER.index(item[0])):
            previous = block["models"].get(tag)
            revision = int(previous["revision"]) + 1 if previous else 1
            config = self.config.model(tag)
            runtime = self.check_runtime(inputs, config)
            model = self.load(config)
            prefix = f"calibrate|{tag}|r{revision}"
            provenance = {**self.provenance(state), "runtime": runtime}
            run_id = self._begin(state, "calibrate", {"model": tag, "revision": revision, "kind": kind, "commit": provenance["protocol_commit"]})
            try:
                record = self._calibrate_model(state, prefix, tag=tag, model=model, inputs=inputs, payload=payload, contract=contract,
                                               md1_record=md1_record, discovery=discovery)
            except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
                if not any(name.startswith(prefix) for name in state["ledgers"]):
                    self._end(state, "calibrate")  # nothing ran: a refusal, not an interruption
                    self.write_state(state)
                    raise
                block["models"][tag] = {"status": "incident", "revision": revision, "commit": provenance["protocol_commit"], "kind": kind}
                return self.record_incident(state, "calibrate", error, model=tag, revision=revision)
            name = calibration_name(tag, revision)
            self.write_file("calibration", {"experiment": rt.EXPERIMENT, "kind": f"calibration on D ({tag}, revision {revision})", "model": tag,
                                            "revision": revision, "rerun": kind, "fix_review": fix_review if kind == "fix" else None,
                                            "md1_record_sha256": rc.file_sha256(self.file("md1")), "discovery_sha256": rc.file_sha256(self.file("discovery")),
                                            **record, **provenance, "run": run_id}, filename=name)
            block["models"][tag] = {"status": record["status"], "revision": revision, "file": name, "commit": provenance["protocol_commit"],
                                    "clearable": bool(record.get("stop", {}) and record["stop"]["clearable"]), "kind": kind}
            self._end(state, "calibrate")
            self.write_state(state)
            stopped = stopped or record["status"] == "stopped"
            self.log(f"{tag}: calibration {record['status']}{' (' + record['stop']['trigger'] + ')' if record['status'] == 'stopped' else ''}; wrote {name}")
        if block.pop("fix_pending", None) is not None:
            self.write_state(state)
        return 3 if stopped else 0

    def _g1_directions(self, reads: rt.ModelReads, directions: rt.FrozenDirections, pairs: Mapping[str, rt.PairGeometry], tag: str,
                       model: Any) -> dict[str, float]:
        """Design §9's G1 at run time (implementation reviews 2 N2, 3 N1): every read recomputes from the weights within
        1e-9 and is orthonormal within 1e-12; every frozen direction and ISO direction is unit and mean-zero within 1e-12,
        ISO orthogonal to ``V``; ``R_⊥`` orthogonal to the centred write axes within 1e-9 (a phase incident otherwise)."""
        worst = {"reads": 0.0, "unit": 0.0, "iso_v": 0.0, "perp": 0.0}
        for space in (reads.primary, reads.held_out, reads.positive_control):
            if space is None:
                continue
            g1 = rt.g1_space(model, space, reads.layer, reads.read_set)
            if not g1["passes"]:
                raise IncidentError(f"G1: {tag}'s read does not recompute from the weights ({g1})")
            worst["reads"] = max(worst["reads"], g1["weights_max_abs"])
        vectors = list(directions.directions.values())
        for frame_id in pairs:
            for j in range(1, rt.K_ISO + 1):
                iso = rt.iso_direction(tag, frame_id, j, reads.primary)
                vectors.append(iso)
                worst["iso_v"] = max(worst["iso_v"], float((reads.primary.basis @ iso).abs().max()))
        for vector in vectors:
            worst["unit"] = max(worst["unit"], abs(float(torch.linalg.vector_norm(vector)) - 1.0), abs(float(vector.mean())))
        write_basis = reads.primary.write_basis()
        for pair in pairs.values():
            worst["perp"] = max(worst["perp"], float((write_basis @ pair.read_perp).abs().max()) / max(pair.s, 1e-300))
        if worst["unit"] > rt.TOLERANCES_70M["G1_unit"] or worst["iso_v"] > rt.TOLERANCES_70M["G1_unit"] or worst["perp"] > rt.TOLERANCES_70M["G1_weights"]:
            raise IncidentError(f"G1: {tag}'s frozen geometry breaks its identities ({worst})")
        return worst

    def _calibrate_model(self, state: dict[str, Any], prefix: str, *, tag: str, model: Any, inputs: Inputs, payload: Mapping[str, Any],
                         contract: Mapping[str, Any], md1_record: Mapping[str, Any], discovery: Mapping[str, Any]) -> dict[str, Any]:
        """One model's calibration on D (design §7): the plain runs, GRAD's backward passes, the frozen directions and G1,
        every arm, the gates, the triggers and, without a stop, the frozen quantities and the reports."""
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
        pairs = {f: rt.pair_geometry(x(f, "ref"), x(f, "two"), reads.primary) for f in ids}
        g1 = self._g1_directions(reads, directions, pairs, tag, model)
        # Mahalanobis lengths in D's within-cue covariance (the four cues' pooled covariance of x(p_c)), shrunk by tr/d to be
        # invertible at d > 144 (implementation review 2, N3; recorded); applied to edits at RESID_PRE.L*, p_c only.
        classes = [torch.stack([rt.centre(v) for v in vectors]) for vectors in (x_ref, *x_cues.values())]
        scatter = sum((group - group.mean(0)).T @ (group - group.mean(0)) for group in classes)
        sigma_w = scatter / float(sum(group.shape[0] for group in classes) - len(classes))
        shrink = float(torch.trace(sigma_w)) / sigma_w.shape[0]
        # At L* = 0 every frame's x(p_c) is the cue's embedding: no within-cue variance, so no Mahalanobis length.
        precision = torch.linalg.inv(sigma_w + shrink * torch.eye(sigma_w.shape[0], dtype=torch.float64)) if shrink > 0.0 else None

        ex = self._executor(state, f"{prefix}|arms", self._arm_keys(frames, prompts, schedule), model=model, config=config,
                            forbidden=forbidden, nouns=nouns, scorable=scorable)
        measurements, failures = self._arm_runs(ex, frames, prompts, schedule, reads, directions, plain, model=model, config=config,
                                                weights=weights, tolerances=tolerances, precision=precision)
        accounting["arms"] = ex.finish()
        fractions = self._fractions(measurements, shifts)
        overshoot = sum(1 for pair in pairs.values() if pair.overshoot)
        gate_names = sorted({failure["gate"] for entries in failures.values() for failure in entries})
        non_void = {f: {tag_: value for tag_, value in values.items() if "void" not in measurements[f].get(tag_, {})} for f, values in fractions.items()}
        triggers = rt.calibration_triggers(overshoot_frames=overshoot, fractions_by_frame=non_void, gate_failures=gate_names, gradient_gaps=gaps)
        stop = rt.calibration_stop(triggers)
        _save_durably({"shifts": shifts, "fractions": fractions, "measurements": measurements,
                         "x_read": {f: {label: x(f, label) for label in plain[f]} for f in ids}, "gradients": gradients},
                        self.output_dir / "calibrate" / f"{prefix.replace('|', '-')}.pt")
        weak = [f for f in ids if md1.weak(shifts[f]["full_two"])]
        weak_map = {f: f in weak for f in ids}
        frame_values = [rt.frame_values(self._by_name(fractions[f]), measurements[f].get("SUF-NEG@two", {}).get("c_bar", math.nan) - shifts[f]["c"]["ref"],
                                        weak=weak_map[f]) for f in ids]
        floors_u = rt.g2_floor_direction(config.d_model, layer)
        floors = [abs(float((x(f, "ref").to(torch.float32).double() + floors_u).to(torch.float32).double() @ floors_u
                            - x(f, "ref").to(torch.float32).double() @ floors_u) - 1.0) for f in ids]
        report = {
            "per_frame": {f: {"s": pairs[f].s, "dr": pairs[f].dr, "off_norm": float(torch.linalg.vector_norm(pairs[f].off_c)), "overshoot": pairs[f].overshoot,
                              "perp_ratio": pairs[f].perp_ratio, "full_two": shifts[f]["full_two"], "weak": weak_map[f]} for f in ids},
            "families_on_D": self._family_report(frame_values, ids, md1.split_d(ids, self.config.d_split) if tag == "p160" else None),
            "directions": direction_report, "g1": g1,
            "arms": self._arm_report(measurements, fractions, schedule),
            "natural_ranges": {cue: [[min(float(v @ c) for v in vectors), max(float(v @ c) for v in vectors)] for c in reads.primary.covectors]
                               for cue, vectors in (("ref", x_ref), *x_cues.items())},
            "g2_floor": {"max": max(floors), "median_over_s": _median([floor / pairs[f].s for floor, f in zip(floors, ids)])},
            "gradient_gaps_max": max(gaps), "weak_frames": weak, "overshoot_frames": overshoot,
            "mahalanobis_covariance": ("the four cues' pooled within-cue covariance of x(p_c) on D, plus tr/d times the identity" if precision is not None
                                       else "undefined: D's within-cue covariance at this site is zero"),
        }
        if reads.k == 1:  # design §7: D's DX, MD and GRAD discrepancies, exploratory evidence on H6
            rows = self._ps_rows(ids, fractions, measurements, weak_map)
            report["ps_discrepancies_on_D"] = {u: {"rem": _median([row[u]["deviation_rem"] for row in rows if row[u]["deviation_rem"] is not None]),
                                                   "ins": _median([row[u]["deviation_ins"] for row in rows if row[u]["deviation_ins"] is not None])}
                                               for u in ("DX", "MD", "GRAD")}
        common = {"reads": {"layer": layer, "read_set": list(read_set), "k": reads.k, "primary": rt.space_to_json(reads.primary),
                            "held_out": rt.space_to_json(reads.held_out),
                            "positive_control": rt.space_to_json(reads.positive_control) if reads.positive_control is not None else None,
                            "primary_source": reads.primary_source},
                  "naive": naive, "schedule": [{"tag": arm.tag, "class": arm.cls, "families": list(arm.definition.families)} for arm in schedule],
                  "tolerances": tolerances, "accounting": accounting, "gate_failures": failures, "triggers": triggers, "report": report,
                  "voids": {f: {tag_: entry["void"] for tag_, entry in measurements[f].items() if not tag_.startswith("_") and "void" in entry} for f in ids}}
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

    @one_at_a_time
    def lock(self) -> int:
        payload = self.committed("confirmation")
        self.committed("contract")
        md1_record = self.committed("md1")
        discovery = self.committed("discovery")
        self.require_committed_code()
        state = self.load_state()
        self._recover_interrupted(state)
        path = self.file("lock")
        if path.exists() and self.tracked(path):
            raise PhaseError("the lock is committed; it is never rewritten")
        if state["phases"].get("calibrate", {}).get("fix_pending"):
            raise PhaseError("a reviewed fix run did not complete; calibrate with --fix-review first")
        if not self._discovery_consistent(discovery):
            raise PhaseError("the discovery record's status does not match its MD-1 section")
        calibrations = self._calibration_records(state, discovery)
        self.check_confirmation(state, md1_record, discovery, *calibrations.values())
        for record in calibrations.values():  # a terminal stop is bound by its digest alone (re-reviews A and B)
            if record["status"] == "calibrated" or record.get("stop", {}).get("clearable"):
                self.require_unchanged_since(record, record["_file"])  # a clearable stop too (final re-check, SHOULD-2)
        surviving = [tag for tag in MODEL_ORDER if tag in calibrations and calibrations[tag]["status"] == "calibrated"]
        if not surviving:
            raise PhaseError("every model's calibration stopped: there is nothing to lock (the report renders the stops)")
        frames_c, _ = self.confirmation_frames(payload)
        prompts = {frame.frame_id: self.c_prompts(frame) for frame in frames_c}
        inputs = self.inputs()
        models: dict[str, Any] = {}
        for tag in surviving:
            record = calibrations[tag]
            reads = self._reads_from(record, tag)
            self.check_runtime(inputs, self.config.model(tag))
            weights_only = self.load(self.config.model(tag))
            with no_forward(weights_only):  # the lock reads the weights (G1) and runs no forward pass
                for name, space in (("primary", reads.primary), ("held_out", reads.held_out), ("positive_control", reads.positive_control)):
                    if space is not None and not rt.g1_space(weights_only, space, reads.layer, reads.read_set)["passes"]:
                        raise PhaseError(f"G1: {tag}'s {name} read does not recompute from the weights; nothing is locked")
            schedule = self._schedule(tag, reads, record["naive"])
            if [(arm.tag, arm.cls) for arm in schedule] != [(entry["tag"], entry["class"]) for entry in record["schedule"]]:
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
        provenance = self.provenance(state)
        lock = {"experiment": rt.EXPERIMENT, "kind": "the preregistration lock (the user commits it before stage 1)",
                "files": {name: rc.file_sha256(self.file(name)) for name in ("confirmation", "contract", "md1", "discovery")},
                "discovery": {"status": discovery["status"], "stop": discovery.get("stop")},
                "stopped": {tag: {**record["stop"], "file": record["_file"], "sha256": record["_sha256"]}
                            for tag, record in calibrations.items() if record["status"] == "stopped"},
                "models": models, "precondition": self.config.precondition, "n_frames": self.config.n_frames,
                "statistics": {"holm_alpha": str(rt.HOLM_ALPHA), "floors": dict(rt.FAMILY_FLOORS), "magnitude": rt.MAGNITUDE,
                               "h_noninferiority": rt.H_NONINFERIORITY, "ps_count": rt.PS_COUNT, "pt_count": rt.PT_COUNT, "ps_band": rt.PS_BAND,
                               "bootstrap": rt.BOOTSTRAP, "seed": rt.BOOTSTRAP_SEED, "worst": {key: str(value) for key, value in rt.WORST.items()}},
                "scope": rt.SCOPE_STRING.format(version=md1.VERSION.split(" ")[-1].lstrip("v")), **provenance}
        written = self.write_file("lock", lock)
        _write_atomic(self.file("preregistration"), self.render_preregistration(_json(written)))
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
        lines += ["", "Labels, thresholds and orders: design revision 5 §8 and plan revision 10 § Statistics, bound by the lock's digest.", ""]
        return "\n".join(lines)

    def _check_lock(self, lock: Mapping[str, Any], *, error: type[Exception] = PhaseError) -> None:
        """The lock's files and rendered preregistration still verify (refusals before stage 1; incidents at the barrier)."""
        for name, digest in lock["files"].items():
            if rc.file_sha256(self.file(name)) != digest:
                raise error(f"{FILES[name]} changed since the lock")
        for tag, model in lock["models"].items():
            if rc.file_sha256(self.experiment_dir / model["calibration_file"]) != model["calibration_sha256"]:
                raise error(f"{tag}'s calibration record changed since the lock")
        for tag, stop in lock.get("stopped", {}).items():
            if rc.file_sha256(self.experiment_dir / stop["file"]) != stop["sha256"]:
                raise error(f"{tag}'s stopped calibration record changed since the lock")
        if not self.tracked(self.file("preregistration")) or not self.clean(self.file("preregistration")):
            raise PhaseError(f"{FILES['preregistration']} must be committed with the lock")
        if self.file("preregistration").read_text(encoding="utf-8") != self.render_preregistration(lock):
            raise error(f"{FILES['preregistration']} is not the lock's rendering")

    def _load_battery_model(self, tag: str, lock: Mapping[str, Any], inputs: Inputs) -> tuple[Any, rt.ModelConfig, rt.ModelReads, rt.FrozenDirections,
                                                                                                tuple[rt.Arm, ...], dict[str, Any], dict[str, Any]]:
        """Load one locked model and re-derive its reads, directions and schedule; G1 on every read (an incident)."""
        model_lock = lock["models"][tag]
        config = self.config.model(tag)
        record = self.committed_path(self.experiment_dir / model_lock["calibration_file"], model_lock["calibration_file"])
        reads = self._reads_from(record, tag)
        directions = self._directions_from(record)
        if {name: rc.tensor_digest(vector) for name, vector in directions.directions.items()} != model_lock["direction_digests"]:
            raise IncidentError(f"{tag}: the frozen directions do not reproduce the lock's digests")
        schedule = self._schedule(tag, reads, model_lock["naive"])
        runtime = self.check_runtime(inputs, config)
        model = self.load(config)
        for name, space in (("primary", reads.primary), ("held_out", reads.held_out), ("positive_control", reads.positive_control)):
            if space is None:
                continue
            g1 = rt.g1_space(model, space, reads.layer, reads.read_set)
            if not g1["passes"]:
                raise IncidentError(f"G1: {tag}'s {name} read does not recompute from the weights ({g1})")
        return model, config, reads, directions, schedule, record, runtime

    def _phase_failure(self, state: dict[str, Any], phase: str, error: BaseException) -> int:
        """After a phase's ledger, or for an integrity failure before it (G1, digests), an incident; otherwise the phase
        block is withdrawn and the refusal raised (implementation review 3, N1)."""
        if any(name.startswith(f"{phase}|") for name in state["ledgers"]) or isinstance(error, IncidentError):
            return self.record_incident(state, phase, error)
        state["phases"].pop(phase, None)
        self.write_state(state)
        raise error

    # -- stage 1 --------------------------------------------------------------

    @one_at_a_time
    def stage1(self) -> int:
        lock = self.committed("lock")
        self._check_lock(lock)
        self.require_unchanged_since(lock, FILES["lock"])
        payload = self.committed("confirmation")
        self.require_committed_code()
        state = self.load_state()
        self._recover_interrupted(state)
        self.check_confirmation(state, lock)
        if "stage1" in state["phases"] or self.file("stage1").exists():
            raise PhaseError("stage 1 runs once")
        inputs = self.inputs()
        frames_c, reserve = self.confirmation_frames(payload)
        prompts = {frame.frame_id: self.c_prompts(frame) for frame in frames_c}
        rt.assert_fresh({**rt.prompt_sequences(frames_c), **rt.prompt_sequences(reserve)}, self.g7_sequences(inputs, state), what="stage 1")
        forbidden = self.guarded(inputs, payload, c=False)
        provenance = self.provenance(state)
        state["phases"]["stage1"] = {"status": "running", "commit": provenance["protocol_commit"]}
        run_id = self._begin(state, "stage1", {"commit": provenance["protocol_commit"]})
        table: dict[str, Any] = {}
        try:
            for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
                model, config, reads, directions, schedule, record, runtime = self._load_battery_model(tag, lock, inputs)
                nouns, scorable = self.nouns_for(model, inputs)
                keys = self._plain_keys(frames_c, prompts, schedule, "S1:")
                if sorted(keys) != lock["models"][tag]["manifests"]["S1"]:
                    raise IncidentError(f"{tag}: the stage-1 keys are not the lock's S1 manifest")
                ex = self._executor(state, f"stage1|{tag}", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                plain = self._plain_runs(ex, frames_c, prompts, schedule, config, reads.layer, key_prefix="S1:")
                accounting = ex.finish()
                shifts = self._shifts(plain, ex)
                _save_durably({frame_id: {label: dict(run.slices) for label, run in runs.items()} for frame_id, runs in plain.items()},
                                self.output_dir / "stage1" / f"{tag}.pt")
                precondition = sum(1 for frame in frames_c if not md1.weak(shifts[frame.frame_id]["full_two"]))
                table[tag] = {"precondition": {"count": precondition, "threshold": self.config.precondition, "met": precondition >= self.config.precondition},
                              "shifts": {frame_id: dict(values) for frame_id, values in shifts.items()}, "runtime": runtime,
                              "logits_digests": {cr.tagged_key(run.prompt, "S1:" + ("REF@two" if label == "ref" else f"PL@{label}")): rc.tensor_digest(run.logits.double())
                                                 for runs in plain.values() for label, run in runs.items()},
                              "accounting": accounting,
                              "pt": self._pt_table(record, reads, directions, plain, frames_c) if reads.k == 1 else "NOT_TESTED_MULTI_HEAD"}
        except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
            return self._phase_failure(state, "stage1", error)
        written = self.write_file("stage1", {"experiment": rt.EXPERIMENT, "kind": "the stage-1 table (the user commits it before stage 2)",
                                             "lock_sha256": rc.file_sha256(self.file("lock")), "models": table, **provenance, "run": run_id})
        state["phases"]["stage1"]["status"] = "complete"
        self._end(state, "stage1")
        self.write_state(state)
        self.log(f"stage 1 complete; wrote {written.name}; THE USER COMMITS IT before confirm")
        return 0

    def _pt_table(self, record: Mapping[str, Any], reads: rt.ModelReads, directions: rt.FrozenDirections,
                  plain: Mapping[str, Mapping[str, pm.PromptRun]], frames: Sequence[pm.Frame]) -> dict[str, Any]:
        """PT's per-frame predictions (design §8.4), before any edit: each predicted arm's planned ``ρ`` (READ's exactly 1)
        and ``λ`` from C's plain captures, the pooled curve plus ``λ`` times D's median OFF effect, and ``τ(ρ)``."""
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
                if name.endswith("READ"):  # READ's planned ρ is 1 by definition (implementation review 2, S1)
                    rows[name].append({"frame": frame.frame_id, **rt.pt_prediction(cal, arm=name, rho=1.0, lam=0.0)})
                    continue
                arm = rt.Arm(name, "two", rt.definition_of(name))
                plan = rt.arm_edit(arm, state, reads, directions, model_tag=reads.model)
                rho = rt.realized_rho(plan.edit, pair.dr, removal=name.startswith("NEC-"), w_c=reads.primary.w_c)
                lam = rt.off_read_coefficient(plan.direction, pair)
                rows[name].append({"frame": frame.frame_id, **rt.pt_prediction(cal, arm=name, rho=rho, lam=lam)})
        for name in ("NEC-DX", "SUF-DX"):  # DX: uninformative if the median over C of τ(ρ_f) exceeds 0.20
            informative = (_median([row["tau"] for row in rows[name]]) or math.inf) <= rt.TAU_CAP
            for row in rows[name]:
                row["informative"] = informative  # from τ alone (design §7); a non-finite prediction disagrees
        return rows

    # -- confirm --------------------------------------------------------------

    @one_at_a_time
    def confirm(self) -> int:
        lock = self.committed("lock")
        table = self.committed("stage1")
        payload = self.committed("confirmation")
        self.require_unchanged_since(lock, FILES["lock"])
        self.require_committed_code()
        rt.assert_frozen_blobs()
        state = self.load_state()
        self._recover_interrupted(state)
        if "confirm" in state["phases"] or self.file("confirm").exists():
            raise PhaseError("stage 2 runs once")
        inputs = self.inputs()
        frames_c, reserve = self.confirmation_frames(payload)
        prompts = {frame.frame_id: self.c_prompts(frame) for frame in frames_c}
        rt.assert_fresh({**rt.prompt_sequences(frames_c), **rt.prompt_sequences(reserve)}, self.g7_sequences(inputs, state, exclude=("stage1|",)),
                        what="the barrier")
        forbidden = self.guarded(inputs, payload, c=False)
        provenance = self.provenance(state)
        state["phases"]["confirm"] = {"status": "running", "commit": provenance["protocol_commit"]}
        run_id = self._begin(state, "confirm", {"commit": provenance["protocol_commit"]})
        results: dict[str, Any] = {}
        try:
            # The barrier's incidents (plan § Phases): the committed files and digests, the stage-1 record, a spent S2 key.
            self.check_confirmation(state, lock, table, error=IncidentError)
            if table["lock_sha256"] != rc.file_sha256(self.file("lock")):
                raise IncidentError("the stage-1 table was not written under the committed lock")
            self._check_lock(lock, error=IncidentError)
            executed_keys = {key for keys in inputs.executed.values() for key in keys} | {key for keys in state["ledgers"].values() for key in keys}
            for tag, model_lock in lock["models"].items():
                if executed_keys & set(model_lock["manifests"]["S2"]):
                    raise IncidentError(f"{tag}: a stage-2 key is already in a ledger")
            for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
                model, config, reads, directions, schedule, record, runtime = self._load_battery_model(tag, lock, inputs)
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
                saved = {"shifts": shifts, "measurements": measurements, "failures": failures,
                         "contrasts": {f: {label: ex.contrasts(run) for label, run in runs.items()} for f, runs in plain.items()}}
                _save_durably(saved, self.output_dir / "confirm" / f"{tag}.pt")
                results[tag] = {"accounting": accounting, "runtime": runtime, "score": self._score(tag, lock, table, saved, schedule)}
        except BaseException as error:  # noqa: BLE001 - an interruption after a ledger is an incident too
            return self._phase_failure(state, "confirm", error)
        verdict = self._verdict(lock, results)
        # The record first (with the state's own results, so a kill before the state restores them), then the state.
        self.write_file("confirm", {"experiment": rt.EXPERIMENT, "kind": "the stage-2 result (written once; the report recomputes it)",
                                    "verdict": normalized(verdict), "results": normalized(results),
                                    "labels": {tag: result["score"]["label"] for tag, result in results.items()},
                                    "measurements": {tag: rc.file_sha256(self.output_dir / "confirm" / f"{tag}.pt") for tag in results}, **provenance,
                                    "run": run_id})
        state["phases"]["confirm"].update({"status": "complete", "results": normalized(results), "verdict": normalized(verdict)})
        self._end(state, "confirm")
        self.write_state(state)
        self.log(f"stage 2 complete; the 160M verdict: {verdict['verdict']}{' + ' + verdict['appended'] if 'appended' in verdict else ''}")
        return 0

    def _verdict(self, lock: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
        """The 160M verdict from the locked outcomes (design §8.6; plan revision 4)."""
        return self._verdict_from(lock["discovery"], lock.get("stopped", {}), results)

    @staticmethod
    def _verdict_from(discovery: Mapping[str, Any], stopped: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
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
        shifts, measurements, failures, contrasts = saved["shifts"], saved["measurements"], saved["failures"], saved["contrasts"]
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
            ps = rt.projection_sufficiency(self._ps_rows(ids, fractions, measurements, weak), model_lock["calibration"]["margins"])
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
                                     "rho": {arm: entry(f, f"{arm}@two")["rho_read"] for arm in ("NEC-DX", "SUF-DX")},
                                     "lambda": {arm: entry(f, f"{arm}@two")["lambda_read"] for arm in ("NEC-DX", "SUF-DX")}})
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
        voids = {f: {name: item["void"] for name, item in measurements[f].items() if not name.startswith("_") and "void" in item} for f in ids}
        return {"label": label, "precondition": {"count": precondition_count, "threshold": self.config.precondition},
                "voided": {name: classes.get(name) for name in voided}, "void_runs": {f: v for f, v in voids.items() if v}, "failures": failures,
                "ps": ps, "pt": pt,
                "per_item": {"label": per_item, "cells": len(cells), "noun_ps_share": noun_share,
                             "third_criterion": "tested" if noun_share is not None else "not tested"},
                "values": values, "reported": self._reported(ids, fractions, measurements, shifts, schedule, values, table, tag, model_lock)}

    def _reported(self, ids: Sequence[str], fractions: Mapping[str, Mapping[str, float]], measurements: Mapping[str, Mapping[str, Mapping[str, Any]]],
                  shifts: Mapping[str, Mapping[str, Any]], schedule: Sequence[rt.Arm], values: Sequence[Mapping[str, float]], table: Mapping[str, Any],
                  tag: str, model_lock: Mapping[str, Any]) -> dict[str, Any]:
        """Design §8.3 and §8.7–§8.9's reported outputs (no force): the decision medians at WORST with bootstrap intervals;
        the stratum with each cue's own weak status; the baselines' ``B^u``; the interchange arms; the selectivity of the
        head choice; every naive head (in ``T``, the same as another, or with its arm, its edit length and realized ``ρ``
        at ``L*``); the ``p_t`` routes, the head and other-reader shares, the layer control and NEC-UP's realized ``ρ`` at
        ``L*``; the no-force PS of the secondary edits; 70M's H against BREAD/BOFF; the Spearman of ``F(NEC-DX)`` against
        PT; the KL and noun-mass records. A void run is excluded and counted (implementation review 2, S7)."""
        index = ri.bootstrap_index(len(ids))
        tags = {arm.tag for arm in schedule}
        weak = {cue: {f: md1.weak(shifts[f][f"full_{cue}"]) for f in ids} for cue in ("two", "three", "many")}
        read_set = list(model_lock["reads"]["read_set"])

        def column(name: str, cue: str = "two") -> list[float]:
            return [fractions[f].get(f"{name}@{cue}", math.nan) for f in ids]

        def summary(family: str, series: Sequence[float], cue: str = "two") -> dict[str, Any]:
            kept = [(-math.inf if weak[cue][f] else value) for f, value in zip(ids, series) if weak[cue][f] or not math.isnan(value)]
            return {**rt.family_summary(family, kept), "void_excluded": len(ids) - len(kept)}

        def med(name: str, key: str) -> float | None:
            return _median([measurements[f][name][key] for f in ids if _finite(measurements[f].get(name, {}).get(key))])

        f_rem, f_ins = column("NEC-READ"), column("SUF-READ")
        out: dict[str, Any] = {"medians": {name: ri.median_with_interval([None if math.isnan(value.get(name, math.nan)) else value[name] for value in values], index)
                                           for name in ("N", "S", "Z", "A_neg", "B", "H", "F_rem", "F_ins") if any(name in value for value in values)}}
        out["stratum"] = {cue: {"R": summary("R", [a - b for a, b in zip(column("NEC-OFF", cue), column("NEC-READ", cue))], cue),
                                "I": summary("I", [a - b for a, b in zip(column("SUF-READ", cue), column("SUF-OFF", cue))], cue),
                                "weak_frames": sum(weak[cue].values())} for cue in ("three", "many")}
        out["baselines_B_u"] = {u: summary("B", [rt.nan_min(a - b, c - d) for a, b, c, d in zip(column(f"NEC-{u}"), f_rem, f_ins, column(f"SUF-{u}"))])
                                for u in ("MD", "PC1", "LDA", "GRAD", "DX-FP") if f"NEC-{u}@two" in tags}
        out["interchange"] = {u: {"removal": summary("R", [a - b for a, b in zip(column("NEC-OFF"), column(f"NEC-IX-{u}"))]),
                                  "installation": summary("I", [a - b for a, b in zip(column(f"SUF-IX-{u}"), column("SUF-OFF"))]),
                                  "length_over_s": _median([measurements[f][f"NEC-IX-{u}@two"]["edit_length"] / measurements[f]["NEC-READ@two"]["edit_length"]
                                                            for f in ids if _finite(measurements[f].get(f"NEC-IX-{u}@two", {}).get("edit_length"))
                                                            and _finite(measurements[f].get("NEC-READ@two", {}).get("edit_length"))])}
                              for u in ("MD", "PC1", "LDA", "GRAD") if f"NEC-IX-{u}@two" in tags}
        others = sorted({arm.name[len("NEC-W-"):] for arm in schedule if arm.name.startswith("NEC-W-")})
        beats = 0
        for i, f in enumerate(ids):
            if weak["two"][f] or not others:
                continue
            rem_med = _median([v for v in (fractions[f].get(f"NEC-W-{h}@two", math.nan) for h in others) if not math.isnan(v)])
            ins_med = _median([v for v in (fractions[f].get(f"SUF-W-{h}@two", math.nan) for h in others) if not math.isnan(v)])
            if rem_med is not None and ins_med is not None and f_rem[i] < rem_med and f_ins[i] > ins_med:
                beats += 1
        out["selectivity"] = {"frames_read_beats_other_heads": beats, "against": 26, "other_heads": len(others)}
        naive: dict[str, Any] = {}
        seen: dict[str, str] = {}
        for name in rt.NAIVE_NAMES:
            head = model_lock["naive"].get(name)
            if head is None:
                naive[name] = {"head": None}
            elif head in read_set:
                naive[name] = {"head": head, "in_T": True}
            elif head in seen:
                naive[name] = {"head": head, "same_as": seen[head]}
            else:
                seen[head] = name
                rem, ins = column(f"NEC-{name}"), column(f"SUF-{name}")
                naive[name] = {"head": head, "layer_below_L*": md1.label_parts(head)[0] < int(model_lock["reads"]["layer"]),
                               "median_F_rem": _median([v for v in rem if _finite(v)]), "median_F_ins": _median([v for v in ins if _finite(v)]),
                               "frames_T_beats": sum(1 for i, f in enumerate(ids) if not weak["two"][f] and f_rem[i] < rem[i] and f_ins[i] > ins[i]),
                               "edit_length": med(f"NEC-{name}@two", "edit_length"), "rho_at_read": med(f"NEC-{name}@two", "rho_read")}
        out["naive"] = naive
        routes: dict[str, Any] = {}
        for pair_name in ("PT", "ABH-PT"):
            if f"NEC-{pair_name}@two" in tags:
                routes[pair_name] = summary("position", [rt.nan_min((1 - a) - 2 * (1 - b), c - 2 * d)
                                                         for a, b, c, d in zip(f_rem, column(f"NEC-{pair_name}"), f_ins, column(f"SUF-{pair_name}"))])
        for name in ("NEC-WPT", "SUF-WPT", "HEAD-NEC", "HEAD-SUF", "HEAD-NEC-V", "HEAD-SUF-V", "ABH-NEC", "ABH-SUF", "NEC-SITE", "SUF-SITE",
                     "NEC-PREV", "SUF-PREV", "NEC-UP", "PC-SWAP-PL", "PC-SWAP-REF"):
            if f"{name}@two" in tags:
                routes[name] = {"median_F": _median([v for v in column(name) if _finite(v)]), "median_rho_at_read": med(f"{name}@two", "rho_read")}
        out["routes_and_shares"] = routes
        if int(model_lock["reads"]["k"]) == 1 and model_lock.get("calibration"):
            margins = model_lock["calibration"]["margins"]
            secondary = [name[len("NEC-"):] for name in (arm.name for arm in schedule)
                         if name.startswith("NEC-") and name[len("NEC-"):] in {"PC1", "LDA", "NAT", "DORM", "UP"} | {f"ISO-{j}" for j in range(1, rt.K_ISO + 1)}
                         | {f"W-{h}" for h in others}]
            rows = self._ps_rows(ids, fractions, measurements, weak["two"], names=secondary)
            ps_secondary = {}
            for u in secondary:
                sides = ("rem",) if u == "UP" else ("rem", "ins")  # NEC-UP has no installation side
                agree = sum(1 for row in rows if all(row[u][f"deviation_{side}"] is not None
                                                     and abs(row[u][f"deviation_{side}"]) <= margins[f"epsilon_{side}"] for side in sides))
                signed = {f"{side}_{'plus' if fill > 0 else 'minus'}": ri.median([fill if row[u][f"deviation_{side}"] is None else row[u][f"deviation_{side}"]
                                                                                  for row in rows])
                          for side in sides for fill in (math.inf, -math.inf)}  # PS's statistic: a non-evaluable frame at ±∞ (design §8.3)
                ps_secondary[u] = {"agree": agree, "frames": len(rows), "signed_medians": signed}
            out["ps_secondary"] = ps_secondary
        if tag == "p70" and "NEC-BREAD@two" in tags:
            ni_rem = [a - b for a, b in zip(column("NEC-HREAD"), column("NEC-BREAD"))]
            ni_ins = [a - b for a, b in zip(column("SUF-BREAD"), column("SUF-HREAD"))]
            both = sum(1 for f, a, b in zip(ids, ni_rem, ni_ins) if not weak["two"][f] and a <= rt.H_NONINFERIORITY and b <= rt.H_NONINFERIORITY)
            out["h_against_bread"] = {"frames_noninferior": both, "median_rem": _median([v for f, v in zip(ids, ni_rem) if not weak["two"][f] and not math.isnan(v)]),
                                      "median_ins": _median([v for f, v in zip(ids, ni_ins) if not weak["two"][f] and not math.isnan(v)])}
        if isinstance(table["models"][tag].get("pt"), Mapping):
            predictions = {row["frame"]: row["prediction"] for row in table["models"][tag]["pt"]["NEC-DX"]}
            pairs = [(fractions[f]["NEC-DX@two"], predictions[f]) for f in ids if _finite(fractions[f].get("NEC-DX@two")) and _finite(predictions.get(f))]
            out["spearman_F_NEC_DX_vs_PT"] = rr.spearman([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) > 2 else None
        out["kl_and_noun_mass"] = {arm.tag: {"kl": med(arm.tag, "kl"), "noun_mass_change": med(arm.tag, "noun_mass_change")}
                                   for arm in schedule if arm.name not in rt.PLAIN_TAGS}
        return out

    # -- verify (the integrity review's entry point) ----------------------------

    @one_at_a_time
    def verify(self, *, record: str = "discovery") -> int:
        """Re-derive a committed MD-1 record's numbers from its saved measurements and the weights alone, in this process,
        with no forward pass (design §9 G0; re-review A, NOTE B): exit 0 if every number reproduces bit for bit, else an
        incident (exit 2)."""
        if record not in ("md1", "discovery"):
            raise PhaseError("verify reads --record md1 or --record discovery")
        self.require_committed_code()
        path_record = self.file(record)
        if not path_record.exists():
            raise PhaseError(f"{FILES[record]} does not exist")
        payload = _json(path_record)  # the integrity review runs before the user commits it: its own digest must verify
        if payload.get("content_sha256") != rc.content_digest(payload):
            raise PhaseError(f"{FILES[record]}'s content digest does not verify")
        if payload.get("discovery_path") != self.discovery_digests():
            raise PhaseError("the discovery path's code differs from the record's digests")
        section = payload["retrodiction"]["md1"] if record == "md1" else payload.get("md1")
        if section is None:
            raise PhaseError(f"{FILES[record]} holds no MD-1 measurements (status {payload.get('status')})")
        verified_sha256 = rc.file_sha256(path_record)
        measurements = section["measurements"]
        path = Path(self.root) / measurements["file"]
        if not path.exists() or rc.file_sha256(path) != measurements["sha256"]:
            raise PhaseError("the saved measurements are missing or are not the file the record names")
        state = self.load_state()
        inputs = self.inputs()
        if payload.get("inputs_sha256") != inputs_digest(inputs):
            raise PhaseError("D's frames, labels or nouns differ from the record's (inputs_sha256)")
        # The record's own outcome must be its MD-1 section's (re-check of 7984872, NOTE-D): a G0 incident otherwise.
        if record == "md1":
            consistent = section.get("found") is True and payload["retrodiction"]["verdict"].get("passes") is True
        else:
            consistent = self._discovery_consistent(payload)
        if not consistent:
            return self.record_incident(state, "verify", IncidentError(f"G0: {FILES[record]}'s outcome does not match its MD-1 section"))
        tag = "p70" if record == "md1" else "p160"
        config = self.config.model(tag)
        model = self.load(config)
        with no_forward(model):
            nouns, scorable = self.nouns_for(model, inputs)
            again, context = self._md1_analysis(torch.load(path, weights_only=False), model, config=config, frames=inputs.d_frames, nouns=nouns,
                                                scorable=scorable, thresholds=self.config.thresholds_for(tag))
            same = pm.canonical_json(normalized({**again, "measurements": measurements})) == pm.canonical_json(normalized(section))
            if same and record == "md1" and payload["retrodiction"].get("read_check"):
                stored = payload["retrodiction"]["read_check"]
                rc_path = Path(self.root) / stored["measurements"]["file"]
                if not rc_path.exists() or rc.file_sha256(rc_path) != stored["measurements"]["sha256"]:
                    raise PhaseError("the read check's saved measurements are missing or are not the file the record names")
                check = self._read_check_analysis(torch.load(rc_path, weights_only=False)["read_check"], context)
                expected = {key: value for key, value in stored.items() if key not in ("accounting", "measurements")}
                same = pm.canonical_json(normalized(check)) == pm.canonical_json(normalized(expected))
        if not same:
            return self.record_incident(state, "verify", IncidentError(f"G0: {FILES[record]} does not recompute from its saved measurements"))
        state["phases"].setdefault("verify", {})[record] = {"status": "reproduced", "at": pm.utc_now(), "commit": self.head(), "sha256": verified_sha256}
        self.write_state(state)
        self.log(f"{FILES[record]}: every MD-1 number recomputes from {measurements['file']} bit for bit")
        return 0

    # -- report ---------------------------------------------------------------

    @one_at_a_time
    def report(self) -> int:
        """Render the report on every path (re-review B, NOTE a): every recorded incident and stop; after a completed
        confirm, every label recomputed from the saved measurements (G6; an incident on any difference), bound to the
        lock. Only a completed result whose lock no longer verifies is refused."""
        state = self.load_state()
        self._recover_interrupted(state)  # a run that died is rendered as what it recorded (re-check of 7984872, SHOULD-A)
        confirm = state["phases"].get("confirm")
        block = state["phases"].setdefault("report", {})
        lines = ["# Experiment 102: report", "", f"Rendered {pm.utc_now()} from `outputs/experiment-102/results.json`.", ""]
        incidents = [(phase, entry) for phase, phase_block in state["phases"].items() for entry in phase_block.get("incidents", [])]
        if incidents:
            lines += ["## Incidents", ""] + [f"- {phase}: {entry['type']}: {entry['message']} ({entry['at']})" for phase, entry in incidents] + [""]
        calibrate = state["phases"].get("calibrate", {}).get("models", {})
        lock, lock_problem = None, None
        if self.file("lock").exists():
            try:
                lock = self.committed("lock")
                self._check_lock(lock)
                self.require_unchanged_since(lock, FILES["lock"])
            except PhaseError as error:
                lock_problem = str(error)
        complete = confirm is not None and confirm.get("status") == "complete"
        if complete and (lock is None or lock_problem):
            raise PhaseError(f"a completed stage 2 is reported only under its verified lock: {lock_problem}")
        if not complete:
            if lock_problem:
                lines += [f"**The lock does not verify:** {lock_problem}", ""]
            for tag, entry in calibrate.items():
                if entry["status"] == "stopped":
                    stop = _json(self.experiment_dir / entry["file"])["stop"]
                    lines.append(f"- {tag}: `CALIBRATION_STOPPED_{stop['trigger']}` ({entry['file']}).")
                elif entry["status"] == "incident":
                    lines.append(f"- {tag}: the calibration had an incident (revision {entry['revision']}); not cleared.")
            discovery = _json(self.file("discovery")) if self.file("discovery").exists() else None
            if confirm is not None and confirm.get("status") == "incident":
                lines += ["", "**The confirmation had an incident; every label is `NOT_INTERPRETABLE`.**"]
            elif discovery is not None and calibrate and all(entry["status"] == "stopped" for entry in calibrate.values()):
                stops = {tag: _json(self.experiment_dir / entry["file"])["stop"] for tag, entry in calibrate.items()}
                verdict = self._verdict_from({"status": discovery["status"], "stop": discovery.get("stop")}, stops, {})
                lines += ["", f"**160M verdict:** `{verdict['verdict']}`" + (f" + `{verdict['appended']}`" if "appended" in verdict else "")]
            else:
                phases = ", ".join(f"{phase} ({phase_block.get('status', 'recorded')})" for phase, phase_block in state["phases"].items() if phase != "report")
                lines += ["", f"No stage-2 result exists. Phases recorded: {phases or 'none'}."]
            lines.append("")
            return self._render(state, block, lines)
        for tag, stop in lock.get("stopped", {}).items():
            lines.append(f"- {tag}: `CALIBRATION_STOPPED_{stop['trigger']}` (terminal; no confirmation for it).")
        table = self.committed("stage1")
        recomputed: dict[str, Any] = {}
        for tag in [tag for tag in MODEL_ORDER if tag in lock["models"]]:
            saved = torch.load(self.output_dir / "confirm" / f"{tag}.pt", weights_only=False)
            reads = self._reads_from(self.committed_path(self.experiment_dir / lock["models"][tag]["calibration_file"], lock["models"][tag]["calibration_file"]), tag)
            schedule = self._schedule(tag, reads, lock["models"][tag]["naive"])
            recomputed[tag] = normalized(self._score(tag, lock, table, saved, schedule))
            if pm.canonical_json(recomputed[tag]) != pm.canonical_json(confirm["results"][tag]["score"]):
                self.record_incident(state, "report", IncidentError(f"G6: {tag}'s results do not recompute from the saved measurements"))
                return 2
        verdict = self._verdict(lock, {tag: {"score": score} for tag, score in recomputed.items()})
        if pm.canonical_json(normalized(verdict)) != pm.canonical_json(confirm["verdict"]):
            self.record_incident(state, "report", IncidentError("G6: the verdict does not recompute"))
            return 2
        lines += ["", f"**160M verdict:** `{verdict['verdict']}`" + (f" + `{verdict['appended']}`" if "appended" in verdict else ""), "",
                  f"Scope: {verdict['scope']}.", ""]
        for tag, score in recomputed.items():
            label = score["label"]
            lines += [f"## {tag}", "", "| component | value |", "|---|---|"]
            lines += [f"| {name} | `{label[name]}` |" for name in ("PRIMARY", "MAGNITUDE", "POSITION", "DIRECTION", "B", "H", "PS", "PT", "PER_ITEM", "PC") if name in label]
            lines += ["", f"Precondition {score['precondition']['count']}/{len(score['values'])}; voided arms: {score['voided'] or 'none'}.", ""]
            lines += [f"- median {name}: {value['median']} (95 % bootstrap {value['interval']})" for name, value in score["reported"]["medians"].items()]
            lines.append("")
        return self._render(state, block, lines)

    def _render(self, state: dict[str, Any], block: dict[str, Any], lines: list[str]) -> int:
        lines += ["No label says that a variable has no causal role. Every review of this run is an AI review unless a human is named.", ""]
        _write_atomic(self.file("report"), "\n".join(lines))
        block.update({"status": "rendered", "at": pm.utc_now()})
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
    parser.add_argument("--fix-review", default=None, help="calibrate: the committed independent review of a gate-stop or incident fix")
    parser.add_argument("--model", action="append", default=None, help="calibrate: limit to these models")
    parser.add_argument("--record", default="discovery", choices=("md1", "discovery"), help="verify: the record to re-derive")
    args = parser.parse_args(argv)
    runner = runner or Runner()
    try:  # every phase but validate (which writes nothing) holds the run lock itself (one_at_a_time)
        if args.phase == "verify":
            return runner.verify(record=args.record)
        if args.phase == "retrodict":
            return runner.retrodict(defect_review=args.defect_review, revision_review=args.revision_review)
        if args.phase == "calibrate":
            return runner.calibrate(models=args.model, fix_review=args.fix_review)
        return getattr(runner, args.phase)()
    except PhaseError as error:
        runner.log(f"refused: {error}")
        return 1
    except IncidentError as error:
        runner.log(f"INCIDENT: {error}")
        return 2
    except StopForReview as error:
        runner.log(f"stopped for review: {error}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
