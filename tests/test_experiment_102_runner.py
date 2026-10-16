"""Experiment 102's runner on TinyPlural worlds (tier B; plan § Testing).

Each world is a deterministic fake: two TinyPlural models standing in for 70M and 160M (their own sizes, under a
non-production ``Configuration`` that the real repository refuses), eight D frames, six C frames and a reserve, oriented
nouns, injected inputs, a freeze builder, raw prompts and git. Nothing here loads a pinned model or tokenizer. The
worlds check every phase end to end, the refusals, the repeat rules, the stops and incidents, the 70M-only path, the
calibration stops, the barrier, the accounting and the report's recomputation.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from neural_decompiler import cue_rotation as cr
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_discovery as md1
from neural_decompiler import read_transfer as rt
from neural_decompiler import readout_calibration as rc
from neural_decompiler.candidate_screening import Split
from neural_decompiler.models import PYTHIA_70M
from plural_fakes import TinyPlural

ROOT = Path(__file__).parents[1]


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("experiment_102_runner", ROOT / "experiments/102-blind-read-discovery-transfer/run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run = _load_runner_module()

# The second fake's spec: never the real 160M (only tests/test_pythia_160m_contract.py names it; tests/conftest.py refuses it).
SECOND = replace(PYTHIA_70M, model_id="fake/second-model", revision="f" * 40)
N_D, N_C = 8, 6
PERMISSIVE = {"concentration_delta": -100.0, "concentration_level": -100.0, "attention_min": 0.0, "joint_d1": -100.0, "joint_d2": -100.0}
LABELS = {"ref": "ref", "two": "cardinal:pl", "three": "three", "many": "many"}


def make_model(seed: int, n_layers: int = 3, n_heads: int = 4, d_model: int = 16, scale: float = 4.0) -> TinyPlural:
    """A TinyPlural whose number cues sit far from ``one`` along a fixed direction, so the plural shift is large."""
    model = TinyPlural(seed=seed, d_model=d_model, n_heads=n_heads, d_mlp=32, n_layers=n_layers, d_vocab=1300)
    model.cfg.d_head = d_model // n_heads
    generator = torch.Generator().manual_seed(1000 + seed)
    direction = torch.randn(d_model, generator=generator)
    base = model.embed.W_E[rt.REF[1]].clone()
    for token, factor in ((rt.PLURAL[1], 1.0), (rt.STRATUM[0][1], 0.9), (rt.STRATUM[1][1], 0.8)):
        model.embed.W_E[token] = base + scale * factor * direction + 0.2 * torch.randn(d_model, generator=generator)
    return model


def d_frames() -> tuple[pm.Frame, ...]:
    return tuple(pm.Frame("coordinated-adjective", f"coordinated-adjective-{i}", (100 + i, 110, 120 + i, 130), (140 + i,),
                          {"sg": rt.REF[1], "pl": rt.PLURAL[1]}, f"d {i} {{cue}} x", "extension") for i in range(1, N_D + 1))


def c_frames(start: int = 200, count: int = N_C, name: str = "coordinated-adjective-102") -> list[pm.Frame]:
    return [pm.Frame("coordinated-adjective", f"{name}-{60 + i}", (start + i, start + 10, start + 20 + i, start + 30), (start + 40 + i,),
                     {"sg": rt.REF[1], "pl": rt.PLURAL[1]}, f"c {i} {{cue}} y", "extension") for i in range(1, count + 1)]


def make_nouns(count: int = 6) -> tuple[pm.Noun, ...]:
    return tuple(pm.Noun(f"n{i}", Split.DEVELOPMENT, "simple-suffix", (30 + 2 * i,), (31 + 2 * i,)) for i in range(count))


def plant_number_agreement(model: Any, frames: tuple[pm.Frame, ...], nouns: tuple[pm.Noun, ...], *, target: float = 6.0, seed: int = 0) -> None:
    """Make the fake agree in number by construction: each noun's plural unembedding column is its singular column plus
    ``β·δ̂``, where ``δ̂`` is the mean change of the final LayerNorm output at ``p_t`` under the plural cue; ``β`` puts the
    median plural shift near ``-target`` nats."""
    def final(frame: pm.Frame, cue: int) -> torch.Tensor:
        captured = {}
        model.run_with_hooks(torch.tensor([frame.prompt_ids(cue)]), fwd_hooks=[("ln_final.hook_out", lambda value, hook: captured.setdefault("x", value))])
        return captured["x"][0, frame.p_t].detach()
    changes = torch.stack([final(frame, rt.PLURAL[1]) - final(frame, rt.REF[1]) for frame in frames])
    direction = changes.mean(0) / changes.mean(0).norm()
    beta = target / float((changes @ direction).median())
    generator = torch.Generator().manual_seed(seed)
    for noun in nouns:
        model.unembed.W_U[:, noun.pl_ids[0]] = model.unembed.W_U[:, noun.sg_ids[0]] + beta * direction + 0.05 * torch.randn(direction.shape, generator=generator)


def raw_prompts() -> dict[str, pm.Prompt]:
    out = {f"neutral-{i}": pm.Prompt(rt._raw_frame(f"neutral-{i}", (400 + i, 410, 420 + i, 430), "n"), 430, "raw") for i in range(1, 5)}
    out["l0-a"] = pm.Prompt(rt._raw_frame("l0-a", (500, 501, 502, 503), "a"), 503, "raw")
    out["l0-b"] = pm.Prompt(rt._raw_frame("l0-b", (500, 504, 502, 503), "b"), 503, "raw")
    return out


@dataclass
class World:
    root: Path
    models: dict[str, Any]
    configs: dict[str, rt.ModelConfig]
    nouns: tuple[pm.Noun, ...]
    expected: dict[str, Any]
    lock_011: dict[str, Any]
    thresholds: dict[str, float] = field(default_factory=lambda: dict(PERMISSIVE))
    thresholds_160m: dict[str, float] | None = None
    history: list[tuple[str, tuple[str, ...]]] = field(default_factory=lambda: [("c0ffee0", ())])  # commits and the paths each changed
    dirty: list[str] = field(default_factory=list)  # uncommitted paths
    messages: list[str] = field(default_factory=list)
    loads: list[str] = field(default_factory=list)
    fail_after: dict[str, int] = field(default_factory=dict)
    interrupt: bool = False
    unclean: set[str] = field(default_factory=set)  # committed files with uncommitted changes, by name
    runtime_reference: dict[str, Any] | None = None
    extra_executed: dict[str, list[str]] = field(default_factory=dict)

    @property
    def config(self) -> Any:
        return run.Configuration("test", tuple(frame.frame_id for frame in d_frames()), N_D // 2, N_C, 0, 0, 3, self.expected,
                                 (self.configs["p70"], self.configs["p160"]), read_check_median=-math.inf, md1_thresholds=dict(self.thresholds),
                                 md1_thresholds_160m=None if self.thresholds_160m is None else dict(self.thresholds_160m))

    def inputs(self, root: Path, tracked: Any) -> Any:
        frames = d_frames()
        spent = [cr.tagged_key(pm.Prompt(frame, rt.CUE_TOKENS[cue], LABELS[cue]), "S1") for frame in frames for cue in LABELS]
        return run.Inputs(frames, dict(LABELS), None, {}, self.lock_011, {"101-calibration": spent, **self.extra_executed},
                          {frame.frame_id: frame for frame in (*frames, *c_frames())}, self.nouns, {"authenticated": [], "unauthenticated": []},
                          self.runtime_reference)

    def load_model(self, spec: Any) -> Any:
        tag = "p70" if spec.revision == PYTHIA_70M.revision else "p160"
        self.loads.append(tag)
        model = self.models[tag]
        if tag in self.fail_after:
            return _Failing(model, self.fail_after[tag], KeyboardInterrupt if self.interrupt else RuntimeError)
        return model

    def freeze_builder(self, tokenizer: Any, *, exclusions: Any, human_check: Any, record_101: Any, n_frames: int) -> dict[str, Any]:
        frames, reserve = c_frames(), c_frames(start=600, count=2, name="coordinated-adjective-102-r")
        return {"experiment": rt.EXPERIMENT, "schema_version": rt.CONFIRMATION_SCHEMA_VERSION, "kind": "a test world's C",
                "selected": list(range(61, 61 + n_frames)), "frames": [{**frame.to_dict(), "number": 61 + i} for i, frame in enumerate(frames[:n_frames])],
                "reserve": [{**frame.to_dict(), "number": 90 + i} for i, frame in enumerate(reserve)]}

    def runner(self, **overrides: Any) -> Any:
        options = dict(root=self.root, config=self.config, model_loader=self.load_model, tokenizer_loader=lambda spec: object(),
                       inputs_loader=self.inputs, freeze_builder=self.freeze_builder, raw_prompt_builder=lambda tokenizer: raw_prompts(),
                       snapshot_verifier=lambda config: None, tracked=lambda path: True, clean=lambda path: Path(path).name not in self.unclean,
                       head=self.head,
                       changed_paths=self.changed_paths, uncommitted=lambda: list(self.dirty), versions=lambda: {"torch": torch.__version__},
                       log=self.messages.append)
        options.update(overrides)
        return run.Runner(**options)

    def file(self, name: str) -> Path:
        return self.root / rt.EXPERIMENT_DIR / name

    def head(self) -> str:
        return self.history[-1][0]

    def commit_change(self, *paths: str) -> str:
        """A new commit changing ``paths`` (a commit-aware git fake; implementation review 3 found a constant one hid a
        deadlock)."""
        self.history.append((f"c0ffee{len(self.history)}", tuple(paths)))
        return self.head()

    def changed_paths(self, commit: str) -> list[str] | None:
        ids = [name for name, _ in self.history]
        if commit not in ids:
            return None
        return sorted({path for _, paths in self.history[ids.index(commit) + 1:] for path in paths})

    def state(self) -> dict[str, Any]:
        return json.loads((self.root / "outputs/experiment-102/results.json").read_text(encoding="utf-8"))


class _Failing:
    """A model that raises after ``count`` forward passes (an incident after a ledger)."""

    def __init__(self, model: Any, count: int, error: type[BaseException] = RuntimeError) -> None:
        self._model, self._count, self._error = model, count, error
        self.cfg = model.cfg

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def run_with_hooks(self, *args: Any, **kwargs: Any) -> Any:
        self._count -= 1
        if self._count < 0:
            raise self._error("the fake model failed mid-round")
        return self._model.run_with_hooks(*args, **kwargs)


def human_check(root: Path) -> None:
    path = root / rt.EXPERIMENT_DIR / "human-linguistic-check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"experiment": "102", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-15", "decisions": {}}),
                    encoding="utf-8")


def make_world(root: Path, *, seeds: tuple[int, int] = (3, 4), layers: tuple[int, int] = (3, 4), expected: dict[str, Any] | None = None,
               lock_011: dict[str, Any] | None = None, thresholds: dict[str, float] | None = None,
               thresholds_160m: dict[str, float] | None = None) -> World:
    models = {"p70": make_model(seeds[0], n_layers=layers[0]), "p160": make_model(seeds[1], n_layers=layers[1])}
    configs = {"p70": rt.ModelConfig("p70", PYTHIA_70M, layers[0], 4, 16, 4), "p160": rt.ModelConfig("p160", SECOND, layers[1], 4, 16, 4)}
    nouns = make_nouns()
    for index, model in enumerate(models.values()):
        plant_number_agreement(model, d_frames(), nouns, seed=index)
    world = World(root, models, configs, nouns, expected or {"layer": -1, "read_set": ()}, lock_011 or {},
                  thresholds=dict(thresholds or PERMISSIVE), thresholds_160m=None if thresholds_160m is None else dict(thresholds_160m))
    human_check(root)
    return world


def probe(tmp_path_factory: Any, **kwargs: Any) -> dict[str, Any]:
    """MD-1's 70M outcome in a world (a retrodiction against an impossible expectation records it)."""
    world = make_world(tmp_path_factory.mktemp("probe"), **kwargs)
    runner = world.runner()
    assert runner.freeze() == 0 and runner.contract() == 0
    assert runner.retrodict() == 3
    record = world.state()["phases"]["retrodict"]["record"]["md1"]
    return {"layer": record["layer"], "read_set": tuple(record["read_set"]), "space": record["read"]["space"], "record": record, "world": kwargs}


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: Any) -> dict[str, Any]:
    return probe(tmp_path_factory)


def passing_world(root: Path, outcome: dict[str, Any], **kwargs: Any) -> World:
    expected = {"layer": outcome["layer"], "read_set": outcome["read_set"]}
    lock_011 = {"test_space": outcome["space"], "test_layer": outcome["layer"], "test_read_set": list(outcome["read_set"])}
    return make_world(root, expected=expected, lock_011=lock_011, **{**outcome.get("world", {}), **kwargs})


def through(world: World, last: str) -> Any:
    """Run the phases in order up to ``last``, each expected to succeed."""
    runner = world.runner()
    for phase in ("freeze", "contract", "retrodict", "discover", "calibrate", "lock", "stage1", "confirm", "report"):
        code = getattr(runner, phase)()
        assert code == 0, (phase, code, world.messages[-3:])
        if phase == last:
            return runner
    return runner


# ---------------------------------------------------------------------------
# The world and the production guards.


def test_production_refuses_a_test_world(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    with pytest.raises(rt.PhaseError, match="real repository"):
        run.Runner(config=world.config)
    with pytest.raises(rt.PhaseError, match="inputs_loader"):
        run.Runner(inputs_loader=world.inputs)
    with pytest.raises(rt.PhaseError, match="freeze_builder"):
        run.Runner(freeze_builder=world.freeze_builder)
    assert run.Runner().production


def test_the_probe_world_has_a_plural_shift_and_a_read(outcome: dict[str, Any]) -> None:
    record = outcome["record"]
    assert record["behavior"]["count"] >= N_D - 2  # the oriented nouns make most frames non-weak
    assert record["found"] and len(outcome["read_set"]) >= 1


# ---------------------------------------------------------------------------
# The full pipeline on both models.


def test_every_phase_runs_once_end_to_end(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "report")
    state = world.state()
    for phase in ("contract", "retrodict", "discover", "calibrate", "lock", "stage1", "confirm", "report"):
        assert phase in state["phases"], phase
    for name in ("confirmation-v1.json", "contract-v1.json", "md1-record.json", "discovery-160m.json", "calibration-p70.json",
                 "calibration-p160.json", "preregistration-lock.json", "preregistration.md", "stage1-table.json", "report.md"):
        assert world.file(name).exists(), name
    verdict = state["phases"]["confirm"]["verdict"]
    assert verdict["verdict"].startswith(("MD1_", "NOT_INTERPRETABLE", "BEHAVIOR_")) and "scope" in verdict
    results = state["phases"]["confirm"]["results"]
    assert set(results) == {"p70", "p160"} and "PC" in results["p70"]["score"]["label"]
    for tag in ("p70", "p160"):
        accounting = results[tag]["accounting"]
        assert accounting["planned"] == accounting["executed"] + len(accounting["void"])
    # Every ledger key is unique per ledger; stage 2's keys never repeat stage 1's.
    ledgers = state["ledgers"]
    s1 = {key for name, keys in ledgers.items() if name.startswith("stage1|") for key in keys}
    s2 = {key for name, keys in ledgers.items() if name.startswith("confirm|") for key in keys}
    assert s1 and s2 and not s1 & s2
    # The discovery path digests bind the MD-1 record and the discovery record.
    md1_record = json.loads(world.file("md1-record.json").read_text())
    discovery = json.loads(world.file("discovery-160m.json").read_text())
    assert md1_record["discovery_path"] == discovery["discovery_path"] == runner.discovery_digests()
    assert {"run.Runner._md1", "run.Runner._md1_analysis", "run.Runner._executor", "run.Runner.write_ledger", "run.round0_sites",
            "rt.arm_edit", "rt.pair_geometry", "rt.g2_values_102"} <= set(md1_record["discovery_path"])
    # G0 for the integrity review: the discovery's numbers recompute from its saved measurements and the weights alone.
    saved = torch.load(world.root / discovery["md1"]["measurements"]["file"], weights_only=False)
    config = world.configs["p160"]
    nouns, scorable = runner.nouns_for(world.models["p160"], world.inputs(world.root, None))
    again, _ = runner._md1_analysis(saved, world.models["p160"], config=config, frames=d_frames(), nouns=nouns, scorable=scorable,
                                    thresholds=world.config.thresholds_for("p160"))
    assert pm.canonical_json(run.normalized({**again, "measurements": discovery["md1"]["measurements"]})) == pm.canonical_json(run.normalized(discovery["md1"]))
    assert md1_record["attempts"][0]["outcome"] == "passed" and json.loads(world.file("retrodiction-a1.json").read_text())["outcome"] == "passed"
    assert json.loads(world.file("confirm-result.json").read_text())["verdict"] == verdict
    # The report recomputes every label (G6) and may re-render.
    assert runner.report() == 0


# ---------------------------------------------------------------------------
# Refusals, repeat rules, stops and incidents.


def _write(path: Path, text: str = "an AI review (test world)\n") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def _rewrite(path: Path, change: Any) -> dict[str, Any]:
    """Edit a committed phase file in a test world, re-digesting it; returns the original."""
    original = json.loads(path.read_text(encoding="utf-8"))
    payload = change(json.loads(json.dumps(original)))
    payload["content_sha256"] = rc.content_digest(payload)
    path.write_text(pm.canonical_json(payload) + "\n", encoding="utf-8")
    return original


def test_every_phase_refuses_out_of_order_and_runs_once(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = world.runner()
    with pytest.raises(rt.PhaseError, match="confirmation-v1.json must be committed"):
        runner.contract()
    assert runner.freeze() == 0
    with pytest.raises(rt.PhaseError, match="never overwrites"):
        runner.freeze()
    with pytest.raises(rt.PhaseError, match="contract-v1.json must be committed"):
        runner.retrodict()
    assert runner.contract() == 0
    with pytest.raises(rt.PhaseError, match="contract stands"):
        runner.contract()
    with pytest.raises(rt.PhaseError, match="md1-record.json must be committed"):
        runner.discover()
    assert runner.retrodict() == 0
    with pytest.raises(rt.PhaseError, match="exactly one"):
        runner.retrodict()  # after a pass, only a reviewed defect fix may re-run it (design §4.4)
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "review.md")).relative_to(tmp_path))
    with pytest.raises(rt.PhaseError, match="committed after the last attempt"):
        runner.retrodict(defect_review=review)  # a review from before the attempt it would clear (re-check of 7984872, NOTE-B)
    world.commit_change(review)  # not scientific
    with pytest.raises(rt.PhaseError, match="follows a recorded RETRODICTION_FAILED"):
        runner.retrodict(revision_review=review)
    with pytest.raises(rt.PhaseError, match="code fix"):
        runner.retrodict(defect_review=review)
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(rt.PhaseError, match="scientific paths changed"):
        runner.discover()
    world.history.pop()
    world.dirty = ["experiments/102-blind-read-discovery-transfer/run.py"]
    with pytest.raises(rt.PhaseError, match="uncommitted"):
        runner.discover()
    world.dirty = []
    world.commit_change("docs/notes.md", f"{rt.EXPERIMENT_DIR}/README.md")  # not scientific
    assert runner.discover() == 0
    with pytest.raises(rt.PhaseError, match="never re-run"):
        runner.discover()
    with pytest.raises(rt.PhaseError, match="once discover"):
        runner.contract()
    with pytest.raises(rt.PhaseError, match="preregistration-lock.json must be committed"):
        runner.stage1()
    assert runner.calibrate() == 0
    with pytest.raises(rt.PhaseError, match="no model to calibrate"):
        runner.calibrate()
    assert runner.lock() == 0
    with pytest.raises(rt.PhaseError, match="never rewritten"):
        runner.lock()
    with pytest.raises(rt.PhaseError, match="once the lock"):
        runner.calibrate()
    with pytest.raises(rt.PhaseError, match="stage1-table.json must be committed"):
        runner.confirm()
    assert runner.stage1() == 0
    with pytest.raises(rt.PhaseError, match="runs once"):
        runner.stage1()
    assert runner.confirm() == 0
    with pytest.raises(rt.PhaseError, match="runs once"):
        runner.confirm()
    assert run.main(["confirm"], runner=runner) == 1  # a refusal exits 1 through the command line


def test_a_failed_retrodiction_writes_nothing_and_follows_the_repeat_rules(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = make_world(tmp_path)  # an expectation MD-1 cannot meet
    runner = world.runner()
    assert runner.freeze() == 0 and runner.contract() == 0
    assert runner.retrodict() == 3 and not world.file("md1-record.json").exists()
    review = _write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "review.md")
    relative = str(Path(review).relative_to(tmp_path))
    with pytest.raises(rt.PhaseError, match="exactly one"):
        runner.retrodict()
    world.commit_change(relative)  # each re-run's review is committed after the attempt it follows (re-check of 7984872, NOTE-B)
    with pytest.raises(rt.PhaseError, match="code fix"):
        runner.retrodict(defect_review=relative)
    world.commit_change("src/neural_decompiler/read_discovery.py")
    assert runner.retrodict(defect_review=relative) == 3
    with pytest.raises(rt.PhaseError, match="committed after the last attempt"):
        runner.retrodict(revision_review=relative)
    world.commit_change(relative)
    with pytest.raises(rt.PhaseError, match="MD-1 v2"):
        runner.retrodict(revision_review=relative)
    monkeypatch.setattr(md1, "VERSION", "MD-1 v2")
    world.commit_change("src/neural_decompiler/read_discovery.py")
    with pytest.raises(rt.PhaseError, match="version or thresholds"):
        runner.retrodict(defect_review=relative)  # a changed rule is a revision, never a defect fix
    assert runner.retrodict(revision_review=relative) == 3
    world.commit_change(relative)
    with pytest.raises(rt.PhaseError, match="once"):
        runner.retrodict(revision_review=relative)
    attempts = world.state()["phases"]["retrodict"]["attempts"]
    assert [attempt["kind"] for attempt in attempts] == ["first", "defect", "revision"]
    assert [json.loads(world.file(f"retrodiction-a{n}.json").read_text())["outcome"] for n in (1, 2, 3)] == ["RETRODICTION_FAILED"] * 3
    assert all(attempt["outcome"] == "RETRODICTION_FAILED" for attempt in attempts)
    assert {name.split("|")[2] for name in world.state()["ledgers"] if name.startswith("retrodict|")} == {"a1", "a2", "a3"}


def test_a_discover_incident_leaves_the_70m_battery(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = world.runner()
    for phase in ("freeze", "contract", "retrodict"):
        assert getattr(runner, phase)() == 0
    world.fail_after["p160"] = 40  # in round 1, after its ledger
    assert runner.discover() == 2
    record = json.loads(world.file("discovery-160m.json").read_text())
    assert record["status"] == "incident" and record["verdict"] == "NOT_INTERPRETABLE" and record["ledgers"]
    del world.fail_after["p160"]
    with pytest.raises(rt.PhaseError, match="never re-run"):
        runner.discover()
    loads_before = len(world.loads)
    for phase in ("calibrate", "lock", "stage1", "confirm", "report"):
        assert getattr(runner, phase)() == 0, phase
    assert "p160" not in world.loads[loads_before:]
    assert not world.file("calibration-p160.json").exists()
    state = world.state()
    assert set(state["phases"]["confirm"]["results"]) == {"p70"}
    assert state["phases"]["confirm"]["verdict"]["verdict"] == "NOT_INTERPRETABLE"


def test_a_discovery_stop_ends_the_160m_part(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome, thresholds_160m={**PERMISSIVE, "joint_d1": 100.0})
    through(world, "report")
    record = json.loads(world.file("discovery-160m.json").read_text())
    assert record["status"] == "stop" and record["stop"] == md1.STOP_NO_COMPACT_READ
    verdict = world.state()["phases"]["confirm"]["verdict"]
    assert verdict["verdict"] == "MD1_DISCOVERY_STOPPED_NO_COMPACT_READ" and "appended" not in verdict
    assert not world.file("calibration-p160.json").exists()


def sabotaged_weights(world: World, tag: str = "p160") -> Any:
    """A test world's stand-in for a code defect on a gate's path: one model's attention output bias is misread, so G3
    fails on every arm of that model (no committed file is touched; the fix is the default loader at a new commit)."""
    def loader(model: Any) -> Any:
        weights = pm.Weights.from_model(model)
        if model is world.models[tag]:
            return replace(weights, attn_b_O=tuple(bias + 1.0 for bias in weights.attn_b_O))
        return weights
    return loader


def test_a_calibration_gate_stop_is_terminal_by_default(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    through(world, "discover")
    runner = world.runner(weights_loader=sabotaged_weights(world))
    assert runner.calibrate() == 3
    record = json.loads(world.file("calibration-p160.json").read_text())
    assert record["status"] == "stopped" and record["stop"]["trigger"] == "GATE_G3" and record["stop"]["clearable"]
    assert record["label"]["PRIMARY"] == "CALIBRATION_STOPPED_GATE_G3" and "directions" not in record
    assert json.loads(world.file("calibration-p70.json").read_text())["status"] == "calibrated"
    with pytest.raises(rt.PhaseError, match="no model to calibrate"):
        runner.calibrate()
    for phase in ("lock", "stage1", "confirm", "report"):
        assert getattr(runner, phase)() == 0, phase
    lock = json.loads(world.file("preregistration-lock.json").read_text())
    assert set(lock["models"]) == {"p70"} and lock["stopped"]["p160"]["trigger"] == "GATE_G3"
    verdict = world.state()["phases"]["confirm"]["verdict"]
    assert verdict["verdict"] == "CALIBRATION_STOPPED_160M_GATE_G3" and "appended" not in verdict


def test_a_reviewed_fix_clears_a_gate_stop_only_outside_the_discovery_path(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    assert world.runner(weights_loader=sabotaged_weights(world)).calibrate() == 3
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "fix-review.md")).relative_to(tmp_path))
    with pytest.raises(rt.PhaseError, match="code fix"):
        runner.calibrate(fix_review=review)
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(rt.PhaseError, match="committed after what it clears"):
        runner.calibrate(fix_review=review)  # a review written before the stop (re-check of 7984872, NOTE-B)
    world.commit_change(review)
    monkeypatch.setattr(rt, "DISCOVERY_PATH", (*rt.DISCOVERY_PATH, "nan_min"))  # as if the fix changed a discovery-path function
    with pytest.raises(rt.PhaseError, match="discovery path"):
        runner.calibrate(fix_review=review)
    monkeypatch.undo()
    assert runner.calibrate(fix_review=review) == 0
    assert json.loads(world.file("calibration-p160-r2.json").read_text())["status"] == "calibrated"
    assert json.loads(world.file("calibration-p160.json").read_text())["status"] == "stopped"  # the record stays
    assert json.loads(world.file("calibration-p70-r2.json").read_text())["rerun"] == "fix"  # O8: every model re-runs at the fix's commit
    assert runner.lock() == 0  # the fix's commit binds every record (review 2 S4, review 3 S2: no deadlock)
    lock = json.loads(world.file("preregistration-lock.json").read_text())
    assert lock["models"]["p160"]["calibration_file"] == "calibration-p160-r2.json" and not lock["stopped"]
    assert lock["models"]["p70"]["calibration_file"] == "calibration-p70-r2.json"


def test_a_calibrate_incident_follows_101s_rerun_rule(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    world.fail_after["p70"] = 60  # inside the arms round
    assert runner.calibrate() == 2
    del world.fail_after["p70"]
    with pytest.raises(rt.PhaseError, match="101's rule"):
        runner.calibrate()
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(rt.PhaseError, match="101's rule"):
        runner.calibrate()
    world.history.pop()
    world.commit_change("docs/environment.md")
    assert runner.calibrate() == 0
    models = world.state()["phases"]["calibrate"]["models"]
    assert models["p70"]["revision"] == 2 and models["p70"]["file"] == "calibration-p70-r2.json" and models["p160"]["revision"] == 1


def test_the_barrier_refuses_a_spent_stage_2_key_and_g6_is_an_incident(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "stage1")
    lock = json.loads(world.file("preregistration-lock.json").read_text())
    world.extra_executed = {"elsewhere": [lock["models"]["p70"]["manifests"]["S2"][0]]}
    with pytest.raises(rt.PhaseError, match="already executed"):
        runner.confirm()  # G7's isolation refuses before the barrier's own spent-key incident is reached
    world.extra_executed = {}

    def change(table: dict[str, Any]) -> dict[str, Any]:
        digests = table["models"]["p70"]["logits_digests"]
        digests[sorted(digests)[0]] = "0" * 64
        return table
    _rewrite(world.file("stage1-table.json"), change)
    assert runner.confirm() == 2
    assert "G6" in world.state()["phases"]["confirm"]["incidents"][0]["message"]


def test_the_report_recomputes_every_label(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "confirm")
    path = world.root / "outputs/experiment-102/confirm/p70.pt"
    saved = torch.load(path, weights_only=False)
    frame = next(iter(saved["measurements"]))
    saved["measurements"][frame]["NEC-READ@two"]["c_bar"] += 1.0
    torch.save(saved, path)
    assert runner.report() == 2
    assert "G6" in world.state()["phases"]["report"]["incidents"][0]["message"]


def test_a_contract_stop_writes_nothing(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    prompts = raw_prompts()
    prompts["l0-b"] = pm.Prompt(rt._raw_frame("l0-b", (500, 504, 502, 503, 505), "b"), 505, "raw")  # not one position apart
    runner = world.runner(raw_prompt_builder=lambda tokenizer: prompts)
    assert runner.freeze() == 0
    assert runner.contract() == 3 and not world.file("contract-v1.json").exists()
    assert world.state()["phases"]["contract"]["record"]["stops"] == ["L0_IDENTITY_FAILED"]


def test_the_executor_accounts_exactly_once_and_guards_by_token_sequence() -> None:
    model = make_model(3)
    config = rt.ModelConfig("p70", PYTHIA_70M, 3, 4, 16, 4)
    frame = d_frames()[0]
    nouns = rt.rd.NounSet.build(pm.Weights.from_model(model), make_nouns(), ())
    two = pm.Prompt(frame, rt.PLURAL[1], "two")
    ref = pm.Prompt(frame, rt.REF[1], "ref")
    guarded = pm.Prompt(c_frames()[0], rt.PLURAL[1], "two")
    keys = [cr.tagged_key(two, "PL@two"), cr.tagged_key(ref, "REF@two"), cr.tagged_key(guarded, "PL@two")]
    ex = run.Executor(model=model, config=config, keys=keys, forbidden={tuple(guarded.token_ids): "C test"}, nouns=nouns,
                      scorable=nouns.exposed_scorable)
    ex.arm(two, "PL@two")
    with pytest.raises(rt.IncidentError, match="twice"):
        ex.arm(two, "PL@two")
    with pytest.raises(rt.IncidentError, match="not in the round's ledger"):
        ex.arm(pm.Prompt(frame, rt.STRATUM[0][1], "three"), "PL@three")
    with pytest.raises(rt.IncidentError, match="G7"):
        ex.arm(guarded, "PL@two")
    with pytest.raises(rt.IncidentError, match="exact-once"):
        ex.finish()


# ---------------------------------------------------------------------------
# The edge worlds: L* the first layer, L* the last layer, and k = 2.


@pytest.fixture(scope="module")
def edges(tmp_path_factory: Any) -> dict[str, dict[str, Any]]:
    return {"first": probe(tmp_path_factory, seeds=(4, 5)), "last": probe(tmp_path_factory, seeds=(5, 6)),
            "k2": probe(tmp_path_factory, thresholds={**PERMISSIVE, "joint_d1": 0.35}, thresholds_160m=dict(PERMISSIVE))}


def _schedule_tags(world: World, tag: str) -> set[str]:
    return {entry["tag"] for entry in json.loads(world.file(f"calibration-{tag}.json").read_text())["schedule"]}


def test_a_first_layer_read_has_no_upstream_arm(tmp_path: Path, edges: dict[str, Any]) -> None:
    assert edges["first"]["layer"] == 0
    world = passing_world(tmp_path, edges["first"])
    through(world, "report")
    tags = _schedule_tags(world, "p70")
    assert "NEC-UP@two" not in tags and "NEC-SITE@two" in tags


def test_a_last_layer_read_has_no_layer_control_and_edits_the_final_residual(tmp_path: Path, edges: dict[str, Any]) -> None:
    """This world's 160M also overshoots on D (‖off_c‖ < s in more than 6 frames): a terminal stop no fix may clear."""
    assert edges["last"]["layer"] == 2
    world = passing_world(tmp_path, edges["last"])
    runner = through(world, "discover")
    assert runner.calibrate() == 3
    stop = json.loads(world.file("calibration-p160.json").read_text())["stop"]
    assert stop["trigger"] == "OVERSHOOT" and not stop["clearable"]
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "fix-review.md")).relative_to(tmp_path))
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(rt.PhaseError, match="clears a gate stop or an incident"):
        runner.calibrate(fix_review=review)
    world.history.pop()
    for phase in ("lock", "stage1", "confirm", "report"):
        assert getattr(runner, phase)() == 0, phase
    assert world.state()["phases"]["confirm"]["verdict"]["verdict"] == "CALIBRATION_STOPPED_160M_OVERSHOOT"
    tags = _schedule_tags(world, "p70")
    assert not {"NEC-SITE@two", "SUF-SITE@two"} & tags and {"NEC-WPT@two", "NEC-UP@two"} <= tags
    saved = torch.load(world.root / "outputs/experiment-102/confirm/p70.pt", weights_only=False)
    assert all(entry["NEC-WPT@two"]["g3"] is None for entry in saved["measurements"].values())  # no block follows the last layer


def test_a_two_head_read_runs_the_k_2_battery(tmp_path: Path, edges: dict[str, Any]) -> None:
    assert len(edges["k2"]["read_set"]) == 2
    world = passing_world(tmp_path, edges["k2"])
    through(world, "report")
    record = json.loads(world.file("calibration-p70.json").read_text())
    classes = {entry["tag"]: entry["class"] for entry in record["schedule"]}
    assert classes["NEC-MD@two"] == "secondary" and classes["NEC-DX@two"] == "qualifier" and "NEC-L25@two" not in classes
    assert record["calibration"] is None and record["reads"]["k"] == 2
    score = world.state()["phases"]["confirm"]["results"]["p70"]["score"]
    assert score["label"]["PS"] in ("NOT_TESTED_MULTI_HEAD", "NOT_REACHED") and score["per_item"]["third_criterion"] == "not tested"


def test_an_interruption_after_a_ledger_is_an_incident(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    world.fail_after["p160"], world.interrupt = 5, True  # an interrupt in round 0, after its ledger
    assert runner.discover() == 2
    assert json.loads(world.file("discovery-160m.json").read_text())["status"] == "incident"
    assert world.state()["phases"]["discover"]["incidents"][0]["type"] == "KeyboardInterrupt"


# ---------------------------------------------------------------------------
# The implementation reviews' fixes (implementation reviews 1–3, 2026-10-15).


def test_the_real_root_refuses_every_test_knob() -> None:
    for knob in ({"model_loader": lambda spec: None}, {"changed_paths": lambda commit: []}, {"uncommitted": lambda: []}, {"head": lambda: "x"},
                 {"tracked": lambda path: True}, {"versions": lambda: {}}):
        with pytest.raises(rt.PhaseError, match="real repository"):
            run.Runner(**knob)


def test_a_missing_state_never_restarts_a_phase_and_c_is_never_replaced(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "calibrate")
    state_path = world.root / "outputs/experiment-102/results.json"
    saved_state = state_path.read_bytes()
    state_path.unlink()
    for phase in ("discover", "calibrate", "lock", "retrodict"):
        with pytest.raises(rt.PhaseError, match="results state is missing"):
            getattr(runner, phase)()
    state_path.write_bytes(saved_state)
    confirmation = world.file("confirmation-v1.json")
    frozen = confirmation.read_bytes()
    confirmation.unlink()
    with pytest.raises(rt.PhaseError, match="never replaced after the freeze"):
        runner.freeze()
    confirmation.write_bytes(frozen.replace(b'"text_template":"c 1', b'"text_template":"x 1'))
    with pytest.raises(rt.PhaseError):
        runner.lock()  # another C: its digest no longer verifies, or it is not the file the freeze wrote
    confirmation.write_bytes(frozen)
    assert runner.lock() == 0


def test_a_defect_found_after_a_passing_retrodiction_reruns_it_before_discover(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "defect-review.md")).relative_to(tmp_path))
    world.commit_change("experiments/102-blind-read-discovery-transfer/run.py", review)
    assert runner.retrodict(defect_review=review) == 0
    record = json.loads(world.file("md1-record.json").read_text())
    assert [attempt["kind"] for attempt in record["attempts"]] == ["first", "defect"] and record["retrodiction"]["attempt"] == 2
    assert record["protocol_commit"] == world.head() and json.loads(world.file("retrodiction-a1.json").read_text())["outcome"] == "passed"
    with pytest.raises(rt.PhaseError, match="scientific paths changed since contract"):
        runner.discover()  # the binding table: the contract re-runs at the fixed code first (authorization 0)
    assert runner.contract() == 0
    assert runner.discover() == 0
    with pytest.raises(rt.PhaseError, match="once discover has started"):
        runner.retrodict(defect_review=review)


def test_voiding_is_per_arm_by_class_end_to_end(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "stage1")
    original = rt.g3_value
    targets = {"NEC-PC1@two", "NEC-READ@three", "NEC-DX@two"}

    def failing(run_: Any, plan: Any, weights: Any, *, n_heads: int) -> Any:
        return 1.0 if getattr(plan, "arm", None) is not None and plan.arm.tag in targets else original(run_, plan, weights, n_heads=n_heads)
    monkeypatch.setattr(rt, "g3_value", failing)
    assert runner.confirm() == 0
    score = world.state()["phases"]["confirm"]["results"]["p70"]["score"]
    assert score["voided"] == {"NEC-DX@two": "qualifier", "NEC-PC1@two": "secondary", "NEC-READ@three": "secondary"}
    assert score["label"]["PRIMARY"] != "NOT_INTERPRETABLE"  # a secondary arm (the stratum included) voids itself alone
    monkeypatch.undo()


def test_a_verdict_arm_failure_makes_the_label_not_interpretable(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "stage1")
    original = rt.g3_value
    monkeypatch.setattr(rt, "g3_value", lambda run_, plan, weights, *, n_heads: 1.0 if plan.arm.tag == "NEC-OFF@two" else original(run_, plan, weights, n_heads=n_heads))
    assert runner.confirm() == 0
    results = world.state()["phases"]["confirm"]["results"]
    assert results["p70"]["score"]["label"]["PRIMARY"] == "NOT_INTERPRETABLE" and results["p160"]["score"]["label"]["PRIMARY"] == "NOT_INTERPRETABLE"
    assert world.state()["phases"]["confirm"]["verdict"]["verdict"] == "NOT_INTERPRETABLE"


def test_a_g1_failure_before_stage_1s_ledger_is_an_incident(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "lock")
    monkeypatch.setattr(rt, "g1_space", lambda model, space, layer, read_set: {"weights_max_abs": 1.0, "orthonormality_max_abs": 0.0, "passes": False})
    assert runner.stage1() == 2
    assert world.state()["phases"]["stage1"]["incidents"][0]["message"].startswith("G1")
    assert list(world.root.joinpath(rt.EXPERIMENT_DIR).glob("incident-stage1-*.json"))
    monkeypatch.undo()
    with pytest.raises(rt.PhaseError, match="runs once"):
        runner.stage1()


@pytest.mark.parametrize("override, stop, verdict", [
    ({"behavior_min": 99}, md1.STOP_BEHAVIOR, "BEHAVIOR_ABSENT_160M"),
    ({"concentration_delta": 100.0}, md1.STOP_NOT_CONCENTRATED, "MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED"),
    ({"joint_d2": 100.0}, md1.STOP_NOT_REPLICATED, "MD1_DISCOVERY_STOPPED_NOT_REPLICATED"),
])
def test_every_discovery_stop_ends_the_160m_part(tmp_path: Path, outcome: dict[str, Any], override: dict[str, float], stop: str, verdict: str) -> None:
    world = passing_world(tmp_path, outcome, thresholds_160m={**PERMISSIVE, **override})
    through(world, "report")
    record = json.loads(world.file("discovery-160m.json").read_text())
    assert record["status"] == "stop" and record["stop"] == stop
    assert world.state()["phases"]["confirm"]["verdict"]["verdict"] == verdict
    assert "CALIBRATION" not in world.file("report.md").read_text() and verdict in world.file("report.md").read_text()


@pytest.mark.parametrize("patch, stop", [
    ("backward", "BACKWARD_FAILED"), ("parallel_block", "PARALLEL_BLOCK_IDENTITY"), ("g2_floor", "G2_FLOOR"),
])
def test_the_contract_stops_for_review_and_writes_nothing(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any, patch: str, stop: str) -> None:
    world = passing_world(tmp_path, outcome)
    runner = world.runner()
    assert runner.freeze() == 0
    if patch == "backward":
        def broken(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("no backward pass")
        monkeypatch.setattr(rt, "grad_at_sites", broken)
    else:
        monkeypatch.setitem(rt.CONTRACT_LIMITS, patch, -1.0)
    assert runner.contract() == 3 and not world.file("contract-v1.json").exists()
    assert stop in world.state()["phases"]["contract"]["record"]["stops"]


def test_more_refusals_160m_d_in_a_ledger_a_foreign_commit_and_a_shortfall(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    state_path = world.root / "outputs/experiment-102/results.json"
    state = run.rd.load_results_state(state_path)
    frame = d_frames()[0]
    state["ledgers"]["elsewhere|p160|x"] = [cr.tagged_key(pm.Prompt(frame, rt.PLURAL[1], LABELS["two"]), "PL@two")]
    runner.write_state(state)
    with pytest.raises(rt.PhaseError, match="160M D prompt is already"):
        runner.discover()
    del state["ledgers"]["elsewhere|p160|x"]
    runner.write_state(state)
    history = list(world.history)
    world.history[:] = [("unrelated", ())]
    with pytest.raises(rt.PhaseError, match="not an ancestor"):
        runner.discover()
    world.history[:] = history
    shortfall = make_world(tmp_path / "shortfall")

    def builder(*args: Any, **kwargs: Any) -> Any:
        raise rt.FreezeShortfall("30 selectable frames of the 36 C needs")
    assert shortfall.runner(freeze_builder=builder).freeze() == 3 and not shortfall.file("confirmation-v1.json").exists()


def test_a_report_incident_is_kept_and_rendered(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "confirm")
    path = world.root / "outputs/experiment-102/confirm/p70.pt"
    original = path.read_bytes()
    saved = torch.load(path, weights_only=False)
    frame = next(iter(saved["measurements"]))
    saved["measurements"][frame]["NEC-READ@two"]["c_bar"] += 1.0
    torch.save(saved, path)
    assert runner.report() == 2
    path.write_bytes(original)
    assert runner.report() == 0
    report = world.file("report.md").read_text()
    assert "## Incidents" in report and "G6" in report and world.state()["phases"]["report"]["incidents"]


# ---------------------------------------------------------------------------
# The re-reviews' fixes (2026-10-16).


def test_an_equal_copy_of_the_production_configuration_is_refused_at_the_real_root() -> None:
    with pytest.raises(rt.PhaseError, match="configuration"):
        run.Runner(config=replace(run.PRODUCTION))


def test_a_fix_beside_a_terminal_stop_still_reaches_the_lock(tmp_path: Path, edges: dict[str, Any]) -> None:
    """Re-reviews A and B: 160M stops terminally (OVERSHOOT), 70M on a gate; the fix re-runs 70M alone, and the lock binds
    160M's stopped record by its digest."""
    world = passing_world(tmp_path, edges["last"])
    runner = through(world, "discover")
    assert world.runner(weights_loader=sabotaged_weights(world, "p70")).calibrate() == 3
    models = world.state()["phases"]["calibrate"]["models"]
    assert models["p70"]["clearable"] and not models["p160"]["clearable"]
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "fix-review.md")).relative_to(tmp_path))
    world.commit_change("src/neural_decompiler/read_transfer.py", review)
    assert runner.calibrate(fix_review=review) == 0
    assert world.state()["phases"]["calibrate"]["models"]["p160"]["revision"] == 1  # the terminal stop is not re-run
    assert runner.lock() == 0
    lock = json.loads(world.file("preregistration-lock.json").read_text())
    assert set(lock["models"]) == {"p70"} and lock["stopped"]["p160"]["file"] == "calibration-p160.json"
    for phase in ("stage1", "confirm", "report"):
        assert getattr(runner, phase)() == 0, phase
    assert world.state()["phases"]["confirm"]["verdict"]["verdict"] == "CALIBRATION_STOPPED_160M_OVERSHOOT"


def test_the_fix_path_calibrates_a_model_without_a_record_and_cannot_be_narrowed(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """Re-review B, NEW-1: a code-caused 70M incident before 160M ran; the reviewed fix calibrates both."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    world.fail_after["p70"] = 60
    assert runner.calibrate() == 2
    del world.fail_after["p70"]
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "fix-review.md")).relative_to(tmp_path))
    world.commit_change("src/neural_decompiler/read_transfer.py", review)
    with pytest.raises(rt.PhaseError, match="may not narrow"):
        runner.calibrate(models=["p70"], fix_review=review)
    assert runner.calibrate(fix_review=review) == 0
    models = world.state()["phases"]["calibrate"]["models"]
    assert models["p70"]["kind"] == models["p160"]["kind"] == "fix" and models["p160"]["revision"] == 1
    assert runner.lock() == 0


def test_a_killed_discovery_becomes_an_incident_and_the_70m_path_continues(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """Re-review B, NOTE b: a run that dies after its marker and a ledger is recorded as an incident at the next call."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    state = run.rd.load_results_state(world.root / "outputs/experiment-102/results.json")
    base = {"md1_record_sha256": rc.file_sha256(world.file("md1-record.json")), "contract_sha256": rc.file_sha256(world.file("contract-v1.json")),
            "discovery_path": runner.discovery_digests(), "protocol_commit": world.head(),
            "confirmation_sha256": rc.file_sha256(world.file("confirmation-v1.json"))}
    state["phases"]["discover"] = {"status": "running", "commit": world.head(), "running": {"commit": world.head(), "base": base, "at": "then"}}
    state["ledgers"]["discover|p160|R0"] = [cr.tagged_key(pm.Prompt(d_frames()[0], rt.REF[1], "ref"), md1.tag("R0", "PLAIN", "ref", "-"))]
    runner.write_state(state)  # as a SIGKILL would leave it
    with pytest.raises(rt.PhaseError, match="never re-run"):
        runner.discover()
    record = json.loads(world.file("discovery-160m.json").read_text())
    assert record["status"] == "incident" and world.state()["phases"]["discover"]["incidents"][0]["interrupted"]
    assert record["protocol_commit"] == base["protocol_commit"] and record["md1_record_sha256"] == base["md1_record_sha256"]
    for phase in ("calibrate", "lock", "stage1", "confirm", "report"):
        assert getattr(runner, phase)() == 0, phase
    assert world.state()["phases"]["confirm"]["verdict"]["verdict"] == "NOT_INTERPRETABLE"


def test_verify_re_derives_both_records_without_a_forward_pass(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    assert runner.verify(record="discovery") == 0 and runner.verify(record="md1") == 0
    assert run.main(["verify", "--record", "md1"], runner=runner) == 0
    monkeypatch.setattr(run.Runner, "_md1_analysis", lambda self, *args, **kwargs: None)
    with pytest.raises(rt.PhaseError, match="discovery path's code differs"):
        runner.verify(record="discovery")  # a changed discovery function is a refusal, before any re-derivation
    monkeypatch.undo()
    # A saved file that does not reproduce its record (its digest re-pointed, as a tampering would) is a G0 incident.
    discovery = json.loads(world.file("discovery-160m.json").read_text())
    path = world.root / discovery["md1"]["measurements"]["file"]
    saved = torch.load(path, weights_only=False)
    frame = next(iter(saved["contrasts"]))
    tag = next(tag for tag in saved["contrasts"][frame] if "|R1|HEAD|" in tag)
    saved["contrasts"][frame][tag] = saved["contrasts"][frame][tag] + 0.5
    torch.save(saved, path)

    def repoint(payload: dict[str, Any]) -> dict[str, Any]:
        payload["md1"]["measurements"]["sha256"] = rc.file_sha256(path)
        return payload
    _rewrite(world.file("discovery-160m.json"), repoint)
    assert runner.verify(record="discovery") == 2
    assert "G0" in world.state()["phases"]["verify"]["incidents"][0]["message"]


def test_voids_replayed_in_calibration_stay_voids(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """Re-review A, NOTE A: DX-FP without a root is a void with no trigger; a failed landing of NEC-READ voids it and its
    HEAD arm with G2 failures (a clearable gate stop), never a non-finite stop or a KeyError."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    monkeypatch.setattr(rt, "footprint_length", lambda *args, **kwargs: None)
    original = rt.run_arm

    def landing(model: Any, prompt: Any, tag: str, **kwargs: Any) -> Any:
        if tag == "NEC-READ@two" and model is world.models["p160"]:
            raise pm.IncidentError("inexact replacement (a test world's landing failure)")
        return original(model, prompt, tag, **kwargs)
    monkeypatch.setattr(rt, "run_arm", landing)
    assert runner.calibrate() == 3
    p70 = json.loads(world.file("calibration-p70.json").read_text())
    p160 = json.loads(world.file("calibration-p160.json").read_text())
    assert p70["status"] == "calibrated" and not p70["triggers"] and any("NEC-DX-FP@two" in voids for voids in p70["voids"].values())
    assert p160["stop"]["trigger"] == "GATE_G2" and p160["stop"]["clearable"]
    assert {"NEC-READ@two", "HEAD-NEC@two"} <= set(p160["gate_failures"])


def test_the_reported_outputs_and_the_stage_1_table(tmp_path: Path, outcome: dict[str, Any], edges: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    through(world, "report")
    table = json.loads(world.file("stage1-table.json").read_text())
    assert all(row["rho"] == 1.0 for name in ("NEC-READ", "SUF-READ") for row in table["models"]["p70"]["pt"][name])
    reported = world.state()["phases"]["confirm"]["results"]["p70"]["score"]["reported"]
    assert {"naive", "routes_and_shares", "ps_secondary", "h_against_bread", "stratum", "baselines_B_u", "medians"} <= set(reported)
    assert all({"head"} <= set(entry) for entry in reported["naive"].values())
    assert "median_rho_at_read" in reported["routes_and_shares"]["NEC-UP"]
    assert all("signed_medians" in entry for entry in reported["ps_secondary"].values())
    k2 = edges["k2"]["record"]["read"]
    assert k2["read_set"] == sorted(k2["read_set"], key=md1.label_parts) and set(k2["ranking"]) == set(k2["read_set"])


def test_more_refusals_runtime_lock_changes_and_unclean_files(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    world.runtime_reference = {"runtime": {}, "versions": {"torch": "0.0"}}
    runner = world.runner()
    with pytest.raises(rt.PhaseError, match="runtime|versions"):
        runner.freeze()
    world.runtime_reference = None
    runner = through(world, "lock")
    world.unclean = {"preregistration-lock.json"}
    with pytest.raises(rt.PhaseError, match="must be committed"):
        runner.stage1()
    world.unclean = set()
    prereg = world.file("preregistration.md")
    rendered = prereg.read_text()
    prereg.write_text(rendered + "\nan edit\n")
    with pytest.raises(rt.PhaseError, match="rendering"):
        runner.stage1()
    prereg.write_text(rendered)
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(rt.PhaseError, match="scientific paths changed since preregistration-lock.json"):
        runner.stage1()
    world.history.pop()
    monkeypatch.setattr(rt, "g1_space", lambda model, space, layer, read_set: {"weights_max_abs": 1.0, "orthonormality_max_abs": 0.0, "passes": False})
    assert runner.stage1() == 2
    monkeypatch.undo()
    assert runner.report() == 0 and "No stage-2 result exists" in world.file("report.md").read_text()


def test_a_g1_failure_in_calibration_is_an_incident(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    monkeypatch.setattr(rt, "g1_space", lambda model, space, layer, read_set: {"weights_max_abs": 1.0, "orthonormality_max_abs": 0.0, "passes": False})
    assert runner.calibrate() == 2
    assert world.state()["phases"]["calibrate"]["incidents"][0]["message"].startswith("G1")


# ---------------------------------------------------------------------------
# The final re-check's fixes (2026-10-16).


def _runner_copy(edit: Any, name: str, folder: Path) -> Any:
    """A copy of the runner with one edit, loaded from its own file (so its sources are readable)."""
    source = (ROOT / "experiments/102-blind-read-discovery-transfer/run.py").read_text(encoding="utf-8")
    changed = edit(source)
    assert changed != source
    path = folder / f"{name}.py"
    path.write_text(changed, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_discovery_closure_pins_the_discovery_functions_only(tmp_path: Path) -> None:
    """Final re-check, SHOULD-1: a calibration-only edit leaves the digests unchanged; an edit to MD-1's analysis does not;
    neither the runner class whole nor a path-valued constant is pinned."""
    world = make_world(tmp_path)
    digests = world.runner().discovery_digests()
    assert "run.Runner" not in digests and "run.ROOT" not in digests and "rt._FROZEN_MODULES" not in digests
    assert {"run.Runner._md1", "run.Runner.retrodict", "run.Runner.nouns_for", "run.Inputs"} <= set(digests) and len(digests) < 120
    assert {"run.load_production_inputs", "run.Runner.inputs", "run.Runner.load"} <= set(digests)  # re-check of 7984872, NOTE-A
    assert {"rt.verify_snapshot", "rt.SNAPSHOT_SHA256"} <= set(digests)  # re-check of a19a00f, NOTE-3
    assert not any(name.startswith(("run._git", "run.Runner.tracked", "run.Runner.head")) for name in digests)  # field defaults are not walked

    def digests_of(module: Any) -> dict[str, str]:
        return module.Runner.discovery_digests(module.Runner.__new__(module.Runner))
    calibration_edit = _runner_copy(lambda text: text.replace('"""One model\'s calibration on D', '"""(edited) One model\'s calibration on D', 1),
                                    "experiment_102_runner_copy_a", tmp_path)
    md1_edit = _runner_copy(lambda text: text.replace('"""Every MD-1 number from the saved measurements',
                                                      '"""(edited) Every MD-1 number from the saved measurements', 1), "experiment_102_runner_copy_b", tmp_path)
    base = digests_of(run)
    assert digests_of(calibration_edit) == base  # a calibration fix passes the discovery-path check
    changed = digests_of(md1_edit)
    assert changed["run.Runner._md1_analysis"] != base["run.Runner._md1_analysis"]


def test_an_incident_inside_a_fix_run_keeps_the_fix_pending(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """Final re-check, SHOULD-2 (N1a, N1c): a fix run is atomic; until every model it covers has a record, the lock refuses
    and only another reviewed fix run may continue, re-running every model that is not terminal."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    assert world.runner(weights_loader=sabotaged_weights(world, "p70")).calibrate() == 3  # 70M gate stop, 160M calibrated
    review = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "fix-review.md")).relative_to(tmp_path))
    world.commit_change("src/neural_decompiler/read_transfer.py", review)
    world.fail_after["p70"] = 60
    assert runner.calibrate(fix_review=review) == 2  # the fix run's first model has an incident
    del world.fail_after["p70"]
    assert world.state()["phases"]["calibrate"]["fix_pending"]
    with pytest.raises(rt.PhaseError, match="did not complete"):
        runner.lock()
    with pytest.raises(rt.PhaseError, match="did not complete"):
        runner.calibrate()  # 101's rule alone would leave 160M's record from before the fix
    # Re-check of 7984872, NOTE-B: the same review continues only on its own code, after an incident at a new commit.
    with pytest.raises(rt.PhaseError, match="new commit"):
        runner.calibrate(fix_review=review)
    world.commit_change("experiments/102-blind-read-discovery-transfer/run.py")
    with pytest.raises(rt.PhaseError, match="further fix"):
        runner.calibrate(fix_review=review)  # a further code change under the same review
    other = str(Path(_write(tmp_path / rt.EXPERIMENT_DIR / "evidence" / "fix-review-2.md")).relative_to(tmp_path))
    with pytest.raises(rt.PhaseError, match="committed after the pending fix"):
        runner.calibrate(fix_review=other)
    world.history.pop()
    world.commit_change(f"{rt.EXPERIMENT_DIR}/evidence/incident-notes.md")  # 101's rule: a new commit, nothing scientific
    assert runner.calibrate(fix_review=review) == 0
    models = world.state()["phases"]["calibrate"]["models"]
    assert models["p70"]["status"] == models["p160"]["status"] == "calibrated" and models["p160"]["revision"] == 2
    assert "fix_pending" not in world.state()["phases"]["calibrate"]
    assert runner.lock() == 0


def test_a_clearable_stop_is_bound_by_the_scientific_path_rule(tmp_path: Path, edges: dict[str, Any]) -> None:
    """Final re-check, SHOULD-2 (N1b): 160M's terminal stop is bound by its digest alone, but 70M's clearable gate stop from
    before a committed code change must be re-run under the fix; without a later change it stands, terminal by default."""
    world = passing_world(tmp_path, edges["last"])
    runner = through(world, "discover")
    assert world.runner(weights_loader=sabotaged_weights(world, "p70")).calibrate() == 3
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(rt.PhaseError, match="scientific paths changed since calibration-p70.json"):
        runner.lock()
    world.history.pop()
    with pytest.raises(rt.PhaseError, match="every model's calibration stopped"):
        runner.lock()
    assert runner.report() == 0 and "CALIBRATION_STOPPED_160M_OVERSHOOT" in world.file("report.md").read_text()


def test_interrupted_runs_are_withdrawn_before_a_ledger_and_restored_after_their_record(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """Final re-check, NOTE-1: a kill before any ledger is not an incident; a kill after the record is written restores it."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    state_path = world.root / "outputs/experiment-102/results.json"
    state = run.rd.load_results_state(state_path)
    state["phases"]["discover"] = {"status": "running", "commit": world.head(), "running": {"commit": world.head(), "at": "then"}}
    runner.write_state(state)  # killed before its first ledger
    assert runner.discover() == 0  # withdrawn, then run
    assert not world.state()["phases"]["discover"].get("incidents")
    state = run.rd.load_results_state(state_path)
    record = json.loads(world.file("discovery-160m.json").read_text())
    state["phases"]["discover"]["running"] = {"commit": record["protocol_commit"], "at": "then", "run": record["run"]}
    state["phases"]["discover"]["status"] = "running"
    runner.write_state(state)  # killed after the record was written, before the mark was cleared
    assert runner.calibrate() == 0
    assert world.state()["phases"]["discover"]["status"] == "result" and not world.state()["phases"]["discover"].get("incidents")


def test_verify_runs_before_the_record_is_committed_and_no_forward_refuses_model_calls(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    world.unclean = {"discovery-160m.json"}  # the integrity review precedes the user's commit
    assert runner.verify(record="discovery") == 0
    model = world.models["p70"]
    with run.no_forward(model), pytest.raises(rt.IncidentError, match="no-forward"):
        model(torch.tensor([[1, 2, 3]]))
    assert model(torch.tensor([[1, 2, 3]])).shape[-1] == 1300  # restored


def test_a_retrodiction_stop_is_recorded_with_its_label(tmp_path: Path) -> None:
    world = make_world(tmp_path, thresholds={**PERMISSIVE, "concentration_delta": 100.0})
    runner = world.runner()
    assert runner.freeze() == 0 and runner.contract() == 0
    assert runner.retrodict() == 3
    record = world.state()["phases"]["retrodict"]["record"]
    assert record["md1"]["stop"] == md1.STOP_NOT_CONCENTRATED and not record["retrodiction"]["passes"]
    assert json.loads(world.file("retrodiction-a1.json").read_text())["summary"]["stop"] == md1.STOP_NOT_CONCENTRATED


def test_a_manifest_that_is_not_the_lock_s_is_an_incident(tmp_path: Path, outcome: dict[str, Any]) -> None:
    world = passing_world(tmp_path, outcome)
    runner = through(world, "lock")

    def change(lock: dict[str, Any]) -> dict[str, Any]:
        lock["models"]["p70"]["manifests"]["S1"] = lock["models"]["p70"]["manifests"]["S1"][1:]
        return lock
    _rewrite(world.file("preregistration-lock.json"), change)
    world.file("preregistration.md").write_text(run.Runner.render_preregistration(json.loads(world.file("preregistration-lock.json").read_text())),
                                               encoding="utf-8")
    assert runner.stage1() == 2
    assert "S1 manifest" in world.state()["phases"]["stage1"]["incidents"][0]["message"]


# ---------------------------------------------------------------------------
# The re-check of 7984872's fixes (2026-10-16): crash safety, the loaders, continuations, verify.


def _mark_killed_retrodiction(world: World, runner: Any, attempt: int, run_id: str) -> dict[str, Any]:
    """A retrodiction attempt killed after its first ledger: its mark and ledger, as a SIGKILL would leave them."""
    state = run.rd.load_results_state(world.root / "outputs/experiment-102/results.json")
    info = {"attempt": attempt, "kind": "defect", "commit": world.head(), "version": md1.VERSION, "thresholds": dict(md1.THRESHOLDS),
            "review": "evidence/review.md", "runtime": {}}
    state["phases"]["retrodict"]["running"] = {**info, "at": "then", "run": run_id}
    state["ledgers"][f"retrodict|p70|a{attempt}|R0"] = [cr.tagged_key(pm.Prompt(d_frames()[0], rt.REF[1], "ref"), md1.tag("R0", "PLAIN", "ref", "-"))]
    runner.write_state(state)
    return info


def test_a_second_interrupt_while_recording_a_discover_incident_is_recovered(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """SHOULD-A (a): a Ctrl-C in round 0, then a second one while the handler writes the incident record. The mark stays
    (the state is written last), so the next call writes the incident record and the 70M-only path continues."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    world.fail_after["p160"], world.interrupt = 5, True

    def interrupted(self: Any, *args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(run.Runner, "_discovery_incident", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.discover()
    monkeypatch.undo()
    del world.fail_after["p160"]
    world.interrupt = False
    mark = world.state()["phases"]["discover"]["running"]
    assert not world.file("discovery-160m.json").exists() and not list(world.file(".").glob("incident-discover-*.json"))
    with pytest.raises(rt.PhaseError, match="never re-run"):
        runner.discover()  # the recovery writes the incident record first, then the refusal
    record = json.loads(world.file("discovery-160m.json").read_text())
    assert record["status"] == "incident" and record["run"] == mark["run"] and record["protocol_commit"] == mark["commit"]
    assert len(list(world.file(".").glob("incident-discover-*.json"))) == 1
    for phase in ("calibrate", "lock", "stage1", "confirm", "report"):
        assert getattr(runner, phase)() == 0, phase
    assert world.state()["phases"]["confirm"]["verdict"]["verdict"] == "NOT_INTERPRETABLE"


def test_records_are_atomic_and_a_damaged_record_is_never_trusted(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """SHOULD-A (b): a kill right after a (non-atomic) attempt write left a truncated file: recovery does not trust it, and
    records the run as an incident; a damaged committed record is a refusal (exit 1), never a traceback."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "contract")
    real = run.Runner.write_file

    def killed(self: Any, name: str, payload: dict[str, Any], *, filename: str | None = None) -> Path:
        path = real(self, name, payload, filename=filename)
        if name == "attempt":
            path.write_text(path.read_text(encoding="utf-8")[:100], encoding="utf-8")
            raise KeyboardInterrupt
        return path
    monkeypatch.setattr(run.Runner, "write_file", killed)
    with pytest.raises(KeyboardInterrupt):
        runner.retrodict()
    monkeypatch.undo()
    with pytest.raises(rt.PhaseError, match="exactly one"):
        runner.retrodict()  # recovered as an incident first; a re-run then needs a reviewed defect fix
    attempt = json.loads(world.file("retrodiction-a1.json").read_text())
    assert attempt["outcome"] == "incident" and attempt["content_sha256"] == rc.content_digest(attempt)
    assert world.state()["phases"]["retrodict"]["status"] == "incident"
    assert not list(world.file(".").glob(".*.part"))  # no temporary file is left behind
    world.file("contract-v1.json").write_text('{"truncated', encoding="utf-8")
    with pytest.raises(rt.PhaseError, match="not readable JSON"):
        runner.retrodict()
    assert run.main(["retrodict"], runner=runner) == 1


def test_a_restored_retrodiction_is_what_the_run_recorded(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """NOTE-C: a failure killed before the candidate's removal is restored as the failure (the removal completed); a pass
    killed before its MD-1 record is an incident; an incident killed before its state is restored with its own message."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    info = _mark_killed_retrodiction(world, runner, 2, "r2")
    runner.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "defect", **info, "outcome": "RETRODICTION_FAILED", "run": "r2"},
                      filename="retrodiction-a2.json")
    assert runner.report() == 0
    block = world.state()["phases"]["retrodict"]
    assert block["status"] == "failed" and block["attempts"][-1]["outcome"] == "RETRODICTION_FAILED" and not world.file("md1-record.json").exists()
    assert "running" not in block and not block.get("incidents")

    world2 = passing_world(tmp_path / "pass", outcome)
    runner2 = through(world2, "retrodict")
    info = _mark_killed_retrodiction(world2, runner2, 2, "r2")
    runner2.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "defect", **info, "outcome": "passed", "run": "r2"},
                       filename="retrodiction-a2.json")  # the MD-1 record beside it is attempt 1's
    assert runner2.report() == 0
    block = world2.state()["phases"]["retrodict"]
    assert block["status"] == "incident" and block["attempts"][-1]["outcome"] == "incident" and block["incidents"][-1]["interrupted"]
    assert json.loads(world2.file("retrodiction-a2.json").read_text())["outcome"] == "incident"
    assert json.loads(world2.file("md1-record.json").read_text())["retrodiction"]["attempt"] == 1  # attempt 1's candidate, not a pass of 2

    world3 = passing_world(tmp_path / "incident", outcome)
    runner3 = through(world3, "retrodict")
    info = _mark_killed_retrodiction(world3, runner3, 2, "r2")
    entry = {"phase": "retrodict", "type": "RuntimeError", "message": "the fake model failed mid-round", "at": "then", "commit": world3.head(),
             "attempt": 2, "run": "r2"}
    runner3.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "defect", **info, "outcome": "incident", "error": "RuntimeError: …",
                                   "incident": entry, "run": "r2"}, filename="retrodiction-a2.json")
    assert runner3.report() == 0
    block = world3.state()["phases"]["retrodict"]
    assert block["status"] == "incident" and block["incidents"][-1]["message"] == "the fake model failed mid-round"
    filed = [json.loads(path.read_text()) for path in world3.file(".").glob("incident-retrodict-*.json")]
    assert [payload["run"] for payload in filed] == ["r2"]
    assert json.loads(world3.file("retrodiction-a2.json").read_text())["error"] == "RuntimeError: …"  # kept, not rewritten (re-check of a19a00f, NOTE-2)


def test_a_confirm_killed_after_its_record_is_restored(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """SHOULD-A: confirm writes its result (with the state's results) before the state; a kill in between is restored,
    and the report recomputes every label against it."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "stage1")
    real_end = run.Runner._end

    def end(state: dict[str, Any], phase: str) -> None:
        if phase == "confirm":
            raise KeyboardInterrupt
        real_end(state, phase)
    monkeypatch.setattr(run.Runner, "_end", staticmethod(end))
    with pytest.raises(KeyboardInterrupt):
        runner.confirm()
    monkeypatch.undo()
    assert world.state()["phases"]["confirm"]["running"] and world.file("confirm-result.json").exists()
    assert runner.report() == 0
    block = world.state()["phases"]["confirm"]
    record = json.loads(world.file("confirm-result.json").read_text())
    assert block["status"] == "complete" and block["verdict"] == record["verdict"] and "running" not in block and not block.get("incidents")
    with pytest.raises(rt.PhaseError, match="runs once"):
        runner.confirm()


def test_the_inputs_are_bound_by_digest(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """NOTE-A: the MD-1 and discovery records bind D's frames, labels and nouns; a change refuses discover and calibrate."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    nouns = world.nouns
    assert json.loads(world.file("md1-record.json").read_text())["inputs_sha256"] == run.inputs_digest(runner.inputs())
    world.nouns = nouns[:-1]
    with pytest.raises(rt.PhaseError, match="inputs_sha256"):
        runner.discover()
    world.nouns = nouns
    assert runner.discover() == 0
    assert json.loads(world.file("discovery-160m.json").read_text())["inputs_sha256"] == run.inputs_digest(runner.inputs())
    world.nouns = nouns[:-1]
    with pytest.raises(rt.PhaseError, match="inputs_sha256"):
        runner.calibrate()


def test_verify_checks_the_record_s_outcome_against_its_md1_section(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """NOTE-D: a discovery record whose status was flipped (its digest recomputed) is a G0 incident in verify, and calibrate
    and lock refuse it; the verified file's sha256 is recorded."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    assert runner.verify(record="discovery") == 0
    assert world.state()["phases"]["verify"]["discovery"]["sha256"] == rc.file_sha256(world.file("discovery-160m.json"))
    _rewrite(world.file("discovery-160m.json"), lambda payload: {**payload, "status": "stop", "stop": md1.STOP_BEHAVIOR})
    assert runner.verify(record="discovery") == 2
    assert "does not match its MD-1 section" in world.state()["phases"]["verify"]["incidents"][-1]["message"]
    with pytest.raises(rt.PhaseError, match="does not match its MD-1 section"):
        runner.calibrate()


# ---------------------------------------------------------------------------
# The re-check of a19a00f's fixes (2026-10-16): pre-ledger incidents, one command at a time, durability.


def _killed_at_the_incident_state(monkeypatch: Any, phase: str) -> None:
    """A kill after the incident file is written and before the state that records it."""
    real = run.Runner.write_state

    def write_state(self: Any, state: Any) -> str:
        if state["phases"].get(phase, {}).get("status") == "incident":
            raise KeyboardInterrupt
        return real(self, state)
    monkeypatch.setattr(run.Runner, "write_state", write_state)


def test_a_pre_ledger_stage_1_incident_killed_before_its_state_is_restored(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """SHOULD-1: stage 1's S1-manifest incident precedes its first ledger; a kill after its incident file is restored as
    that incident (never withdrawn), so stage 1 does not run again."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "lock")

    def change(lock: dict[str, Any]) -> dict[str, Any]:
        lock["models"]["p70"]["manifests"]["S1"] = lock["models"]["p70"]["manifests"]["S1"][1:]
        return lock
    _rewrite(world.file("preregistration-lock.json"), change)
    world.file("preregistration.md").write_text(run.Runner.render_preregistration(json.loads(world.file("preregistration-lock.json").read_text())),
                                               encoding="utf-8")
    _killed_at_the_incident_state(monkeypatch, "stage1")
    with pytest.raises(KeyboardInterrupt):
        runner.stage1()
    monkeypatch.undo()
    assert world.state()["phases"]["stage1"]["running"] and not any(name.startswith("stage1|") for name in world.state()["ledgers"])
    assert runner.report() == 0
    block = world.state()["phases"]["stage1"]
    assert block["status"] == "incident" and "S1 manifest" in block["incidents"][-1]["message"] and "running" not in block
    assert len(list(world.file(".").glob("incident-stage1-*.json"))) == 1
    with pytest.raises(rt.PhaseError, match="runs once"):
        runner.stage1()


def test_a_barrier_incident_killed_before_its_state_is_restored(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """SHOULD-1: the barrier's digest incident precedes stage 2's first ledger; a kill after its incident file is restored,
    and stage 2 never runs."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "stage1")
    original = _rewrite(world.file("stage1-table.json"), lambda table: {**table, "lock_sha256": "0" * 64})
    _killed_at_the_incident_state(monkeypatch, "confirm")
    with pytest.raises(KeyboardInterrupt):
        runner.confirm()
    monkeypatch.undo()
    world.file("stage1-table.json").write_text(pm.canonical_json(original) + "\n", encoding="utf-8")
    assert runner.report() == 0
    block = world.state()["phases"]["confirm"]
    assert block["status"] == "incident" and "stage-1 table" in block["incidents"][-1]["message"]
    with pytest.raises(rt.PhaseError, match="runs once"):
        runner.confirm()
    assert not any(name.startswith("confirm|") for name in world.state()["ledgers"])


def test_one_command_at_a_time(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """NOTE-1: every command but validate holds an exclusive lock; a second command refuses (exit 1) and recovers nothing."""
    import fcntl

    world = passing_world(tmp_path, outcome)
    runner = through(world, "discover")
    lock_path = world.root / "outputs/experiment-102/.run.lock"
    with open(lock_path, "a+", encoding="utf-8") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)  # a live command
        before = world.state()
        assert run.main(["report"], runner=runner) == 1
        assert "another Experiment 102 command is running" in world.messages[-1] and world.state() == before
        with pytest.raises(rt.PhaseError, match="another Experiment 102 command"):
            runner.report()  # a launcher calling the method holds the lock too (re-check of 5d3ba13, NOTE-A)
        assert world.state() == before
    assert run.main(["report"], runner=runner) == 0  # the lock is released with its holder
    with run.exclusive(world.root / "outputs/experiment-102"), pytest.raises(rt.PhaseError, match="another Experiment 102 command"):
        runner.report()  # a nested call in the same process refuses as well


def test_a_damaged_results_state_is_a_refusal_and_records_use_a_full_fsync(tmp_path: Path, outcome: dict[str, Any], monkeypatch: Any) -> None:
    """NOTE-4: an unreadable or unverifiable results state is a refusal naming the file (exit 1); every durable write asks
    the drive to flush its cache where the platform can (F_FULLFSYNC)."""
    import fcntl

    world = passing_world(tmp_path, outcome)
    runner = through(world, "contract")
    calls: list[int] = []
    real = run.fcntl.fcntl

    def counting(descriptor: int, command: int, *args: Any) -> Any:
        calls.append(command)
        return real(descriptor, command, *args)
    monkeypatch.setattr(run.fcntl, "fcntl", counting)
    runner.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "a probe"}, filename="probe.json")
    monkeypatch.undo()
    if hasattr(fcntl, "F_FULLFSYNC"):
        assert calls.count(fcntl.F_FULLFSYNC) == 2  # the file, then its directory
    world.file("probe.json").unlink()
    state_path = world.root / "outputs/experiment-102/results.json"
    text = state_path.read_text(encoding="utf-8")
    state_path.write_text(text.replace('"experiment":"102"', '"experiment":"103"'), encoding="utf-8")
    with pytest.raises(rt.PhaseError, match="does not verify"):
        runner.retrodict()
    state_path.write_text(text[: len(text) // 2], encoding="utf-8")
    with pytest.raises(rt.PhaseError, match="unreadable"):
        runner.retrodict()
    assert run.main(["retrodict"], runner=runner) == 1



# ---------------------------------------------------------------------------
# The passing re-check of 5d3ba13 (2026-10-16): its NOTEs, settled in plan revision 10.


def test_a_recovered_pass_without_its_md1_record_keeps_its_fields(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """NOTE-B: the attempt file of a pass whose MD-1 record was never written becomes an incident, keeping its summary and
    provenance under it."""
    world = passing_world(tmp_path, outcome)
    runner = through(world, "retrodict")
    info = _mark_killed_retrodiction(world, runner, 2, "r2")
    runner.write_file("attempt", {"experiment": rt.EXPERIMENT, "kind": "defect", **info, "outcome": "passed", "run": "r2",
                                  "summary": {"stop": None, "layer": 1}, "protocol_commit": world.head(), "plan": dict(rt.PLAN)},
                      filename="retrodiction-a2.json")
    assert runner.report() == 0
    attempt = json.loads(world.file("retrodiction-a2.json").read_text())
    assert attempt["outcome"] == "incident" and attempt["incident"]["interrupted"] and attempt["run"] == "r2"
    assert attempt["summary"] == {"stop": None, "layer": 1} and attempt["plan"] == rt.PLAN and attempt["protocol_commit"] == world.head()


def test_a_report_before_the_freeze_does_not_block_it(tmp_path: Path, outcome: dict[str, Any]) -> None:
    """NOTE-D: report may run before the freeze; the freeze still runs."""
    world = passing_world(tmp_path, outcome)
    runner = world.runner()
    assert runner.report() == 0
    assert runner.freeze() == 0
