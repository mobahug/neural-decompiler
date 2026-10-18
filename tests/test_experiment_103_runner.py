"""Experiment 103's runner (design revision 4), tier B.

The pure parts (the C₃ arm grammar, the score, the ordered answer, the human check, MD-1's tables recomputed from 102's
archive) and, on TinyPlural worlds, every phase's state machine: three deterministic fakes stand in for 70M, 160M and
410M under a non-production ``Setup`` that the real repository refuses, with fake 102 records and archives made by
103's own round code, injected inputs, raw prompts and git. Nothing here loads a pinned model or tokenizer. The worlds
check the phases end to end, G0, the refusals and repeat rules, the run marks and their recovery (withdrawn, restored,
interrupted), the end of the 410M part, the confirm preflight and its per-model persistence, and the report's
recomputation.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from neural_decompiler import cue_rotation as cr
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_transfer as rt
from neural_decompiler import readout_calibration as rc
from neural_decompiler.candidate_screening import Split
from neural_decompiler.models import PYTHIA_70M
from plural_fakes import TinyPlural

ROOT = Path(__file__).parents[1]


def _load_runner():
    name = "experiment_103_run_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/103-multi-stage-read-discovery/run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load_runner()
md1, md2 = run.md1, run.md2


# ---------------------------------------------------------------------------
# The pure parts.


def _frame(number: int = 113) -> object:
    return pm.Frame("coordinated-adjective", f"coordinated-adjective-103-{number}", (10, 11, 12, 13), (14,), {"sg": 581, "pl": 767},
                    "A and B fed {cue} tame")


def test_the_arm_specs_follow_md1_s_grammar_and_are_unique():
    arms = {"T": ["L03.H01", "L07.H07"], "R0": ["L03.H02", "L07.H03"], "B-1L": ["L03.H01", "L03.H06"]}
    specs = run.Runner.arm_specs(_frame(), arms)
    assert [spec.prompt for _, _, spec in specs[:2]] == ["ref", "two"] and all(name is None for name, _, _ in specs[:2])
    for name, direction, spec in specs[2:]:
        parsed = md1.parse_tag(spec.tag)
        assert parsed["kind"] == "JOINT" and parsed["detail"] == f"C3-{name}"
        assert spec.prompt == ("ref" if direction == md1.INSTALL else "two") and [site for site, _ in spec.sites] == arms[name]
    keys = run.Runner.arm_keys(_frame(), arms)
    assert len(keys) == len(set(keys)) == 2 + 2 * len(arms)


def _measured(values: dict[str, tuple[float, float]], frames: int = 36, full: float = -3.0) -> dict:
    """``values[name] = (ins share, blk share)`` in every frame, turned into shifts against ``full``."""
    out = {"full": {}, "shifts": {}}
    for index in range(frames):
        f = f"f{index:02d}"
        out["full"][f] = full
        out["shifts"][f] = {name: {"ins": ins * full, "blk": (1 - blk) * full} for name, (ins, blk) in values.items()}
    return out


def _lock(stage_layers, coincides=None) -> dict:
    return {"stage_layers": stage_layers, "arms": {}, "comparison_sets": {"coincides": coincides or {"B-DLA": True, "B-ATTN": False, "B-TOP": True}}}


def test_the_score_on_synthetic_measurements():
    values = {"T": (0.85, 0.75), "B-1L": (0.45, 0.35), "B-ATTN": (0.3, 0.2), **{f"R{i}": (0.12, 0.08) for i in range(10)}}
    model_lock = {**_lock([[3, 0.42], [7, 0.29]]), "arms": {name: [] for name in values}}
    score = run.Runner.score(_measured(values), model_lock)
    assert score["precondition"]["met"] and score["carries"]["label"] == "CARRIES"
    assert score["decisive"]["R"]["wins"] == 36 and score["decisive"]["B-1L"]["wins"] == 36
    assert score["decisive_holm"] == {"R": True, "B-1L": True} and score["baseline_holm"] == {"B-ATTN": True}
    assert abs(score["arms"]["T"]["median_rec"] - 0.80) < 1e-12


def test_a_weak_confirmation_is_not_evaluable():
    values = {"T": (0.9, 0.9), **{f"R{i}": (0.1, 0.1) for i in range(10)}}
    score = run.Runner.score(_measured(values, full=-0.5), {**_lock([[3, 0.8]]), "arms": {name: [] for name in values}})
    assert not score["precondition"]["met"] and score["carries"] is None
    assert run.Runner.model_label(score, _lock([[3, 0.8]]), None) == "FOUND_CONFIRMATION_NOT_EVALUABLE"
    assert run.Runner.model_label(score, _lock([[3, 0.8]]), "an incident") == "NOT_EVALUABLE_INCIDENT"


def _answer(p410_values, p70_values, stages=([3, 0.42], [7, 0.29]), discovery_status="result", p160_values=None):
    runner = run.Runner()
    lock = {"models": {"p70": {**_lock([[3, 0.844]]), "arms": {name: [] for name in p70_values}},
                       "p410": {**_lock([list(item) for item in stages]), "arms": {name: [] for name in p410_values}}}}
    results = {"p70": {"score": run.Runner.score(_measured(p70_values), lock["models"]["p70"])},
               "p410": {"score": run.Runner.score(_measured(p410_values), lock["models"]["p410"])}}
    if p160_values is not None:
        lock["models"]["p160"] = {**_lock([[3, 0.42], [7, 0.29], [11, 0.15]]), "arms": {name: [] for name in p160_values}}
        results["p160"] = {"score": run.Runner.score(_measured(p160_values), lock["models"]["p160"])}
    discovery = {"status": discovery_status, "stop": None if discovery_status == "result" else "NO_COMPACT_READ",
                 "md2": {"chain": {"read_set": ["L03.H01", "L07.H07"] if discovery_status == "result" else None, "stages": 2}}}
    return runner.answer(lock, discovery, results, {})


def test_the_ordered_answer_end_to_end():
    good = {"T": (0.85, 0.75), "B-1L": (0.45, 0.35), **{f"R{i}": (0.12, 0.08) for i in range(10)}}
    control = {"T": (0.86, 0.80), **{f"R{i}": (0.1, 0.1) for i in range(10)}}
    answer = _answer(good, control, p160_values=good)
    assert answer["p410"] == "MULTI_STAGE_READ_TRANSFERS" and answer["H4"] == "T70_CARRIES" and answer["H3"] == "T160_MULTI_STAGE_READ_TRANSFERS"
    assert answer["baselines"]["p410"] == {"B-DLA": "COINCIDES", "B-ATTN": "NOT_TESTED", "B-TOP": "COINCIDES"}  # B-ATTN not among the arms
    weak_control = {"T": (0.3, 0.2), **{f"R{i}": (0.1, 0.1) for i in range(10)}}
    failed = _answer(good, weak_control, p160_values=good)
    assert failed["p410"] == "MULTI_STAGE_READ_TRANSFERS_POSITIVE_CONTROL_FAILED" and failed["H4"] == "T70_NOT_CARRIES"
    assert failed["H3"] == "T160_MULTI_STAGE_READ_TRANSFERS_POSITIVE_CONTROL_FAILED"
    assert _answer(good, control)["H3"] == "T160_NOT_EVALUABLE_INCIDENT"  # 160M not locked
    no_better = {"T": (0.85, 0.75), "B-1L": (0.84, 0.74), **{f"R{i}": (0.12, 0.08) for i in range(10)}}
    assert _answer(no_better, control)["p410"] == "MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER"
    assert _answer(good, weak_control, discovery_status="stop")["p410"] == "MD2_STOPPED_NO_COMPACT_READ"  # a stop takes no suffix
    weak_frames = {"T": (0.85, 0.75), **{f"R{i}": (0.1, 0.1) for i in range(10)}}
    lock = {"models": {"p70": {**_lock([[3, 0.844]]), "arms": {name: [] for name in weak_frames}}}}
    weak_score = run.Runner.score(_measured(weak_frames, full=-0.5), lock["models"]["p70"])
    out = run.Runner().answer(lock, {"status": "incident"}, {"p70": {"score": weak_score}}, {})
    assert out["H4"] == "T70_NOT_EVALUABLE_PRECONDITION" and out["p410"] == "NOT_EVALUABLE_INCIDENT"
    assert out["baselines"]["p70"] == {"B-DLA": "COINCIDES", "B-ATTN": "NOT_TESTED", "B-TOP": "COINCIDES"}


def test_the_human_check_validator():
    texts = {**run.RESERVE_TEXTS, **dict(run.CANDIDATES)}
    rows = {str(number): {"decision": "keep", "text": text} for number, text in texts.items()}
    check = {"experiment": "103", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-18", "decisions": rows}
    assert len(run.Runner.validate_human_check(check)) == 84
    rows["119"] = {"decision": "flag"}
    with pytest.raises(run.PhaseError, match="a flag needs a reason"):
        run.Runner.validate_human_check(check)
    rows["119"] = {"decision": "keep", "text": "another text"}
    with pytest.raises(run.PhaseError, match="not the runner's"):
        run.Runner.validate_human_check(check)
    del rows["119"]
    with pytest.raises(run.PhaseError, match="exactly the 7 reserve frames and the 77 candidates"):
        run.Runner.validate_human_check(check)


def test_the_committed_human_check_gives_the_designed_c3():
    """Design revision 5 §3: the committed check flags every AI-flagged row and keeps the others; the fill rule then
    takes reserve 101, 105, 110, the 14 kept candidates of 113–160 and 166–178 and 180–185 (tokenizer-free:
    eligibility and G7 are the freeze's)."""
    check = json.loads((ROOT / run.EXPERIMENT_DIR / run.FILES["human_check"]).read_text(encoding="utf-8"))
    decisions = run.Runner.validate_human_check(check)
    assert {number for number, decision in decisions.items() if decision == "flag"} == set(run.AI_FLAGS) and len(run.AI_FLAGS) == 45
    kept = [number for number in [*run.RESERVE, *(n for n, _ in run.CANDIDATES)] if decisions[number] == "keep"]
    assert kept[:3] == [101, 105, 110] and len(kept) == 39
    c3 = kept[:36]
    assert c3[3:17] == [114, 115, 120, 122, 130, 133, 140, 141, 143, 152, 154, 155, 159, 160]
    assert c3[17:] == [*range(166, 179), 180, 181, 182, 183, 184, 185]


@pytest.mark.skipif(not (ROOT / run.ARCHIVES["p70"]).exists(), reason="102's 70M archive is a local, git-ignored file")
def test_md1_s_tables_recompute_from_102_s_archive():
    record = json.loads((ROOT / "experiments/102-blind-read-discovery-transfer/md1-record.json").read_text(encoding="utf-8"))["retrodiction"]["md1"]
    saved = torch.load(ROOT / run.ARCHIVES["p70"], weights_only=False)
    inputs_frames = run.run102.load_production_inputs(ROOT, run.run102._git_tracked).d_frames
    frame_of = {frame.frame_id: frame for frame in inputs_frames}
    assert set(saved["contrasts"]) == set(frame_of)
    tables = run.Runner.tables(saved, [f.frame_id for f in inputs_frames], record["d1"], frame_of, 6, 8)
    for key in ("attention", "singleton_d1"):
        assert max(abs(float(tables[key][label]) - float(record[key][label])) for label in record[key]) < run.MATCH_TOLERANCE
    assert tables["behavior"]["count"] == 36


# ---------------------------------------------------------------------------
# The TinyPlural worlds.

SECOND = replace(PYTHIA_70M, model_id="fake/second-model", revision="f" * 40)
THIRD = replace(PYTHIA_70M, model_id="fake/third-model", revision="e" * 40)
N_D, N_C = 12, 6
LABELS = {"ref": "ref", "two": "cardinal:pl", "three": "three", "many": "many"}
PERMISSIVE = {**md2.THRESHOLDS, "stage_floor": 0.0, "attention_min": 0.0, "joint_d1": -100.0, "joint_d2": -100.0}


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


def frames_named(name: str, start: int, count: int) -> list[pm.Frame]:
    return [pm.Frame("coordinated-adjective", f"{name}-{i}", (start + i, start + 10, start + 20 + i, start + 30), (start + 40 + i,),
                     {"sg": rt.REF[1], "pl": rt.PLURAL[1]}, f"{name} {i} {{cue}} y", "extension") for i in range(1, count + 1)]


def c3_frames() -> list[pm.Frame]:
    return frames_named("coordinated-adjective-103", 800, N_C)


def make_nouns(count: int = 6) -> tuple[pm.Noun, ...]:
    return tuple(pm.Noun(f"n{i}", Split.DEVELOPMENT, "simple-suffix", (30 + 2 * i,), (31 + 2 * i,)) for i in range(count))


def plant_number_agreement(model: Any, frames: Any, nouns: tuple[pm.Noun, ...], *, target: float = 6.0, seed: int = 0) -> None:
    """Make the fake agree in number by construction (102's tests): each noun's plural column is its singular column plus
    ``β·δ̂``, ``δ̂`` the mean change of the final LayerNorm output at ``p_t`` under the plural cue."""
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


def _write_json(path: Path, payload: dict[str, Any], *, digest: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = run.ri.encode_nonfinite(run.jsonable(payload))
    if digest:
        payload["content_sha256"] = rc.content_digest(payload)
    path.write_text(pm.canonical_json(payload) + "\n", encoding="utf-8")
    return rc.file_sha256(path)


@dataclass
class World:
    root: Path
    models: dict[str, Any]
    configs: dict[str, rt.ModelConfig]
    nouns: tuple[pm.Noun, ...]
    expected: dict[str, tuple[str, ...]]
    thresholds: dict[str, float] = field(default_factory=lambda: dict(PERMISSIVE))
    history: list[tuple[str, tuple[str, ...]]] = field(default_factory=lambda: [("c0ffee0", ())])
    dirty: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    loads: list[str] = field(default_factory=list)
    fail_after: dict[str, int] = field(default_factory=dict)
    interrupt: bool = False
    load_interrupt: set[str] = field(default_factory=set)
    runtime_reference: dict[str, Any] | None = None

    @property
    def setup(self) -> Any:
        return run.Setup("test", dict(self.configs), tuple(frame.frame_id for frame in d_frames()), N_D // 2, N_C, N_D - 2, dict(self.thresholds),
                         N_C - 1, dict(self.expected), {})

    def inputs(self, root: Path, tracked: Any) -> Any:
        frames = d_frames()
        spent = [cr.tagged_key(pm.Prompt(frame, rt.CUE_TOKENS[cue], LABELS[cue]), "S1") for frame in frames for cue in LABELS]
        sources = {frame.frame_id: frame for frame in (*frames, *frames_named("c102", 200, 4), *frames_named("r102", 600, 7))}
        return run.run102.Inputs(frames, dict(LABELS), None, {}, {}, {"101-calibration": spent}, sources, self.nouns,
                                 {"authenticated": [], "unauthenticated": []}, self.runtime_reference)

    def load_model(self, spec: Any) -> Any:
        tag = {PYTHIA_70M.revision: "p70", SECOND.revision: "p160", THIRD.revision: "p410"}[spec.revision]
        self.loads.append(tag)
        if tag in self.load_interrupt:
            raise KeyboardInterrupt(f"interrupted while {tag} loads")
        model = self.models[tag]
        if tag in self.fail_after:
            return _Failing(model, self.fail_after[tag], KeyboardInterrupt if self.interrupt else RuntimeError)
        return model

    def runner(self, **overrides: Any) -> Any:
        options = dict(root=self.root, setup=self.setup, model_loader=self.load_model, tokenizer_loader=lambda spec: object(), inputs_loader=self.inputs,
                       raw_prompt_builder=lambda tokenizer: raw_prompts(), snapshot_verifier=lambda config: None, tracked=lambda path: True,
                       clean=lambda path: True, head=self.head, changed_paths=self.changed_paths, uncommitted=lambda: list(self.dirty),
                       versions=lambda: {"torch": torch.__version__}, log=self.messages.append)
        options.update(overrides)
        return run.Runner(**options)

    def file(self, name: str) -> Path:
        return self.root / run.EXPERIMENT_DIR / name

    def head(self) -> str:
        return self.history[-1][0]

    def commit_change(self, *paths: str) -> str:
        self.history.append((f"c0ffee{len(self.history)}", tuple(paths)))
        return self.head()

    def changed_paths(self, commit: str) -> list[str] | None:
        ids = [name for name, _ in self.history]
        if commit not in ids:
            return None
        return sorted({path for _, paths in self.history[ids.index(commit) + 1:] for path in paths})

    def state(self) -> dict[str, Any]:
        return json.loads((self.root / "outputs/experiment-103/results.json").read_text(encoding="utf-8"))

    def review(self, name: str = "review.md") -> str:
        path = self.root / run.EXPERIMENT_DIR / "evidence" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("an AI review (test world)\n", encoding="utf-8")
        relative = str(path.relative_to(self.root))
        self.commit_change(relative)
        return relative


def _measure_archive(root: Path, tag: str, model: Any, config: rt.ModelConfig, nouns: tuple[pm.Noun, ...], setup: Any, inputs: Any) -> dict[str, Any]:
    """102's rounds 0 and 1 for a fake model, made by 103's own round code in a scratch root (the fake archive)."""
    scratch = run.Runner(root=root / f"scratch-{tag}", setup=setup, model_loader=lambda spec: model, tokenizer_loader=lambda spec: object(),
                         inputs_loader=lambda r, t: inputs, snapshot_verifier=lambda c: None, tracked=lambda p: True, clean=lambda p: True,
                         head=lambda: "c0ffee0", changed_paths=lambda c: [], uncommitted=lambda: [], versions=lambda: {"torch": torch.__version__},
                         log=lambda m: None)
    frames = list(inputs.d_frames)
    ids = [frame.frame_id for frame in frames]
    state = scratch.load_state()
    noun_set, scorable = scratch.nouns_for(model, inputs)
    weights = pm.Weights.from_model(model)
    saved = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {}}
    scratch.md2_rounds(state, f"archive|{tag}", model=model, config=config, frames=frames, prompts={f.frame_id: inputs.d_prompts(f) for f in frames},
                       saved=saved, measure01=True, tolerances=None, forbidden={}, nouns=noun_set, scorable=scorable, weights=weights, persist=lambda: None)
    record = scratch.analyse(saved, config=config, frames=frames, weights=weights, nouns=noun_set, scorable=scorable)
    return {"saved": {key: saved[key] for key in ("plain", "contrasts", "g3", "logits_digests", "accounting")}, "record": record}


def make_world(root: Path, *, seeds: tuple[int, int, int] = (3, 4, 5), layers: tuple[int, int, int] = (3, 4, 3),
               expected: dict[str, tuple[str, ...]] | None = None, thresholds: dict[str, float] | None = None,
               planted: tuple[str, ...] = ("p70", "p160", "p410")) -> World:
    configs = {"p70": rt.ModelConfig("p70", PYTHIA_70M, layers[0], 4, 16, 4), "p160": rt.ModelConfig("p160", SECOND, layers[1], 4, 16, 4),
               "p410": rt.ModelConfig("p410", THIRD, layers[2], 4, 16, 4)}
    models = {tag: make_model(seed, n_layers=n) for tag, seed, n in zip(("p70", "p160", "p410"), seeds, layers)}
    nouns = make_nouns()
    for index, (tag, model) in enumerate(models.items()):
        if tag in planted:
            plant_number_agreement(model, (*d_frames(), *c3_frames()), nouns, seed=index)
    world = World(root, models, configs, nouns, dict(expected or {"p70": ("none",), "p160": ("none",)}), dict(thresholds or PERMISSIVE))
    inputs = world.inputs(root, None)
    sections = {}
    for tag in ("p70", "p160"):
        made = _measure_archive(root, tag, models[tag], configs[tag], nouns, world.setup, inputs)
        path = root / run.ARCHIVES[tag]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(made["saved"], path)
        record = made["record"]
        sections[tag] = {"measurements": {"sha256": rc.file_sha256(path)}, "attention": record["attention"], "singleton_d1": record["singleton_d1"],
                         "dla": record["dla"], "chain": record["chain"]}
    exp102 = root / run.EXP102
    _write_json(exp102 / "md1-record.json", {"retrodiction": {"md1": sections["p70"]}})
    _write_json(exp102 / "discovery-160m.json", {"md1": sections["p160"]})
    _write_json(exp102 / "post-closure-2026-10-17/chain_diagnostic.json", {"results": {}})
    reserve = frames_named("r102", 600, 7)
    _write_json(exp102 / "confirmation-v1.json", {"frames": [{**frame.to_dict(), "number": 60 + i} for i, frame in enumerate(frames_named("c102", 200, 4))],
                                                  "reserve": [{**frame.to_dict(), "number": number} for number, frame in zip(run.RESERVE, reserve)]})
    state102 = {"ledgers": {}, "raw_frames": {}}
    (root / "outputs/experiment-102").mkdir(parents=True, exist_ok=True)
    (root / "outputs/experiment-102/results.json").write_text(pm.canonical_json({**state102, "state_sha256": pm.sha256_text(pm.canonical_json(state102))}) + "\n",
                                                               encoding="utf-8")
    world.probed = {tag: tuple(sections[tag]["chain"]["read_set"] or ()) for tag in ("p70", "p160")}  # type: ignore[attr-defined]
    return world


def freeze(world: World) -> Any:
    """The test world's C₃, written as the freeze would (the real freeze needs the pinned tokenizer)."""
    runner = world.runner()
    frames = c3_frames()
    state = runner.load_state()
    written = runner.write_file("confirmation", {"kind": "a test world's C₃", "frames": [{**frame.to_dict(), "number": 113 + i} for i, frame in enumerate(frames)],
                                                 **runner.provenance()})
    state["confirmation_sha256"] = rc.file_sha256(written)
    state["phases"]["freeze"] = {"status": "complete"}
    runner.write_state(state)
    return runner


@pytest.fixture(scope="module")
def probed(tmp_path_factory: Any) -> dict[str, tuple[str, ...]]:
    return make_world(tmp_path_factory.mktemp("probe")).probed  # type: ignore[attr-defined]


def passing_world(root: Path, probed: dict[str, tuple[str, ...]], **kwargs: Any) -> World:
    return make_world(root, expected=dict(probed), **kwargs)


def through(world: World, last: str) -> Any:
    runner = freeze(world)
    for phase in ("contract", "retrodict", "discover", "lock", "confirm", "report"):
        code = getattr(runner, phase)()
        assert code == 0, (phase, code, world.messages[-3:])
        if phase == last:
            return runner
    return runner


def test_production_refuses_a_test_world(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    with pytest.raises(run.PhaseError, match="real repository"):
        run.Runner(setup=world.setup)
    with pytest.raises(run.PhaseError, match="inputs_loader"):
        run.Runner(inputs_loader=world.inputs)
    assert run.Runner().production


def test_the_probe_world_finds_reads(probed: Any) -> None:
    assert probed["p70"] and probed["p160"] and "none" not in probed["p70"]


def test_every_phase_runs_once_end_to_end_with_g0(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "report")
    state = world.state()
    assert {phase: state["phases"][phase]["status"] for phase in ("contract", "retrodict", "discover", "confirm")} == \
        {"contract": "complete", "retrodict": "passed", "discover": "result", "confirm": "complete"}
    for name in ("confirmation-103.json", "contract-410m.json", "retrodiction-a1.json", "md2-record.json", "discovery-410m.json",
                 "preregistration-lock.json", "preregistration.md", "confirm-result.json", "report.md"):
        assert world.file(name).exists(), name
    # Every ledger ran exactly once, its keys unique.
    discovery = json.loads(world.file("discovery-410m.json").read_text())
    for name, accounting in discovery["md2"]["accounting"].items():
        assert accounting["planned"] == accounting["executed"] and not accounting["void"], name
        assert discovery["md2"]["ledgers"][name] == run.ledger_digest(state["ledgers"][name])
    assert {name.rsplit("|", 1)[1] for name in discovery["md2"]["ledgers"]} >= {"R0", "R1", "J1"}
    # G0 for the integrity review: the discovery recomputes from its saved measurements and the weights alone.
    saved = torch.load(world.root / discovery["md2"]["measurements"]["file"], weights_only=False)
    model = world.models["p410"]
    nouns, scorable = runner.nouns_for(model, world.inputs(world.root, None))
    again = runner.analyse(saved, config=world.configs["p410"], frames=list(d_frames()), weights=pm.Weights.from_model(model), nouns=nouns, scorable=scorable)
    recorded = {key: value for key, value in discovery["md2"].items() if key not in ("measurements", "ledgers", "accounting", "g3_max")}
    assert run.canonical(again) == run.canonical(recorded)
    assert discovery["md2"]["robustness"] and discovery["md2"]["md1_prefixes"] is not None
    # The MD-2 record binds the code, the inputs and the retrodictions; its joint measurements re-derive.
    md2_record = json.loads(world.file("md2-record.json").read_text())
    assert md2_record["code_sha256"] == run.code_digests() and md2_record["status"] == "passed"
    assert {tag: tuple(md2_record["models"][tag]["chain"]["read_set"]) for tag in ("p70", "p160")} == probed
    # The result, recomputed by the report (G0), and every locked model's labels.
    result = json.loads(world.file("confirm-result.json").read_text())
    assert set(result["results"]) == set(json.loads(world.file("preregistration-lock.json").read_text())["models"]) and not result["incidents"]
    assert result["answer"]["H4"].startswith("T70_") and result["answer"]["H3"].startswith("T160_") and result["answer"]["p410"]
    assert "## p410" in world.file("report.md").read_text()
    assert runner.report() == 0  # the report may re-render


def test_phases_refuse_out_of_order_and_run_once(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = world.runner()
    with pytest.raises(run.PhaseError, match="confirmation-103.json must be committed"):
        runner.contract()
    runner = freeze(world)
    with pytest.raises(run.PhaseError, match="contract-410m.json must be committed"):
        runner.discover()
    assert runner.contract() == 0
    with pytest.raises(run.PhaseError, match="contract stands"):
        runner.contract()
    with pytest.raises(run.PhaseError, match="md2-record.json must be committed"):
        runner.discover()
    assert runner.retrodict() == 0
    with pytest.raises(run.PhaseError, match="--defect-review"):
        runner.retrodict()
    review = world.review()
    with pytest.raises(run.PhaseError, match="needs a committed fix"):
        runner.retrodict(defect_review=review)  # after a pass, only a reviewed code fix re-runs it
    world.dirty = [run.RUNNER_PATH]
    with pytest.raises(run.PhaseError, match="uncommitted"):
        runner.discover()
    world.dirty = []
    world.commit_change("docs/notes.md")  # not scientific
    assert runner.discover() == 0
    with pytest.raises(run.PhaseError, match="never re-run"):
        runner.discover()
    with pytest.raises(run.PhaseError, match="once discover"):
        runner.contract()
    with pytest.raises(run.PhaseError, match="once discover"):
        runner.retrodict(defect_review=review)
    with pytest.raises(run.PhaseError, match="preregistration-lock.json must be committed"):
        runner.confirm()
    assert runner.lock() == 0
    assert runner.confirm() == 0
    with pytest.raises(run.PhaseError, match="runs once"):
        runner.confirm()
    assert run.main(["confirm"], runner=runner) == 1
    assert run.main(["lock", "--fix-review", review], runner=runner) == 1  # only contract and retrodict take a review


def test_a_scientific_change_after_the_md2_record_blocks_discover(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "retrodict")
    world.commit_change("src/neural_decompiler/read_chain.py")
    with pytest.raises(run.PhaseError, match="scientific paths changed"):
        runner.discover()


def test_an_interrupted_discover_is_an_incident_record_and_410m_is_row_1(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "retrodict")
    world.fail_after["p410"], world.interrupt = 200, True
    assert runner.discover() == 2
    discovery = json.loads(world.file("discovery-410m.json").read_text())
    state = world.state()
    assert discovery["status"] == "incident" and discovery["run"] and discovery["incidents"][0]["type"] == "KeyboardInterrupt"
    assert state["phases"]["discover"]["status"] == "incident" and "running" not in state["phases"]["discover"]
    with pytest.raises(run.PhaseError, match="never re-run"):
        runner.discover()
    del world.fail_after["p410"]
    assert runner.lock() == 0 and runner.confirm() == 0
    result = json.loads(world.file("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70", "p160"} and result["answer"]["p410"] == "NOT_EVALUABLE_INCIDENT"


def _mark(world: World, phase: str, info: dict[str, Any]) -> None:
    """A run mark as a killed process leaves it (the state rewritten with its digest)."""
    runner = world.runner()
    state = runner.load_state()
    state["phases"].setdefault(phase, {})["running"] = {**info, "commit": world.head(), "at": "2026-10-18T00:00:00Z"}
    runner.write_state(state)


def test_a_killed_discover_is_restored_from_its_record_or_recorded_under_its_own_commit(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "discover")
    record = json.loads(world.file("discovery-410m.json").read_text())
    # A kill after the record, before the state: restored from the record carrying the run's id.
    state = runner.load_state()
    status = state["phases"]["discover"].pop("status")
    runner.write_state(state)
    _mark(world, "discover", {"run": record["run"], "base": {}})
    with pytest.raises(run.PhaseError, match="never re-run"):
        runner.discover()
    assert world.state()["phases"]["discover"]["status"] == status
    # A kill before the record (no record carries the id): an incident, recorded under the run's own commit.
    world.file("discovery-410m.json").unlink()
    _mark(world, "discover", {"run": "another-run", "base": {"protocol_commit": "c0ffee-the-run"}})
    world.commit_change("docs/later.md")
    with pytest.raises(run.PhaseError, match="never re-run"):
        runner.discover()
    written = json.loads(world.file("discovery-410m.json").read_text())
    assert written["status"] == "incident" and written["protocol_commit"] == "c0ffee-the-run" and written["incidents"][0]["interrupted"]


def test_a_run_mark_without_a_ledger_is_withdrawn(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "retrodict")
    _mark(world, "discover", {"run": "never-ran"})
    assert runner.discover() == 0  # the mark is withdrawn: nothing ran
    assert world.state()["phases"]["discover"]["status"] == "result"


def test_an_interrupted_confirm_keeps_the_completed_models(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "lock")
    world.fail_after["p160"], world.interrupt = 5, True
    assert runner.confirm() == 2
    result = json.loads(world.file("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70"} and set(result["incidents"]) == {"p160", "p410"}
    assert result["answer"]["H3"] == "T160_NOT_EVALUABLE_INCIDENT" and result["answer"]["p410"] == "NOT_EVALUABLE_INCIDENT"
    assert result["answer"]["H4"].startswith("T70_")
    with pytest.raises(run.PhaseError, match="runs once"):
        runner.confirm()
    assert runner.report() == 0


def test_a_killed_confirm_is_settled_from_its_persisted_models(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "confirm")
    complete = world.state()["phases"]["confirm"]["models"]
    original = json.loads(world.file("confirm-result.json").read_text())
    base = {key: value for key, value in original.items() if key not in ("results", "incidents", "answer", "run", "content_sha256")}
    world.file("confirm-result.json").unlink()
    state = runner.load_state()
    block = state["phases"]["confirm"]
    block.pop("status")
    block["models"] = {"p70": complete["p70"]}  # killed during 160M's runs: 70M persisted, the rest never completed
    runner.write_state(state)
    _mark(world, "confirm", {"run": "the-killed-run", "base": base})
    assert runner.report() == 0  # the report settles the interrupted run first (re-check N-2), then renders it
    with pytest.raises(run.PhaseError, match="runs once"):
        runner.confirm()
    result = json.loads(world.file("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70"} and set(result["incidents"]) == {"p160", "p410"} and result["run"] == "the-killed-run"


def test_the_confirm_preflight_refuses_before_its_mark(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "lock")
    world.runtime_reference = {"runtime": {}, "versions": {"torch": "0.0"}}
    with pytest.raises(run.PhaseError, match="runtime"):
        runner.confirm()
    state = world.state()
    assert "confirm" not in state["phases"] and not [name for name in state["ledgers"] if name.startswith("confirm|")]
    world.runtime_reference = None
    lock = json.loads(world.file("preregistration-lock.json").read_text())
    lock["models"]["p70"]["arms"]["T"] = lock["models"]["p70"]["arms"]["R0"]  # a lock that its records do not give
    lock.pop("content_sha256")
    _write_json(world.file("preregistration-lock.json"), lock)
    world.file("preregistration.md").write_text(runner.render_preregistration(json.loads(world.file("preregistration-lock.json").read_text())), encoding="utf-8")
    with pytest.raises(run.PhaseError, match="not the ones its records give"):
        runner.confirm()


def test_the_contract_s_attempts_and_the_end_of_the_410m_part(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = freeze(world)
    world.fail_after["p410"] = 2
    assert runner.contract() == 2
    with pytest.raises(run.PhaseError, match="--fix-review"):
        runner.contract()
    review = world.review("contract-review-1.md")
    with pytest.raises(run.PhaseError, match="committed fix"):
        runner.contract(fix_review=review)
    world.commit_change("src/neural_decompiler/read_transfer.py")
    assert runner.contract(fix_review=review) == 2  # the second failed attempt
    world.commit_change("src/neural_decompiler/read_transfer.py")
    with pytest.raises(run.PhaseError, match="after the last attempt"):
        runner.contract(fix_review=review)  # a review from before the attempt it would clear
    review = world.review("contract-review-2.md")
    assert runner.contract(fix_review=review) == 2  # the third: the 410M part ends
    discovery = json.loads(world.file("discovery-410m.json").read_text())
    assert discovery["status"] == "incident" and "did not hold" in discovery["incidents"][0]["message"]
    assert world.state()["phases"]["contract"]["status"] == "ended"
    with pytest.raises(run.PhaseError, match="410M part has ended"):
        runner.contract(fix_review=world.review("contract-review-3.md"))
    del world.fail_after["p410"]
    assert runner.retrodict() == 0 and runner.lock() == 0 and runner.confirm() == 0
    result = json.loads(world.file("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70", "p160"} and result["answer"]["p410"] == "NOT_EVALUABLE_INCIDENT"


def test_an_interrupted_contract_counts_its_attempt_and_needs_only_a_review(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = freeze(world)
    _mark(world, "contract", {"run": "killed", "attempt": 1, "kind": "first"})
    state = runner.load_state()
    state["ledgers"]["contract|p410|a1"] = ["a key"]
    runner.write_state(state)
    with pytest.raises(run.PhaseError, match="--fix-review"):
        runner.contract()
    attempts = world.state()["phases"]["contract"]["attempts"]
    assert [attempt["outcome"] for attempt in attempts] == ["interrupted"]
    assert runner.contract(fix_review=world.review()) == 0  # no code change needed after an interruption
    assert [attempt["outcome"] for attempt in world.state()["phases"]["contract"]["attempts"]] == ["interrupted", "held"]


def test_a_second_retrodiction_mismatch_ends_103(tmp_path: Path, probed: Any) -> None:
    world = make_world(tmp_path, expected={"p70": probed["p70"], "p160": ("L00.H00", "L01.H01")})  # 160M cannot give that
    runner = freeze(world)
    assert runner.contract() == 0
    assert runner.retrodict() == 2
    attempt = json.loads(world.file("retrodiction-a1.json").read_text())
    assert attempt["outcome"] == "mismatch" and not world.file("md2-record.json").exists()
    with pytest.raises(run.PhaseError, match="needs a committed fix"):
        runner.retrodict(defect_review=world.review())
    world.commit_change("src/neural_decompiler/read_chain.py")
    assert runner.retrodict(defect_review=world.review("review-2.md")) == 2
    assert world.state()["phases"]["retrodict"]["status"] == "ended"
    world.commit_change("src/neural_decompiler/read_chain.py")
    with pytest.raises(run.PhaseError, match="103 has ended"):
        runner.retrodict(defect_review=world.review("review-3.md"))
    with pytest.raises(run.PhaseError, match="md2-record.json must be committed"):
        runner.lock()


def test_a_killed_retrodiction_is_recorded_as_interrupted_and_its_record_removed(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "retrodict")
    record = json.loads(world.file("md2-record.json").read_text())
    world.file("retrodiction-a1.json").unlink()  # killed after the MD-2 record, before the attempt file and the state
    state = runner.load_state()
    state["phases"]["retrodict"]["attempts"].pop()
    state["phases"]["retrodict"].pop("status")
    runner.write_state(state)
    _mark(world, "retrodict", {"run": record["run"], "attempt": 1, "kind": "first", "version": md2.VERSION, "thresholds": dict(world.thresholds)})
    with pytest.raises(run.PhaseError, match="--defect-review"):
        runner.retrodict()
    assert not world.file("md2-record.json").exists()
    assert json.loads(world.file("retrodiction-a1.json").read_text())["outcome"] == "interrupted"
    assert runner.retrodict(defect_review=world.review()) == 0  # after an interruption, the review alone
    assert json.loads(world.file("md2-record.json").read_text())["attempt"] == 2


def test_the_report_refuses_a_score_its_measurements_do_not_give(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "confirm")
    result = json.loads(world.file("confirm-result.json").read_text())
    tag = next(iter(result["results"]))
    result["results"][tag]["score"]["precondition"]["count"] -= 1
    result.pop("content_sha256")
    _write_json(world.file("confirm-result.json"), result)
    with pytest.raises(run.PhaseError, match="G0"):
        runner.report()


MULTI = {**PERMISSIVE, "joint_d1": 0.5}  # the fakes' first stage alone stays below 0.5 on D1; two stages pass


def test_a_multi_stage_world_runs_end_to_end(tmp_path_factory: Any) -> None:
    probe = make_world(tmp_path_factory.mktemp("multi-probe"), thresholds=MULTI).probed  # type: ignore[attr-defined]
    world = make_world(tmp_path_factory.mktemp("multi"), expected=dict(probe), thresholds=MULTI)
    through(world, "report")
    lock = json.loads(world.file("preregistration-lock.json").read_text())
    model = lock["models"]["p410"]
    layers = {layer for layer, _ in model["stage_layers"]}
    assert len(layers) >= 2 and len({md1.label_parts(label)[0] for label in model["read_set"]}) >= 2
    arms = model["arms"]
    assert "B-1L" in arms and {f"LOO-L{layer:02d}" for layer in layers} <= set(arms) and "MD1-3" in arms
    assert {md1.label_parts(label)[0] for label in arms["MD1-3"]} == {model["comparison_sets"]["one_layer"]}
    assert set(arms["ALL-LAYERS"]) == {md1.head_label(layer, h) for layer in layers for h in range(4)}
    result = json.loads(world.file("confirm-result.json").read_text())
    score = result["results"]["p410"]["score"]
    assert score["precondition"]["met"] and set(score["decisive"]) == {"R", "B-1L"}  # B-1L is decisive for a multi-stage read


def test_the_second_pass_and_md1_s_prefixes_run_when_the_first_pass_finds_nothing(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    strict = replace(world.setup, thresholds={**PERMISSIVE, "joint_d1": 100.0})  # unreachable: both passes find nothing
    runner = world.runner(setup=strict)
    inputs = world.inputs(world.root, None)
    frames = list(inputs.d_frames)
    model, config = world.models["p410"], world.configs["p410"]
    nouns, scorable = runner.nouns_for(model, inputs)
    weights = pm.Weights.from_model(model)
    state = runner.load_state()
    ids = [frame.frame_id for frame in frames]
    saved = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {}}
    runner.md2_rounds(state, "probe|p410", model=model, config=config, frames=frames, prompts={f.frame_id: inputs.d_prompts(f) for f in frames},
                      saved=saved, measure01=True, tolerances=None, forbidden={}, nouns=nouns, scorable=scorable, weights=weights, persist=lambda: None)
    assert {name.rsplit("|", 1)[1] for name in state["ledgers"]} == {"R0", "R1", "J1", "J2", "JM"}
    record = runner.analyse(saved, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
    assert record["chain"]["stop"] == md2.STOP_NO_COMPACT_READ and record["second_pass"]
    assert {point["pass"] for point in record["greedy_curve"]} == {1, 2}
    assert [entry["k"] for entry in record["md1_prefixes"]] == [2, 3] and all(entry["measured"] for entry in record["md1_prefixes"])
    assert len(record["robustness"]) == len(md2.ROBUSTNESS)


@pytest.mark.pythia_smoke
@pytest.mark.skipif(not (ROOT / run.ARCHIVES["p70"]).exists(), reason="102's 70M archive is a local, git-ignored file")
def test_discover_s_round_code_reproduces_102_s_70m_archive_bit_for_bit(tmp_path: Path) -> None:
    """The rehearsal (a gate before discover): 103's rounds 0 and 1, the code ``discover`` runs on 410M, run on the pinned
    70M over its spent D in a scratch root; every contrast must equal 102's archived one bit for bit, the tables the
    committed ones, the L0 check and G3 must hold, and C₃'s measure (``measure_c3``) on D must give T₇₀'s committed
    singleton recovery. No 103 record or ledger is touched."""
    import os

    if os.environ.get("NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE") != "1":
        pytest.skip("set NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE=1 to run")
    production = run.Runner()
    inputs = production.inputs()
    scratch = run.Runner(root=tmp_path, setup=replace(run.PRODUCTION, name="rehearsal"), inputs_loader=lambda root, tracked: inputs,
                         tracked=lambda path: True, clean=lambda path: True, head=lambda: "rehearsal", changed_paths=lambda commit: [],
                         uncommitted=lambda: [], log=lambda message: None)
    config = run.MODELS["p70"]
    model = scratch.load(config)
    nouns, scorable = scratch.nouns_for(model, inputs)
    weights = pm.Weights.from_model(model)
    frames = list(inputs.d_frames)
    ids = [frame.frame_id for frame in frames]
    state = scratch.load_state()
    saved = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {}}
    scratch.md2_rounds(state, "rehearsal|p70", model=model, config=config, frames=frames, prompts={f.frame_id: inputs.d_prompts(f) for f in frames},
                       saved=saved, measure01=True, tolerances=dict(rt.TOLERANCES_70M), forbidden=production.guarded(), nouns=nouns, scorable=scorable,
                       weights=weights, persist=lambda: None)
    archive = torch.load(ROOT / run.ARCHIVES["p70"], weights_only=False)
    compared = 0
    for f in ids:
        for tag, value in saved["contrasts"][f].items():
            assert torch.equal(value, archive["contrasts"][f][tag]), (f, tag)
            compared += 1
    assert compared == 36 * 4 + 36 * 6 * 2 * 2 + 18 * 48 * 2
    assert {key: archive["g3"][key] for key in saved["g3"]} == saved["g3"]
    record = scratch.analyse(saved, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
    committed = json.loads((ROOT / run.EXP102 / "md1-record.json").read_text(encoding="utf-8"))["retrodiction"]["md1"]
    for key in ("attention", "singleton_d1", "dla"):
        assert max(abs(float(record[key][label]) - float(committed[key][label])) for label in committed[key]) == 0.0, key
    assert tuple(record["chain"]["read_set"]) == ("L03.H04",)
    # C₃'s measure on D: T₇₀'s per-frame recovery equals its committed singleton.
    arms = {"T": ["L03.H04"]}
    keys = [key for frame in frames for key in run.Runner.arm_keys(frame, arms)]
    ex = scratch.executor(state, "rehearsal|p70|C3", keys, model=model, config=config, forbidden={}, nouns=nouns, scorable=scorable)
    measured = scratch.measure_c3(ex, frames, arms, config)
    ex.finish()
    ref = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
    for f in ids:
        c = {tag: float(value.mean()) for tag, value in archive["contrasts"][f].items()}
        singleton = md1.recovery(c[md1.tag(md1.ROUND_SCAN, "HEAD", "L03.H04", md1.INSTALL)] - c[ref], c[md1.tag(md1.ROUND_SCAN, "HEAD", "L03.H04", md1.BLOCK)] - c[ref],
                                 c[md1.tag(md1.ROUND_PLAIN, "PLAIN", "two", md1.NO_DIRECTION)] - c[ref])
        shares = md2.shares(measured["shifts"][f]["T"]["ins"], measured["shifts"][f]["T"]["blk"], measured["full"][f])
        assert abs(shares["rec"] - singleton) <= run.MATCH_TOLERANCE, f


def _rewrite(path: Path, change: Any) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("content_sha256", None)
    change(payload)
    _write_json(path, payload)


def test_a_table_mismatch_before_the_first_ledger_is_a_counted_mismatch(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = freeze(world)
    assert runner.contract() == 0

    def perturb(payload: dict[str, Any]) -> None:
        label = sorted(payload["retrodiction"]["md1"]["dla"])[0]
        payload["retrodiction"]["md1"]["dla"][label] = float(payload["retrodiction"]["md1"]["dla"][label]) + 1e-3

    _rewrite(world.root / run.EXP102 / "md1-record.json", perturb)
    assert runner.retrodict() == 2
    assert json.loads(world.file("retrodiction-a1.json").read_text())["outcome"] == "mismatch"
    assert not [name for name in world.state()["ledgers"] if name.startswith("retrodict|")]  # counted although nothing ran
    with pytest.raises(run.PhaseError, match="--defect-review"):
        runner.retrodict()


def test_a_confirm_interrupted_before_its_first_ledger_is_withdrawn(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "lock")
    world.load_interrupt = {"p70"}
    with pytest.raises(KeyboardInterrupt):
        runner.confirm()
    state = world.state()
    assert "confirm" not in state["phases"] and not world.file("confirm-result.json").exists()
    world.load_interrupt = set()
    assert runner.confirm() == 0  # nothing ran, so confirm was never spent


def test_a_committed_contract_rebinds_after_a_scientific_change(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = freeze(world)
    assert runner.contract() == 0
    world.commit_change("src/neural_decompiler/read_chain.py")
    assert runner.contract() == 0
    assert [(attempt["kind"], attempt["outcome"]) for attempt in world.state()["phases"]["contract"]["attempts"]] == [("first", "held"), ("rebind", "held")]


def test_md2_retrodiction_failed_twice_ends_103(tmp_path: Path, probed: Any) -> None:
    world = make_world(tmp_path, expected={"p70": ("L00.H00", "L00.H01"), "p160": probed["p160"]})  # 70M cannot give that
    runner = freeze(world)
    assert runner.contract() == 0 and runner.retrodict() == 3
    attempt = json.loads(world.file("retrodiction-a1.json").read_text())
    assert attempt["outcome"] == "MD2_RETRODICTION_FAILED" and not world.file("md2-record.json").exists()
    assert world.state()["phases"]["retrodict"]["status"] == "failed"
    world.commit_change("src/neural_decompiler/read_chain.py")
    assert runner.retrodict(defect_review=world.review()) == 3
    assert world.state()["phases"]["retrodict"]["status"] == "ended"


def test_a_stopped_discovery_goes_through_lock_confirm_and_report(tmp_path: Path, probed: Any) -> None:
    world = passing_world(tmp_path, probed, planted=("p70", "p160"))  # 410M has no planted agreement: its behavior is absent
    through(world, "report")
    discovery = json.loads(world.file("discovery-410m.json").read_text())
    assert discovery["status"] == "stop" and discovery["stop"] == md2.STOP_BEHAVIOR
    result = json.loads(world.file("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70", "p160"} and result["answer"]["p410"] == "NOT_EVALUABLE_BEHAVIOR"
    assert "BEHAVIOR_ABSENT" in world.file("report.md").read_text()


def test_discover_s_g3_and_g0_failures_are_incidents(tmp_path: Path, probed: Any, monkeypatch: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "retrodict")
    _rewrite(world.file("contract-410m.json"), lambda payload: payload["record"]["tolerances"].update({"G3": 0.0}))
    assert runner.discover() == 2
    discovery = json.loads(world.file("discovery-410m.json").read_text())
    assert discovery["status"] == "incident" and discovery["incidents"][0]["message"].startswith("G3")
    world2 = passing_world(tmp_path / "g0", probed)
    runner2 = through(world2, "retrodict")
    calls = {"n": 0}
    original = run.Runner.analyse

    def drifting(self: Any, saved: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        record = original(self, saved, **kwargs)
        return {**record, "drift": calls["n"]}  # the reloaded file's analysis differs

    monkeypatch.setattr(run.Runner, "analyse", drifting)
    assert runner2.discover() == 2
    assert json.loads(world2.file("discovery-410m.json").read_text())["incidents"][0]["message"].startswith("G0")


def test_lock_and_confirm_refuse_records_whose_bindings_differ(tmp_path: Path, probed: Any) -> None:
    """Re-check S-3: an MD-2 record or a contract edited after discover breaks the discovery record's bindings."""
    world = passing_world(tmp_path, probed)
    runner = through(world, "discover")
    original = world.file("md2-record.json").read_text()
    _rewrite(world.file("md2-record.json"), lambda payload: payload.update({"kind": "an edited MD-2 record"}))
    with pytest.raises(run.PhaseError, match="md2_record_sha256"):
        runner.lock()
    world.file("md2-record.json").write_text(original)
    _rewrite(world.file("contract-410m.json"), lambda payload: payload.update({"kind": "an edited contract"}))
    with pytest.raises(run.PhaseError, match="contract_sha256"):
        runner.lock()


def test_an_l0_mismatch_in_discover_is_an_incident(tmp_path: Path, probed: Any, monkeypatch: Any) -> None:
    world = passing_world(tmp_path, probed)
    runner = through(world, "retrodict")
    original = run._save_durably

    def corrupting(saved: Any, path: Path) -> None:  # after round 0, one source's saved logits drift: the L0 patch no longer reproduces them
        for frame in saved["plain"].values():
            if "ref" in frame and "logits" in frame["ref"] and not frame["ref"].get("drifted"):
                frame["ref"]["logits"] = frame["ref"]["logits"] + 1e-3
                frame["ref"]["drifted"] = True
        original(saved, path)

    monkeypatch.setattr(run, "_save_durably", corrupting)
    assert runner.discover() == 2
    message = json.loads(world.file("discovery-410m.json").read_text())["incidents"][0]["message"]
    assert message.startswith("G0: the L0 patch")

