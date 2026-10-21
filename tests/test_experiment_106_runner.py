"""Experiment 106's runner: the candidates and the linguistic check, the arms and their keys, the freeze order, the
measure path on a TinyPlural (plain runs, the whole patch, the joint and value-only splits, the identity check, R_m(0)),
the scores, the answers and the predictions, and the refusal of a test world against the real repository."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import test_experiment_103_runner as t103
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import position_test as ptest
from neural_decompiler import read_transfer as rt
from neural_decompiler.models import PYTHIA_70M

ROOT = Path(__file__).parents[1]


def _load_runner():
    name = "experiment_106_run_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/106-position-test/run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load_runner()
md1, md2 = run.md1, run.md2


# ---------------------------------------------------------------------------
# The candidates, the check and the freeze order.


def test_the_candidates_are_numbered_and_templated() -> None:
    numbers = [number for number, _ in run.CANDIDATES]
    assert numbers == list(range(601, 731)) and len(set(text for _, text in run.CANDIDATES)) == len(numbers)
    for _, text in run.CANDIDATES:
        words = text.split(" ")
        assert len(words) == 6 and words[1] == "and" and words[4] == "{cue}" and text.count("{cue}") == 1
        assert run.d2_text(text).split(" ")[4:6] == ["{cue}", "very"]


def test_the_linguistic_check_record_validates() -> None:
    record = json.loads((ROOT / run.EXPERIMENT_DIR / run.FILES["check"]).read_text(encoding="utf-8"))
    c3 = [entry["number"] for entry in json.loads((ROOT / run.EXP103 / "confirmation-103.json").read_text(encoding="utf-8"))["frames"]]
    decisions, notes, gradable = run.Runner.validate_check(record, c3)
    assert len(decisions) == 130 and sum(d == "flag" for d in decisions.values()) == 44 and sum(bool(n) for n in notes.values()) == 22
    assert sorted(n for n, v in gradable.items() if v == "yes") == [101, 105, 110, 114, 115, 122, 140, 141, 160, 166, 168, 171, 172, 174, 176, 180, 181, 184, 185]
    assert not set(run.GATE_C3) & {n for n, v in gradable.items() if v == "yes"}
    broken = json.loads(json.dumps(record))
    broken["decisions"]["601"]["text"] = "something else"
    with pytest.raises(run.PhaseError, match="not the runner's"):
        run.Runner.validate_check(broken, c3)
    broken = json.loads(json.dumps(record))
    broken["decisions"]["602"] = {**broken["decisions"]["602"], "reason": ""}
    with pytest.raises(run.PhaseError, match="needs a reason"):
        run.Runner.validate_check(broken, c3)
    broken = json.loads(json.dumps(record))
    del broken["gradable"]["101"]
    with pytest.raises(run.PhaseError, match="gradability"):
        run.Runner.validate_check(broken, c3)


def test_the_freeze_order_puts_rows_with_a_note_last() -> None:
    decisions = {1: "keep", 2: "flag", 3: "keep", 4: "keep", 5: "keep"}
    notes = {1: "borderline: x", 2: "", 3: "", 4: "", 5: "borderline: y"}
    assert run.freeze_order([5, 4, 3, 2, 1], decisions, notes) == [3, 4, 1, 5]


# ---------------------------------------------------------------------------
# The arms and their keys.


def frames_pair(number: int = 1, prefix: tuple[int, ...] = (100, 110, 120, 130), adjective: int = 140) -> tuple[pm.Frame, ptest.GapFrame]:
    d1 = pm.Frame(pm.COORDINATED_TEMPLATE, run.FORMATS["c6_d1"].format(number=number), prefix, (adjective,), dict(run.CUE_IDS), "a b c {cue} x", origin="extension")
    return d1, ptest.gap_frame(d1, run.INSERT_ID, run.FORMATS["c6_d2"].format(number=number), "a b c {cue} very x")


def test_the_arms_and_keys() -> None:
    d1, d2 = frames_pair()
    t = ["L01.H00", "L02.H01", "L02.H03"]
    arms1, arms2 = run.t_arms(t, gap=False, per_head=False), run.t_arms(t, gap=True, per_head=True)
    assert [arm.name for arm in arms1] == ["T-whole", "T-cue"]
    assert [arm.name for arm in arms2][:7] == ["T-whole", "T-cue", "T-mid", "T-self", "T-prefix", "T-cueV", "T-midV"] and len(arms2) == 7 + 9
    assert [arm.name for arm in run.t_arms(["L03.H04"], gap=True, per_head=True)] == ["T-whole", "T-cue", "T-mid", "T-self", "T-prefix", "T-cueV", "T-midV"]
    keys = run.plan_keys(d1, arms1) + run.plan_keys(d2, arms2)
    assert len(keys) == len(set(keys)) == 6 + 2 + 2 * 16
    for key in keys:
        frame_id, label, token, *tag = key.split("|")
        assert md1.parse_tag("|".join(tag))
        assert (label, int(token)) in (("ref", 581), ("two", 767))
    assert all(md1.parse_tag(run.arm_tag(arm.detail, md1.INSTALL)) for arm in run.profile_arms(3) + run.round2_arms(["L00.H01"]))


# ---------------------------------------------------------------------------
# The measure path on a TinyPlural (design §5).


@pytest.fixture(scope="module")
def tiny() -> dict:
    model = t103.make_model(3, n_layers=3, n_heads=4, d_model=16)
    nouns_list = t103.make_nouns()
    pairs = [frames_pair(i, (100 + i, 110, 120 + i, 130), 140 + i) for i in range(1, 5)]
    t103.plant_number_agreement(model, [frame for pair in pairs for frame in pair], nouns_list)
    config = rt.ModelConfig("tiny", PYTHIA_70M, 3, 4, 16, 4)
    nouns = rt.rd.NounSet.build(pm.Weights.from_model(model), nouns_list, ())
    return {"model": model, "pairs": pairs, "config": config, "nouns": nouns}


def test_the_measure_path_on_a_tiny_model(tiny: dict) -> None:
    model, config, nouns = tiny["model"], tiny["config"], tiny["nouns"]
    read_set = ["L01.H00", "L02.H01"]
    arms1 = run.t_arms(read_set, gap=False, per_head=False) + run.head_arms("T", read_set, ("all",))
    arms2 = run.t_arms(read_set, gap=True, per_head=True) + run.head_arms("T", read_set, ("all",)) + [run.Arm("RM-L00", part="p_m", layer=0)]
    keys = [key for d1, d2 in tiny["pairs"] for key in (*run.plan_keys(d1, arms1), *run.plan_keys(d2, arms2))]
    ex = run.Executor(model=model, config=config, keys=keys, forbidden={}, nouns=nouns, scorable=nouns.exposed_scorable)
    programs = run.programs_for(model, read_set, ptest.ValueProgram.from_model)
    contrasts, attention = {}, {}
    for d1, d2 in tiny["pairs"]:
        for frame, arms in ((d1, arms1), (d2, arms2)):
            sites = ptest.capture_sites(frame, n_layers=3, n_heads=4, value_layers=run.layers_of(read_set), profile=isinstance(frame, ptest.GapFrame))
            plain, frame_contrasts = run.run_plain(ex, frame, sites)
            measured = run.run_arms(ex, frame, plain, arms, programs, 1e-3)
            assert not measured["identity_failed"] and max(measured["identity"].values()) < 1e-4 and not measured["void"]
            frame_contrasts.update(measured["contrasts"])
            contrasts[frame.frame_id] = frame_contrasts
            attention[frame.frame_id] = run.attention_rows(plain, frame, 3)
            for direction in (md1.INSTALL, md1.BLOCK):  # S = every key against the whole patch
                whole = float(frame_contrasts[run.arm_tag("P6-T-whole", direction)].mean())
                every = float(frame_contrasts[run.arm_tag("P6-T-all", direction)].mean())
                assert abs(whole - every) < 1e-4
            if isinstance(frame, ptest.GapFrame):  # R_m(0) changes nothing: " very" is the same token in both runs
                assert torch.equal(frame_contrasts[run.arm_tag("P6-RM-L00", md1.INSTALL)], frame_contrasts[run.plain_tag("ref")])
                assert torch.equal(frame_contrasts[run.arm_tag("P6-RM-L00", md1.BLOCK)], frame_contrasts[run.plain_tag("two")])
    accounting = ex.finish()
    assert accounting["executed"] == len(keys) and not accounting["void"]
    score = run.score_pairs(contrasts, attention, tiny["pairs"], read_set, d1_arms=run.t_arms(read_set, gap=False, per_head=False),
                            d2_arms=run.t_arms(read_set, gap=True, per_head=True), scaled=True)
    assert score["precondition"]["threshold"] == ptest.precondition_threshold(4)
    assert set(score["d1"]["attention"]) == {"cue", "offset2"} and set(score["d2"]["attention"]) == {"cue", "mid"}
    if score["precondition"]["d2_met"]:
        assert score["source"]["label"] in ptest.SOURCE_LABELS and score["cue_qualifier"]["qualifier"] in ("content", "positional")
        assert set(score["cue_qualifier_heads"]) == set(read_set)
    again = run.score_pairs(contrasts, attention, tiny["pairs"], read_set, d1_arms=run.t_arms(read_set, gap=False, per_head=False),
                            d2_arms=run.t_arms(read_set, gap=True, per_head=True), scaled=True)
    assert run.canonical(again) == run.canonical(score)  # G0: the score is a function of the saved contrasts and rows


def test_a_split_head_that_fails_its_identity_is_void(tiny: dict) -> None:
    model, config, nouns = tiny["model"], tiny["config"], tiny["nouns"]
    d1, d2 = tiny["pairs"][0]
    arms = run.head_arms("T", ["L01.H00"], ("whole", "cue"))
    keys = run.plan_keys(d2, arms)
    ex = run.Executor(model=model, config=config, keys=keys, forbidden={}, nouns=nouns, scorable=nouns.exposed_scorable)
    programs = run.programs_for(model, ["L01.H00"], ptest.ValueProgram.from_model)
    plain, _ = run.run_plain(ex, d2, ptest.capture_sites(d2, n_layers=3, n_heads=4, value_layers=[1]))
    measured = run.run_arms(ex, d2, plain, arms, programs, -1.0)  # an impossible tolerance: every split head fails
    assert measured["identity_failed"] == ["L01.H00"] and len(measured["void"]) == 2 and run.arm_tag("P6-T-whole", md1.INSTALL) in measured["contrasts"]
    accounting = ex.finish()
    assert len(accounting["void"]) == 2


def test_the_executor_refuses_a_guarded_prompt(tiny: dict) -> None:
    model, config, nouns = tiny["model"], tiny["config"], tiny["nouns"]
    d1, d2 = tiny["pairs"][1]
    keys = run.plan_keys(d2, [])
    ex = run.Executor(model=model, config=config, keys=keys, forbidden={d2.prompt_ids(581): "C6 test"}, nouns=nouns, scorable=nouns.exposed_scorable)
    with pytest.raises(run.IncidentError, match="G7"):
        run.run_plain(ex, d2, [])


# ---------------------------------------------------------------------------
# Answers, predictions and the Holm family.


def synthetic_score(label: str = "CUE_READ", d2_met: bool = True, d1_met: bool = True, d1_carries: str = "CARRIES") -> dict:
    return {"n": 36, "precondition": {"d1": 36 if d1_met else 20, "d2": 36 if d2_met else 20, "threshold": 30, "d1_met": d1_met, "d2_met": d2_met},
            "d1": {"carries": {"label": d1_carries}}, "d2": {"carries": {"label": "CARRIES"}, "summaries": {}}, "source": {"label": label},
            "source_p": {"CUE_OVER_MID": "1/68719476736", "MID_OVER_CUE": "1"}, "distance_label": "CARRIES_AT_DISTANCE",
            "cue_qualifier": {"qualifier": "content"}, "relay_qualifier": {"qualifier": "value"}}


def test_the_answers() -> None:
    checked = run.CHECKED["user"]
    assert run.answer_of(None, "boom", None, checked)["label"] == "NOT_EVALUABLE_INCIDENT"
    assert run.answer_of(synthetic_score(d2_met=False), None, None, checked)["label"] == "PRECONDITION_FAILED"
    answer = run.answer_of(synthetic_score(), None, {"source_label": "CUE_READ", "qualifier": "content", "distance_label": "CARRIES_AT_DISTANCE"}, checked)
    assert answer["label"] == "CUE_READ" and answer["qualifier"] == "content" and answer["prediction_met"] and not answer["qualified_by_d1"]
    assert answer["checked"] == "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)"
    relay = run.answer_of(synthetic_score("RELAY_READ", d1_met=False), None, None, run.CHECKED["waiver"])
    assert relay["qualifier"] == "value" and relay["d1_control"] == "PRECONDITION_FAILED_AT_D1" and relay["qualified_by_d1"]
    assert run.answer_of(synthetic_score("SPLIT", d1_carries="NOT_CARRIES"), None, None, checked)["qualifier"] is None
    assert run.answer_of(synthetic_score(), None, {"source_label": "NONE", "distance_label": "NONE"}, checked)["prediction_met"] is None


def test_the_predictions() -> None:
    assert run.predictions_of(None)["source_label"] == "NONE"
    assert run.predictions_of(synthetic_score(d2_met=False))["source_label"] == "NONE"
    assert run.predictions_of(synthetic_score(), void=True)["source_label"] == "NONE"
    prediction = run.predictions_of(synthetic_score("RELAY_READ"))
    assert prediction["source_label"] == "RELAY_READ" and prediction["qualifier"] == "value" and prediction["count_threshold"] == 27


def test_the_holm_family() -> None:
    family = run.holm_family({"p70": synthetic_score(), "p160": synthetic_score(d2_met=False)})
    assert set(family["p"]) == {"p70:CUE_OVER_MID", "p70:MID_OVER_CUE"}
    assert family["holm"]["p70:CUE_OVER_MID"] and not family["holm"]["p70:MID_OVER_CUE"]


# ---------------------------------------------------------------------------
# The real repository refuses a test world.


def test_production_refuses_a_test_world() -> None:
    with pytest.raises(run.PhaseError, match="test world"):
        run.Runner(setup=replace(run.PRODUCTION, name="test"))
    with pytest.raises(run.PhaseError, match="test world"):
        run.Runner(external=object())
    with pytest.raises(run.PhaseError, match="test world"):
        run.Runner(program_loader=lambda model, layer: None)


# ---------------------------------------------------------------------------
# Every phase on a TinyPlural world (three fakes; ported from the AI implementation review's scratch world, with
# assertions): the freeze, the reproduction against "103's archive" made by 103's own measure_c3, explore, the user's
# check, the lock, confirm and the report's G0; the guards per phase; and the failure paths.

from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402

CUE = {"sg": rt.REF[1], "pl": rt.PLURAL[1]}
C3_NUMBERS = [101, 102, 103, 104, 105, 106, 107, 108]
GRADABLE = {101: "yes", 102: "yes", 103: "yes", 104: "no", 105: "yes", 106: "yes", 107: "yes", 108: "borderline"}


def _frame(frame_id: str, prefix: list[int], adjective: int, text: str) -> pm.Frame:
    return pm.Frame("coordinated-adjective", frame_id, tuple(prefix), (adjective,), dict(CUE), text, "extension")


C3 = {n: _frame(f"coordinated-adjective-103-{n}", [300 + i, 310, 320 + i, 330] + ([340 + i] if i % 2 else []), 400 + i, f"c3 {n} {{cue}} y")
      for i, n in enumerate(C3_NUMBERS)}
C6_NUMBERS = [601, 602, 603, 604, 605, 606, 607, 608, 609]
C6_D1 = {n: _frame(run.FORMATS["c6_d1"].format(number=n), [600 + i, 610, 620 + i, 630, 640 + i], 700 + i, run.ROWS[n]) for i, n in enumerate(C6_NUMBERS)}
C6_D2 = {n: ptest.gap_frame(f, run.INSERT_ID, run.FORMATS["c6_d2"].format(number=n), run.d2_text(f.text_template)) for n, f in C6_D1.items()}


class FakeTokenizer:
    """The world's sentences, each mapped to its prompt; " very" to the inserted token."""

    def __init__(self, frames: list[pm.Frame]) -> None:
        self.table = {" very": [run.INSERT_ID]}
        for frame in frames:
            for word, cue in (("one", rt.REF[1]), ("two", rt.PLURAL[1])):
                self.table[frame.text_template.replace("{cue}", word)] = list(frame.prompt_ids(cue))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self.table[text])

    def decode(self, ids: list[int]) -> str:
        names = {rt.REF[1]: " one", rt.PLURAL[1]: " two"}
        return "".join(names.get(int(i), f" w{int(i)}") for i in ids)


@dataclass
class World:
    root: Path
    models: dict
    configs: dict
    nouns: tuple
    read_sets: dict
    history: list = field(default_factory=lambda: [("c0ffee0", ())])
    messages: list = field(default_factory=list)
    fail_after: dict = field(default_factory=dict)
    interrupt: bool = False
    archives: dict = field(default_factory=dict)
    forbidden_seen: dict = field(default_factory=dict)
    tolerances: dict = field(default_factory=lambda: {"p70": 1e-3, "p160": 0.0304, "p410": 0.0475})

    def head(self) -> str:
        return self.history[-1][0]

    def changed_paths(self, commit: str) -> list[str] | None:
        ids = [name for name, _ in self.history]
        if commit not in ids:
            return None
        return sorted({path for _, paths in self.history[ids.index(commit) + 1:] for path in paths})

    def inputs(self, root: Path, tracked: Any) -> Any:
        frames = t103.d_frames()
        return run.run102.Inputs(frames, dict(t103.LABELS), None, {}, {}, {}, {f.frame_id: f for f in frames}, self.nouns, {}, None)

    def load_model(self, spec: Any) -> Any:
        tag = {PYTHIA_70M.revision: "p70", t103.SECOND.revision: "p160", t103.THIRD.revision: "p410"}[spec.revision]
        model = self.models[tag]
        if tag in self.fail_after:
            return t103._Failing(model, self.fail_after[tag], KeyboardInterrupt if self.interrupt else RuntimeError)
        return model

    @property
    def setup(self) -> Any:
        return run.Setup("test", dict(self.configs), dict(self.read_sets), tuple(f.frame_id for f in t103.d_frames()), 6, 5, gate_c3=(104, 108),
                         gate_d=("coordinated-adjective-2", "coordinated-adjective-3"), head_cap=4)

    def external(self) -> Any:
        c3 = list(C3.values())
        guarded = {seq: f"103 C3 {name}" for seq, name in run.all_cue_sequences(c3).items()}
        executed = set(run.all_cue_sequences(list(t103.d_frames()))) | {f.prompt_ids(c) for f in c3 for c in (rt.REF[1], rt.PLURAL[1])}
        return run.External(dict(self.read_sets), self.tolerances, dict(C3), guarded, executed, set(), set(), {}, {},
                            {tag: {"file": "fake", "sha256": "fake"} for tag in self.read_sets}, lambda tag: self.archives[tag])

    def runner(self, **over: Any) -> Any:
        texts = [*[ptest.gap_frame(C3[n], run.INSERT_ID, "x", run.d2_text(C3[n].text_template)) for n in C3],
                 *[ptest.gap_frame(f, run.INSERT_ID, "x", run.d2_text(f.text_template)) for f in t103.d_frames()]]
        options = dict(root=self.root, setup=self.setup, model_loader=self.load_model, tokenizer_loader=lambda spec: FakeTokenizer(texts),
                       inputs_loader=self.inputs, snapshot_verifier=lambda config: None, tracked=lambda p: Path(p).exists(), clean=lambda p: True,
                       head=self.head, changed_paths=self.changed_paths, uncommitted=lambda: [], versions=lambda: {"torch": torch.__version__},
                       log=self.messages.append, external=self.external())
        options.update(over)
        runner = run.Runner(**options)
        runner.candidate_rows = lambda tokenizer, inputs, spent: ([{"number": n, "eligible": n in C6_D1, "reasons": []} for n, _ in run.CANDIDATES],
                                                                  {n: (C6_D1[n], C6_D2[n]) for n in C6_NUMBERS})
        executor, world = runner.executor, self

        def spy(state: Any, ledger: str, keys: Any, **kwargs: Any) -> Any:
            world.forbidden_seen[ledger] = dict(kwargs["forbidden"])
            return executor(state, ledger, keys, **kwargs)

        runner.executor = spy
        return runner

    def write(self, name: str, payload: dict) -> None:
        path = self.root / run.EXPERIMENT_DIR / run.FILES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def user_check(self, flags: tuple[int, ...] = (), waiver: bool = False, spares: dict | None = None) -> None:
        frames = json.loads((self.root / run.EXPERIMENT_DIR / run.FILES["frames"]).read_text(encoding="utf-8"))
        decisions = {str(entry["number"]): ({"decision": "flag", "reason": "rule 1: a test flag"} if entry["number"] in flags else {"decision": "keep"})
                     for entry in frames["c6"]}
        decisions.update({str(n): {"decision": d, **({"reason": "rule 1: a test flag"} if d == "flag" else {})} for n, d in (spares or {}).items()})
        decisions = {key: {**value, "text": run.ROWS[int(key)]} for key, value in decisions.items()}
        self.write("user_check", {"experiment": "106", "kind": "user check of C6", "checker": "a test", "date": "2026-10-22", "instructions": "test",
                                  "exploration_results_shown": False, "answer": "a test answer", "waiver": {"text": "go ahead"} if waiver else None,
                                  "decisions": {} if waiver else decisions})

    def record(self, name: str) -> dict:
        return json.loads((self.root / run.EXPERIMENT_DIR / run.FILES[name]).read_text(encoding="utf-8"))

    def state(self) -> dict:
        return json.loads((self.root / "outputs/experiment-106/results.json").read_text(encoding="utf-8"))


def make_world(root: Path, read_sets: dict | None = None) -> World:
    configs = {"p70": rt.ModelConfig("p70", PYTHIA_70M, 3, 4, 16, 4), "p160": rt.ModelConfig("p160", t103.SECOND, 4, 4, 16, 4),
               "p410": rt.ModelConfig("p410", t103.THIRD, 3, 4, 16, 4)}
    models = {tag: t103.make_model(seed, n_layers=config.n_layers) for (tag, config), seed in zip(configs.items(), (3, 4, 5))}
    nouns = t103.make_nouns()
    every = [*C3.values(), *t103.d_frames(), *C6_D1.values(), *C6_D2.values(),
             *[ptest.gap_frame(f, run.INSERT_ID, "x", "t {cue}") for f in (*C3.values(), *t103.d_frames())]]
    for index, model in enumerate(models.values()):
        t103.plant_number_agreement(model, every, nouns, seed=index)
    read_sets = read_sets or {"p70": ("L01.H00",), "p160": ("L01.H01", "L02.H00", "L03.H02"), "p410": ("L01.H02", "L01.H03", "L02.H01")}
    world = World(root, models, configs, nouns, read_sets)
    for tag, model in models.items():  # "103's archive": 103's own measure_c3 on the world's C₃
        ns, scorable = world.runner().nouns_for(model, world.inputs(root, None))
        frames = list(C3.values())
        keys = [key for frame in frames for key in run.run103.Runner.arm_keys(frame, {"T": list(read_sets[tag])})]
        ex = run.Executor(model=model, config=configs[tag], keys=keys, forbidden={}, nouns=ns, scorable=scorable)
        world.archives[tag] = run.run103.Runner.measure_c3(run.run103.Runner, ex, frames, {"T": list(read_sets[tag])}, configs[tag])["contrasts"]
        ex.finish()
    decisions = {str(n): ({"decision": "keep", "text": t} if n in C6_D1 else {"decision": "flag", "reason": "a test flag", "text": t}) for n, t in run.CANDIDATES}
    decisions["603"]["note"] = "borderline: a test note"
    world.write("check", {"experiment": "106", "kind": "linguistic check", "checker": "a test", "date": "2026-10-21", "instructions": "test",
                          "deviation": "test", "decisions": decisions, "gradable": {str(n): {"verdict": v} for n, v in GRADABLE.items()}})
    return world


def through(world: World, runner: Any, phases: tuple[str, ...]) -> None:
    for phase in phases:
        if phase == "user_check":
            world.user_check()
            continue
        assert getattr(runner, phase)() == 0, (phase, world.messages[-3:])


def test_every_phase_runs_once_end_to_end_with_g0(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce", "explore"))
    frames = world.record("frames")
    assert [entry["number"] for entry in frames["c6"]] == [601, 602, 604, 605, 606, 607]  # kept without a note first
    assert [entry["number"] for entry in frames["spares"]] == [608, 609, 603]  # then the rest; the noted row last
    exploration = world.record("exploration")
    assert all(entry["d1_plain_equal_103"] and all(entry["d1_plain_equal_103"].values()) for entry in exploration["models"].values())
    assert all(entry["predictions"]["source_label"] in (*ptest.SOURCE_LABELS, "NONE") for entry in exploration["models"].values())
    with pytest.raises(run.PhaseError, match="user-check.json must be committed"):  # the lock waits for the user's check (design §2)
        runner.lock()
    world.user_check()
    through(world, runner, ("lock", "confirm", "report"))
    lock, result = world.record("lock"), world.record("confirm")
    assert lock["c6"] == [601, 602, 604, 605, 606, 607] and lock["checked"] == run.CHECKED["user"]
    assert all(answer["checked"] == run.CHECKED["user"] for answer in result["answer"].values())
    report = (tmp_path / "w" / run.EXPERIMENT_DIR / "report.md").read_text(encoding="utf-8")
    assert f"## Labels (design §6; {run.CHECKED['user']})" in report and "checked by an AI agent only" not in report
    for name in ("freeze", "reproduce", "explore", "lock", "confirm"):
        if name in ("freeze", "lock"):
            continue
        with pytest.raises(run.PhaseError):
            getattr(runner, name)()
    state = world.state()
    assert {name.split("|")[0] for name in state["ledgers"]} == {"reproduce", "explore", "confirm"}
    assert (tmp_path / "w" / run.EXPERIMENT_DIR / "report.md").read_text(encoding="utf-8").startswith("# Experiment 106: report")


def test_the_guards_by_phase(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce", "explore", "user_check", "lock", "confirm"))
    frames = runner.frames_106()
    lock = world.record("lock")
    c6 = runner.c6_pairs(frames, lock["c6"])
    spares = [pair for pair in frames["spares"] if pair["number"] not in lock["c6"]]
    one_two = lambda fs: {f.prompt_ids(CUES) for f in fs for CUES in (rt.REF[1], rt.PLURAL[1])}  # noqa: E731
    three_many = lambda fs: {f.prompt_ids(c) for f in fs for c in (rt.STRATUM[0][1], rt.STRATUM[1][1])}  # noqa: E731
    c6_frames = [f for pair in c6 for f in (pair["d1"], pair["d2"])]
    spare_frames = [f for pair in spares for f in (pair["d1"], pair["d2"])]
    e6 = list(frames["e6"])
    e6_d1 = [C3[int(f.frame_id.rsplit("-", 1)[1])] for f in e6]
    for ledger, forbidden in world.forbidden_seen.items():
        phase = ledger.split("|")[0]
        assert three_many(c6_frames) <= set(forbidden) and set(run.all_cue_sequences(spare_frames)) <= set(forbidden)
        assert (one_two(c6_frames) <= set(forbidden)) == (phase != "confirm")
        assert (one_two(e6) <= set(forbidden)) == (phase != "explore") and three_many(e6) <= set(forbidden)
        assert (one_two(e6_d1) <= set(forbidden)) == (phase != "explore")
        assert (one_two(frames["gate_d"]) <= set(forbidden)) == (phase != "reproduce")
        assert (one_two([C3[n] for n in frames["gate_c3"]]) <= set(forbidden)) == (phase != "reproduce")


def test_the_user_check_replaces_flagged_rows_from_the_spares_or_stops(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce", "explore"))
    frames = runner.frames_106()
    world.user_check(flags=(602,))
    with pytest.raises(run.PhaseError, match="spare 608 is needed"):
        runner.final_c6(frames)
    world.user_check(flags=(602,), spares={608: "flag", 609: "keep"})
    assert runner.final_c6(frames)[0] == [601, 604, 605, 606, 607, 609]
    world.user_check(flags=(601, 602, 604, 605), spares={608: "keep", 609: "keep", 603: "keep"})
    with pytest.raises(run.PhaseError, match="falls short"):
        runner.final_c6(frames)
    world.user_check(waiver=True)
    numbers, checked, _ = runner.final_c6(frames)
    assert numbers == [601, 602, 604, 605, 606, 607] and checked == run.CHECKED["waiver"]
    world.user_check(flags=(602,), spares={608: "keep"})
    through(world, runner, ("lock", "confirm", "report"))
    assert world.record("lock")["c6"] == [601, 604, 605, 606, 607, 608]
    assert run.CHECKED["user"] in (tmp_path / "w" / run.EXPERIMENT_DIR / "report.md").read_text(encoding="utf-8")
    assert sorted({key.split("|")[0] for key in world.state()["ledgers"]["confirm|p70"]}) == sorted(
        f"pos-106-d{d}-{n}" for n in (601, 604, 605, 606, 607, 608) for d in (1, 2))


def test_an_explore_incident_gives_no_prediction_and_the_rest_goes_on(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))
    world.fail_after = {"p160": 20}
    assert runner.explore() == 2
    world.fail_after = {}
    models = world.record("exploration")["models"]
    assert models["p160"]["status"] == "incident" and models["p160"]["predictions"]["source_label"] == "NONE"
    assert models["p70"].get("score") and models["p410"].get("score")
    through(world, runner, ("user_check", "lock", "confirm", "report"))
    assert world.record("confirm")["answer"]["p160"].get("prediction_met") is None


def test_an_interrupted_explore_marks_the_later_models_and_never_reruns(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))
    world.fail_after, world.interrupt = {"p160": 20}, True
    assert runner.explore() == 2
    world.fail_after, world.interrupt = {}, False
    models = world.state()["phases"]["explore"]["models"]
    assert models["p70"]["status"] == "complete" and models["p160"]["status"] == models["p410"]["status"] == "incident"
    with pytest.raises(run.PhaseError, match="never re-run"):
        runner.explore()


def test_a_killed_explore_is_recovered_from_the_state(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))

    def killed(*args: Any, **kwargs: Any) -> Any:
        raise SystemExit("killed before the record")

    runner._write_model_record = killed
    with pytest.raises(SystemExit):
        runner.explore()
    assert "running" in world.state()["phases"]["explore"]
    fresh = world.runner()
    through(world, fresh, ("user_check", "lock", "confirm", "report"))
    exploration = world.record("exploration")  # the three models had completed before the kill: the record keeps them
    assert all("score" in entry and entry["predictions"]["source_label"] != "NONE" for entry in exploration["models"].values())
    assert exploration["run"] == world.state()["phases"]["explore"]["run"]


def test_an_identity_failure_in_explore_stops_106_before_the_lock(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))
    world.tolerances["p160"] = 1e-12
    assert runner.explore() == 2 and "STOPS before the lock" in world.messages[-1]
    world.tolerances["p160"] = 0.0304
    entry = world.record("exploration")["models"]["p160"]
    assert entry["t_void"] and entry["predictions"]["source_label"] == "NONE"
    world.user_check()
    with pytest.raises(run.PhaseError, match="stops 106 before the lock"):
        runner.lock()


def test_an_identity_failure_in_confirm_leaves_the_split_not_evaluable(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce", "explore", "user_check", "lock"))
    world.tolerances["p410"] = 1e-12
    assert runner.confirm() == 0
    world.tolerances["p410"] = 0.0475
    result = world.record("confirm")
    assert "p410" in result["split_incidents"]
    answer = result["answer"]["p410"]
    assert answer["label"] in ("SPLIT_NOT_EVALUABLE", "PRECONDITION_FAILED") and answer.get("checked") == run.CHECKED["user"]
    assert runner.report() == 0


def test_the_report_refuses_a_tampered_measurement(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce", "explore", "user_check", "lock", "confirm"))
    result = world.record("confirm")
    path = tmp_path / "w" / result["results"]["p70"]["measurements"]["file"]
    saved = torch.load(path, weights_only=False)
    frame_id = next(iter(saved["contrasts"]))
    tag = next(iter(saved["contrasts"][frame_id]))
    saved["contrasts"][frame_id][tag] = saved["contrasts"][frame_id][tag] + 0.5
    torch.save(saved, path)
    with pytest.raises(run.PhaseError, match="measurements"):
        runner.report()


def test_a_missing_archive_refuses_explore_before_any_ledger(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))
    archives = dict(world.archives)
    world.archives.pop("p410")
    with pytest.raises(KeyError):
        runner.explore()
    assert not any(name.startswith("explore|") for name in world.state()["ledgers"]) and "explore" not in world.state()["phases"]
    world.archives.update(archives)
    assert runner.explore() == 0


def test_a_reproduction_mismatch_is_recorded_and_a_rerun_needs_a_review(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze",))
    tag = "p70"
    frame_id = C3[104].frame_id
    world.archives[tag] = {**world.archives[tag], frame_id: {key: value + 1.0 for key, value in world.archives[tag][frame_id].items()}}
    assert runner.reproduce() == 2 and "STOP FOR REVIEW" in world.messages[-1]
    block = world.state()["phases"]["reproduce"]
    assert block["attempts"][-1]["outcome"] == "environment_mismatch"
    with pytest.raises(run.PhaseError, match="defect-review"):
        runner.reproduce()


def test_a_waiver_is_stated_in_the_report(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce", "explore"))
    world.user_check(waiver=True)
    through(world, runner, ("lock", "confirm", "report"))
    report = (tmp_path / "w" / run.EXPERIMENT_DIR / "report.md").read_text(encoding="utf-8")
    assert f"## Labels (design §6; {run.CHECKED['waiver']})" in report
    assert all(answer["checked"] == run.CHECKED["waiver"] for answer in world.record("confirm")["answer"].values())


def test_the_user_check_schema() -> None:
    c6, spares = [601, 602], [603]
    good = {"experiment": "106", "kind": "user check of C6", "checker": "u", "date": "d", "instructions": "q", "exploration_results_shown": False,
            "answer": "all fine", "decisions": {str(n): {"decision": "keep", "text": run.ROWS[n]} for n in c6}}
    assert run.Runner.validate_user_check(good, c6, spares) == ({601: "keep", 602: "keep"}, False)
    for broken, match in ((dict(good, exploration_results_shown=None), "exploration_results_shown"), (dict(good, answer=""), "quotes no answer"),
                          (dict(good, decisions={"601": {"decision": "keep", "text": "x"}, "602": good["decisions"]["602"]}), "not the runner's"),
                          (dict(good, decisions={"601": good["decisions"]["601"]}), "every frozen"),
                          (dict(good, decisions={**good["decisions"], "602": {"decision": "flag", "text": run.ROWS[602]}}), "flag with a reason"),
                          (dict(good, waiver={"text": "go"}), "carries no decisions")):
        with pytest.raises(run.PhaseError, match=match):
            run.Runner.validate_user_check(broken, c6, spares)
    assert run.Runner.validate_user_check(dict(good, decisions={}, waiver={"text": "go ahead"}), c6, spares) == ({}, True)


def test_a_second_round_identity_failure_stops_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))
    t_heads = {head for heads in world.read_sets.values() for head in heads}
    original = run.identity_errors

    def failing(programs: Any, inputs: Any) -> dict:
        errors = original(programs, inputs)
        return {key: (1.0 if key.split("@")[0] not in t_heads else value) for key, value in errors.items()}

    monkeypatch.setattr(run, "identity_errors", failing)
    assert runner.explore() == 0
    monkeypatch.setattr(run, "identity_errors", original)
    models = world.record("exploration")["models"]
    assert any(entry["void"] for entry in models.values()) and not any(entry["t_void"] for entry in models.values())
    through(world, runner, ("user_check", "lock"))


def test_a_distance_1_mismatch_with_the_archive_stops_106_before_the_lock(tmp_path: Path) -> None:
    world = make_world(tmp_path / "w")
    runner = world.runner()
    through(world, runner, ("freeze", "reproduce"))
    frame_id = C3[101].frame_id
    world.archives["p70"] = {**world.archives["p70"], frame_id: {key: value + 1.0 for key, value in world.archives["p70"][frame_id].items()}}
    assert runner.explore() == 2 and "STOPS before the lock" in world.messages[-1]
    world.user_check()
    with pytest.raises(run.PhaseError, match="d1_archive"):
        runner.lock()
