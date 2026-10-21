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
from neural_decompiler import attention_patterns as atp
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
    assert len(decisions) == 130 and sum(d == "flag" for d in decisions.values()) == 43 and sum(bool(n) for n in notes.values()) == 22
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
    programs = run.programs_for(model, run.layers_of(read_set), atp.LayerProgram.from_model)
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
    again = run.score_pairs(contrasts, attention, tiny["pairs"], read_set, d1_arms=run.t_arms(read_set, gap=False, per_head=False),
                            d2_arms=run.t_arms(read_set, gap=True, per_head=True), scaled=True)
    assert run.canonical(again) == run.canonical(score)  # G0: the score is a function of the saved contrasts and rows


def test_a_split_head_that_fails_its_identity_is_void(tiny: dict) -> None:
    model, config, nouns = tiny["model"], tiny["config"], tiny["nouns"]
    d1, d2 = tiny["pairs"][0]
    arms = run.head_arms("T", ["L01.H00"], ("whole", "cue"))
    keys = run.plan_keys(d2, arms)
    ex = run.Executor(model=model, config=config, keys=keys, forbidden={}, nouns=nouns, scorable=nouns.exposed_scorable)
    programs = run.programs_for(model, [1], atp.LayerProgram.from_model)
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
    assert run.answer_of(None, "boom", None)["label"] == "NOT_EVALUABLE_INCIDENT"
    assert run.answer_of(synthetic_score(d2_met=False), None, None)["label"] == "PRECONDITION_FAILED"
    answer = run.answer_of(synthetic_score(), None, {"source_label": "CUE_READ", "qualifier": "content", "distance_label": "CARRIES_AT_DISTANCE"})
    assert answer["label"] == "CUE_READ" and answer["qualifier"] == "content" and answer["prediction_met"] and not answer["qualified_by_d1"]
    assert answer["checked"] == "C₆ checked by an AI agent only"
    relay = run.answer_of(synthetic_score("RELAY_READ", d1_met=False), None, None)
    assert relay["qualifier"] == "value" and relay["d1_control"] == "PRECONDITION_FAILED_AT_D1" and relay["qualified_by_d1"]
    assert run.answer_of(synthetic_score("SPLIT", d1_carries="NOT_CARRIES"), None, None)["qualifier"] is None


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
