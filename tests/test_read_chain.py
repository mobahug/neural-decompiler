"""MD-2 and Experiment 103's statistics (design revision 4), tier A: the retrodictions on the committed 70M and 160M
numbers, the stage rules, the comparison sets and the outcome table."""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from neural_decompiler import read_chain as md2
from neural_decompiler import read_discovery as md1

ROOT = Path(__file__).parents[1]
EXP102 = ROOT / "experiments/102-blind-read-discovery-transfer"


def _record(name: str) -> dict:
    return json.loads((EXP102 / name).read_text(encoding="utf-8"))


def _section(name: str) -> dict:
    record = _record(name)
    return record["retrodiction"]["md1"] if "retrodiction" in record else record["md1"]


def _r_c(section: dict) -> dict[int, float]:
    return {layer: value for layer, value in enumerate(section["profile"]["r_c"])}


def test_the_constants_and_the_scope():
    assert md2.VERSION == "MD-2 v1" and md2.STAGE_FLOOR == 0.05 and md2.COVERAGE == 0.5 and md2.HEADS_PER_STAGE == 3
    assert (md2.MAX_STAGES, md2.MAX_HEADS, md2.JOINT_D1, md2.JOINT_D2, md2.ATTENTION_MIN) == (6, 8, 0.70, 0.60, 0.1)
    assert md2.ALPHA == Fraction(1, 40) and md2.CARRIES_COUNT == 27 and md2.MARGIN == 0.10 and md2.BOOTSTRAP_SEED == 20261017
    assert "not the model's algorithm" in md2.SCOPE and "no claim of composition" in md2.SCOPE


def test_md2_retrodicts_70m_on_the_committed_numbers():
    section = _section("md1-record.json")
    r_c = _r_c(section)
    assert [(layer, round(delta, 3)) for layer, delta in md2.stages(r_c, 6)] == [(3, 0.844), (5, 0.133)]
    records = md2.stage_records(r_c, 6, section["attention"], section["singleton_d1"], 8)
    assert [record["heads"] for record in records] == [["L03.H04"], ["L05.H07"]]
    path = md2.greedy_sets(records)
    assert path == [("L03.H04",), ("L03.H04", "L05.H07")]
    joints_d1 = {("L03.H04",): section["joint_d1"]["L03.H04"]}
    joints_d2 = {("L03.H04",): section["joint_d2"]["L03.H04"]}
    chain = md2.decide(behavior_record=section["behavior"], r_c=r_c, n_layers=6, records=records, joint_d1=joints_d1, joint_d2=joints_d2)
    assert chain.found and chain.read_set == ("L03.H04",) and chain.stages == 1


def test_md2_returns_the_predicted_160m_set_on_the_committed_numbers():
    section = _section("discovery-160m.json")
    r_c = _r_c(section)
    assert [layer for layer, _ in md2.stages(r_c, 12)] == [3, 7, 11, 10]
    records = md2.stage_records(r_c, 12, section["attention"], section["singleton_d1"], 12)
    assert [record["heads"] for record in records] == [["L03.H01"], ["L07.H07"], ["L11.H00"], ["L10.H09"]]
    assert all(record["coverage"] >= 0.5 for record in records)
    path = md2.greedy_sets(records)
    assert path[:3] == [("L03.H01",), ("L03.H01", "L07.H07"), ("L03.H01", "L07.H07", "L11.H00")]
    diagnostic = json.loads((EXP102 / "post-closure-2026-10-17/chain_diagnostic.json").read_text(encoding="utf-8"))["results"]
    joint_d1 = {path[0]: diagnostic["L3"]["D1"], path[1]: diagnostic["L3+L7"]["D1"], path[2]: diagnostic["L3+L7+L11"]["D1"],
                path[3]: diagnostic["chain4"]["D1"]}
    joint_d2 = {path[0]: diagnostic["L3"]["D2"], path[1]: diagnostic["L3+L7"]["D2"], path[2]: diagnostic["L3+L7+L11"]["D2"],
                path[3]: diagnostic["chain4"]["D2"]}
    chain = md2.decide(behavior_record=section["behavior"], r_c=r_c, n_layers=12, records=records, joint_d1=joint_d1, joint_d2=joint_d2)
    assert chain.found and chain.read_set == ("L03.H01", "L07.H07", "L11.H00") and chain.stages == 3
    assert 0.69 < joint_d1[path[1]] < 0.70  # j = 2 misses D1 by a hair, as the design records


def test_the_stage_rules_skip_and_cap():
    attention = {md1.head_label(1, 0): 0.5, md1.head_label(1, 1): 0.3, md1.head_label(1, 2): 0.2, md1.head_label(2, 0): 0.05}
    singleton = {md1.head_label(1, 0): 0.1, md1.head_label(1, 1): 0.1, md1.head_label(1, 2): 0.1, md1.head_label(2, 0): 0.4}
    record = md2.stage_heads(1, 0.8, attention, singleton, 4)  # 0.1 + 0.1 + 0.1 < 0.4: three heads, the cap
    assert record["heads"] == ["L01.H00", "L01.H01", "L01.H02"] and record["skipped"] is None
    assert md2.stage_heads(2, 0.5, attention, singleton, 4)["skipped"]  # no candidate above the attention floor
    negative = md2.stage_heads(1, 0.5, attention, {key: -0.1 for key in singleton}, 4)
    assert negative["skipped"] and not negative["heads"]
    records = [{"heads": [f"L0{layer}.H00", f"L0{layer}.H01"], "skipped": None} for layer in range(1, 8)]
    assert len(md2.greedy_sets(records)) == 4  # the fifth stage would exceed eight heads
    assert len(md2.greedy_sets([{"heads": [f"L0{layer}.H00"], "skipped": None} for layer in range(1, 9)])) == 6


def test_decide_stops():
    passing = {"passes": True}
    r_c = {0: 1.0, 1: 0.9, 2: 0.2}
    records = md2.stage_records(r_c, 3, {"L01.H00": 0.5}, {"L01.H00": 0.6}, 1)
    assert md2.decide(behavior_record={"passes": False}, r_c=r_c, n_layers=3, records=records, joint_d1={}, joint_d2={}).stop == md2.STOP_BEHAVIOR
    assert md2.decide(behavior_record=passing, r_c={0: 1.0, 1: None, 2: 0.2}, n_layers=3, records=records, joint_d1={},
                      joint_d2={}).stop == md2.STOP_PROFILE
    assert md2.decide(behavior_record=passing, r_c=r_c, n_layers=3, records=[], joint_d1={}, joint_d2={}).stop == md2.STOP_NO_STAGE
    path = md2.greedy_sets(records)
    assert md2.decide(behavior_record=passing, r_c=r_c, n_layers=3, records=records, joint_d1={path[0]: 0.5},
                      joint_d2={path[0]: 0.9}).stop == md2.STOP_NO_COMPACT_READ
    assert md2.decide(behavior_record=passing, r_c=r_c, n_layers=3, records=records, joint_d1={path[0]: 0.8},
                      joint_d2={path[0]: 0.5}).stop == md2.STOP_NOT_REPLICATED


def test_the_comparison_sets_on_160m():
    section = _section("discovery-160m.json")
    t = ("L03.H01", "L07.H07", "L11.H00")
    stages = [(3, 0.420), (7, 0.291), (11, 0.148)]
    sets = md2.comparison_sets(t, stages, attention=section["attention"], singleton_d1=section["singleton_d1"], dla=section["dla"], n_heads=12)
    assert sets["multi_stage"] and sets["one_layer"] == 3  # the strongest stage layer is still L3 (S-C)
    assert sets["baselines"]["B-1L"] == ["L03.H01", "L03.H02", "L03.H06"]  # MD-1's committed prefix
    assert sets["coincides"]["B-DLA"] and sets["coincides"]["B-TOP"]  # the review's finding: both equal T on 160M's D1
    assert sets["baselines"]["B-ATTN"] == ["L11.H00", "L11.H05", "L11.H10"]
    assert len(sets["random"]) == 10 and all(len(item) == 3 for item in sets["random"])
    for item in sets["random"]:
        assert [md1.label_parts(label)[0] for label in item] == [3, 7, 11] and not set(item) & set(t)
    again = md2.comparison_sets(t, stages, attention=section["attention"], singleton_d1=section["singleton_d1"], dla=section["dla"], n_heads=12)
    assert again == sets  # the sampler is pinned


def test_a_single_stage_read_has_no_one_layer_baseline():
    section = _section("md1-record.json")
    sets = md2.comparison_sets(("L03.H04",), [(3, 0.844)], attention=section["attention"], singleton_d1=section["singleton_d1"], dla=section["dla"], n_heads=8)
    assert not sets["multi_stage"] and "B-1L" not in sets["baselines"]


def test_carries_beats_and_holm():
    frames = [f"f{i}" for i in range(36)]
    weak = {f: False for f in frames}
    rec = {f: 0.8 for f in frames}
    assert md2.carries(rec, {f: 0.9 for f in frames}, {f: 0.7 for f in frames}, weak, frames)["label"] == "CARRIES"
    assert md2.carries(rec, {f: 0.9 for f in frames}, {f: 0.4 for f in frames}, weak, frames)["label"] == "CARRIES_SUFFICIENCY_ONLY"
    assert md2.carries(rec, {f: 0.4 for f in frames}, {f: 0.9 for f in frames}, weak, frames)["label"] == "CARRIES_NECESSITY_ONLY"
    nine_weak = {f: i < 10 for i, f in enumerate(frames)}
    assert md2.carries(rec, {f: 0.9 for f in frames}, {f: 0.7 for f in frames}, nine_weak, frames)["label"] == "NOT_CARRIES"  # 26 < 27
    result = md2.beats(rec, {f: 0.6 for f in frames}, weak, frames)
    assert result["wins"] == 36 and result["p"] == Fraction(1, 2 ** 36)
    exact = md2.beats({f: 0.75 for f in frames}, {f: 0.625 for f in frames}, weak, frames, margin=0.125)
    assert exact["wins"] == 0 and exact["p"] == 1  # a difference of exactly the margin is a loss (binary-exact values)
    assert md2.binomial_tail(25, 36) < Fraction(1, 40) < md2.binomial_tail(24, 36)  # one test at 0.025: 25 of 36; Holm over 4: 26/26/26/25
    decisions = md2.holm({"R": Fraction(1, 1000), "B": Fraction(1, 50), "C": Fraction(1, 30)})
    assert decisions == {"R": True, "B": False, "C": False}


@pytest.mark.parametrize("kwargs, label", [
    ({"incident": True, "chain": None}, "NOT_EVALUABLE_INCIDENT"),
    ({"chain": md2.Chain(md2.STOP_BEHAVIOR, None, None, {})}, "NOT_EVALUABLE_BEHAVIOR"),
    ({"chain": md2.Chain(md2.STOP_NO_COMPACT_READ, None, None, {}), "positive_control": "NOT_CARRIES"}, "MD2_STOPPED_NO_COMPACT_READ"),
    ({"precondition_met": False, "positive_control": "NOT_CARRIES"}, "MD2_FOUND_CONFIRMATION_NOT_EVALUABLE"),
    ({"carries_label": "CARRIES_SUFFICIENCY_ONLY"}, "MD2_READ_NOT_CONFIRMED"),
    ({"beats_random": False}, "MD2_READ_NOT_SPECIFIC"),
    ({"multi_stage": False}, "SINGLE_STAGE_READ_TRANSFERS"),
    ({"beats_one_layer": False}, "MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER"),
    ({}, "MULTI_STAGE_READ_TRANSFERS"),
    ({"positive_control": "NOT_CARRIES"}, "MULTI_STAGE_READ_TRANSFERS_POSITIVE_CONTROL_FAILED"),
    ({"positive_control": "NOT_EVALUABLE"}, "MULTI_STAGE_READ_TRANSFERS_POSITIVE_CONTROL_NOT_EVALUABLE"),
    ({"incident": True, "positive_control": "NOT_CARRIES"}, "NOT_EVALUABLE_INCIDENT"),  # the first matching row applies
])
def test_the_ordered_outcome_table(kwargs, label):
    base = {"incident": False, "chain": md2.Chain(None, ("L03.H01", "L07.H07"), 2, {}), "precondition_met": True, "carries_label": "CARRIES",
            "beats_random": True, "multi_stage": True, "beats_one_layer": True, "positive_control": "CARRIES"}
    assert md2.answer_410(**{**base, **kwargs}) == label


def test_the_second_pass_fills_a_stage_when_the_first_finds_nothing():
    attention = {"L01.H00": 0.5, "L01.H01": 0.4, "L01.H02": 0.3}
    singleton = {"L01.H00": 0.5, "L01.H01": 0.25, "L01.H02": 0.05}
    r_c = {0: 1.0, 1: 0.95, 2: 0.05}  # one stage at L1 (Δ 0.9)
    records = md2.stage_records(r_c, 3, attention, singleton, 3)
    filled = md2.stage_records(r_c, 3, attention, singleton, 3, fill=True)
    assert records[0]["heads"] == ["L01.H00"] and filled[0]["heads"] == ["L01.H00", "L01.H01", "L01.H02"]
    first, second = ("L01.H00",), ("L01.H00", "L01.H01", "L01.H02")
    chain = md2.decide(behavior_record={"passes": True}, r_c=r_c, n_layers=3, records=records, filled=filled,
                       joint_d1={first: 0.5, second: 0.78}, joint_d2={second: 0.7})
    assert chain.found and chain.read_set == second and chain.detail["pass"] == 2
    stop = md2.decide(behavior_record={"passes": True}, r_c=r_c, n_layers=3, records=records, filled=filled,
                      joint_d1={first: 0.5, second: 0.6}, joint_d2={})
    assert stop.stop == md2.STOP_NO_COMPACT_READ


def test_md1_would_accept_70m_layer_3_but_no_160m_layer():
    assert md2.md1_accepts(_r_c(_section("md1-record.json")), 6, 3)
    assert not any(md2.md1_accepts(_r_c(_section("discovery-160m.json")), 12, layer) for layer in range(12))


def test_the_median_treats_weak_frames_as_worst():
    assert md2.median([md2.WORST, 1.0, 2.0]) == 1.0 and math.isinf(md2.median([md2.WORST, md2.WORST, 1.0]))


def test_md1_s_own_prefixes_never_fill_below_the_attention_floor():
    """Revision 4, N8: MD-1's k-head prefix is the first k ranked candidates, or none (the 70M and 160M prefixes are the
    ones 102's round 2 measured)."""
    section = _section("md1-record.json")
    assert md2.md1_prefix(3, 2, section["attention"], section["singleton_d1"], 8) == ("L03.H04", "L03.H07")
    assert md2.md1_prefix(3, 3, section["attention"], section["singleton_d1"], 8) == ("L03.H04", "L03.H07", "L03.H02")
    big = _section("discovery-160m.json")
    assert md2.md1_prefix(3, 3, big["attention"], big["singleton_d1"], 12) == ("L03.H01", "L03.H06", "L03.H02")
    attention = {md1.head_label(1, 0): 0.5, md1.head_label(1, 1): 0.05}
    assert md2.md1_prefix(1, 2, attention, {md1.head_label(1, 0): 0.3, md1.head_label(1, 1): 0.2}, 2) is None


def test_the_robustness_map_on_the_committed_160m_numbers():
    section = _section("discovery-160m.json")
    r_c = _r_c(section)
    records = md2.stage_records(r_c, 12, section["attention"], section["singleton_d1"], 12)
    path = md2.greedy_sets(records)
    diagnostic = json.loads((EXP102 / "post-closure-2026-10-17/chain_diagnostic.json").read_text(encoding="utf-8"))["results"]
    names = ("L3", "L3+L7", "L3+L7+L11", "chain4")
    joint_d1 = {heads: diagnostic[name]["D1"] for heads, name in zip(path, names)}
    joint_d2 = {heads: diagnostic[name]["D2"] for heads, name in zip(path, names)}
    cells = {(cell["rule"], cell["value"]): cell for cell in md2.robustness_map(
        behavior_record=section["behavior"], r_c=r_c, n_layers=12, attention=section["attention"], singleton_d1=section["singleton_d1"],
        n_heads=12, joint_d1=joint_d1, joint_d2=joint_d2)}
    assert len(cells) == len(md2.ROBUSTNESS) == 10
    assert cells[("joint", -0.1)]["decision"]["read_set"] == ["L03.H01", "L07.H07"]  # j = 2 (0.696) passes 0.60 on D1, 0.657 ≥ 0.50 on D2
    assert cells[("joint", 0.1)]["decision"]["read_set"] == ["L03.H01", "L07.H07", "L11.H00"]  # j = 3 (0.814 / 0.811) passes 0.80 / 0.70
    for key in (("max_stages", 4), ("max_stages", 8), ("stage_floor", 0.1), ("coverage", 0.7)):
        assert cells[key]["decision"]["read_set"] == ["L03.H01", "L07.H07", "L11.H00"], key
    assert all(cell["decision"] is not None or cell["unmeasured"] for cell in cells.values())


def test_the_bootstrap_interval_and_a_zero_shift():
    assert md2.bootstrap_interval([0.7] * 36) == (0.7, 0.7)
    low, high = md2.bootstrap_interval([index / 35 for index in range(36)])
    assert 0.3 < low < 0.5 < high < 0.7 and md2.bootstrap_interval([index / 35 for index in range(36)]) == (low, high)  # seeded
    low, high = md2.bootstrap_interval([0.9] * 30 + [md2.WORST] * 6)
    assert low == high == 0.9
    assert all(math.isnan(value) for value in md2.shares(0.0, 0.0, 0.0).values())  # a weak frame's values: never an exception

