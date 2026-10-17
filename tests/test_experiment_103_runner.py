"""Experiment 103's runner (design revision 3), tier B: the C₃ arm grammar, the score and the ordered answer on
synthetic measurements, the human check, and MD-1's tables recomputed from 102's archive. No model loads here."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _load_runner():
    name = "experiment_103_run_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/103-multi-stage-read-discovery/run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load_runner()
md1, md2, pm = run.md1, run.md2, run.pm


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
    assert run.Runner.model_label(score, _lock([[3, 0.8]]), None)["label"] == "CONFIRMATION_NOT_EVALUABLE"


def _answer(p410_values, p70_values, stages=([3, 0.42], [7, 0.29]), discovery_status="result"):
    runner = run.Runner()
    lock = {"models": {"p70": {**_lock([[3, 0.844]]), "arms": {name: [] for name in p70_values}},
                       "p410": {**_lock([list(item) for item in stages]), "arms": {name: [] for name in p410_values}}}}
    results = {"p70": {"score": run.Runner.score(_measured(p70_values), lock["models"]["p70"])},
               "p410": {"score": run.Runner.score(_measured(p410_values), lock["models"]["p410"])}}
    discovery = {"status": discovery_status, "stop": None if discovery_status == "result" else "NO_COMPACT_READ",
                 "md2": {"chain": {"read_set": ["L03.H01", "L07.H07"] if discovery_status == "result" else None, "stages": 2}}}
    return runner.answer(lock, discovery, results, {})


def test_the_ordered_answer_end_to_end():
    good = {"T": (0.85, 0.75), "B-1L": (0.45, 0.35), **{f"R{i}": (0.12, 0.08) for i in range(10)}}
    control = {"T": (0.86, 0.80), **{f"R{i}": (0.1, 0.1) for i in range(10)}}
    answer = _answer(good, control)
    assert answer["p410"] == "MULTI_STAGE_READ_TRANSFERS" and answer["H4"] == "T70_CARRIES" and answer["H3"] == "T160_NOT_LOCKED"
    assert answer["baselines"]["p410"] == {"B-DLA": "COINCIDES", "B-ATTN": "NOT_BEATS", "B-TOP": "COINCIDES"}
    weak_control = {"T": (0.3, 0.2), **{f"R{i}": (0.1, 0.1) for i in range(10)}}
    assert _answer(good, weak_control)["p410"] == "MULTI_STAGE_READ_TRANSFERS_POSITIVE_CONTROL_FAILED"
    no_better = {"T": (0.85, 0.75), "B-1L": (0.84, 0.74), **{f"R{i}": (0.12, 0.08) for i in range(10)}}
    assert _answer(no_better, control)["p410"] == "MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER"
    assert _answer(good, weak_control, discovery_status="stop")["p410"] == "MD2_STOPPED_NO_COMPACT_READ"  # a stop takes no suffix


def test_the_human_check_validator():
    rows = {str(number): {"decision": "keep"} for number in (*run.RESERVE, *(n for n, _ in run.CANDIDATES))}
    check = {"experiment": "103", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-17", "decisions": rows}
    assert len(run.Runner.validate_human_check(check)) == 60
    rows["119"] = {"decision": "flag"}
    with pytest.raises(run.PhaseError, match="a flag needs a reason"):
        run.Runner.validate_human_check(check)
    del rows["119"]
    with pytest.raises(run.PhaseError, match="exactly the 7 reserve frames and the 53 candidates"):
        run.Runner.validate_human_check(check)


@pytest.mark.skipif(not (ROOT / run.ARCHIVES["p70"]).exists(), reason="102's 70M archive is a local, git-ignored file")
def test_md1_s_tables_recompute_from_102_s_archive():
    import torch

    record = json.loads((ROOT / "experiments/102-blind-read-discovery-transfer/md1-record.json").read_text(encoding="utf-8"))["retrodiction"]["md1"]
    saved = torch.load(ROOT / run.ARCHIVES["p70"], weights_only=False)
    ids = sorted(saved["contrasts"])
    d1 = record["d1"]
    frames = {entry: None for entry in ids}
    inputs_frames = run.run102.load_production_inputs(ROOT, run.run102._git_tracked).d_frames
    frame_of = {frame.frame_id: frame for frame in inputs_frames}
    assert set(frames) == set(frame_of)
    tables = run.Runner.tables(saved, [f.frame_id for f in inputs_frames], d1, frame_of, 6, 8)
    for key in ("attention", "singleton_d1"):
        assert max(abs(float(tables[key][label]) - float(record[key][label])) for label in record[key]) < run.MATCH_TOLERANCE
    assert tables["behavior"]["count"] == 36
