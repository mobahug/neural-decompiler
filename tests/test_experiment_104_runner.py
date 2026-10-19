"""Experiment 104's runner (design revision 4), tier B: the control sets on the real committed 103 records (no model), the
pure statistics, and, on TinyPlural worlds (103's fakes, with fake 102/103 records made by 103's own round code), every
phase's state machine: the reproduction gate, the lock, the one-shot confirm, its recovery and the report's G0."""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

import test_experiment_103_runner as t103
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_transfer as rt
from neural_decompiler import readout_calibration as rc

ROOT = Path(__file__).parents[1]


def _load_runner():
    name = "experiment_104_run_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/104-read-specificity-controls/run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load_runner()
md1, md2 = run.md1, run.md2


# ---------------------------------------------------------------------------
# The pure parts, and the plan on the real committed records.


def test_draw_sets_enumerates_small_pools_and_samples_large_ones_deterministically():
    pool = [md1.head_label(layer, h) for layer in range(2) for h in range(4)]
    assert run.draw_sets(pool, 1, 50, 1) == [[label] for label in pool]  # 8 ≤ 50: every set once
    assert run.draw_sets(pool, 2, 100, 1) == [list(c) for c in __import__("itertools").combinations(pool, 2)]  # 28 ≤ 100
    big = [md1.head_label(layer, h) for layer in range(10) for h in range(8)]
    a, b = run.draw_sets(big, 3, 100, run.SEED_ALL), run.draw_sets(big, 3, 100, run.SEED_ALL)
    assert a == b and len(a) == 100 and all(len(set(s)) == 3 and s == sorted(s, key=md1.label_parts) for s in a)
    with pytest.raises(run.PhaseError, match="fewer than"):
        run.draw_sets(pool[:1], 2, 10, 1)


def test_the_nearest_rank_is_exact():
    assert run.nearest_rank(list(range(100))) == 94  # the 95th smallest
    assert run.nearest_rank(list(range(50))) == 47  # the 48th
    assert run.nearest_rank(list(range(47))) == 44  # the 45th
    assert run.nearest_rank(list(range(18))) == 17  # the maximum


def test_the_plan_on_103_s_committed_records():
    runner = run.Runner()
    records = {name: json.loads((ROOT / run.EXP103 / run.RECORDS_103[name]).read_text()) for name in ("md2", "discovery")}
    reads = runner.reads(records)
    plan = runner.plan_for("p410", reads["p410"])
    assert plan["T"] == ["L07.H02", "L07.H10", "L17.H04"] and len(plan["pools"]["N-ALL"]) == 381 and len(plan["pools"]["N-CUE"]) == 97
    assert plan["n_best"] == {"singleton": ["L21.H02", "L22.H11", "L23.H13"], "dla": ["L22.H11", "L23.H11", "L23.H13"]}
    assert plan["members"] == {"L07.H02": ["L07.H10", "L17.H04"], "L07.H10": ["L07.H02", "L17.H04"], "L17.H04": ["L07.H02", "L07.H10"]}
    assert plan["selection"] == {"B-DLA": ["L07.H02", "L17.H04", "L23.H13"], "B-TOP": ["L07.H02", "L17.H04", "L22.H11"]}
    assert plan["selection_coincides"] == {"B-DLA": False, "B-TOP": False}
    assert [plan["descriptive"][f"GREEDY+{i}"] for i in (1, 2, 3)][0] == ["L07.H02", "L07.H10", "L17.H04", "L23.H13"]
    assert len(plan["nulls"]["N-ALL"]) == 100 and len(plan["nulls"]["N-CUE"]) == 50
    p70 = runner.plan_for("p70", reads["p70"])
    assert len(p70["nulls"]["N-ALL"]) == 47 and len(p70["nulls"]["N-CUE"]) == 18 and p70["members"] == {}  # enumerated
    assert p70["n_best"] == {"singleton": ["L05.H07"], "dla": ["L05.H07"]} and all(p70["selection_coincides"].values())
    p160 = runner.plan_for("p160", reads["p160"])
    assert p160["n_best"]["singleton"] == p160["n_best"]["dla"] == ["L09.H03", "L10.H09", "L11.H07"] and all(p160["selection_coincides"].values())
    sets, names = run.plan_arms(plan)
    assert names["T"] == "S0" and sets["S0"] == plan["T"] and len(set(map(tuple, sets.values()))) == len(sets)
    assert names["B-DLA"] == names["DLA-TOP3"] and names["MEMBER-L07.H10"] == names["DLA-TOP2"]  # a set measured once, under every name


def _measured(values: dict[str, tuple[float, float]], names: dict[str, str], frames: int = 36, full: float = -3.0) -> dict:
    out = {"full": {}, "shares": {}}
    for index in range(frames):
        f = f"f{index:02d}"
        out["full"][f] = full
        out["shares"][f] = {}
        for name, (ins, blk) in values.items():
            out["shares"][f][names[name]] = md2.shares(ins * full, (1 - blk) * full, full)
    return out


def _synthetic_lock(t_values=(0.85, 0.75), best=(0.2, 0.1), member=(0.5, 0.4), selection=(0.8, 0.7), random=(0.0, 0.0), cue=(0.05, 0.05)):
    plan = {"T": ["L01.H00", "L02.H00"], "nulls": {"N-ALL": [["L00.H00", "L00.H01"]] * 4, "N-CUE": [["L00.H02", "L00.H03"]] * 2},
            "n_best": {"singleton": ["L03.H00", "L03.H01"], "dla": ["L03.H00", "L03.H02"]},
            "members": {"L01.H00": ["L02.H00"], "L02.H00": ["L01.H00"]}, "selection": {"B-DLA": ["L01.H00", "L03.H00"], "B-TOP": ["L01.H00", "L02.H00"]},
            "selection_coincides": {"B-DLA": False, "B-TOP": True}, "descriptive": {}}
    sets, names = run.plan_arms(plan)
    values = {"T": t_values, "N-ALL-000": random, "N-CUE-000": cue, "N-BEST-SINGLETON": best, "N-BEST-DLA": best,
              "MEMBER-L01.H00": member, "MEMBER-L02.H00": member, "B-DLA": selection}
    return {"plan": plan, "sets": sets, "names": names}, values


def test_the_score_and_the_answer_on_synthetic_measurements():
    model_lock, values = _synthetic_lock()
    measured = _measured(values, model_lock["names"])
    score = run.Runner.score(measured, model_lock)
    assert score["carries"]["label"] == "CARRIES" and all(score["specificity"]["holm"].values())
    answer = run.Runner.model_answer(score, model_lock, None)
    assert answer["label"] == "READ_SET_SPECIFIC" and answer["members"] == {"L01.H00": "NEEDED", "L02.H00": "NEEDED"}
    assert answer["selection"] == {"B-DLA": "NOT_BEATS", "B-TOP": "COINCIDES"}  # T 0.80 vs 0.75: within the margin
    hard_lock, hard_values = _synthetic_lock(best=(0.8, 0.7))
    hard = run.Runner.model_answer(run.Runner.score(_measured(hard_values, hard_lock["names"]), hard_lock), hard_lock, None)
    assert hard["label"] == "READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS" and hard["nulls"]["BEATS_RANDOM_HEADS"] == "BEATS"
    weak_lock, weak_values = _synthetic_lock(t_values=(0.4, 0.3))
    weak = run.Runner.model_answer(run.Runner.score(_measured(weak_values, weak_lock["names"]), weak_lock), weak_lock, None)
    assert weak["label"] == "READ_NOT_REPLICATED" and weak["carries"] == "NOT_CARRIES" and set(weak["members"].values()) == {"NOT_TESTED"}
    assert weak["selection"] == {"B-DLA": "NOT_TESTED", "B-TOP": "COINCIDES"}


def _answer(model_lock: dict, values: dict, *, full: float = -3.0) -> dict:
    return run.Runner.model_answer(run.Runner.score(_measured(values, model_lock["names"], full=full), model_lock), model_lock, None)


def test_rows_two_four_and_five_and_the_selection_verdict_in_rows_one_and_two():
    lock4, values4 = _synthetic_lock(random=(0.8, 0.7))  # a random set within the margin of T in every frame
    row4 = _answer(lock4, values4)
    assert row4["label"] == "READ_NOT_SPECIFIC_VS_RANDOM_HEADS" and row4["nulls"]["BEATS_RANDOM_HEADS"] == "NOT_BEATS"
    assert row4["nulls"]["BEATS_CUE_ATTENDING_HEADS"] == "BEATS"  # each null's outcome is appended, whatever the row
    lock5, values5 = _synthetic_lock(cue=(0.8, 0.7))
    row5 = _answer(lock5, values5)
    assert row5["label"] == "READ_NOT_SPECIFIC_VS_CUE_ATTENDING_HEADS" and row5["nulls"]["BEATS_RANDOM_HEADS"] == "BEATS"
    lock2, values2 = _synthetic_lock()
    row2 = _answer(lock2, values2, full=-0.5)  # every frame weak: the precondition fails
    assert row2 == {"label": "CONFIRMATION_NOT_EVALUABLE", "selection": {"B-DLA": "NOT_TESTED", "B-TOP": "COINCIDES"}}
    row1 = run.Runner.model_answer(None, lock2, "an incident")
    assert row1 == {"label": "NOT_EVALUABLE_INCIDENT", "selection": {"B-DLA": "NOT_TESTED", "B-TOP": "COINCIDES"}}


def test_the_positive_control_suffix_qualifies_only_tested_outcomes():
    good_lock, good_values = _synthetic_lock()
    bad_lock, bad_values = _synthetic_lock(t_values=(0.4, 0.3))
    lock = {"models": {"p70": bad_lock, "p410": good_lock, "p160": bad_lock}}

    def scored(model_lock: dict, values: dict) -> dict:
        return {"score": run.Runner.score(_measured(values, model_lock["names"]), model_lock)}

    results = {"p70": scored(bad_lock, bad_values), "p410": scored(good_lock, good_values), "p160": scored(bad_lock, bad_values)}
    failed = run.Runner().answer(lock, results, {})
    assert failed["p70"]["label"] == "T70_READ_NOT_REPLICATED"
    assert failed["p410"]["label"] == "READ_SET_SPECIFIC_POSITIVE_CONTROL_FAILED"
    assert failed["p410"]["members"] == {"L01.H00": "NEEDED_POSITIVE_CONTROL_FAILED", "L02.H00": "NEEDED_POSITIVE_CONTROL_FAILED"}
    assert failed["p410"]["selection"] == {"B-DLA": "NOT_BEATS_POSITIVE_CONTROL_FAILED", "B-TOP": "COINCIDES"}
    assert failed["p160"]["label"] == "T160_READ_NOT_REPLICATED_POSITIVE_CONTROL_FAILED"
    assert set(failed["p160"]["members"].values()) == {"NOT_TESTED"} and failed["p160"]["selection"] == {"B-DLA": "NOT_TESTED", "B-TOP": "COINCIDES"}
    lock["models"]["p70"] = good_lock
    results["p70"] = scored(good_lock, good_values)
    unevaluable = run.Runner().answer(lock, results, {"p70": "interrupted"})
    assert unevaluable["p70"] == {"label": "T70_NOT_EVALUABLE_INCIDENT", "selection": {"B-DLA": "NOT_TESTED", "B-TOP": "COINCIDES"}}
    assert unevaluable["p410"]["label"] == "READ_SET_SPECIFIC_POSITIVE_CONTROL_NOT_EVALUABLE"
    assert unevaluable["p410"]["selection"] == {"B-DLA": "NOT_BEATS_POSITIVE_CONTROL_NOT_EVALUABLE", "B-TOP": "COINCIDES"}
    clean = run.Runner().answer(lock, results, {})
    assert clean["p410"]["label"] == "READ_SET_SPECIFIC" and clean["p410"]["selection"] == {"B-DLA": "NOT_BEATS", "B-TOP": "COINCIDES"}
    assert clean["p70"]["label"] == "T70_READ_SET_SPECIFIC"


def test_the_human_check_validator():
    rows = {str(number): {"decision": "keep", "text": text} for number, text in run.CANDIDATES}
    check = {"experiment": "104", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-18", "decisions": rows}
    assert len(run.Runner.validate_human_check(check)) == 46
    rows["197"] = {"decision": "flag"}
    with pytest.raises(run.PhaseError, match="a flag needs a reason"):
        run.Runner.validate_human_check(check)
    rows["197"] = {"decision": "flag", "reason": "a reason"}
    check["spares"] = {"188": {"decision": "flag", "reason": "comparable to 209"}, "186": {"decision": "keep"}}
    assert run.Runner.validate_human_check(check)[197] == "flag" and run.Runner.withdrawn_spares(check) == {188}
    check["spares"] = {"189": {"decision": "flag", "reason": "r"}}
    with pytest.raises(run.PhaseError, match="186, 187 and 188"):
        run.Runner.validate_human_check(check)
    check["spares"] = {"188": {"decision": "flag"}}
    with pytest.raises(run.PhaseError, match="flag with a reason"):
        run.Runner.validate_human_check(check)


# ---------------------------------------------------------------------------
# The TinyPlural worlds.

N_C = 6


def c4_frames() -> list[pm.Frame]:
    return t103.frames_named("coordinated-adjective-104", 900, N_C)


class World(t103.World):
    """103's world, with 104's setup and records."""

    @property
    def setup104(self) -> Any:
        return run.Setup("test", dict(self.configs), tuple(frame.frame_id for frame in t103.d_frames()), N_C, N_C - 1)

    def runner104(self, **overrides: Any) -> Any:
        options = dict(root=self.root, setup=self.setup104, model_loader=self.load_model, tokenizer_loader=lambda spec: object(), inputs_loader=self.inputs,
                       snapshot_verifier=lambda config: None, tracked=lambda path: Path(path).exists(), clean=lambda path: True, head=self.head,
                       changed_paths=self.changed_paths, uncommitted=lambda: list(self.dirty), versions=lambda: {"torch": torch.__version__},
                       log=self.messages.append)
        options.update(overrides)
        return run.Runner(**options)

    def file104(self, name: str) -> Path:
        return self.root / run.EXPERIMENT_DIR / name

    def state104(self) -> dict[str, Any]:
        return json.loads((self.root / "outputs/experiment-104/results.json").read_text(encoding="utf-8"))


def make_world(root: Path, *, perturb: float = 0.0, drift: bool = False) -> World:
    """103's world with every model's planted agreement on D, C₃ and C₄; 103's records made by 103's own analysis."""
    base = t103.make_world(root)
    world = World(**{name: getattr(base, name) for name in ("root", "models", "configs", "nouns", "expected", "thresholds")})
    for index, (tag, model) in enumerate(world.models.items()):
        t103.plant_number_agreement(model, (*t103.d_frames(), *t103.c3_frames(), *c4_frames()), world.nouns, seed=10 + index)
    inputs = world.inputs(root, None)
    records, archives = {}, {}
    paths = {"p70": run.run103.ARCHIVES["p70"], "p160": run.run103.ARCHIVES["p160"], "p410": "outputs/experiment-103/measurements/discover-p410.pt"}
    for tag in ("p70", "p160", "p410"):
        made = t103._measure_archive(root / "rec", tag, world.models[tag], world.configs[tag], world.nouns, world.setup, inputs)
        record = made["record"]
        if perturb:  # 103's committed joints, nudged: the reproduction gate must catch it as a code defect
            key = "+".join(run.canonical_heads(record["chain"]["read_set"]))
            first = sorted(record["per_frame"][key])[0]
            record["per_frame"][key][first] += perturb
        saved = made["saved"]
        if drift and tag == "p410":  # the archive's plain contrast drifts: an environment mismatch, not a code defect
            first = sorted(saved["contrasts"])[0]
            tag_ref = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
            saved["contrasts"][first][tag_ref] = saved["contrasts"][first][tag_ref] + 1e-12
        path = root / paths[tag]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, path)
        archives[tag] = {"path": paths[tag], "sha256": rc.file_sha256(path)}
        records[tag] = record
    records["p410"]["measurements"] = {"file": archives["p410"]["path"], "sha256": archives["p410"]["sha256"]}
    exp103 = root / run.EXP103
    t103._write_json(exp103 / "md2-record.json", {"models": {"p70": records["p70"], "p160": records["p160"]},
                                                   "archives": {"p70": archives["p70"], "p160": archives["p160"]}})
    t103._write_json(exp103 / "discovery-410m.json", {"md2": records["p410"]})
    t103._write_json(exp103 / "confirmation-103.json", {"frames": [{**frame.to_dict(), "number": 113 + i} for i, frame in enumerate(t103.c3_frames())]})
    t103._write_json(exp103 / "human-linguistic-check.json", {"decisions": {str(n): {"decision": "keep"} for n in (186, 187, 188)}}, digest=False)
    state103 = {"ledgers": {}, "raw_frames": {}}
    (root / "outputs/experiment-103").mkdir(parents=True, exist_ok=True)
    (root / "outputs/experiment-103/results.json").write_text(pm.canonical_json({**state103, "state_sha256": pm.sha256_text(pm.canonical_json(state103))}) + "\n")
    return world


def freeze(world: World) -> Any:
    runner = world.runner104()
    state = runner.load_state()
    written = runner.write_file("confirmation", {"kind": "a test world's C₄", "frames": [{**f.to_dict(), "number": 190 + i} for i, f in enumerate(c4_frames())],
                                                 **runner.provenance()})
    state["confirmation_sha256"] = rc.file_sha256(written)
    state["phases"]["freeze"] = {"status": "complete"}
    runner.write_state(state)
    return runner


def through(world: World, last: str) -> Any:
    runner = freeze(world)
    for phase in ("reproduce", "lock", "confirm", "report"):
        code = getattr(runner, phase)()
        assert code == 0, (phase, code, world.messages[-3:])
        if phase == last:
            return runner
    return runner


@pytest.fixture(scope="module")
def world_root(tmp_path_factory: Any) -> Path:
    return tmp_path_factory.mktemp("w104")


def test_production_refuses_a_test_world(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    with pytest.raises(run.PhaseError, match="real repository"):
        run.Runner(setup=world.setup104)
    assert run.Runner().production


def test_every_phase_runs_once_end_to_end_with_g0(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "report")
    state = world.state104()
    assert state["phases"]["reproduce"]["status"] == "passed" and state["phases"]["confirm"]["status"] == "complete"
    reproduction = json.loads(world.file104("reproduction.json").read_text())
    assert all(model["max_difference"] <= run.MATCH_TOLERANCE for model in reproduction["models"].values())
    lock = json.loads(world.file104("preregistration-lock.json").read_text())
    result = json.loads(world.file104("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70", "p160", "p410"} and not result["incidents"]
    for tag in run.MODEL_ORDER:
        accounting = result["results"][tag]["accounting"]
        assert accounting["planned"] == accounting["executed"] == len(lock["models"][tag]["manifest"])
    assert result["answer"]["p410"]["label"] and result["answer"]["p160"]["label"].startswith("T160_") and result["answer"]["p70"]["label"].startswith("T70_")
    report = world.file104("report.md").read_text()
    assert "## p410" in report and "| T > N-ALL |" in report and "the five distinct sets with the largest measured median rec" in report
    assert "median ins [95 % CI]" in report
    assert runner.report() == 0
    with pytest.raises(run.PhaseError, match="runs once"):
        runner.confirm()


def test_a_reproduction_mismatch_is_counted_and_a_second_ends_104(tmp_path: Path) -> None:
    world = make_world(tmp_path, perturb=1e-6)
    runner = freeze(world)
    assert runner.reproduce() == 2
    block = world.state104()["phases"]["reproduce"]
    assert block["status"] == "incident" and block["attempts"][-1]["outcome"] == "mismatch"
    with pytest.raises(run.PhaseError, match="--defect-review"):
        runner.reproduce()
    review = world.review("r104.md")
    with pytest.raises(run.PhaseError, match="committed fix"):
        runner.reproduce(defect_review=review)
    world.commit_change("src/neural_decompiler/read_chain.py")
    assert runner.reproduce(defect_review=world.review("r104b.md")) == 2
    assert world.state104()["phases"]["reproduce"]["status"] == "ended"
    with pytest.raises(run.PhaseError, match="reproduction.json must be committed"):
        runner.lock()


def test_a_confirm_interrupted_before_its_first_ledger_is_withdrawn(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "lock")
    world.load_interrupt = {"p70"}  # 70M loads first
    with pytest.raises(KeyboardInterrupt):
        runner.confirm()
    assert "confirm" not in world.state104()["phases"] and not world.file104("confirm-result.json").exists()
    world.load_interrupt = set()
    assert runner.confirm() == 0


def test_a_killed_confirm_is_settled_by_the_report(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "confirm")
    complete = world.state104()["phases"]["confirm"]["models"]
    original = json.loads(world.file104("confirm-result.json").read_text())
    base = {key: value for key, value in original.items() if key not in ("results", "incidents", "answer", "run", "content_sha256")}
    world.file104("confirm-result.json").unlink()
    state = runner.load_state()
    block = state["phases"]["confirm"]
    block.pop("status")
    block["models"] = {"p70": complete["p70"], "p410": complete["p410"]}  # killed during 160M's runs
    block["running"] = {"run": "killed", "base": base, "commit": world.head(), "at": "t"}
    runner.write_state(state)
    assert runner.report() == 0
    result = json.loads(world.file104("confirm-result.json").read_text())
    assert set(result["results"]) == {"p70", "p410"} and set(result["incidents"]) == {"p160"} and result["run"] == "killed"
    assert result["answer"]["p160"]["label"] == "T160_NOT_EVALUABLE_INCIDENT"
    assert not result["answer"]["p410"]["label"].endswith("_POSITIVE_CONTROL_NOT_EVALUABLE")  # 70M completed first, so its outcome stands


def test_the_lock_needs_the_reproduction_and_confirm_re_derives_it(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = freeze(world)
    with pytest.raises(run.PhaseError, match="reproduction.json must be committed"):
        runner.lock()
    assert runner.reproduce() == 0 and runner.lock() == 0
    lock = json.loads(world.file104("preregistration-lock.json").read_text())
    lock["models"]["p410"]["sets"]["S0"] = lock["models"]["p410"]["sets"]["S1"]
    lock.pop("content_sha256")
    t103._write_json(world.file104("preregistration-lock.json"), lock)
    world.file104("preregistration.md").write_text(runner.render_preregistration(json.loads(world.file104("preregistration-lock.json").read_text())))
    with pytest.raises(run.PhaseError, match="not the ones its records give"):
        runner.confirm()


def test_the_report_refuses_a_score_its_measurements_do_not_give(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "confirm")
    result = json.loads(world.file104("confirm-result.json").read_text())
    result["results"]["p410"]["score"]["precondition"]["count"] -= 1
    result.pop("content_sha256")
    t103._write_json(world.file104("confirm-result.json"), result)
    with pytest.raises(run.PhaseError, match="G0"):
        runner.report()


def test_an_environment_mismatch_stops_for_review_and_is_not_a_code_defect(tmp_path: Path) -> None:
    world = make_world(tmp_path, drift=True)
    runner = freeze(world)
    assert runner.reproduce() == 2
    block = world.state104()["phases"]["reproduce"]
    assert block["status"] == "environment_mismatch" and block["attempts"][-1]["outcome"] == "environment_mismatch"
    with pytest.raises(run.PhaseError, match="--defect-review"):
        runner.reproduce()
    with pytest.raises(run.PhaseError, match="reproduction.json must be committed"):
        runner.lock()
    with pytest.raises(run.PhaseError, match="design revision"):
        runner.reproduce(defect_review=world.review("decision.md"))  # a review alone is not a design revision (design §8)
    world.commit_change(run.DESIGN["path"])
    assert runner.reproduce(defect_review=world.review("decision-b.md")) == 2  # the reviewed revision; the drift remains
    block = world.state104()["phases"]["reproduce"]
    assert block["status"] == "environment_mismatch" and len(block["attempts"]) == 2  # never counted toward the end of 104
    assert all(rc.file_sha256(world.root / a["measurements"]["file"]) == a["measurements"]["sha256"] for a in block["attempts"])


def test_the_reproduction_record_holds_the_three_checks_and_the_smoke_test(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = freeze(world)
    assert runner.reproduce() == 0
    record = json.loads(world.file104("reproduction.json").read_text())
    assert rc.file_sha256(world.root / record["measurements"]["file"]) == record["measurements"]["sha256"]
    saved = torch.load(world.root / record["measurements"]["file"], weights_only=False)
    assert set(saved) == set(run.MODEL_ORDER)
    for tag, model in record["models"].items():
        assert model["plain_contrasts_equal"] and model["head_results_equal"] and model["max_difference"] <= run.MATCH_TOLERANCE
        assert model["largest_differences"] == {"plain_contrasts": 0.0, "head_results": 0.0}
        assert model["smoke_u_out"]["heads"] == world.configs[tag].n_layers * world.configs[tag].n_heads - len(model["T"]) and len(model["smoke_u_out"]["shares"]) == 2



def test_a_reviewed_re_run_supersedes_an_uncommitted_lock_and_never_a_committed_one(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = freeze(world)
    assert runner.reproduce() == 0 and runner.lock() == 0
    uncommitted = world.runner104(tracked=lambda path: Path(path).exists() and Path(path).name not in ("preregistration-lock.json", "preregistration.md"))
    with pytest.raises(run.PhaseError, match="committed fix"):
        uncommitted.reproduce(defect_review=world.review("r104-s1.md"))
    assert world.file104("preregistration-lock.json").exists()  # a refused re-run removes nothing
    world.commit_change(run.RUNNER_PATH)
    assert uncommitted.reproduce(defect_review=world.review("r104-s1b.md")) == 0
    state = world.state104()
    assert "lock" not in state["phases"] and [a["outcome"] for a in state["phases"]["reproduce"]["attempts"]] == ["passed", "passed"]
    assert not world.file104("preregistration-lock.json").exists() and not world.file104("preregistration.md").exists()
    assert uncommitted.lock() == 0
    deleted = world.runner104(tracked=lambda path: True)  # a committed lock deleted from the working tree is still in the index
    kept = world.file104("preregistration-lock.json").read_bytes()
    world.file104("preregistration-lock.json").unlink()
    with pytest.raises(run.PhaseError, match="never rewritten"):
        deleted.lock()
    world.file104("preregistration-lock.json").write_bytes(kept)
    world.commit_change(run.RUNNER_PATH)
    with pytest.raises(run.PhaseError, match="once the lock is committed"):
        runner.reproduce(defect_review=world.review("r104-s1c.md"))  # every existing file tracked: the lock is committed
    world.file104("preregistration-lock.json").unlink()
    with pytest.raises(run.PhaseError, match="once the lock is committed"):
        deleted.reproduce(defect_review=world.review("r104-s1d.md"))
    assert world.file104("preregistration.md").exists()  # nothing removed


def test_confirm_refuses_inputs_the_lock_does_not_bind(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "lock")
    lock = json.loads(world.file104("preregistration-lock.json").read_text())
    lock["inputs_sha256"] = "0" * 64
    lock.pop("content_sha256")
    t103._write_json(world.file104("preregistration-lock.json"), lock)
    world.file104("preregistration.md").write_text(runner.render_preregistration(json.loads(world.file104("preregistration-lock.json").read_text())))
    with pytest.raises(run.PhaseError, match="inputs_sha256"):
        runner.confirm()
    assert "confirm" not in world.state104()["phases"]


def test_a_withdrawn_re_run_after_the_removal_leaves_a_consistent_state(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = freeze(world)
    assert runner.reproduce() == 0 and runner.lock() == 0
    uncommitted = world.runner104(tracked=lambda path: Path(path).exists() and Path(path).name not in ("preregistration-lock.json", "preregistration.md"))
    world.commit_change(run.RUNNER_PATH)
    review = world.review("r104-w.md")
    world.load_interrupt = {"p70"}  # 70M loads first, after the removal and the run mark, before any ledger
    with pytest.raises(KeyboardInterrupt):
        uncommitted.reproduce(defect_review=review)
    state = world.state104()
    assert not world.file104("preregistration-lock.json").exists() and "lock" not in state["phases"]
    assert "running" not in state["phases"]["reproduce"] and len(state["phases"]["reproduce"]["attempts"]) == 1
    with pytest.raises(run.PhaseError, match="scientific paths changed"):
        uncommitted.lock()  # the old reproduction no longer binds the runner
    world.load_interrupt = set()
    assert uncommitted.reproduce(defect_review=review) == 0 and uncommitted.lock() == 0  # withdrawn, so the same review stands


def test_a_stray_lock_or_rendering_before_any_attempt_is_refused(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = world.runner104(tracked=lambda path: Path(path).exists() and Path(path).name != "preregistration.md")
    freeze(world)
    world.file104("preregistration.md").write_text("stray\n")
    with pytest.raises(run.PhaseError, match="without a reproduction attempt"):
        runner.reproduce()
    assert world.file104("preregistration.md").read_text() == "stray\n"  # nothing removed


def test_after_confirm_neither_the_reproduction_nor_the_lock_re_runs(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    through(world, "confirm")
    uncommitted = world.runner104(tracked=lambda path: Path(path).exists() and Path(path).name not in ("preregistration-lock.json", "preregistration.md"))
    with pytest.raises(run.PhaseError, match="never rewritten"):
        uncommitted.lock()
    world.commit_change(run.RUNNER_PATH)
    with pytest.raises(run.PhaseError, match="confirm has started"):
        uncommitted.reproduce(defect_review=world.review("r104-c.md"))


def test_the_lock_checks_the_reproduction_s_saved_measurements(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = freeze(world)
    assert runner.reproduce() == 0
    record = json.loads(world.file104("reproduction.json").read_text())
    (world.root / record["measurements"]["file"]).write_bytes(b"not the measurements")
    with pytest.raises(run.PhaseError, match="saved measurements"):
        runner.lock()


def test_the_pinned_ledgers_must_all_be_present_and_authenticated() -> None:
    def authentication(**changes: Any) -> dict:
        out = {"102": {"authenticated": [n for n in run.LEDGERS["102"] if n != "contract|p160|a1"], "unauthenticated": ["contract|p160|a1"]},
               "103": {"authenticated": [n for n in run.LEDGERS["103"] if n != "contract|p410|a1"], "unauthenticated": [],
                       "authenticated_by_raw_prompts": ["contract|p410|a1"]}}
        for label, value in changes.items():
            out[label.replace("x", "")].update(value)
        return out

    run.Runner.require_authenticated(authentication())
    with pytest.raises(run.PhaseError, match="missing"):
        run.Runner.require_authenticated(authentication(x102={"authenticated": [n for n in run.LEDGERS["102"] if n not in ("contract|p160|a1", "stage1|p70")]}))
    with pytest.raises(run.PhaseError, match="not authenticated"):
        run.Runner.require_authenticated(authentication(x103={"authenticated": [n for n in run.LEDGERS["103"] if n not in ("contract|p410|a1", "confirm|p70")],
                                                              "unauthenticated": ["confirm|p70"]}))


def test_the_freeze_honours_the_check_and_withdraws_a_flagged_spare(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = world.runner104()
    rows = {str(number): {"text": text, "decision": "keep", "reason": ""} for number, text in run.CANDIDATES}
    rows["191"] = {"text": dict(run.CANDIDATES)[191], "decision": "flag", "reason": "a test flag"}
    check = {"experiment": "104", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-19", "decisions": rows,
             "spares": {"188": {"decision": "flag", "reason": "a test withdrawal"}}}
    world.file104(run.FILES["human_check"]).parent.mkdir(parents=True, exist_ok=True)
    world.file104(run.FILES["human_check"]).write_text(json.dumps(check))
    numbers = [*run.SPARES, *(number for number, _ in run.CANDIDATES)]
    made = dict(zip(numbers, t103.frames_named("coordinated-adjective-104", 1000, len(numbers))))
    runner.candidate_frames = lambda tokenizer, inputs: ([], {n: made[n] for n, _ in run.CANDIDATES}, {n: made[n] for n in run.SPARES})
    assert runner.freeze() == 0
    record = json.loads(world.file104(run.FILES["confirmation"]).read_text())
    assert record["selected"] == [186, 187, 190, 192, 193, 194]  # 188 withdrawn, 191 flagged; N_C = 6
    assert record["rejected"]["188"] == "withdrawn in the 104 check" and record["rejected"]["191"] == "flagged in the human check"
    assert record["human_check_sha256"] == rc.file_sha256(world.file104(run.FILES["human_check"]))
    with pytest.raises(run.PhaseError, match="never overwrites"):
        runner.freeze()
