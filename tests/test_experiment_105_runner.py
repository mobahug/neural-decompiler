"""Experiment 105's runner (design revision 3), tier B: the strict adapter and the pure parts, and, on TinyPlural worlds
(103's fakes, with fake 102/103/104 records made by MD-2's own round code and 104's plans), every phase's state machine:
the reproduction gate (a, b, e), the blind discovery through the adapter (the review's S2c rehearsal), the lock, the
one-shot confirm, its recovery and the report's G0."""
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
from neural_decompiler import cue_rotation as cr
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_transfer as rt
from neural_decompiler import readout_calibration as rc

ROOT = Path(__file__).parents[1]


def _load_runner():
    name = "experiment_105_run_test"
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/105-cross-template-read/run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load_runner()
md1, md2 = run.md1, run.md2
N = t103.N_D  # D₂ and C₂ hold as many frames as the test world's D, so one MD-2 setup serves both


# ---------------------------------------------------------------------------
# The pure parts.


def test_the_adapter_exposes_only_103_s_md2_code_and_105_s_executor() -> None:
    calls = []
    adapter = run.MD2Adapter(run.MD2Setup(), lambda *args, **kwargs: calls.append((args, kwargs)) or "ex")
    with pytest.raises(AttributeError, match="adapter does not provide"):
        adapter.state_path  # noqa: B018 - 103's paths are not reachable
    with pytest.raises(AttributeError, match="adapter does not provide"):
        adapter.provenance  # noqa: B018
    assert adapter.executor({}, "x", ["k"], model=None, config=None, forbidden={}, nouns=None, scorable=()) == "ex" and calls
    assert run.MD2Adapter.md2_rounds is run.run103.Runner.md2_rounds and run.MD2Adapter.analyse is run.run103.Runner.analyse
    assert adapter.joint_detail("JM", ("L01.H00",)) == "MD1P:L01.H00"  # 103's static helpers stay static
    assert run.MD2Setup().to_json() == {"d_split": 18, "thresholds": dict(md2.THRESHOLDS), "behavior_min": 30}


def test_the_core_outcome() -> None:
    assert run.core_outcome(None) == "NO_READ"
    assert run.core_outcome(["L07.H02", "L07.H10", "L17.H04"]) == "CORE_SAME"
    assert run.core_outcome(["L07.H02", "L23.H13"]) == "CORE_PARTIAL"
    assert run.core_outcome(["L07.H10", "L23.H13"]) == "CORE_NEITHER"


def test_the_rows_follow_the_design() -> None:
    assert [row[0] for row in run.D2_ROWS] == list(range(301, 337)) and [row[0] for row in run.C2_ROWS] == list(range(337, 373))
    assert [row[0] for row in run.SPARE_ROWS] == list(range(373, 385)) and all(row[1] is None for row in run.SPARE_ROWS)
    occupations = [row[2] for row in run.ROWS.values()]
    phrases = [row[3] for row in run.ROWS.values()]
    assert len(set(occupations)) == len(occupations) == 84 and len(set(phrases)) == len(phrases)
    assert run.text_of(run.ROWS[301]) == "The florist decorated with {cue} lovely"
    preps = {}
    for part, rows in (("d2", run.D2_ROWS), ("c2", run.C2_ROWS), ("spares", run.SPARE_ROWS)):
        for row in rows:
            preps.setdefault(part, {}).setdefault(row[3].split(" ")[-1], 0)
            preps[part][row[3].split(" ")[-1]] += 1
    assert all(set(counts) == set(run.PREPOSITIONS) for counts in preps.values())
    assert set(preps["d2"].values()) == set(preps["c2"].values()) == {6} and set(preps["spares"].values()) == {2}  # design §2: balanced
    d1, _ = md1.split_d([run.FRAME_ID_FORMAT.format(number=row[0]) for row in run.D2_ROWS], 18)
    in_d1 = {}
    for row in run.D2_ROWS:
        if run.FRAME_ID_FORMAT.format(number=row[0]) in set(d1):
            in_d1[row[3].split(" ")[-1]] = in_d1.get(row[3].split(" ")[-1], 0) + 1
    assert set(in_d1.values()) == {3} and set(in_d1) == set(run.PREPOSITIONS)  # 3 of each in D1, so 3 in D2


def test_the_human_check_validator() -> None:
    rows = {str(n): {"decision": "keep", "text": run.text_of(row)} for n, row in run.ROWS.items()}
    check = {"experiment": "105", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-19", "decisions": rows}
    decisions, alternates = run.Runner.validate_human_check(check)
    assert len(decisions) == 84 and alternates == {}
    rows["329"] = {"decision": "flag", "reason": "a test flag"}
    check["alternates"] = {"329": {"text": "The pipefitter searched through {cue} usable", "decision": "keep"}}
    assert run.Runner.validate_human_check(check)[1][329]["decision"] == "keep"
    check["alternates"] = {"330": {"text": "The x y z {cue} organic", "decision": "keep"}}
    with pytest.raises(run.PhaseError, match="only a flagged paired row"):
        run.Runner.validate_human_check(check)
    check["alternates"] = {"329": {"text": "The pipefitter searched through {cue} other", "decision": "keep"}}
    with pytest.raises(run.PhaseError, match="end with the row's adjective"):
        run.Runner.validate_human_check(check)
    check["alternates"] = {"373": {"text": "The x y z {cue} carved", "decision": "keep"}}
    with pytest.raises(run.PhaseError, match="only a flagged paired row"):
        run.Runner.validate_human_check(check)


def _x_score(met=True, carries="CARRIES", beaten=True, needed=("a", "b")) -> dict:
    cross: dict[str, Any] = {"n_best": {}}
    if met:
        cross["carries"] = {"label": carries}
        if carries == "CARRIES":
            cross["specificity"] = {"holm": {"BEATS_BEST_OTHER_HEADS": beaten}}
            cross["members"] = {"tests": {h: {} for h in ("a", "b", "c")}, "holm": {h: h in needed for h in ("a", "b", "c")}}
    return {"precondition": {"met": met}, "x": cross}


def test_the_cross_frame_labels() -> None:
    assert run.Runner.x_label(None, "boom")["label"] == "X_NOT_EVALUABLE_INCIDENT"
    assert run.Runner.x_label(_x_score(met=False), None)["label"] == "X_CONFIRMATION_NOT_EVALUABLE"
    assert run.Runner.x_label(_x_score(carries="NOT_CARRIES"), None) == {"label": "X_READ_NOT_TRANSFERRED", "carries": "NOT_CARRIES"}
    assert run.Runner.x_label(_x_score(beaten=False), None)["label"] == "X_READ_TRANSFERS_NOT_SPECIFIC"
    full = run.Runner.x_label(_x_score(), None)
    assert full["label"] == "X_READ_TRANSFERS" and full["members"] == {"a": "NEEDED", "b": "NEEDED", "c": "NOT_SHOWN_NEEDED"}


# ---------------------------------------------------------------------------
# The TinyPlural world.


def numbered_frames(numbers: list[int], start: int) -> dict[int, pm.Frame]:
    """Fake frames with 105's ids (token ids below the fake vocabulary's 1300 and clear of the cue ids)."""
    return {number: pm.Frame("coordinated-adjective", run.FRAME_ID_FORMAT.format(number=number), (start + i, start + 10, start + 20 + i, start + 30),
                             (start + 40 + i,), {"sg": rt.REF[1], "pl": rt.PLURAL[1]}, f"fake {number} {{cue}} z", "extension")
            for i, number in enumerate(numbers, start=1)}


D2_FAKE = numbered_frames([row[0] for row in run.D2_ROWS[:N]], 960)
C2_FAKE = numbered_frames([row[0] for row in run.C2_ROWS[:N]], 1020)
SPARES_FAKE = numbered_frames([row[0] for row in run.SPARE_ROWS], 1080)
ALTERNATES_FAKE = numbered_frames([row[0] + run.ALTERNATE_OFFSET for row in run.D2_ROWS[:N]], 1150)
C4_FAKE = t103.frames_named("coordinated-adjective-104", 850, 6)


def fake_candidates(tokenizer: Any, inputs: Any, alternates: Any = None) -> tuple[list[dict[str, Any]], dict[int, pm.Frame]]:
    frames = {**D2_FAKE, **C2_FAKE, **SPARES_FAKE}
    for number in (alternates or {}):
        frames[number + run.ALTERNATE_OFFSET] = ALTERNATES_FAKE[number + run.ALTERNATE_OFFSET]
    return [{"number": n, "eligible": True, "reasons": []} for n in sorted(frames)], frames


def setup105(world: Any) -> Any:
    ids = tuple(frame.frame_id for frame in t103.d_frames())
    d1, _ = md1.split_d(ids, N // 2)
    gate = tuple(f for f in ids if f in set(d1))[:2]
    return run.Setup("test", dict(world.configs), ids, N, N - 1, run.MD2Setup(d_split=N // 2, thresholds=dict(t103.PERMISSIVE), behavior_min=N - 2),
                     gate_frames=gate, gate_heads=tuple(world.t410[:2]), gate_profiles=(("PROFc", 0), ("PROFc", 1), ("PROFt", 1)),
                     t410=tuple(world.t410), core=tuple(world.t410[:2]))


def runner105(world: Any, **overrides: Any) -> Any:
    options = dict(root=world.root, setup=setup105(world), model_loader=world.load_model, tokenizer_loader=lambda spec: object(), inputs_loader=world.inputs,
                   snapshot_verifier=lambda config: None, tracked=lambda path: Path(path).exists(), clean=lambda path: True, head=world.head,
                   changed_paths=world.changed_paths, uncommitted=lambda: list(world.dirty), versions=lambda: {"torch": torch.__version__}, log=world.messages.append)
    options.update(overrides)
    runner = run.Runner(**options)
    runner.candidate_frames = fake_candidates
    return runner


def _write_json(path: Path, payload: dict[str, Any], *, digest: bool = True) -> str:
    return t103._write_json(path, payload, digest=digest)


def _state(path: Path, ledgers: dict[str, Any] | None = None) -> None:
    state = {"ledgers": dict(ledgers or {}), "raw_frames": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pm.canonical_json({**state, "state_sha256": pm.sha256_text(pm.canonical_json(state))}) + "\n", encoding="utf-8")


def make_world(root: Path, *, flags: dict[int, str] | None = None, alternates: dict[int, dict[str, Any]] | None = None) -> Any:
    """103's world, every model then re-planted on every fake frame; 102's 70M archive and 103's 70M joints made
    by MD-2's round code through 105's adapter; 160M's and 410M's records by 103's own round code; 104's lock from
    104's ``control_plan``; the 105 human check."""
    world = t103.make_world(root)  # its own 102 records; every archive 105 reads is remade below, after the re-planting
    every = (*t103.d_frames(), *t103.c3_frames(), *C4_FAKE, *D2_FAKE.values(), *C2_FAKE.values(), *SPARES_FAKE.values(), *ALTERNATES_FAKE.values())
    for index, model in enumerate(world.models.values()):
        t103.plant_number_agreement(model, every, world.nouns, seed=10 + index)
    inputs = world.inputs(root, None)
    frames = list(inputs.d_frames)
    ids = [frame.frame_id for frame in frames]
    prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}
    world.t410 = ("L00.H00", "L01.H00", "L02.H00")  # replaced below by the fake 410M's read
    scratch = runner105(world, root=root / "scratch-105")
    records: dict[str, Any] = {}
    archives: dict[str, Any] = {}
    for tag in ("p70", "p410"):
        model, config = world.models[tag], world.configs[tag]
        nouns, scorable = scratch.nouns_for(model, inputs)
        weights = pm.Weights.from_model(model)
        state = scratch.load_state()
        saved = {"plain": {f: {} for f in ids}, "contrasts": {f: {} for f in ids}, "joint": {}, "g3": {}, "logits_digests": {}, "accounting": {},
                 "dla_inputs": {"u_bar": nouns.dw[list(scorable)].double().mean(dim=0), "gamma": weights.ln_final_w.double().reshape(-1), "eps": float(weights.eps)}}
        adapter = run.MD2Adapter(scratch.setup.md2, lambda st, ledger, keys, **kw: run.Executor(keys=keys, **kw))
        adapter.md2_rounds(state, f"archive|{tag}", model=model, config=config, frames=frames, prompts=prompts, saved=saved, measure01=True, tolerances=None,
                           forbidden={}, nouns=nouns, scorable=scorable, weights=weights, persist=lambda: None)
        records[tag] = adapter.analyse(saved, config=config, frames=frames, weights=weights, nouns=nouns, scorable=scorable)
        archives[tag] = saved
    made160 = t103._measure_archive(root / "again", "p160", world.models["p160"], world.configs["p160"], world.nouns, world.setup, inputs)
    records["p160"] = made160["record"]
    world.t410 = tuple(records["p410"]["chain"]["read_set"])
    for name, payload in (("p70_rounds", {key: archives["p70"][key] for key in ("plain", "contrasts", "g3", "logits_digests", "accounting")}),
                          ("p70_joints", {"joint": archives["p70"]["joint"], "accounting": archives["p70"]["accounting"]}),
                          ("p410", {key: archives["p410"][key] for key in ("plain", "contrasts", "joint", "g3", "logits_digests", "accounting", "dla_inputs")})):
        path = root / run.ARCHIVES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
    exp103, exp104 = root / run.EXP103, root / run.EXP104
    _write_json(exp103 / "md2-record.json", {"version": md2.VERSION, "thresholds": dict(t103.PERMISSIVE),
                                             "models": {"p70": {**records["p70"], "measurements": {}, "accounting": {}, "runtime": {}, "checks": {}},
                                                        "p160": records["p160"]}})
    _write_json(exp103 / "discovery-410m.json", {"code_sha256": {}, "md2": {**records["p410"], "measurements": {}, "ledgers": {}, "accounting": {}, "g3_max": None}})
    _write_json(exp103 / "confirmation-103.json", {"frames": [{**frame.to_dict(), "number": 101 + i} for i, frame in enumerate(t103.c3_frames())]})
    _write_json(exp103 / "human-linguistic-check.json", {"decisions": {}}, digest=False)
    _write_json(exp103 / "contract-410m.json", {"record": {"tolerances": dict(rt.TOLERANCES_70M)}})
    _state(root / "outputs/experiment-103/results.json")
    lock104 = {}
    for tag in ("p70", "p160"):
        record, config = records[tag], world.configs[tag]
        plan = run.run104.control_plan(record["chain"]["read_set"], attention=record["attention"], singleton_d1=record["singleton_d1"], dla=record["dla"],
                                       n_layers=config.n_layers, n_heads=config.n_heads, greedy=[list(p["set"]) for p in record.get("greedy_curve", [])],
                                       b_attn=(record.get("comparison_sets") or {}).get("baselines", {}).get("B-ATTN"))
        sets, names = run.run104.plan_arms(plan)
        lock104[tag] = {"plan": plan, "sets": sets, "names": names, "proxies": {key: run.run104.proxy(heads, record["singleton_d1"]) for key, heads in sets.items()}}
    _write_json(exp104 / "preregistration-lock.json", {"models": lock104})
    _write_json(exp104 / "confirmation-104.json", {"frames": [{**frame.to_dict(), "number": 186 + i} for i, frame in enumerate(C4_FAKE)]})
    _write_json(exp104 / "reproduction.json", {"models": {}})
    _write_json(exp104 / "confirm-result.json", {"results": {}, "answer": {}})
    _state(root / "outputs/experiment-104/results.json")
    decisions = {str(n): {"decision": "keep", "text": run.text_of(row)} for n, row in run.ROWS.items()}
    for number, reason in (flags or {}).items():
        decisions[str(number)] = {"decision": "flag", "reason": reason}
    check = {"experiment": "105", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-19", "decisions": decisions}
    if alternates:
        check["alternates"] = {str(n): entry for n, entry in alternates.items()}
    _write_json(root / run.EXPERIMENT_DIR / "human-linguistic-check.json", check, digest=False)
    world.records105 = records
    return world


def through(world: Any, last: str, runner: Any | None = None) -> Any:
    runner = runner or runner105(world)
    for phase in ("freeze", "reproduce", "discover", "lock", "confirm", "report"):
        code = getattr(runner, phase)()
        assert code == 0, (phase, code, world.messages[-3:])
        if phase == last:
            return runner
    return runner


def file105(world: Any, name: str) -> Path:
    return world.root / run.EXPERIMENT_DIR / run.FILES[name]


def state105(world: Any) -> dict[str, Any]:
    return json.loads((world.root / "outputs/experiment-105/results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built(tmp_path_factory: Any) -> Any:
    """One world run end to end (the slowest part), shared by the read-only assertions below."""
    world = make_world(tmp_path_factory.mktemp("w105"))
    before = {path: rc.file_sha256(path) for folder in (run.EXP102, run.EXP103, run.EXP104) for path in sorted((world.root / folder).rglob("*.json"))}
    runner = through(world, "report")
    return world, runner, before


def test_every_phase_runs_once_end_to_end_with_g0(built: Any) -> None:
    world, runner, before = built
    state = state105(world)
    assert state["phases"]["reproduce"]["status"] == "passed" and state["phases"]["discover"]["status"] == "result"
    assert state["phases"]["confirm"]["status"] == "complete" and "running" not in state["phases"]["confirm"]
    reproduction = json.loads(file105(world, "reproduction").read_text())
    assert reproduction["results"]["a"]["equal"] and reproduction["results"]["b"]["equal"] and reproduction["results"]["e"]["record_equal"]
    assert reproduction["results"]["e"]["rounds_compared"] > 0 and reproduction["results"]["e"]["joints_compared"] > 0
    result = json.loads(file105(world, "confirm").read_text())
    assert set(result["results"]) == {"p70", "p160", "p410"} and not result["incidents"]
    answer = result["answer"]
    assert answer["p410"]["discovery"] == "MD2_FOUND" and answer["p410"]["x_label"]["label"].startswith("X_")
    assert answer["p410"]["t2_label"].startswith("T2_") and answer["p160"]["label"].startswith("T160_") and answer["p70"]["label"].startswith("T70_")
    assert "_POSITIVE_CONTROL" not in json.dumps(answer)  # no suffix in 105 (design §8)
    assert "## p410" in file105(world, "report").read_text() and runner.report() == 0
    after = {path: rc.file_sha256(path) for path in before}
    assert after == before  # nothing outside 105's paths was written
    with pytest.raises(run.PhaseError, match="runs once"):
        runner.confirm()
    with pytest.raises(run.PhaseError, match="runs once and is never re-run"):
        runner.discover()


def test_the_discovery_rehearsal_s_ledgers_split_and_record(built: Any) -> None:
    """The review's S2c and the re-check's N4: the discovery's ledgers are MD-2's specs over D₂ with 105's labels and cue
    ids; every key parses against the frames file; the split is ``md1.split_d``'s; discover's guards hold C₂ and not D₂;
    the record carries H2 and recomputes."""
    world, runner, _ = built
    state = state105(world)
    frames = json.loads(file105(world, "frames").read_text())
    assert {entry["family"] for entry in (*frames["d2"], *frames["c2"])} == {run.FAMILY}
    d2 = [run.frame_from_entry(entry) for entry in frames["d2"]]
    c2 = [run.frame_from_entry(entry) for entry in frames["c2"]]
    guards = runner.guarded(c2=True, d2=False)
    assert set(run.all_cue_sequences(c2)) <= set(guards) and not set(run.all_cue_sequences(d2)) & set(guards)
    ids = [frame.frame_id for frame in d2]
    prompts = {frame.frame_id: run.Runner.prompts(frame) for frame in d2}
    r0 = {cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in md1.round0_specs(ids)}
    assert set(state["ledgers"]["discover|p410|R0"]) == r0
    d1, _ = md1.split_d(ids, N // 2)
    d1_set = set(d1)
    r1 = {cr.tagged_key(prompts[s.frame_id][s.prompt], s.tag) for s in md1.round1_specs(ids, d1, world.configs["p410"].n_layers, 4)
          if md1.parse_tag(s.tag)["kind"] in ("PROFc", "PROFt") or (md1.parse_tag(s.tag)["kind"] == "HEAD" and s.frame_id in d1_set)}
    assert set(state["ledgers"]["discover|p410|R1"]) == r1
    for name, keys in state["ledgers"].items():
        if name.startswith("discover|"):
            assert rt.executed_sequences(keys, {frame.frame_id: frame for frame in d2}, what=name) <= set(run.all_cue_sequences(d2))
            assert all(key.split("|")[1] in run.LABELS.values() for key in keys)
    discovery = json.loads(file105(world, "discovery").read_text())
    assert discovery["summary"]["h2"]["outcome"] in ("CORE_SAME", "CORE_PARTIAL", "CORE_NEITHER") and "calibration" in discovery["summary"]
    assert discovery["frames_sha256"] == rc.file_sha256(file105(world, "frames"))
    saved = torch.load(world.root / discovery["md2"]["measurements"]["file"], weights_only=False)
    weights = pm.Weights.from_model(world.models["p410"])
    nouns, scorable = runner.nouns_for(world.models["p410"], world.inputs(world.root, None))
    again = runner.adapter().analyse(saved, config=world.configs["p410"], frames=d2, weights=weights, nouns=nouns, scorable=scorable)
    stored = {key: value for key, value in discovery["md2"].items() if key not in run.EXCLUDED_410}
    assert run.canonical(run.encoded(again)) == run.canonical(stored)


def test_the_gate_s_three_checks_and_their_failures(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0
    path = world.root / run.EXP103 / "discovery-410m.json"
    payload = json.loads(path.read_text())
    payload.pop("content_sha256")
    payload["md2"]["drops"] = None  # 103's committed record no longer matches the analysis: a wiring defect
    _write_json(path, payload)
    assert runner.reproduce() == 2
    block = state105(world)["phases"]["reproduce"]
    assert block["attempts"][-1]["outcome"] == "mismatch" and "(a)" in block["attempts"][-1]["error"]
    with pytest.raises(run.PhaseError, match="committed fix"):
        runner.reproduce(defect_review=world.review("r105.md"))
    world.commit_change(run.RUNNER_PATH)
    assert runner.reproduce(defect_review=world.review("r105b.md")) == 2
    assert state105(world)["phases"]["reproduce"]["status"] == "ended"
    with pytest.raises(run.PhaseError, match="has ended"):
        runner.reproduce(defect_review=world.review("r105c.md"))


def test_an_archive_drift_is_an_environment_mismatch_that_needs_a_design_revision(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0
    path = world.root / run.ARCHIVES["p70_rounds"]
    archive = torch.load(path, weights_only=False)
    first = sorted(archive["contrasts"])[0]
    tag = md1.tag(md1.ROUND_PLAIN, "PLAIN", "ref", md1.NO_DIRECTION)
    archive["contrasts"][first][tag] = archive["contrasts"][first][tag] + 1e-12
    torch.save(archive, path)
    assert runner.reproduce() == 2
    block = state105(world)["phases"]["reproduce"]
    assert block["status"] == "environment_mismatch" and "(e)" in block["attempts"][-1]["error"]
    assert rc.file_sha256(world.root / block["attempts"][-1]["measurements"]["file"]) == block["attempts"][-1]["measurements"]["sha256"]
    with pytest.raises(run.PhaseError, match="design revision"):
        runner.reproduce(defect_review=world.review("decision.md"))
    with pytest.raises(run.PhaseError, match="reproduction.json must be committed"):
        runner.discover()


def test_the_freeze_uses_alternates_before_spares(tmp_path: Path) -> None:
    rows = [row[0] for row in run.D2_ROWS[:N]]
    flags = {rows[1]: "flag one", rows[3]: "flag two", run.C2_ROWS[0][0]: "flag three"}
    alternates = {rows[1]: {"text": f"The fakeoccupation fakeverb on {{cue}} {run.ROWS[rows[1]][4]}", "decision": "keep"},
                  rows[3]: {"text": f"The otheroccupation otherverb at {{cue}} {run.ROWS[rows[3]][4]}", "decision": "flag", "reason": "also flagged"}}
    world = make_world(tmp_path, flags=flags, alternates=alternates)
    runner = runner105(world)
    assert runner.freeze() == 0
    frames = json.loads(file105(world, "frames").read_text())
    kinds = {item["row"]: (item["kind"], item["number"]) for item in frames["d2"]}
    assert kinds[rows[1]] == ("alternate", rows[1] + run.ALTERNATE_OFFSET)
    assert kinds[rows[3]] == ("spare", 373)  # its alternate was flagged too
    assert {item["row"]: item["kind"] for item in frames["c2"]}[run.C2_ROWS[0][0]] == "spare" and frames["c2"][0]["number"] == 374
    assert frames["rejected"][str(rows[3] + run.ALTERNATE_OFFSET)] == "the alternate was flagged"
    with pytest.raises(run.PhaseError, match="never overwrites"):
        runner.freeze()


def test_discover_needs_the_gate_and_refuses_a_changed_runner(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0
    with pytest.raises(run.PhaseError, match="reproduction.json must be committed"):
        runner.discover()
    assert runner.reproduce() == 0
    world.commit_change(run.RUNNER_PATH)
    with pytest.raises(run.PhaseError, match="scientific paths changed"):
        runner.discover()


def test_an_interrupted_discover_is_an_incident_and_confirm_still_runs_t410_and_the_smaller_models(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0 and runner.reproduce() == 0
    world.fail_after = {"p410": 200}  # dies mid-round after its first ledger
    assert runner.discover() == 2
    discovery = json.loads(file105(world, "discovery").read_text())
    assert discovery["status"] == "incident" and discovery["incidents"]
    world.fail_after = {}
    assert runner.lock() == 0
    lock = json.loads(file105(world, "lock").read_text())
    assert not lock["models"]["p410"]["found"] and lock["models"]["p410"]["plan_x"]["tables"].startswith("D (fallback")
    assert runner.confirm() == 0
    answer = json.loads(file105(world, "confirm").read_text())["answer"]
    assert answer["p410"]["discovery"] == "NOT_EVALUABLE_INCIDENT" and answer["p410"]["t2_label"] == "T2_NO_READ"
    assert answer["p410"]["h2"]["outcome"] == "NO_READ" and answer["p410"]["x_label"]["label"].startswith("X_")
    assert runner.report() == 0


def test_a_killed_confirm_is_settled_by_the_report(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "confirm")
    complete = state105(world)["phases"]["confirm"]["models"]
    original = json.loads(file105(world, "confirm").read_text())
    base = {key: value for key, value in original.items() if key not in ("results", "incidents", "answer", "run", "content_sha256")}
    file105(world, "confirm").unlink()
    state = runner.load_state()
    block = state["phases"]["confirm"]
    block.pop("status")
    block["models"] = {"p70": complete["p70"], "p410": complete["p410"]}
    block["running"] = {"run": "killed", "base": base, "commit": world.head(), "at": "t"}
    runner.write_state(state)
    assert runner.report() == 0
    result = json.loads(file105(world, "confirm").read_text())
    assert set(result["results"]) == {"p70", "p410"} and set(result["incidents"]) == {"p160"}
    assert result["answer"]["p160"]["label"] == "T160_NOT_EVALUABLE_INCIDENT"


def test_the_report_refuses_a_score_its_measurements_do_not_give(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "confirm")
    path = file105(world, "confirm")
    result = json.loads(path.read_text())
    result["results"]["p410"]["score"]["precondition"]["count"] -= 1
    result.pop("content_sha256")
    _write_json(path, result)
    with pytest.raises(run.PhaseError, match="G0"):
        runner.report()


def test_confirm_refuses_a_lock_its_records_do_not_give(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    runner = through(world, "lock")
    path = file105(world, "lock")
    lock = json.loads(path.read_text())
    lock["models"]["p410"]["sets"]["S0"] = lock["models"]["p410"]["sets"]["S1"]
    lock.pop("content_sha256")
    _write_json(path, lock)
    file105(world, "preregistration").write_text(runner.render_preregistration(json.loads(path.read_text())))
    with pytest.raises(run.PhaseError, match="not the ones its records give"):
        runner.confirm()
    assert "confirm" not in state105(world)["phases"]


def test_production_refuses_a_test_world(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    with pytest.raises(run.PhaseError, match="real repository"):
        run.Runner(setup=setup105(world))
    assert run.Runner().production


def test_the_calibration_s_known_answer_on_103_s_record() -> None:
    """The re-check's N4: 105's summary code applied to 103's committed 410M record as both D and D₂ gives EXACT, identical
    ranks, a Spearman correlation of 1 and L07.H02's coverage 0.4926."""
    record = json.loads((ROOT / run.EXP103 / "discovery-410m.json").read_text())["md2"]
    summary = run.Runner.discovery_summary(record, record, run.MODELS["p410"])
    assert summary["h2"]["outcome"] == "CORE_SAME" and summary["h2"]["exact"] and summary["h1"]["stages_are_7_and_17"]
    calibration = summary["calibration"]
    assert all(calibration["ranks"][key]["d2"] == calibration["ranks"][key]["d"] for key in ("singleton_d1", "dla", "attention"))
    assert calibration["spearman"] == {"singleton_d1": pytest.approx(1.0), "dla": pytest.approx(1.0)} and calibration["top10_overlap"] == {"singleton_d1": 10, "dla": 10}
    coverage = calibration["first_core_head_coverage"]
    assert coverage["head"] == "L07.H02" and coverage["layer"] == 7 and round(coverage["coverage"], 4) == 0.4926
    assert {cell["h2"] for cell in calibration["robustness"]} <= {"CORE_SAME", "CORE_PARTIAL", "CORE_NEITHER", "NO_READ"}
