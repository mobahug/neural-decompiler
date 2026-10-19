"""Experiment 105's runner (design revision 5), tier B: the strict adapter and the pure parts, and, on TinyPlural worlds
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
    with pytest.raises(run.PhaseError, match="no instructions"):  # the review's N4: the question asked is recorded
        run.Runner.validate_human_check(check)
    check["instructions"] = "Keep or flag each row."
    decisions, alternates = run.Runner.validate_human_check(check)
    assert len(decisions) == 84 and alternates == {}
    rows["301"] = {"decision": "keep"}
    with pytest.raises(run.PhaseError, match="row 301: the checked text is missing"):
        run.Runner.validate_human_check(check)
    rows["301"] = {"decision": "keep", "text": "The florist decorated with {cue} lovely flowers"}
    with pytest.raises(run.PhaseError, match="row 301: the checked text is missing or is not the runner's"):
        run.Runner.validate_human_check(check)
    rows["301"] = {"decision": "keep", "text": run.text_of(run.ROWS[301])}
    rows["329"] = {"decision": "flag", "reason": "a test flag", "text": run.text_of(run.ROWS[329])}
    check["alternates"] = {"329": {"text": "The pipefitter searched through {cue} usable", "decision": "keep"}}
    with pytest.raises(run.PhaseError, match="alternates' round records no instructions"):
        run.Runner.validate_human_check(check)
    check["alternates_instructions"] = "Keep or flag each alternate."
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
C4_FAKE = t103.frames_named("coordinated-adjective-104", 850, N)  # numbered as C₂'s paired C₄ frames, so every test-world pair exists
C4_NUMBERS = [row[1] for row in run.C2_ROWS[:N]]
INSTRUCTIONS = "Keep or flag each row by design §4's rules (a test world)."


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
    _write_json(exp103 / "md2-record.json", {"version": md2.VERSION, "thresholds": dict(t103.PERMISSIVE), "inputs_sha256": run.run102.inputs_digest(inputs),
                                             "models": {"p70": {**records["p70"], "measurements": {}, "accounting": {}, "runtime": {}, "checks": {}},
                                                        "p160": records["p160"]}})
    _write_json(exp103 / "discovery-410m.json", {"code_sha256": {}, "md2": {**records["p410"], "measurements": {}, "ledgers": {}, "accounting": {}, "g3_max": None}})
    _write_json(exp103 / "confirmation-103.json", {"frames": [{**frame.to_dict(), "number": 101 + i} for i, frame in enumerate(t103.c3_frames())]})
    _write_json(exp103 / "human-linguistic-check.json", {"decisions": {}}, digest=False)
    _write_json(exp103 / "contract-410m.json", {"record": {"tolerances": dict(rt.TOLERANCES_70M)}})
    _state(root / "outputs/experiment-103/results.json")
    lock104 = {}
    for tag in ("p70", "p160", "p410"):
        record, config = records[tag], world.configs[tag]
        plan = run.run104.control_plan(record["chain"]["read_set"], attention=record["attention"], singleton_d1=record["singleton_d1"], dla=record["dla"],
                                       n_layers=config.n_layers, n_heads=config.n_heads, greedy=[list(p["set"]) for p in record.get("greedy_curve", [])],
                                       b_attn=(record.get("comparison_sets") or {}).get("baselines", {}).get("B-ATTN"))
        sets, names = run.run104.plan_arms(plan)
        lock104[tag] = {"plan": plan, "sets": sets, "names": names, "proxies": {key: run.run104.proxy(heads, record["singleton_d1"]) for key, heads in sets.items()}}
    _write_json(exp104 / "preregistration-lock.json", {"models": lock104})
    _write_json(exp104 / "confirmation-104.json", {"frames": [{**frame.to_dict(), "number": number} for number, frame in zip(C4_NUMBERS, C4_FAKE)]})
    _write_json(exp104 / "reproduction.json", {"models": {}})
    _write_json(exp104 / "confirm-result.json", {"results": {tag: {"measurements": fake_c4_measurements(root, tag, lock104[tag]["names"]["T"])}
                                                             for tag in ("p70", "p160", "p410")}, "answer": {}})
    _state(root / "outputs/experiment-104/results.json")
    decisions = {str(n): {"decision": "keep", "text": run.text_of(row)} for n, row in run.ROWS.items()}
    for number, reason in (flags or {}).items():
        decisions[str(number)] = {"decision": "flag", "reason": reason, "text": run.text_of(run.ROWS[number])}
    check = {"experiment": "105", "kind": "human linguistic check", "checker": "a test", "date": "2026-10-19", "instructions": INSTRUCTIONS,
             "decisions": decisions}
    if alternates:
        check["alternates"] = {str(n): entry for n, entry in alternates.items()}
        check["alternates_instructions"] = INSTRUCTIONS
    _write_json(root / run.EXPERIMENT_DIR / "human-linguistic-check.json", check, digest=False)
    world.records105 = records
    return world


def c4_rec(index: int) -> float:
    return 0.5 + 0.03 * index


def fake_c4_measurements(root: Path, tag: str, key: str) -> dict[str, str]:
    """104's saved C₄ contrasts for its read ``key`` only (enough for 105's paired analysis): frame i's ``rec`` is
    ``c4_rec(i)``, and the third frame is weak."""
    plain = {cue: md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION) for cue in ("ref", "two")}
    contrasts = {}
    for index, frame in enumerate(C4_FAKE):
        full = -0.5 if index == 2 else -5.0
        r = c4_rec(index)
        contrasts[frame.frame_id] = {plain["ref"]: torch.tensor([0.0]), plain["two"]: torch.tensor([full]),
                                     md1.tag(md1.ROUND_JOINT, "JOINT", f"C4-{key}", md1.INSTALL): torch.tensor([r * full]),
                                     md1.tag(md1.ROUND_JOINT, "JOINT", f"C4-{key}", md1.BLOCK): torch.tensor([(1 - r) * full])}
    path = root / "outputs/experiment-104/confirm" / f"{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"contrasts": contrasts}, path)
    return {"file": str(path.relative_to(root)), "sha256": rc.file_sha256(path)}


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


OWN = (f"{run.EXPERIMENT_DIR}/", "outputs/experiment-105/")  # 105's paths


def snapshot(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): rc.file_sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture(scope="module")
def built(tmp_path_factory: Any) -> Any:
    """One world run end to end (the slowest part), shared by the read-only assertions below; every executor call's
    forbidden map is kept (the review's N2) and every file is snapshotted before the run."""
    world = make_world(tmp_path_factory.mktemp("w105"))
    before = snapshot(world.root)
    runner = runner105(world)
    forbidden: dict[str, set[tuple[int, ...]]] = {}
    executor = runner.executor

    def spy(state: Any, ledger: str, keys: Any, **kwargs: Any) -> Any:
        forbidden[ledger] = set(kwargs["forbidden"])
        return executor(state, ledger, keys, **kwargs)

    runner.executor = spy
    through(world, "report", runner)
    world.forbidden = forbidden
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
    after = snapshot(world.root)
    changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
    assert changed and all(path.startswith(OWN) for path in changed), [path for path in changed if not path.startswith(OWN)][:5]  # 105's paths only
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
    c2_sequences, d2_sequences = set(run.all_cue_sequences(c2)), set(run.all_cue_sequences(d2))
    assert {name.split("|")[0] for name in world.forbidden} == {"reproduce", "discover", "confirm"}
    for name, guards in world.forbidden.items():  # the maps each phase handed its executor
        phase = name.split("|")[0]
        if phase == "confirm":
            assert not c2_sequences & guards and d2_sequences <= guards, name
        elif phase == "discover":
            assert c2_sequences <= guards and not d2_sequences & guards, name
        else:
            assert c2_sequences <= guards and d2_sequences <= guards, name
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
    cells = {(cell["rule"], cell["value"]): cell for cell in calibration["robustness"]}
    assert len(cells) == 10 and cells[("coverage", 0.3)]["h2"] == "UNMEASURED" and "was not measured" in cells[("coverage", 0.3)]["unmeasured"]
    assert all(cell["h2"] == "CORE_SAME" for key, cell in cells.items() if key != ("coverage", 0.3))  # the review's S1


# ---------------------------------------------------------------------------
# The review's fixes (design revision 4).


def test_the_paired_analysis_pairs_c2_with_c4_and_reports_both_directions(built: Any) -> None:
    """The review's S2: each read's rec on C₂ against its rec on C₄ (104's saved contrasts, verified by digest), by
    shift and by preposition; T₂ against T₄₁₀ in both directions whenever they differ."""
    world, runner, _ = built
    lock = json.loads(file105(world, "lock").read_text())
    result = json.loads(file105(world, "confirm").read_text())
    scores = {tag: entry["score"] for tag, entry in result["results"].items()}
    paired = runner.paired_reads(lock, scores)
    assert paired["pairs"] == N and not paired["unpaired"] and not paired["unavailable"] and set(paired["reads"]) == {"p70", "p410", "p160"}
    frames = json.loads(file105(world, "frames").read_text())["c2"]
    weak_c4 = C4_FAKE[2].frame_id
    for tag, read in paired["reads"].items():
        key = lock["models"][tag]["names"]["X:T" if tag == "p410" else "T"]
        assert read["heads"] == lock["models"][tag]["sets"][key]
        for row, entry in zip(read["rows"], frames):
            index = C4_NUMBERS.index(entry["paired"])
            assert row["c4"] == pytest.approx(c4_rec(index)) and row["c2"] == scores[tag]["per_set"][key]["rec"][entry["frame_id"]]
            assert row["weak"] == (C4_FAKE[index].frame_id == weak_c4 or entry["frame_id"] in scores[tag]["weak"])
            assert row["shift"] == entry["p_c"] - C4_FAKE[index].p_c
        used = [row for row in read["rows"] if not row["weak"]]
        assert read["n"] == len(used) and read["excluded"] == [row["number"] for row in read["rows"] if row["weak"]]
        assert read["spearman"] == run.spearman([row["c2"] for row in used], [row["c4"] for row in used])
        assert sum(group["n"] for group in read["by_shift"].values()) == sum(group["n"] for group in read["by_preposition"].values()) == len(used)
    report = file105(world, "report").read_text()
    assert "## Paired comparisons with C₄" in report and "### p410" in report and "unavailable" not in report
    assert "- By the cue's shift p_c(C₂) − p_c(C₄), over the pairs used: " in report and "- By preposition, over the pairs used: " in report
    assert report.count("median rec C₂") >= 3 * 3 and "not the confirm table's medians" in report  # the re-check's NOTE B
    assert "## The preregistered reading" in report and "the same runner" in report
    versus = scores["p410"]["t2_vs_t410"]
    if not versus["coincides"]:
        assert set(versus["descriptive"]) == {"frames", "t2_minus_t410_above_margin", "t410_minus_t2_above_margin", "median_difference"}


def test_the_paired_analysis_reports_missing_104_measurements_as_unavailable(built: Any, tmp_path: Path) -> None:
    world, runner, _ = built
    lock = json.loads(file105(world, "lock").read_text())
    scores = {tag: entry["score"] for tag, entry in json.loads(file105(world, "confirm").read_text())["results"].items()}
    path = world.root / "outputs/experiment-104/confirm/p70.pt"
    moved = tmp_path / "p70.pt"
    path.rename(moved)
    try:
        paired = runner.paired_reads(lock, scores)
    finally:
        moved.rename(path)
    assert "missing" in paired["unavailable"]["p70"] and set(paired["reads"]) == {"p410", "p160"}
    assert "- p70: unavailable" in "\n".join(run.Runner.render_paired(paired, str))


def test_the_inputs_must_be_103_s(tmp_path: Path) -> None:
    """The review's S3: D's frames, labels and nouns must give 103's MD-2 record's inputs digest before the gate runs."""
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0
    path = world.root / run.EXP103 / "md2-record.json"
    payload = json.loads(path.read_text())
    payload.pop("content_sha256")
    payload["inputs_sha256"] = "0" * 64
    _write_json(path, payload)
    with pytest.raises(run.PhaseError, match="inputs_sha256"):
        runner.reproduce()
    assert "reproduce" not in state105(world)["phases"]


def test_an_in_round_g3_failure_in_gate_e_is_an_environment_mismatch(tmp_path: Path, monkeypatch: Any) -> None:
    """The review's N1: 103's round code raises an incident on G3 or on the L0 check; on spent data that is the
    environment's, as in (b)."""
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0
    monkeypatch.setattr(run.rt, "TOLERANCES_70M", {**rt.TOLERANCES_70M, "G3": -1.0})
    assert runner.reproduce() == 2
    block = state105(world)["phases"]["reproduce"]
    assert block["status"] == "environment_mismatch" and block["attempts"][-1]["error"].startswith("EnvironmentMismatch: (e) G3:")


def test_a_failing_summary_never_spends_d2_as_an_incident(tmp_path: Path, monkeypatch: Any) -> None:
    """The review's S4: the descriptive summary runs after the once-only runs; its failure is recorded, and H2 is
    recomputed from the chain."""
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0 and runner.reproduce() == 0

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("a summary defect")

    monkeypatch.setattr(run.Runner, "discovery_summary", staticmethod(boom))
    assert runner.discover() == 0
    discovery = json.loads(file105(world, "discovery").read_text())
    assert discovery["status"] == "result" and discovery["summary"] == {"error": "ValueError: a summary defect"}
    monkeypatch.undo()
    assert runner.lock() == 0 and runner.confirm() == 0
    answer = json.loads(file105(world, "confirm").read_text())["answer"]["p410"]
    assert answer["h2"] == run.h2_of(discovery["md2"]["chain"], world.t410, world.t410[:2]) and answer["h2"]["outcome"] != "NO_READ"
    assert runner.report() == 0
    report = file105(world, "report").read_text()
    assert "The descriptive summary failed at discover" in report  # the re-check's NOTE A: T₂, H1 and H2 from the record
    assert f"- T₂ = {discovery['md2']['chain']['read_set']} (stop None); H1 {run.h1_of(discovery['md2'])}." in report
    assert f"- H2: {answer['h2']}." in report and "T₂ = None" not in report


def test_the_lock_re_derives_the_discovery_from_its_measurements(tmp_path: Path) -> None:
    """The review's N6: the lock checks the discovery's and the reproduction's saved measurements and re-derives the
    discovery record with the DLA shim (no model)."""
    world = make_world(tmp_path)
    runner = through(world, "discover")
    path = file105(world, "discovery")
    original = json.loads(path.read_text())
    payload = json.loads(json.dumps({key: value for key, value in original.items() if key != "content_sha256"}))
    payload["md2"]["drops"] = "tampered"
    _write_json(path, payload)
    with pytest.raises(run.PhaseError, match="does not re-derive"):
        runner.lock()
    _write_json(path, {key: value for key, value in original.items() if key != "content_sha256"})
    measurements = world.root / original["md2"]["measurements"]["file"]
    data = measurements.read_bytes()
    measurements.write_bytes(data + b"\0")
    with pytest.raises(run.PhaseError, match="discovery's measurements are missing or are not the record's"):
        runner.lock()
    measurements.write_bytes(data)
    reproduction = world.root / json.loads(file105(world, "reproduction").read_text())["measurements"]["file"]
    kept = reproduction.read_bytes()
    reproduction.unlink()
    with pytest.raises(run.PhaseError, match="reproduction's measurements are missing"):
        runner.lock()
    reproduction.write_bytes(kept)
    assert runner.lock() == 0


def test_a_discovery_incident_restored_by_recovery_keeps_its_incidents(tmp_path: Path) -> None:
    """The review's N8: a discover that wrote its incident record and died before the state is restored with its incidents."""
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0 and runner.reproduce() == 0
    world.fail_after = {"p410": 200}
    assert runner.discover() == 2
    world.fail_after = {}
    record = json.loads(file105(world, "discovery").read_text())
    state = runner.load_state()
    state["phases"]["discover"] = {"running": {"base": {}, "commit": world.head(), "at": "t", "run": record["run"]}}
    runner.write_state(state)
    assert runner.lock() == 0
    block = state105(world)["phases"]["discover"]
    assert block["status"] == "incident" and block["incidents"] == record["incidents"] and "running" not in block


def test_the_freeze_records_the_halves_and_the_moved_rows(tmp_path: Path) -> None:
    """The review's N3: D₂'s halves, the prepositions per half and in C₂, and every row a replacement moved."""
    rows = [row[0] for row in run.D2_ROWS[:N]]
    flags = {number: "a test flag" for number in rows[:4]}
    world = make_world(tmp_path, flags=flags)  # four spares replace four D₂ rows
    runner = runner105(world)
    assert runner.freeze() == 0
    frames = json.loads(file105(world, "frames").read_text())
    split = frames["split"]
    d1, d2 = md1.split_d([entry["frame_id"] for entry in frames["d2"]], N // 2)
    assert (split["d1"], split["d2"]) == (list(d1), list(d2))
    planned = set(md1.split_d([run.FRAME_ID_FORMAT.format(number=n) for n in rows], N // 2)[0])
    expected = [{"row": entry["row"], "number": entry["number"], "kind": entry["kind"],
                 "planned": "d1" if run.FRAME_ID_FORMAT.format(number=entry["row"]) in planned else "d2", "frozen": "d1" if entry["frame_id"] in set(d1) else "d2"}
                for entry in frames["d2"]]
    assert split["moved"] == [item for item in expected if item["planned"] != item["frozen"]]
    assert all(entry["kind"] == "spare" for entry in frames["d2"] if entry["row"] in flags)
    assert [sum(split["prepositions"][part].values()) for part in ("d1", "d2", "c2")] == [N // 2, N // 2, N]


@pytest.mark.slow
def test_the_real_eligibility_rules_on_adversarial_alternates() -> None:
    """The review's S5 (ii): 105's rules in the real ``candidate_frames`` (the offline tokenizer, the production inputs)
    on alternates written to break them; the 84 rows stay eligible."""
    runner = run.Runner()
    alternates = {
        301: "The dressmaker decorated with {cue} lovely",  # ' dress' is a target-noun form
        302: "The shepherd laughed with {cue} silly",  # ' she' is an earlier cue id
        303: "The tailor fussed over {cue} ragged",  # 'over' is not one of the six prepositions
        304: "The florist scrubbed with {cue} moist",  # row 301's occupation
        305: "The weaver knitted with {cue} coarse",  # the paired frame's verb (115: knitted)
        306: "The tour guide hiked toward {cue} mature",  # seven words (the review's N5)
        307: "The cartographer reported on {cue} rural",  # row 307's verb phrase
        308: "The reviewer slept through {cue} terrible",  # eligible
        309: "The explorer wandered across {cue} awful",  # not the paired frame's adjective
    }
    statuses, frames = runner.candidate_frames(runner.tokenizer(), runner.inputs(), alternates)
    by_number = {status["number"]: status for status in statuses}
    assert all(by_number[number]["eligible"] for number in run.ROWS) and set(run.ROWS) <= set(frames)
    expected = {401: "prefix tokens are excluded types", 402: "prefix tokens are excluded types", 403: "the preposition is not one of",
                404: "the occupation is row 301's", 405: "the verb is the paired frame's", 406: "(six words)", 407: "the verb phrase is row 307's",
                409: "the adjective token is not the paired frame's"}
    for number, reason in expected.items():
        assert not by_number[number]["eligible"] and any(reason in text for text in by_number[number]["reasons"]), (number, by_number[number]["reasons"])
    assert by_number[408]["eligible"] and frames[408].frame_id == "np-prep-105-408", by_number[408]["reasons"]


# The lock, the scores, the answer and the renders on production-shaped plans (the review's S5 (i)): 103's committed
# 410M record stands in for D₂'s, 104's committed C₄ frames for C₂, and synthetic shares replace the runs.

D_RECORD = json.loads((ROOT / run.EXP103 / "discovery-410m.json").read_text())["md2"]
C4_FRAMES = [run.frame_from_entry(entry) for entry in json.loads((ROOT / run.EXP104 / "confirmation-104.json").read_text())["frames"]]


def stand_in(case: str) -> dict[str, Any]:
    record = json.loads(json.dumps(D_RECORD))
    status = "result"
    if case == "different":
        record["chain"]["read_set"] = ["L07.H02", "L12.H05", "L17.H04"]
    elif case == "subset":
        record["chain"]["read_set"] = ["L07.H02", "L17.H04"]
    elif case == "one":
        record["chain"]["read_set"] = ["L07.H02"]
    elif case == "not_replicated":
        record["chain"]["stop"] = "NOT_REPLICATED"
        status = "stop"
    elif case == "behavior":
        record = {"chain": {"stop": "BEHAVIOR_ABSENT", "read_set": None, "stages": 0, "detail": {}}, "behavior": record["behavior"]}
        status = "stop"
    summary = run.Runner.discovery_summary(record, D_RECORD, run.MODELS["p410"])
    return {"status": status, "stop": record["chain"]["stop"], "md2": record, "summary": summary}


def synthetic(sets: dict[str, Any], value: Any, weak: int = 0) -> dict[str, Any]:
    frames = [frame.frame_id for frame in C4_FRAMES]
    return {"full": {f: (-0.5 if i < weak else -5.0) for i, f in enumerate(frames)},
            "shares": {f: {key: dict.fromkeys(("ins", "blk", "rec"), float(value(key, i))) for key in sets} for i, f in enumerate(frames)}}


CASES = {  # case: (T₂'s rec, T₄₁₀'s rec by frame, weak frames)
    "different": (lambda i: 0.9, lambda i: 0.75 if i < 34 else 0.85, 0),
    "same": (lambda i: 0.9, lambda i: 0.9, 0),
    "subset": (lambda i: 0.75, lambda i: 0.9 if i < 23 else 0.8, 0),
    "one": (lambda i: 0.7, lambda i: 0.9, 0),
    "not_replicated": (lambda i: 0.0, lambda i: 0.3, 0),
    "behavior": (lambda i: 0.0, lambda i: 0.9, 10),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_lock_scores_answer_and_renders_on_production_shaped_plans(case: str) -> None:
    runner = run.Runner()
    discovery = stand_in(case)
    models = runner.lock_models({"c2": C4_FRAMES}, discovery, {"discovery": {"md2": D_RECORD}})
    lock = {"models": models, "statistics": {"precondition": 30}, "content_sha256": "c" * 64, "protocol_commit": "c0ffee0", "design": dict(run.DESIGN),
            "scope": run.SCOPE}
    t2_rec, x_rec, weak = CASES[case]
    p410 = models["p410"]
    names = p410["names"]

    def value(key: str, i: int) -> float:
        if key == names["X:T"]:
            return x_rec(i)
        return t2_rec(i) if "T" in names and key == names["T"] else 0.3

    scores = {"p410": run.Runner.score_model("p410", synthetic(p410["sets"], value, weak), p410, 30)}
    for tag in ("p70", "p160"):
        key_t = models[tag]["names"]["T"]
        scores[tag] = run.Runner.score_model(tag, synthetic(models[tag]["sets"], lambda key, i, key_t=key_t: 0.85 if key == key_t else 0.3), models[tag], 30)
    answer = runner.answer(lock, discovery, {tag: {"score": score} for tag, score in scores.items()}, {})
    a410 = answer["p410"]
    assert answer["p70"]["label"] == "T70_READ_SET_SPECIFIC" and answer["p160"]["label"] == "T160_READ_SET_SPECIFIC"
    if case == "different":
        assert len(p410["sets"]) > 150 and not p410["plan_x"]["descriptive"] == {} and p410["plan_x"]["tables"] == "D2"
        assert a410["t2_label"] == "T2_READ_SET_SPECIFIC" and a410["t2_vs_t410"] == "BEATS" and a410["x_label"]["label"] == "X_READ_TRANSFERS"
        versus = scores["p410"]["t2_vs_t410"]
        assert versus["test"]["wins"] == 34 and versus["reverse_wins"] == 0
        assert versus["descriptive"]["t2_minus_t410_above_margin"] == 34 and versus["descriptive"]["t410_minus_t2_above_margin"] == 0
        assert a410["h2"]["outcome"] == "CORE_SAME" and not a410["h2"]["exact"]
    elif case == "same":
        assert p410["plan_x"]["descriptive"] == {} and names["T"] == names["X:T"]
        assert a410["t2_vs_t410"] == "COINCIDES" and a410["h2"]["exact"] and "descriptive" not in scores["p410"]["t2_vs_t410"]
        assert a410["t2_label"] == "T2_READ_SET_SPECIFIC" and a410["x_label"]["label"] == "X_READ_TRANSFERS" and "N-BEST-SINGLETON" in names
    elif case == "subset":
        assert a410["t2_vs_t410"] == "NOT_BEATS" and scores["p410"]["t2_vs_t410"]["reverse_wins"] == 23
        assert scores["p410"]["t2_vs_t410"]["descriptive"]["t410_minus_t2_above_margin"] == 23
        assert names["X:MEMBER-L07.H10"] == names["T"] and a410["x_label"]["members"] == {"L07.H02": "NEEDED", "L07.H10": "NOT_SHOWN_NEEDED", "L17.H04": "NEEDED"}
    elif case == "one":
        assert a410["h2"]["outcome"] == "CORE_PARTIAL" and a410["t2"]["members"] == "NONE" and a410["t2_vs_t410"] == "NOT_BEATS"
    elif case == "not_replicated":
        assert not p410["found"] and a410["t2_label"] == "T2_NO_READ" and a410["discovery"] == "MD2_STOPPED_NOT_REPLICATED"
        assert a410["h2"]["outcome"] == "NO_READ" and a410["h2"]["candidate_overlap"] == list(run.T410)
        assert a410["x_label"]["label"] == "X_READ_NOT_TRANSFERRED"
    else:
        assert p410["plan_x"]["tables"].startswith("D (fallback") and a410["x_label"]["label"] == "X_CONFIRMATION_NOT_EVALUABLE"
    row = {"different": ["X_READ_TRANSFERS", "CORE_SAME"], "same": ["X_READ_TRANSFERS", "CORE_SAME"], "subset": ["X_READ_TRANSFERS", "CORE_SAME"],
           "one": ["X_READ_TRANSFERS", "CORE_PARTIAL"], "not_replicated": ["X_READ_NOT_TRANSFERRED", "T2_NOT_CARRIES"], "behavior": ["NOT_EVALUABLE", "any"]}[case]
    stage_layers = [7, 17] if case not in ("not_replicated", "behavior") else None
    assert run.reading(a410, stage_layers)["row"] == row
    prereg = run.Runner.render_preregistration(lock)
    assert "## p410" in prereg and "## p70" in prereg
    pairs = [{"number": 337 + i, "paired": 186 + i, "c2": frame.frame_id, "c4": frame.frame_id, "shift": i % 3 - 1, "preposition": run.PREPOSITIONS[i % 6]}
             for i, frame in enumerate(C4_FRAMES)]
    paired = {"pairs": len(pairs), "unpaired": [], "unavailable": {"p70": "a test"},
              "reads": {"p410": {"heads": list(run.T410), **run.paired_analysis(pairs, scores["p410"]["per_set"][names["X:T"]]["rec"],
                                                                                 {frame.frame_id: 0.8 for frame in C4_FRAMES}, scores["p410"]["weak"], [])}}}
    text = "\n".join(runner.render_result({"answer": answer, "incidents": {}}, lock, discovery, scores, paired))
    assert run.READINGS[tuple(row)] in text and "### p410" in text and "- p70: unavailable (a test)." in text


def test_the_core_same_qualification_and_the_readings() -> None:
    base = {"x_label": {"label": "X_READ_TRANSFERS"}, "h2": {"outcome": "CORE_SAME", "size": 3}, "t2_label": "T2_READ_SET_SPECIFIC", "t2_vs_t410": "COINCIDES"}
    assert run.reading(base, [7, 17])["qualification"] is None
    assert run.reading({**base, "h2": {"outcome": "CORE_SAME", "size": 4}}, [7, 17])["qualification"] == run.QUALIFICATION
    assert run.reading(base, [7, 12, 17])["qualification"] == run.QUALIFICATION
    assert run.reading(base, [7, 17])["t2_vs_t410_reading"] == run.VERSUS_READINGS["COINCIDES"]
    carried = {**base, "x_label": {"label": "X_READ_NOT_TRANSFERRED"}, "t2_label": "T2_READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS"}
    assert run.reading(carried, [7, 17])["row"] == ["X_READ_NOT_TRANSFERRED", "T2_CARRIES"]
    assert run.reading({**carried, "t2_label": "T2_READ_NOT_REPLICATED"}, [7, 17])["row"] == ["X_READ_NOT_TRANSFERRED", "T2_NOT_CARRIES"]
    assert run.reading({**base, "x_label": {"label": "X_READ_TRANSFERS_NOT_SPECIFIC"}}, None)["row"] == ["X_READ_TRANSFERS_NOT_SPECIFIC", "any"]
    assert run.reading({**base, "h2": {"outcome": "NO_READ"}}, None)["row"] == ["X_READ_TRANSFERS", "NO_READ"]
    assert run.spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0) and run.spearman([1.0, 2.0], [1.0, 2.0]) is None
    assert "an incident in 410M's runs" in run.VERSUS_READINGS["NOT_TESTED"]  # the re-check's NOTE E


def test_gate_e_maps_both_of_103_s_in_round_messages() -> None:
    """The re-check's NOTE G: both of 103's in-round incidents become environment mismatches in gate (e); any other
    incident stays one."""
    source = (ROOT / run.EXP103 / "run.py").read_text(encoding="utf-8")
    assert 'raise IncidentError(f"G3: {spec.tag}' in source and 'raise IncidentError(f"G0: the L0 patch at p_c' in source
    for message in ("G3: SCAN:PROFc:L01:install in f: 0.002 > 0.0001", "G0: the L0 patch at p_c does not reproduce the two prompt in f bit for bit"):
        mapped = run.as_environment(run.IncidentError(message))
        assert isinstance(mapped, run.EnvironmentMismatch) and str(mapped) == f"(e) {message}"
    other = run.IncidentError("round 1 is missing from the saved measurements")
    assert run.as_environment(other) is other


def test_a_stopped_discovery_runs_lock_confirm_and_report(tmp_path: Path, monkeypatch: Any) -> None:
    """The re-check's NOTE G: a discovery that stops (a behavior stop without D₂'s tables, made by wrapping the adapter's
    ``analyse`` after the gate) goes through the lock's re-derivation, confirm's T₄₁₀ and smaller-model parts, and the
    report."""
    world = make_world(tmp_path)
    runner = runner105(world)
    assert runner.freeze() == 0 and runner.reproduce() == 0
    original = run.MD2Adapter.analyse

    def stopped(self: Any, saved: Any, **kwargs: Any) -> Any:
        record = original(self, saved, **kwargs)
        kept = {key: value for key, value in record.items() if key not in ("attention", "singleton_d1", "dla")}
        return {**kept, "chain": {**record["chain"], "stop": "BEHAVIOR_ABSENT", "read_set": None}}

    monkeypatch.setattr(run.MD2Adapter, "analyse", stopped)
    assert runner.discover() == 0
    discovery = json.loads(file105(world, "discovery").read_text())
    assert discovery["status"] == "stop" and discovery["stop"] == "BEHAVIOR_ABSENT" and discovery["summary"]["h2"]["outcome"] == "NO_READ"
    assert "calibration" not in discovery["summary"] and not discovery["summary"]["h1"]["found"]
    assert runner.lock() == 0  # the stopped record re-derives from its measurements
    lock = json.loads(file105(world, "lock").read_text())
    assert not lock["models"]["p410"]["found"] and lock["models"]["p410"]["plan_x"]["tables"].startswith("D (fallback")
    assert runner.confirm() == 0 and runner.report() == 0
    answer = json.loads(file105(world, "confirm").read_text())["answer"]
    assert answer["p410"]["discovery"] == "MD2_STOPPED_BEHAVIOR_ABSENT" and answer["p410"]["t2_label"] == "T2_NO_READ"
    assert answer["p410"]["x_label"]["label"].startswith("X_") and "t2_vs_t410" not in answer["p410"]
    assert answer["p70"]["label"].startswith("T70_") and answer["p160"]["label"].startswith("T160_")
    report = file105(world, "report").read_text()
    assert "MD2_STOPPED_BEHAVIOR_ABSENT" in report and "## Paired comparisons with C₄" in report


def test_validate_judges_the_check_s_alternates(tmp_path: Path) -> None:
    """The re-check's NOTE D: ``validate`` reports each alternate's eligibility and freshness before the freeze would."""
    rows = [row[0] for row in run.D2_ROWS[:N]]
    alternates = {rows[1]: {"text": f"The fakeoccupation fakeverb on {{cue}} {run.ROWS[rows[1]][4]}", "decision": "keep"}}
    world = make_world(tmp_path, flags={rows[1]: "a test flag"}, alternates=alternates)
    runner = runner105(world)
    assert runner.validate() == 0
    assert any(message.startswith(f"alternate {rows[1] + run.ALTERNATE_OFFSET} (row {rows[1]}") and message.endswith("eligible and fresh")
               for message in world.messages), world.messages[-3:]
    assert any("candidates eligible 36/36" in message and "1 flags, 1 alternates" in message for message in world.messages), world.messages[-3:]
