"""Experiment 102's tier-C checks on the pinned Pythia-70M (plan § Testing): spent prompts only.

Every number-agreement prompt here is one of D's (spent in 101's calibration; a guard checks each against 101's
ledger and against C and the reserve, rebuilt in memory from the real tokenizer with a fake all-keep human check).
The contract's measurement runs on the neutral prompts. Nothing here loads Pythia-160M (``tests/conftest.py`` refuses
it), writes a phase file, or computes an outcome: the checks are mechanical (landing, NOOP, clamps, gradients, the
guards, the real loaders).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

from neural_decompiler import cue_rotation as cr
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_discovery as md1
from neural_decompiler import read_transfer as rt
from neural_decompiler import readout_decompilation as rd

pytestmark = pytest.mark.pythia_smoke
ROOT = Path(__file__).parents[1]


def _runner_module():
    spec = importlib.util.spec_from_file_location("experiment_102_runner_c", ROOT / "experiments/102-blind-read-discovery-transfer/run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def world():
    if os.environ.get("NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE") != "1":
        pytest.skip("set NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE=1 to run")
    from transformers import AutoTokenizer

    from neural_decompiler.models import load_model

    run = _runner_module()
    inputs = run.load_production_inputs(ROOT, lambda path: True)
    tokenizer = AutoTokenizer.from_pretrained(rt.P70.spec.model_id, revision=rt.P70.spec.revision)
    human = {"experiment": "102", "kind": "human linguistic check", "checker": "tier C (fake, all keep)", "date": "2026-10-15",
             "decisions": {str(n): {"decision": "keep"} for n in rt.checkable_candidates()}}
    payload = rt.freeze_payload_102(tokenizer, exclusions=inputs.exclusions, human_check=human, record_101=inputs.record_101)
    guarded = {**rt.prompt_sequences(rt.frames_from_payload(payload)), **rt.prompt_sequences(rt.reserve_from_payload(payload))}
    rt.verify_snapshot(rt.P70)
    model = load_model(rt.P70.spec)
    rt.P70.check(model)
    nouns = rd.NounSet.build(pm.Weights.from_model(model), tuple(inputs.nouns), ())
    spent = inputs.spent_70m()
    frames = inputs.d_frames[:3]
    prompts = {frame.frame_id: inputs.d_prompts(frame) for frame in frames}
    for group in prompts.values():
        for prompt in group.values():
            assert prompt.key in spent and tuple(prompt.token_ids) not in guarded  # spent, and never C or the reserve
    return {"run": run, "inputs": inputs, "tokenizer": tokenizer, "guarded": guarded, "model": model, "nouns": nouns, "frames": frames,
            "prompts": prompts}


def test_validate_runs_the_real_loaders(world) -> None:
    messages: list[str] = []
    assert world["run"].Runner(log=messages.append).validate() == 0, messages


def test_replace_lands_at_resid_pre_and_resid_post_and_noop_is_bitwise(world) -> None:
    model, frame = world["model"], world["frames"][0]
    two = world["prompts"][frame.frame_id]["two"]
    plain = rt.run_arm(model, two, "PL@two", capture_sites=[("RESID_PRE.L2", frame.p_c), ("RESID_POST.L3", frame.p_t), ("RESID_PRE.L4", frame.p_t)])
    x = plain.slice(("RESID_PRE.L2", frame.p_c))
    edited = (x.double() + 0.5 * rt.g2_floor_direction(512, 2).reshape(x.shape)).to(torch.float32)
    run = rt.run_arm(model, two, "NEC-READ@two", replacements={("RESID_PRE.L2", frame.p_c): edited}, capture_sites=[("RESID_PRE.L2", frame.p_c)])
    assert torch.equal(run.slice(("RESID_PRE.L2", frame.p_c)), edited)
    post = plain.slice(("RESID_POST.L3", frame.p_t))
    assert torch.equal(post, plain.slice(("RESID_PRE.L4", frame.p_t)))
    moved = (post.double() + 0.25).to(torch.float32)
    run = rt.run_arm(model, two, "NEC-WPT@two", replacements={("RESID_POST.L3", frame.p_t): moved}, capture_sites=[("RESID_PRE.L4", frame.p_t)])
    assert torch.equal(run.slice(("RESID_PRE.L4", frame.p_t)), moved)
    noop = rt.run_arm(model, two, "NOOP@two", replacements={("RESID_PRE.L3", frame.p_c): plain_slice(model, two, frame)})
    assert torch.equal(noop.logits, rt.run_arm(model, two, "PL@two").logits)


def plain_slice(model, prompt, frame):
    return rt.run_arm(model, prompt, "PL@two", capture_sites=[("RESID_PRE.L3", frame.p_c)]).slice(("RESID_PRE.L3", frame.p_c)).clone()


def test_a_head_clamp_and_a_residual_edit_land_in_one_pass(world) -> None:
    model, frame = world["model"], world["frames"][1]
    two = world["prompts"][frame.frame_id]["two"]
    plain = rt.run_arm(model, two, "PL@two", capture_sites=[("RESID_PRE.L3", frame.p_t), ("L03.H04", frame.p_t)])
    x = plain.slice(("RESID_PRE.L3", frame.p_t))
    clamp = plain.slice(("L03.H04", frame.p_t))
    edited = (x.double() + 0.5).to(torch.float32)
    run = rt.run_arm(model, two, "NEC-PTX@two", replacements={("RESID_PRE.L3", frame.p_t): edited, ("L03.H04", frame.p_t): clamp},
                     capture_sites=[("RESID_PRE.L3", frame.p_t), ("L03.H04", frame.p_t)])
    assert torch.equal(run.slice(("RESID_PRE.L3", frame.p_t)), edited) and torch.equal(run.slice(("L03.H04", frame.p_t)), clamp)


def test_gradients_after_an_inference_mode_forward_and_the_delta_leaves_equal_single_sites(world) -> None:
    model, nouns, frame = world["model"], world["nouns"], world["frames"][2]
    ref = world["prompts"][frame.frame_id]["ref"]
    with torch.inference_mode():
        plain = rt.run_arm(model, ref, "REF@two")
    scorable = nouns.exposed_scorable
    sites = [(md1.head_label(3, h), frame.p_t) for h in range(8)] + [("RESID_PRE.L3", frame.p_c)]
    joint = rt.grad_at_sites(model, ref, sites, nouns, scorable=scorable)
    assert abs(joint["c_bar"] - float(nouns.contrasts(plain.logits)[list(scorable)].mean())) < 1e-4  # gate GG
    assert float(torch.linalg.vector_norm(joint["gradients"][("RESID_PRE.L3", frame.p_c)])) > 0
    for site in (sites[4], sites[-1]):
        single = rt.grad_at_sites(model, ref, [site], nouns, scorable=scorable)
        assert torch.allclose(joint["gradients"][site], single["gradients"][site], atol=1e-5, rtol=1e-4), site


def test_the_contract_measurement_holds_on_70m_neutral_prompts(world) -> None:
    prompts = {name: prompt for name, prompt in rt.raw_prompts(world["tokenizer"]).items() if name.startswith(("neutral-", "l0-"))}
    record = rt.contract_measure(world["model"], rt.P70, prompts, nouns=world["nouns"], scorable=world["nouns"].exposed_scorable)
    assert record["stops"] == [], record["stops"]
    assert record["noop_bitwise"] and record["l0"]["bitwise"] and record["maxima"]["g2_floor"] < 1e-5


def test_the_guards_refuse_guarded_and_number_sequences(world) -> None:
    run, model, nouns = world["run"], world["model"], world["nouns"]
    sequence, name = next(iter(world["guarded"].items()))
    frame_id, cue = name.split("|")
    frame = next(f for f in world["inputs"].d_frames)
    guarded_frame = pm.Frame(rt.TEMPLATE, frame_id, tuple(sequence[: len(sequence) - 2]), (sequence[-1],), {"sg": rt.REF[1], "pl": rt.PLURAL[1]}, "g {cue}",
                             origin="extension")
    prompt = pm.Prompt(guarded_frame, int(cue), "two")
    assert tuple(prompt.token_ids) == tuple(sequence)
    ex = run.Executor(model=model, config=rt.P70, keys=[cr.tagged_key(prompt, "PL@two")], forbidden=world["guarded"], nouns=nouns,
                      scorable=nouns.exposed_scorable)
    with pytest.raises(rt.IncidentError, match="G7"):
        ex.arm(prompt, "PL@two")
    d_prompt = world["prompts"][frame.frame_id]["two"]
    with pytest.raises(rt.PhaseError):
        rt.run_tokens(model, d_prompt, allowed={tuple(d_prompt.token_ids): "d"})
