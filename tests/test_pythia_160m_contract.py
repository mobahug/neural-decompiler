"""Experiment 102's 160M contract (plan § Phases, ``contract``; design §10 step 3).

It runs ONLY under the user's authorization 0, with ``NEURAL_DECOMPILER_RUN_160M_CONTRACT=1``; tier C sets
``NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE``, never this, and ``tests/conftest.py`` refuses any 160M load in a session without
it. It calls the contract phase's own code (``rt.contract_measure``) on the neutral prompts and the L0 pair only, never a
number-agreement prompt, and writes nothing: the runner's ``contract`` phase is the only producer of ``contract-v1.json``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from neural_decompiler.models import PYTHIA_160M

pytestmark = pytest.mark.pythia_smoke
ROOT = Path(__file__).parents[1]


def test_the_160m_contract_holds_on_the_neutral_prompts() -> None:
    if os.environ.get("NEURAL_DECOMPILER_RUN_160M_CONTRACT") != "1":
        pytest.skip("102's 160M contract runs only under authorization 0 (NEURAL_DECOMPILER_RUN_160M_CONTRACT=1)")
    from transformers import AutoTokenizer

    from neural_decompiler import plural_mechanism as pm
    from neural_decompiler import read_transfer as rt
    from neural_decompiler import readout_decompilation as rd
    from neural_decompiler import upstream_localization as ul
    from neural_decompiler.models import load_model

    config = rt.P160
    assert config.spec == PYTHIA_160M
    rt.verify_snapshot(config)
    tokenizer = AutoTokenizer.from_pretrained(config.spec.model_id, revision=config.spec.revision)
    prompts = {name: prompt for name, prompt in rt.raw_prompts(tokenizer).items() if name.startswith(("neutral-", "l0-"))}
    assert sorted(prompts) == ["l0-a", "l0-b", "neutral-1", "neutral-2", "neutral-3", "neutral-4"]
    model = load_model(config.spec)
    nouns = rd.NounSet.build(pm.Weights.from_model(model), tuple(ul.load_frozen_inputs(ROOT).pool.nouns), ())
    record = rt.contract_measure(model, config, prompts, nouns=nouns, scorable=nouns.exposed_scorable)
    middle = config.n_layers // 2
    p_t = prompts["neutral-1"].p_t
    assert record["backward"]["sites"] == [f"RESID_PRE.L{middle}@{p_t}", f"L{middle:02d}.H00@{p_t}"]  # named capture requests
    assert record["architecture"]["n_layers"] == 12 and record["architecture"]["d_mlp"] == 3072
    assert record["stops"] == [], record
