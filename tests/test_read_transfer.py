"""Experiment 102's module (``read_transfer``): tier A (unit) on synthetic vectors and tables. No model, no prompt."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import pytest
import torch

from neural_decompiler import read_discovery as md1
from neural_decompiler import read_intervention as ri
from neural_decompiler import read_transfer as rt

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pins, constants and the import ban.


def test_the_pins_cover_101s_modules_and_the_helpers_101_left_to_the_path_rule():
    blobs = rt.assert_frozen_blobs()
    assert len(rt.FROZEN_BLOBS) == 24 and set(ri.FROZEN_BLOBS) <= set(rt.FROZEN_BLOBS)
    assert {"read_intervention.py", "candidate_screening.py", "behavior.py", "provenance.py"} <= set(rt.FROZEN_BLOBS)
    listing = subprocess.run(["git", "ls-tree", rt.DESIGN["commit"], "src/neural_decompiler/"], cwd=ROOT, check=True, capture_output=True,
                             text=True).stdout
    at_design = {line.split()[3].rsplit("/", 1)[1]: line.split()[2] for line in listing.splitlines()}
    assert {name: at_design[name] for name in rt.FROZEN_BLOBS} == rt.FROZEN_BLOBS == {name: blobs[name] for name in rt.FROZEN_BLOBS}


def test_no_102_module_reaches_70m_bound_code():
    import ast
    for name in ("read_transfer.py", "read_discovery.py"):
        tree = ast.parse((ROOT / "src" / "neural_decompiler" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in rt.BANNED_NAMES, (name, node.attr, node.lineno)
                if isinstance(node.value, ast.Name):
                    assert (node.value.id, node.attr) not in rt.BANNED_ATTRIBUTES, (name, node.lineno)
            elif isinstance(node, ast.Name):
                assert node.id not in rt.BANNED_NAMES, (name, node.id, node.lineno)
            elif isinstance(node, ast.alias):
                assert node.name not in rt.BANNED_NAMES, (name, node.name)
            elif isinstance(node, ast.JoinedStr):  # no zero-padding of layer labels by format string
                assert not any(isinstance(part, ast.Constant) and str(part.value).endswith("L0") for part in node.values), (name, node.lineno)


def test_the_models_and_constants():
    assert (rt.P70.n_layers, rt.P70.n_heads, rt.P70.d_model, rt.P70.d_head) == (6, 8, 512, 64)
    assert (rt.P160.n_layers, rt.P160.n_heads, rt.P160.d_model, rt.P160.d_head) == (12, 12, 768, 64)
    assert rt.P70.spec.revision.startswith("e93a9faa") and rt.P160.spec.revision.startswith("582159a2")
    assert rt.TOKENIZER_SHA256.startswith("c24618a1") and rt.TOKENIZER_SHA256.endswith("f25624") and len(rt.TOKENIZER_SHA256) == 64
    assert rt.model_config("p160") is rt.P160
    with pytest.raises(rt.PhaseError):
        rt.model_config("p410")
    assert (rt.REF, rt.PLURAL, rt.STRATUM) == (("one", 581), ("two", 767), (("three", 1264), ("many", 1142)))
    assert rt.C_FROM_101 == tuple(range(37, 61)) and len(rt.NEW_CANDIDATES) == 52
    assert [number for number, _ in rt.NEW_CANDIDATES] == list(range(61, 113))
    assert rt.FLAGGED == {73, 74, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 95, 96}
    # design §15's unflagged replacements, in order
    assert sorted(set(range(73, 113)) - rt.FLAGGED) == [75, 76, 77, 78, 79, 90, 91, 94] + list(range(97, 113))
    assert len(set(range(37, 61)) | (set(range(61, 113)) - rt.FLAGGED)) == 60  # 60 checkable candidates for 36 slots
    assert len({text.rsplit(" ", 1)[1] for _, text in rt.NEW_CANDIDATES}) == 52  # distinct adjectives
    assert rt.LADDER == (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0) and rt.BOOTSTRAP_SEED == 20261015


def test_the_pinned_inputs_of_plan_revision_3():
    assert rt.DESIGN == {"path": "docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md", "revision": 5,
                         "commit": "6f22c20"}
    assert set(rt.SNAPSHOT_SHA256) == {"p70", "p160"}
    for model in ("p70", "p160"):
        assert set(rt.SNAPSHOT_SHA256[model]) == {"config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
                                                  "tokenizer_config.json"}
        assert all(len(value) == 64 for value in rt.SNAPSHOT_SHA256[model].values())
        assert rt.SNAPSHOT_SHA256[model]["tokenizer.json"] == rt.TOKENIZER_SHA256
    assert rt.SNAPSHOT_SHA256["p70"]["model.safetensors"].startswith("3da38833")
    assert rt.SNAPSHOT_SHA256["p160"]["model.safetensors"].startswith("bbaae5c0")
    assert rt.LOCK_011_SHA256 == rt.rc.LOCK_DIGESTS["lock_011"]
    assert rt.RETRODICTION_EXPECTED == {"layer": 3, "read_set": ("L03.H04",)} == md1.RETRODICTION_EXPECTED
    assert rt.SMOKE_TEXTS == ("Ross and Una sorted {cue} dotted", "Seth and Ivy kept {cue} silent")
    assert rt.SMOKE_CUES == ((" red", 2502), (" blue", 4797))
    assert len(rt.NEUTRAL_PROMPTS) == 4 and rt.L0_PAIR[0] == rt.NEUTRAL_PROMPTS[0]
    left, right = (pair.split() for pair in rt.L0_PAIR)
    assert len(left) == len(right) and sum(a != b for a, b in zip(left, right)) == 1
    number_words = {"one", "two", "three", "many"}
    assert not any(number_words & set(text.lower().split()) for text in (*rt.NEUTRAL_PROMPTS, *rt.L0_PAIR))
    assert len(rt.D_IDS) == 36 and len(set(rt.D_IDS)) == 36 and md1.split_d(rt.D_IDS)[0][0] == "coordinated-adjective-017-3"


def test_every_head_weights_call_names_its_layer_and_head():
    import ast
    for path in (ROOT / "src" / "neural_decompiler" / "read_transfer.py", ROOT / "src" / "neural_decompiler" / "read_discovery.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_model":
                if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "HeadWeights":
                    assert len(node.args) + len(node.keywords) >= 3, (path.name, node.lineno)  # (model, layer, head)


def test_the_design_text_lists_the_same_new_candidates():
    design = (ROOT / rt.DESIGN["path"]).read_text(encoding="utf-8")
    for number, text in rt.NEW_CANDIDATES:
        assert f"| {number} | {text} |" in design, number


def test_holm_thresholds_by_rank_from_exact_tails():
    assert rt.holm_thresholds(1) == (25,)
    assert rt.holm_thresholds(2) == (26, 25)
    assert rt.holm_thresholds(3) == (26, 26, 25)
    assert rt.holm_thresholds(4) == (26, 26, 26, 25)
    assert float(ri.binomial_tail(36, 26)) == pytest.approx(0.005665, abs=1e-6)
    assert float(ri.binomial_tail(36, 25)) == pytest.approx(0.014408, abs=1e-6)


# ---------------------------------------------------------------------------
# Geometry.


def _space(d: int, k: int = 1, seed: int = 0) -> rt.ReadSpace:
    generator = torch.Generator().manual_seed(seed)
    covectors = [rt.centre(torch.randn(d, generator=generator, dtype=torch.float64)) for _ in range(k)]
    axes = [md1.unit(torch.randn(d, generator=generator, dtype=torch.float64)) for _ in range(k)]
    return rt.ReadSpace.from_covectors(covectors, axes)


@pytest.mark.parametrize("d", [512, 768])
def test_the_pair_geometry_equals_101s_for_k_1(d):
    space = _space(d)
    generator = torch.Generator().manual_seed(1)
    x_ref, x_pl = torch.randn(d, generator=generator), torch.randn(d, generator=generator)
    pair = rt.pair_geometry(x_ref, x_pl, space)
    w = space.w_c
    geometry = ri.ReadGeometry(w, w / torch.linalg.vector_norm(w), float(torch.linalg.vector_norm(w)), float(w @ w), space.write_axes[0])
    reference = ri.pair_quantities(x_pl.double() - x_ref.double(), geometry)
    assert torch.allclose(pair.read, reference.read - reference.read.mean() * 0, atol=1e-10)
    assert pair.s == pytest.approx(reference.s, rel=1e-12) and pair.dr == pytest.approx(reference.dr, rel=1e-12)
    assert torch.allclose(pair.u_off, reference.u_off, atol=1e-10) and pair.overshoot == reference.overshoot
    assert abs(float(pair.u_off @ w)) < 1e-10 and abs(float(pair.u_off.mean())) < 1e-12


def test_r_perp_has_no_write_axis_component_and_r_tilde_has_the_reads_length():
    space = _space(768)
    generator = torch.Generator().manual_seed(2)
    pair = rt.pair_geometry(torch.randn(768, generator=generator), torch.randn(768, generator=generator), space)
    write = space.write_basis()
    assert torch.allclose(write @ pair.read_perp, torch.zeros(1, dtype=torch.float64), atol=1e-10)
    assert float(torch.linalg.vector_norm(pair.read_perp_scaled)) == pytest.approx(pair.s, rel=1e-12)
    assert 0.0 < pair.perp_ratio <= 1.0
    # The write basis is built from the centred axes (design §5).
    assert abs(float(write[0].mean())) < 1e-12


def test_rho_and_lambda_for_the_cue_change_edit():
    space = _space(512)
    generator = torch.Generator().manual_seed(3)
    pair = rt.pair_geometry(torch.randn(512, generator=generator), torch.randn(512, generator=generator), space)
    edit = -pair.s * pair.dx_hat  # NEC-DX
    rho = rt.realized_rho(edit, pair.dr, removal=True, w_c=space.w_c)
    assert rho == pytest.approx(abs(float(pair.dx_hat @ space.w_hat)), rel=1e-10)  # ρ = |cos(Δx̂_c, ŵ)|, whatever Δr's sign
    lam = rt.off_read_coefficient(pair.dx_hat, pair)
    assert lam == pytest.approx(math.sqrt(1.0 - rho ** 2), rel=1e-10)
    read_edit = -pair.read  # NEC-READ removes Δr exactly
    assert rt.realized_rho(read_edit, pair.dr, removal=True, w_c=space.w_c) == pytest.approx(1.0, rel=1e-12)


def test_orientation_and_the_isotropic_directions():
    reference = torch.zeros(16, dtype=torch.float64)
    reference[0] = 1.0
    reference = rt.centre(reference)
    flipped = rt.orient(-reference, reference)
    assert float(flipped @ reference) > 0 and abs(float(flipped.mean())) < 1e-12
    with pytest.raises(ValueError):
        rt.orient(torch.tensor([1.0, -1.0, 0.0, 0.0] + [0.0] * 12), torch.tensor([0.0, 0.0, 1.0, -1.0] + [0.0] * 12))
    space = _space(768, k=2)
    directions = [rt.iso_direction("p160", "coordinated-adjective-102-61", j, space) for j in range(1, 9)]
    for v in directions:
        assert abs(float(torch.linalg.vector_norm(v)) - 1.0) < 1e-12 and abs(float(v.mean())) < 1e-12
        assert float((space.basis @ v).abs().max()) < 1e-12
    assert not torch.equal(directions[0], rt.iso_direction("p70", "coordinated-adjective-102-61", 1, _space(768, k=2)))
    assert rt.ISO_TAG.format(model="p70", frame_id="f", j=1) == "102|iso|p70|f|1"
