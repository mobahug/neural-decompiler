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


RUNNER = ROOT / "experiments/102-blind-read-discovery-transfer/run.py"


def test_no_102_module_reaches_70m_bound_code():
    import ast
    for path in (ROOT / "src" / "neural_decompiler" / "read_transfer.py", ROOT / "src" / "neural_decompiler" / "read_discovery.py", RUNNER):
        name = path.name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                assert (node.value.id, node.attr) not in rt.BANNED_ATTRIBUTES, (name, node.value.id, node.attr, node.lineno)
            elif isinstance(node, ast.ImportFrom):
                assert not {alias.name for alias in node.names} & set(rt.BANNED_NAMES), (name, node.lineno)
            elif isinstance(node, ast.JoinedStr):  # no zero-padding of layer labels by format string
                assert not any(isinstance(part, ast.Constant) and str(part.value).endswith("L0") for part in node.values), (name, node.lineno)
    assert ("ri", "run_arm") in rt.BANNED_ATTRIBUTES and ("ul", "ModelPrograms") in rt.BANNED_ATTRIBUTES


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


def test_the_pinned_inputs_of_plan_revision_4():
    assert rt.DESIGN == {"path": "docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md", "revision": 5,
                         "commit": "6f22c20"}
    assert rt.PLAN == {"path": "docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md", "revision": 10,
                       "commit": "dbc7364"}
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
    for path in (ROOT / "src" / "neural_decompiler" / "read_transfer.py", ROOT / "src" / "neural_decompiler" / "read_discovery.py", RUNNER):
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


# ---------------------------------------------------------------------------
# Each model's reads, the arm tables and every arm's edit (task 5).


def test_the_literal_arm_table_and_both_models_schedules():
    names = [definition.name for definition in rt.ARM_TABLE]
    assert names[:10] == ["REF", "PL", "NOOP", "NEC-READ", "SUF-READ", "NEC-OFF", "SUF-OFF", "NEC-PTX", "SUF-PTX", "SUF-NEG"]
    assert [d.cls for d in rt.ARM_TABLE[:10]] == ["verdict"] * 10
    assert {d.name for d in rt.ARM_TABLE if d.cls == "qualifier"} == {
        "NEC-LM50", "NEC-L25", "NEC-L50", "NEC-L75", "SUF-LM50", "SUF-L25", "SUF-L50", "SUF-L75", "NEC-AMP", "NEC-DX", "SUF-DX",
        "NEC-MD", "SUF-MD", "NEC-GRAD", "SUF-GRAD", "NEC-HREAD", "SUF-HREAD", "NEC-HOFF", "SUF-HOFF", "NEC-BREAD", "SUF-BREAD",
        "NEC-BOFF", "SUF-BOFF"}
    naive70 = {"ATTN": "L05.H07", "DLA": "L04.H01", "TOP": "L03.H04"}
    s70 = rt.arm_schedule(model="p70", k=1, layer=3, n_layers=6, n_heads=8, read_set=("L03.H04",), naive=naive70)
    assert len(s70) == 121  # TOP is in T: no arm of its own
    assert "NEC-TOP@two" not in {arm.tag for arm in s70} and "NEC-ATTN@two" in {arm.tag for arm in s70}
    full160 = rt.arm_schedule(model="p160", k=1, layer=5, n_layers=12, n_heads=12, read_set=("L05.H02",),
                              naive={"ATTN": "L08.H01", "DLA": "L09.H00", "TOP": "L07.H03"})
    assert len(full160) == 131 and not any("BREAD" in arm.tag for arm in full160)
    assert sum(1 for arm in full160 if arm.tag.startswith("NEC-WS-")) == 11
    dup = rt.arm_schedule(model="p160", k=1, layer=5, n_layers=12, n_heads=12, read_set=("L05.H02",),
                          naive={"ATTN": "L08.H01", "DLA": "L08.H01", "TOP": None})
    assert sum(1 for arm in dup if arm.naive) == 2  # DLA equals ATTN: de-duplicated
    multi = rt.arm_schedule(model="p160", k=2, layer=11, n_layers=12, n_heads=12, read_set=("L11.H02", "L11.H05"), naive={})
    tags = {arm.tag for arm in multi}
    assert not tags & {"NEC-L25@two", "NEC-AMP@two", "NEC-NAT@two", "SUF-DORM@two", "NEC-SITE@two"}  # k > 1; the last layer
    assert {"NEC-DX@two", "NEC-HREAD@two", "NEC-PTX@two", "NEC-UP@two", "NEC-WPT@two"} <= tags
    by_tag = {arm.tag: arm for arm in multi}
    for name in ("NEC-MD", "SUF-MD", "NEC-GRAD", "SUF-GRAD"):  # kept as secondary arms for §8.9's B^u (plan revision 4)
        assert by_tag[f"{name}@two"].cls == "secondary" and by_tag[f"{name}@two"].definition.families == ("8.9",)
    assert by_tag["NEC-DX@two"].cls == "qualifier" and len(multi) == 107
    assert sum(1 for arm in multi if arm.tag.startswith("NEC-WS-")) == 10
    first = rt.arm_schedule(model="p160", k=1, layer=0, n_layers=12, n_heads=12, read_set=("L00.H01",), naive={})
    assert "NEC-UP@two" not in {arm.tag for arm in first}
    assert [arm.tag for arm in s70][-10:] == [f"{name}@{cue}" for cue in ("three", "many") for name in rt.STRATUM_ARMS]
    for arm in s70:
        assert arm.prompt == ("ref" if arm.definition.prompt == "ref" else arm.cue)


def _world(d: int = 48, n_heads: int = 12, layer: int = 5, k: int = 1, seed: int = 0):
    """A synthetic frame: plain captures for every site an arm reads, and reads with ``k`` heads at ``layer``."""
    generator = torch.Generator().manual_seed(seed)
    frame = rt.pm.Frame("coordinated-adjective", "synthetic-frame", (1, 2, 3, 4, 5), (7,), {"sg": 581, "pl": 767},
                        "A and B did {cue} x", "extension")
    p_c, p_t = frame.p_c, frame.p_t
    heads = [md1.head_label(layer, h) for h in range(n_heads)]
    runs = {}
    for prompt in ("ref", "two", "three", "many"):
        slices = {}
        for key in (f"RESID_PRE.L{layer}", f"RESID_PRE.L{layer - 1}", f"RESID_POST.L{layer}", "RESID_PRE.L2"):
            for position in (p_c - 1, p_c, p_t):
                slices[f"{key}@{position}"] = torch.randn(1, 1, d, generator=generator).float()
        for label in heads:
            slices[f"{label}@{p_t}"] = torch.randn(1, 1, 1, d, generator=generator).float()
        pattern = torch.rand(1, n_heads, 1, p_t + 1, generator=generator)
        slices[f"ATTN_PATTERN.L{layer}@{p_t}"] = (pattern / pattern.sum(-1, keepdim=True)).float()
        runs[prompt] = slices
    state = rt.PlainState(frame, runs)
    covectors = [rt.centre(torch.randn(d, generator=generator, dtype=torch.float64)) for _ in range(k)]
    axes = [md1.unit(torch.randn(d, generator=generator, dtype=torch.float64)) for _ in range(k)]
    primary = rt.ReadSpace.from_covectors(covectors, axes)
    held = rt.ReadSpace.from_covectors([rt.centre(torch.randn(d, generator=generator, dtype=torch.float64)) for _ in range(k)], axes)
    reads = rt.ModelReads("p160", layer, tuple(heads[:k]), primary, held, primary, "md1")
    names = ["MD", "PC1", "LDA", "GRAD", "DORM", "NAT"] + [f"W-{label}" for label in heads[k:]]
    directions = {name: rt.unit(rt.centre(torch.randn(d, generator=generator, dtype=torch.float64))) for name in names}
    covs = {f"WS-{label}": rt.centre(torch.randn(d, generator=generator, dtype=torch.float64)) for label in heads[k:]}
    naive = {"ATTN": (2, rt.centre(torch.randn(d, generator=generator, dtype=torch.float64)))}
    return state, reads, rt.FrozenDirections(directions, covs, naive)


def test_every_arm_of_a_schedule_builds_and_its_g2_is_exact_when_the_edit_lands():
    state, reads, directions = _world()
    schedule = rt.arm_schedule(model="p160", k=1, layer=5, n_layers=12, n_heads=12, read_set=reads.read_set, naive={"ATTN": "L02.H00"})
    head_weights = {label: _fake_head_weights(48, seed=i) for i, label in enumerate(reads.read_set)}
    gamma_eps = (torch.ones(48, dtype=torch.float64), 1e-5)
    dependencies = {f"NEC-READ@{cue}": state.runs[cue] for cue in ("two",)} | {"SUF-READ@two": state.runs["ref"]}
    for arm in schedule:
        plan = rt.arm_edit(arm, state, reads, directions, model_tag="p160", head_weights=head_weights, dependencies=dependencies,
                           gamma_eps=gamma_eps, fp_target=0.5)
        if plan.site is not None and plan.kind not in ("identity",):
            after = plan.replacements[plan.site]
            pair = rt.pair_geometry(state.vector("ref", "RESID_PRE.L5", "p_c"), state.vector(arm.cue, "RESID_PRE.L5", "p_c"), reads.primary)
            values = rt.g2_values_102(plan, after, reads, reference_length=pair.s)
            assert values["edit_max_abs_error"] < 1e-5, arm.tag
            assert values.get("direction_error", 0.0) < 1e-5 and values["length_error"] < 1e-5, arm.tag  # float32 landing, G2's 1e-4
        for (key, _), tensor in plan.replacements.items():
            assert tensor.dtype == torch.float32 and key in {k.split("@")[0] for k in state.runs[arm.prompt]}, arm.tag


def _fake_head_weights(d: int, seed: int):
    generator = torch.Generator().manual_seed(100 + seed)
    return rt.ht.HeadWeights(5, 0, torch.rand(d, generator=generator, dtype=torch.float64) + 0.5,
                             torch.zeros(d, dtype=torch.float64), 1e-5, torch.randn(d, 4, generator=generator, dtype=torch.float64),
                             torch.zeros(4, dtype=torch.float64), torch.randn(4, d, generator=generator, dtype=torch.float64))


def test_the_read_edits_set_the_read_coordinate_and_the_controls_leave_it():
    state, reads, directions = _world()
    by_tag = {arm.tag: arm for arm in rt.arm_schedule(model="p160", k=1, layer=5, n_layers=12, n_heads=12, read_set=reads.read_set,
                                                      naive={})}
    w = reads.primary.w_c
    x_ref, x_pl = state.vector("ref", "RESID_PRE.L5", "p_c"), state.vector("two", "RESID_PRE.L5", "p_c")
    def edited(tag):
        plan = rt.arm_edit(by_tag[tag], state, reads, directions, model_tag="p160")
        return plan, plan.replacements[plan.site].double().reshape(-1)
    _, x = edited("NEC-READ@two")
    assert float(x @ w) == pytest.approx(float(x_ref @ w), abs=1e-4)
    _, x = edited("SUF-READ@two")
    assert float(x @ w) == pytest.approx(float(x_pl @ w), abs=1e-4)
    plan, x = edited("NEC-OFF@two")
    assert float(x @ w) == pytest.approx(float(x_pl @ w), abs=1e-4)
    pair = rt.pair_geometry(x_ref, x_pl, reads.primary)
    assert float(torch.linalg.vector_norm(rt.centre(x - x_pl))) == pytest.approx(pair.s, rel=1e-5)
    for tag, q in (("NEC-L25@two", 0.25), ("NEC-L50@two", 0.5), ("NEC-LM50@two", -0.5), ("SUF-L75@two", 0.75)):
        plan, x = edited(tag)
        values = rt.g2_values_102(plan, plan.replacements[plan.site], reads, pair)
        assert values["rho"] == pytest.approx(q, abs=1e-5), tag
    plan, _ = edited("NEC-DX@two")
    assert rt.g2_values_102(plan, plan.replacements[plan.site], reads, pair)["rho"] == pytest.approx(abs(float(pair.dx_hat @ reads.primary.w_hat)), abs=1e-5)
    plan, x = edited("NEC-PTX@two")
    assert plan.site == ("RESID_PRE.L5", state.frame.p_t) and plan.clamped == reads.read_set
    write = reads.primary.write_basis()
    assert float((write @ rt.centre(plan.edit)).abs().max()) < 1e-10
    assert float(torch.linalg.vector_norm(plan.edit)) == pytest.approx(pair.s, rel=1e-12)
    clamp_key = (reads.read_set[0], state.frame.p_t)
    assert torch.equal(plan.replacements[clamp_key], state.raw("two", reads.read_set[0], "p_t"))
    plan, _ = edited("PC-SWAP-PL@two")
    assert torch.equal(plan.replacements[plan.site], state.raw("ref", "RESID_PRE.L5", "p_c"))
    plan, _ = edited("NOOP@two")
    assert torch.equal(plan.replacements[plan.site], state.raw("two", "RESID_PRE.L5", "p_c"))
    plan, x = edited("NEC-SITE@two")
    assert plan.site == ("RESID_POST.L5", state.frame.p_c)
    plan, x = edited("NEC-UP@two")
    assert plan.site == ("RESID_PRE.L4", state.frame.p_c)
    plan, x = edited("NEC-PREV@two")
    assert plan.site == ("RESID_PRE.L5", state.frame.p_c - 1)


def test_the_swap_baselines_and_the_footprint_match():
    state, reads, directions = _world()
    schedule = rt.arm_schedule(model="p160", k=1, layer=5, n_layers=12, n_heads=12, read_set=reads.read_set, naive={"ATTN": "L02.H00"})
    by_tag = {arm.tag: arm for arm in schedule}
    x_ref, x_pl = state.vector("ref", "RESID_PRE.L5", "p_c"), state.vector("two", "RESID_PRE.L5", "p_c")
    other = schedule[[arm.tag for arm in schedule].index(next(t for t in by_tag if t.startswith("NEC-WS-")))]
    plan = rt.arm_edit(other, state, reads, directions, model_tag="p160")
    covector = directions.covectors[f"WS-{other.head}"]
    x = plan.replacements[plan.site].double().reshape(-1)
    assert float(x @ covector) == pytest.approx(float(x_ref @ covector), abs=1e-4)  # the other head's coordinate swapped
    plan = rt.arm_edit(by_tag["NEC-ATTN@two"], state, reads, directions, model_tag="p160")
    layer, cov = directions.naive_reads["ATTN"]
    assert plan.site == (f"RESID_PRE.L{layer}", state.frame.p_c)
    x = plan.replacements[plan.site].double().reshape(-1)
    assert float(x @ cov) == pytest.approx(float(state.vector("ref", "RESID_PRE.L2", "p_c") @ cov), abs=1e-4)
    plan = rt.arm_edit(by_tag["NEC-IX-MD@two"], state, reads, directions, model_tag="p160")
    u = directions.directions["MD"]
    x = plan.replacements[plan.site].double().reshape(-1)
    assert float(rt.centre(x) @ u) == pytest.approx(float(rt.centre(x_ref) @ u), abs=1e-4)  # interchange along u
    gamma = torch.rand(48, dtype=torch.float64, generator=torch.Generator().manual_seed(9)) + 0.5
    plan = rt.arm_edit(by_tag["NEC-DX-FP@two"], state, reads, directions, model_tag="p160", gamma_eps=(gamma, 1e-5), fp_target=0.7)
    x = plan.replacements[plan.site].double().reshape(-1)
    sigma = math.sqrt(float((rt.centre(x) ** 2).mean()) + 1e-5)
    assert float(torch.linalg.vector_norm(gamma * plan.edit)) / sigma == pytest.approx(0.7, rel=1e-5)


def test_the_footprint_root_is_the_smallest_positive_and_void_without_one():
    base = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float64)
    u = rt.unit(rt.centre(torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)))
    gamma = torch.ones(4, dtype=torch.float64)
    t = rt.footprint_length(base, u, gamma, 1e-5, 0.5, -1.0)
    sigma = math.sqrt(float((rt.centre(base - t * u) ** 2).mean()) + 1e-5)
    assert t > 0 and t * float(torch.linalg.vector_norm(gamma * u)) / sigma == pytest.approx(0.5, rel=1e-9)
    assert rt.footprint_length(base, u, gamma, 1e-5, 10.0, 1.0) is None  # a footprint the direction cannot reach


def test_reads_round_trip_with_digests_and_011s_read_is_c004s(tmp_path):
    state, reads, _ = _world(k=2)
    record = rt.space_to_json(reads.primary)
    again = rt.space_from_json(record)
    assert torch.equal(again.basis, reads.primary.basis)
    record["covector_digests"][0] = "0" * 64
    with pytest.raises(rt.PhaseError):
        rt.space_from_json(record)
    lock = {"read_weight": [1.0, 2.0, 3.0], "axes_vectors": {"T": [0.0, 1.0, 0.0]}}
    with pytest.raises(rt.PhaseError):
        rt.space_from_lock_011(lock)  # not 101's w_c


def test_the_baseline_directions_are_centred_unit_and_oriented():
    generator = torch.Generator().manual_seed(4)
    d, n = 24, 12
    base_shift = torch.randn(d, generator=generator, dtype=torch.float64)
    x_ref = [torch.randn(d, generator=generator, dtype=torch.float64) for _ in range(n)]
    x_cues = {cue: [x + scale * base_shift + 0.1 * torch.randn(d, generator=generator, dtype=torch.float64) for x in x_ref]
              for cue, scale in (("two", 1.0), ("three", 1.2), ("many", 0.9))}
    gradients = [-(base_shift + 0.2 * torch.randn(d, generator=generator, dtype=torch.float64)) for _ in range(2 * n)]
    w_hat = rt.unit(rt.centre(base_shift + torch.randn(d, generator=generator, dtype=torch.float64)))
    weights = _fake_head_weights(d, seed=7)
    changes = [torch.randn(d, generator=generator, dtype=torch.float64) + 2.0 for _ in range(n)]
    frozen, report = rt.freeze_directions(x_ref=x_ref, x_cues=x_cues, gradients=gradients, w_hat=w_hat,
                                          other_heads={"L05.H01": (weights, changes)}, naive_heads={"ATTN": (2, weights, changes)})
    delta = rt.mean_cue_change(x_ref, x_cues["two"])
    for name, vector in frozen.directions.items():
        assert abs(float(torch.linalg.vector_norm(vector)) - 1.0) < 1e-12 and abs(float(vector.mean())) < 1e-12, name
        if name != "DORM":
            assert float(vector @ delta) > 0.0, name
    assert float(frozen.directions["DORM"] @ w_hat) > 0.0
    assert float(frozen.directions["MD"] @ rt.unit(rt.centre(base_shift))) > 0.99  # the planted shift
    assert float(frozen.directions["GRAD"] @ rt.unit(rt.centre(base_shift))) > 0.9  # −∇ points plural-ward after orienting
    assert 1 <= report["nat_k"] <= 3 * n and 0.0 < report["nat_norm_inside"] <= 1.0
    assert frozen.naive_reads["ATTN"][0] == 2 and "WS-L05.H01" in frozen.covectors
    assert set(report["digests"]) == set(frozen.directions)


# ---------------------------------------------------------------------------
# The freeze and G7 (task 6).


def _human_check(flags=()):
    return {"experiment": "102", "kind": "human linguistic check", "checker": "A. Reviewer", "date": "2026-10-16",
            "decisions": {str(number): ({"decision": "flag", "reason": "noun reading"} if number in flags else {"decision": "keep"})
                          for number in rt.checkable_candidates()}}


def test_the_human_check_must_cover_exactly_the_checkable_candidates():
    assert len(rt.checkable_candidates()) == 60 and rt.checkable_candidates()[:24] == tuple(range(37, 61))
    assert not set(rt.checkable_candidates()) & rt.FLAGGED
    assert set(rt.validate_human_check(_human_check()).values()) == {"keep"}
    record = _human_check()
    del record["decisions"]["61"]
    with pytest.raises(rt.PhaseError, match="missing"):
        rt.validate_human_check(record)
    record = _human_check()
    record["decisions"]["73"] = {"decision": "keep"}  # a flagged candidate may not be checked in
    with pytest.raises(rt.PhaseError, match="extra"):
        rt.validate_human_check(record)
    record = _human_check()
    record["decisions"]["40"] = {"decision": "flag"}
    with pytest.raises(rt.PhaseError, match="reason"):
        rt.validate_human_check(record)
    with pytest.raises(rt.PhaseError):
        rt.validate_human_check({**_human_check(), "checker": " "})


def test_the_selection_takes_the_first_36_kept_eligible_frames_and_never_a_flagged_one():
    every = set(rt.checkable_candidates())
    assert rt.select_frames(every, rt.validate_human_check(_human_check())) == list(range(37, 61)) + list(range(61, 73))
    flags = {39, 41, 43, 44, 48, 50, 53, 58}  # the AI's firm flags of design §15
    picked = rt.select_frames(every, rt.validate_human_check(_human_check(flags)))
    assert len(picked) == 36 and not set(picked) & flags and picked[-1] == 94 and 73 not in picked  # 16 + 61–72 + 75–79 + 90, 91, 94
    assert rt.select_frames(every - {37}, rt.validate_human_check(_human_check()))[0] == 38
    with pytest.raises(rt.FreezeShortfall):
        rt.select_frames(every, rt.validate_human_check(_human_check(set(list(every)[:25]))))


def test_g7_isolation_by_token_sequence_fails_closed():
    frame = rt.pm.Frame("coordinated-adjective", "f-1", (1, 2, 3, 4), (9,), {"sg": 581, "pl": 767}, "x {cue} y", "extension")
    other = rt.pm.Frame("coordinated-adjective", "f-2", (1, 2, 3, 4), (9,), {"sg": 581, "pl": 767}, "x {cue} y", "extension")
    candidates = rt.prompt_sequences([frame])
    assert len(candidates) == 4
    executed = rt.executed_sequences(["f-2|ref|581|S1", "f-2|two|767"], {"f-2": other}, what="test ledger")
    with pytest.raises(rt.PhaseError, match="already executed"):
        rt.assert_fresh(candidates, executed, what="test")  # same tokens under another frame id: caught by sequence
    with pytest.raises(rt.PhaseError, match="no source"):
        rt.executed_sequences(["f-9|ref|581"], {"f-2": other}, what="test ledger")
    rt.assert_fresh(candidates, rt.executed_sequences(["f-2|three|1264"], {"f-2": rt.pm.Frame(
        "coordinated-adjective", "f-2", (5, 6, 7, 8), (9,), {"sg": 581, "pl": 767}, "z {cue} y", "extension")}, what="t"), what="t")


@pytest.mark.pythia_smoke
def test_the_real_tokenizer_freeze_reproduces_101_and_selects_37_to_72_in_memory():
    import json
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rt.P70.spec.model_id, revision=rt.P70.spec.revision)
    record_path = ROOT / ri.CONFIRMATION_RELATIVE_PATH
    assert rt.rc.file_sha256(record_path) == rt.CONFIRMATION_101_FILE_SHA256
    record_101 = json.loads(record_path.read_text(encoding="utf-8"))
    sys_path = str(ROOT / "experiments" / "101-read-component-intervention")
    import sys
    sys.path.insert(0, sys_path)
    try:
        import run as run101  # noqa: PLC0415
        exclusions = run101.Runner()._base().exclusions
    finally:
        sys.path.remove(sys_path)
    payload = rt.freeze_payload_102(tokenizer, exclusions=exclusions, human_check=_human_check(), record_101=record_101)
    assert payload["selected"] == list(range(37, 73)) and payload["content_sha256"] == rt.rc.content_digest(payload)
    frames = rt.frames_from_payload(payload)
    assert [frame.frame_id for frame in frames][:2] == ["coordinated-adjective-101-37", "coordinated-adjective-101-38"]
    assert frames[-1].frame_id == "coordinated-adjective-102-72" and all(entry["eligible"] for entry in payload["candidates_new"])


# ---------------------------------------------------------------------------
# Measurement on the TinyPlural fake (task 7): the entry points, gradients, G3, records.

from types import SimpleNamespace  # noqa: E402

from plural_fakes import TinyPlural  # noqa: E402


def _fake_world(n_layers: int = 3, n_heads: int = 4, d_model: int = 16):
    model = TinyPlural(seed=5, d_model=d_model, n_heads=n_heads, d_mlp=32, n_layers=n_layers, d_vocab=1300)
    frame = rt.pm.Frame("coordinated-adjective", "fake-frame", (11, 12, 13, 14), (20,), {"sg": 581, "pl": 767}, "a b {cue} c", "extension")
    prompts = {label: rt.pm.Prompt(frame, token, label) for label, token in rt.CUE_TOKENS.items()}
    nouns_list = tuple(SimpleNamespace(lexical_key=f"n{i}", single_token=True, sg_ids=(30 + 2 * i,), pl_ids=(31 + 2 * i,)) for i in range(5))
    nouns = rt.rd.NounSet(nouns_list, tuple(range(5)), (), torch.zeros(5, d_model, dtype=torch.float64), torch.zeros(5, dtype=torch.float64), ())
    return model, frame, prompts, nouns


def test_the_entry_points_check_tags_against_prompts_and_land_edits():
    model, frame, prompts, _ = _fake_world()
    plain = rt.run_arm(model, prompts["two"], "PL@two", capture_sites=[("RESID_PRE.L1", frame.p_c)])
    x = plain.slice(("RESID_PRE.L1", frame.p_c))
    edited = x.clone()
    edited[..., 0] += 1.0
    run = rt.run_arm(model, prompts["two"], "NEC-READ@two", replacements={("RESID_PRE.L1", frame.p_c): edited},
                     capture_sites=[("RESID_PRE.L1", frame.p_c)])
    assert torch.equal(run.slice(("RESID_PRE.L1", frame.p_c)), edited)
    with pytest.raises(rt.PhaseError, match="needs the ref prompt"):
        rt.run_arm(model, prompts["two"], "SUF-READ@two", replacements={("RESID_PRE.L1", frame.p_c): edited})
    with pytest.raises(rt.PhaseError, match="plain run"):
        rt.run_arm(model, prompts["two"], "PL@two", replacements={("RESID_PRE.L1", frame.p_c): edited})
    with pytest.raises(rt.PhaseError, match="needs its replacements"):
        rt.run_arm(model, prompts["two"], "NEC-READ@two")
    with pytest.raises(rt.PhaseError):
        rt.run_arm(model, prompts["two"], "NEC-BOGUS@two")
    spec = md1.PatchSpec(frame.frame_id, "ref", md1.tag("R1", "PROFc", "L01", "INS"), (("RESID_PRE.L1", "p_c"),))
    patched = rt.run_patch(model, prompts["ref"], spec, replacements={("RESID_PRE.L1", frame.p_c): x}, capture_sites=[("RESID_PRE.L1", frame.p_c)])
    assert torch.equal(patched.slice(("RESID_PRE.L1", frame.p_c)), x)
    with pytest.raises(rt.PhaseError):
        rt.run_patch(model, prompts["two"], spec, replacements={("RESID_PRE.L1", frame.p_c): x})  # INS runs the ref prompt
    with pytest.raises(rt.PhaseError, match="grad_at_sites"):
        rt.run_patch(model, prompts["ref"], md1.PatchSpec(frame.frame_id, "ref", md1.tag("R1", "GRAD", "HEADS", "-")))


def test_a_resid_post_replacement_lands_and_feeds_the_next_block():
    model, frame, prompts, _ = _fake_world()
    plain = rt.run_arm(model, prompts["two"], "PL@two", capture_sites=[("RESID_POST.L1", frame.p_t), ("RESID_PRE.L2", frame.p_t)])
    assert torch.equal(plain.slice(("RESID_POST.L1", frame.p_t)), plain.slice(("RESID_PRE.L2", frame.p_t)))
    edited = plain.slice(("RESID_POST.L1", frame.p_t)).clone() + 0.25
    run = rt.run_arm(model, prompts["two"], "NEC-WPT@two", replacements={("RESID_POST.L1", frame.p_t): edited},
                     capture_sites=[("RESID_PRE.L2", frame.p_t)])
    assert torch.equal(run.slice(("RESID_PRE.L2", frame.p_t)), edited)
    assert not torch.equal(run.logits, plain.logits)


def test_the_delta_leaf_gradients_are_total_derivatives():
    model, frame, prompts, nouns = _fake_world()
    sites = [(md1.head_label(layer, head), frame.p_t) for layer in range(3) for head in range(4)] + [("RESID_PRE.L1", frame.p_c)]
    joint = rt.grad_at_sites(model, prompts["ref"], sites, nouns, scorable=range(5))
    plain = rt.run_arm(model, prompts["ref"], "REF@two")
    assert joint["c_bar"] == pytest.approx(float(nouns.contrasts(plain.logits).mean()), abs=1e-5)
    for site in (sites[0], sites[5], sites[-1]):
        single = rt.grad_at_sites(model, prompts["ref"], [site], nouns, scorable=range(5))
        assert torch.allclose(joint["gradients"][site], single["gradients"][site], atol=1e-5), site
    # A finite difference along the residual leaf's gradient agrees with it (first order).
    gradient = joint["gradients"][("RESID_PRE.L1", frame.p_c)]
    base = rt.run_arm(model, prompts["ref"], "REF@two", capture_sites=[("RESID_PRE.L1", frame.p_c)])
    x = base.slice(("RESID_PRE.L1", frame.p_c))
    step = 1e-2 * gradient / float(torch.linalg.vector_norm(gradient))
    moved = rt.run_arm(model, prompts["ref"], "SUF-READ@two", replacements={("RESID_PRE.L1", frame.p_c): (x.double().reshape(-1) + step).float().reshape(x.shape)})
    finite = float(nouns.contrasts(moved.logits).mean()) - float(nouns.contrasts(base.logits).mean())
    assert finite == pytest.approx(float(gradient @ step), rel=0.05)
    # The early head's total derivative differs from its direct path alone (later heads at p_t carry part of it).
    assert torch.linalg.vector_norm(joint["gradients"][sites[0]]) > 0


def test_the_g3_pass_through_and_the_run_record():
    model, frame, prompts, nouns = _fake_world()
    weights = SimpleNamespace(attn_b_O=[block.attn.b_O for block in model.blocks])
    arm = rt.Arm("NEC-READ", "two", rt.definition_of("NEC-READ"))
    plain = rt.run_arm(model, prompts["two"], "PL@two", capture_sites=[("RESID_PRE.L1", frame.p_c)])
    x = plain.slice(("RESID_PRE.L1", frame.p_c))
    plan = rt.EditPlan(arm, {("RESID_PRE.L1", frame.p_c): (x + 0.1)}, ("RESID_PRE.L1", frame.p_c), x.double().reshape(-1),
                       torch.full((16,), 0.1, dtype=torch.float64), "read", None, "primary")
    sites = rt.arm_capture_sites(plan, frame, layer=1, n_layers=3, n_heads=4, read_set=("L01.H00",))
    run = rt.run_arm(model, prompts["two"], "NEC-READ@two", replacements=plan.replacements, capture_sites=sites)
    assert rt.g3_value(run, plan, weights, n_heads=4) < 1e-5
    record = rt.run_record(run, nouns, range(5), plain.logits.double().log_softmax(-1))
    assert record["kl_from_plain"] >= 0.0 and len(record["contrasts"]) == 5 and 0.0 < record["noun_mass"] < 1.0
    same = rt.run_record(plain, nouns, range(5), plain.logits.double().log_softmax(-1))
    assert same["kl_from_plain"] == pytest.approx(0.0, abs=1e-12) and same["noun_mass_change"] == 0.0
    plain_sites = rt.plain_capture_sites(frame, n_layers=12, n_heads=12, layer=5, all_patterns=True)
    assert ("RESID_PRE.L5", 0) in plain_sites and ("ATTN_PATTERN.L11", frame.p_t) in plain_sites and len(plain_sites) == len(set(plain_sites))


# ---------------------------------------------------------------------------
# Calibration's quantities and the predictions (task 8).


def _fractions(scale: float = 1.0, off_ins: float = -0.03) -> dict[str, float]:
    """A frame whose removal curve is F = 1 − ρ^0.8·scale-ish and installation F = ρ (simple synthetic shapes)."""
    f = {"NEC-AMP": 1.1, "NEC-LM50": 1.05, "NEC-L25": 0.85, "NEC-L50": 0.7, "NEC-L75": 0.45, "NEC-READ": 0.0 * scale,
         "SUF-NEG": -0.9, "SUF-LM50": -0.4, "SUF-L25": 0.3, "SUF-L50": 0.72, "SUF-L75": 0.9, "SUF-READ": 1.0,
         "NEC-OFF": 1.0, "SUF-OFF": off_ins}
    return f


def test_ladders_interpolation_and_the_leave_one_rung_out_error():
    points = rt.ladder(_fractions(), removal=True)
    assert points[2] == (0.0, 1.0) and points[0] == (-1.0, 1.1) and points[-1] == (1.0, 0.0)
    assert rt.interpolate(points, 0.375) == pytest.approx(0.5 * (0.85 + 0.7))
    assert math.isnan(rt.interpolate(points, 1.2)) and math.isnan(rt.interpolate(points, -1.5))
    assert rt.leave_one_rung_out_error(points) == pytest.approx(abs(0.7 - 0.5 * (0.85 + 0.45)))
    install = rt.ladder(_fractions(), removal=False)
    assert install[2] == (0.0, 0.0) and install[0] == (-1.0, -0.9)


def test_the_margins_pooled_curve_and_spread_tolerance():
    frames = {f"f{i}": _fractions() for i in range(10)}
    for i, frame in enumerate(frames):
        frames[frame]["NEC-L50"] = 0.70 + 0.01 * i
    full = {frame: -4.0 for frame in frames}
    full["f9"] = -0.5  # weak: excluded
    calibration = rt.calibrate_model(frames, full, list(frames))
    assert calibration.weak_frames == ("f9",) and len(calibration.removal_ladders) == 9
    errors = sorted(abs(0.70 + 0.01 * i - 0.65) for i in range(9))
    assert calibration.margins["e90_rem"] == pytest.approx(errors[ri.nearest_rank(9, 90) - 1])
    assert calibration.margins["epsilon_rem"] == pytest.approx(max(0.05, calibration.margins["e90_rem"] / 4))
    assert calibration.margins["informative"]
    assert dict(calibration.pooled(True))[0.5] == pytest.approx(ri.median([0.70 + 0.01 * i for i in range(9)]))
    assert calibration.tau(1.0, True) == 0.02  # identical READ rungs: the floor
    assert calibration.tau(0.5, True) > 0.02
    assert calibration.off_median_ins == pytest.approx(-0.03)


def test_the_predictions_carry_the_off_read_term():
    frames = {f"f{i}": _fractions() for i in range(8)}
    calibration = rt.calibrate_model(frames, {frame: -4.0 for frame in frames}, list(frames))
    rho, lam = 0.4, math.sqrt(1 - 0.4 ** 2)
    pt = rt.pt_prediction(calibration, arm="SUF-DX", rho=rho, lam=lam)
    assert pt["prediction"] == pytest.approx(rt.interpolate(calibration.pooled(False), rho) + lam * (-0.03))
    assert pt["informative"] and pt["tau"] >= 0.02
    ps = rt.ps_prediction(_fractions(off_ins=-0.08), arm="SUF-DX", rho=rho, lam=lam)
    assert ps == pytest.approx(rt.interpolate(rt.ladder(_fractions(), removal=False), rho) + lam * (-0.08))
    assert rt.pt_prediction(calibration, arm="NEC-READ", rho=1.0, lam=0.0)["prediction"] == pytest.approx(0.0)


def test_the_calibration_triggers():
    frames = {"f0": {"NEC-READ": 0.0}, "f1": {"NEC-READ": math.nan}}
    assert rt.calibration_triggers(overshoot_frames=7, fractions_by_frame=frames, gate_failures=["G2"], gradient_gaps=[2e-3]) == [
        "gate:G2", "overshoot:7", "nonfinite:f1:NEC-READ", "gate:GG"]
    assert rt.calibration_triggers(overshoot_frames=6, fractions_by_frame={"f0": {"x": 1.0}}, gate_failures=[], gradient_gaps=[1e-4]) == []


# ---------------------------------------------------------------------------
# Statistics, gatekeeping, labels and the verdict (task 9).


def _good_fractions(i: int = 0) -> dict[str, float]:
    return {"NEC-READ": 0.0, "SUF-READ": 1.0, "NEC-OFF": 1.0, "SUF-OFF": 0.0, "NEC-PTX": 0.95, "SUF-PTX": 0.05,
            "NEC-DX": 0.7, "SUF-DX": 0.5, "NEC-HREAD": 0.05, "SUF-HREAD": 0.95, "NEC-HOFF": 1.0, "SUF-HOFF": 0.0}


def _values(n_good: int = 36, n_weak: int = 0, override=None):
    values = []
    for i in range(36):
        fractions = _good_fractions(i)
        if override and i >= 36 - override[0]:
            fractions.update(override[1])
        values.append(rt.frame_values(fractions, 0.9, weak=i < n_weak))
    return values


def _label(model="p160", values=None, **overrides):
    kwargs = dict(model=model, values=values or _values(), precondition_count=36, verdict_voided=False, voided_qualifiers=set(), k=1,
                  position_evaluable=True, ps={"label": "PROJECTION_SUFFICIENT"}, pt={"label": "FRAMES_WITHIN_SPREAD"},
                  per_item="PER_ITEM_COMPLETE", collinear=False, near_redundant=False)
    kwargs.update(overrides)
    return rt.model_label(**kwargs)


def test_frame_values_and_the_worst_values_of_weak_frames():
    value = rt.frame_values(_good_fractions(), 0.9, weak=False)
    assert value["N"] == 1.0 and value["S"] == 1.0 and value["Z"] == pytest.approx(min(1 - 2 * 0.05, 1 - 2 * 0.05))
    assert value["B"] == pytest.approx(min(0.7, 0.5)) and value["H"] == pytest.approx(0.95) and value["NI_rem"] == pytest.approx(0.05)
    weak = rt.frame_values(_good_fractions(), 0.9, weak=True)
    assert weak == rt.WORST and weak["F_rem"] == math.inf and weak["F_ins"] == -math.inf and weak["NI_ins"] == math.inf
    assert rt.count_positive([1.0, 0.0, -0.1, math.inf, -math.inf]) == 2  # ties fail


def test_the_all_pass_world_and_the_160m_verdict():
    label = _label()
    assert (label["PRIMARY"], label["MAGNITUDE"], label["POSITION"], label["DIRECTION"], label["B"], label["H"]) == (
        "READ_EFFECTS_ESTABLISHED", "READ_CARRIES_HALF_OR_MORE", "POSITION_SPECIFIC", "REVERSAL_DIRECTIONAL", "PER_LENGTH_ADVANTAGE",
        "HELD_OUT_AXIS_NONINFERIOR")
    verdict = rt.verdict_160m(label, discovery_stop=None, behavior_absent=False, incident=False, pc="PC_PASSED")
    assert verdict["verdict"] == "MD1_READ_TRANSFERS_TO_160M" and "not the decompiled programs" in verdict["scope"]
    failed_pc = rt.verdict_160m(label, discovery_stop=None, behavior_absent=False, incident=False, pc="PC_FAILED")
    assert failed_pc["appended"] == "METHOD_POSITIVE_CONTROL_FAILED"


def test_holm_needs_26_and_25_and_the_floors():
    # 26 frames positive for R, 25 for I: both pass (26 ≤ α/2, 25 ≤ α).
    values = _values()
    for i in range(10):
        values[i]["N"] = -0.1
    for i in range(11):
        values[i]["S"] = -0.1
    assert _label(values=values)["PRIMARY"] == "READ_EFFECTS_ESTABLISHED"
    values = _values()
    for i in range(11):
        values[i]["N"] = -0.1
        values[i]["S"] = -0.1  # 25 and 25: the smaller p (0.0144) exceeds 0.0125, so neither is rejected
    assert _label(values=values)["PRIMARY"] == "READ_EFFECTS_NOT_ESTABLISHED"
    values = _values()
    for value in values:
        value["N"] = 0.04  # every frame positive, median below the 0.05 floor
    assert _label(values=values)["PRIMARY"] == "READ_INSTALLATION_ONLY"
    assert _label(values=_values(n_weak=11))["PRIMARY"] == "READ_EFFECTS_NOT_ESTABLISHED"  # 25 of 36 each: not enough for Holm


def test_serial_gatekeeping_for_160m_and_one_stage_for_70m():
    values = _values()
    for value in values:
        value["Z"] = -0.5  # position fails everywhere
    p160 = _label(values=values)
    assert p160["POSITION"] == "POSITION_SPECIFICITY_NOT_ESTABLISHED" and p160["B"] == "NOT_REACHED" and p160["H"] == "NOT_REACHED"
    verdict = rt.verdict_160m(p160, discovery_stop=None, behavior_absent=False, incident=False, pc="PC_PASSED")
    assert verdict["verdict"] == "MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M" and verdict["failing"] == ["POSITION"]
    p70 = _label(model="p70", values=values, pc="PC_PASSED")
    assert p70["POSITION"] == "POSITION_SPECIFICITY_NOT_ESTABLISHED" and p70["B"] == "PER_LENGTH_ADVANTAGE" and p70["PC"] == "PC_PASSED"
    untested = _label(position_evaluable=False)
    assert untested["POSITION"] == "NOT_EVALUABLE_AS_SITE_TEST" and untested["B"] == "PER_LENGTH_ADVANTAGE"  # passed for gatekeeping only
    assert rt.verdict_160m(untested, discovery_stop=None, behavior_absent=False, incident=False, pc=None)["verdict"] == \
        "MD1_READ_TRANSFERS_TO_160M_POSITION_UNTESTED"


def test_magnitude_noninferiority_voiding_and_collinearity():
    values = _values(override=(20, {"NEC-READ": 0.6, "SUF-READ": 0.4, "NEC-OFF": 1.0, "SUF-OFF": 0.0}))
    label = _label(values=values)
    assert label["MAGNITUDE"] == "READ_PARTIAL"
    assert rt.verdict_160m(label, discovery_stop=None, behavior_absent=False, incident=False, pc=None)["verdict"] == "MD1_READ_PARTIAL_160M"
    values = _values(override=(15, {"NEC-HREAD": 0.3, "SUF-HREAD": 0.7}))  # H positive but 0.3 behind the read in 15 frames
    assert _label(values=values)["H"] == "HELD_OUT_AXIS_NOT_ESTABLISHED"
    assert _label(near_redundant=True)["H"] == "HELD_OUT_AXIS_NONINFERIOR_NEAR_REDUNDANT"
    voided = _label(voided_qualifiers=rt.voided_families(["NEC-DX@two"]))
    assert voided["B"] == "NOT_EVALUABLE" and voided["PS"] == "PROJECTION_SUFFICIENCY_NOT_EVALUABLE" and voided["H"] == "HELD_OUT_AXIS_NONINFERIOR"
    values = _values(override=(36, {"NEC-DX": 0.0, "SUF-DX": 1.0}))
    assert _label(values=values, collinear=True)["B"] == "NO_ADVANTAGE_COLLINEAR"
    assert _label(values=values)["B"] == "NO_ADVANTAGE"
    assert _label(verdict_voided=True)["PRIMARY"] == "NOT_INTERPRETABLE"
    assert _label(precondition_count=29)["PRIMARY"] == "BEHAVIOR_PRECONDITION_NOT_MET"
    assert _label(k=2)["PS"] == "NOT_TESTED_MULTI_HEAD"


def test_ps_pt_pc_per_item_and_the_stop_verdicts():
    margins = {"informative": True, "epsilon_rem": 0.05, "epsilon_ins": 0.05}
    good = {u: {"deviation_rem": 0.01, "deviation_ins": -0.01} for u in ("DX", "MD", "GRAD")}
    assert rt.projection_sufficiency([good] * 36, margins)["label"] == "PROJECTION_SUFFICIENT"
    shifted = {**good, "GRAD": {"deviation_rem": 0.06, "deviation_ins": 0.0}}
    assert rt.projection_sufficiency([shifted] * 36, margins)["label"] == "PROJECTION_SUFFICIENCY_NOT_SUPPORTED"
    weak = {u: {"deviation_rem": None, "deviation_ins": None} for u in ("DX", "MD", "GRAD")}
    result = rt.projection_sufficiency([good] * 18 + [weak] * 18, margins)  # ±∞ entries push both signed medians out
    assert result["label"] == "PROJECTION_SUFFICIENCY_NOT_SUPPORTED"
    assert rt.projection_sufficiency([good] * 36, {"informative": False})["label"] == "PROJECTION_SUFFICIENCY_NOT_EVALUABLE"
    row = {"measured": 0.5, "prediction": 0.52, "tau": 0.05, "informative": True}
    assert rt.frames_within_spread({arm: [row] * 36 for arm in rt.PT_ARMS})["label"] == "FRAMES_WITHIN_SPREAD"
    off = {**row, "prediction": 0.7}
    assert rt.frames_within_spread({**{arm: [row] * 36 for arm in rt.PT_ARMS}, "NEC-DX": [off] * 10 + [row] * 26})["label"] == "FRAMES_NOT_WITHIN_SPREAD"
    bad = {**row, "informative": False}
    assert rt.frames_within_spread({arm: [bad] * 36 if i < 5 else [row] * 36 for i, arm in enumerate(rt.PT_ARMS)})["label"] == "PT_NOT_EVALUABLE"
    pc_values = [{"N": 1.0, "S": 1.0}] * 36
    assert rt.positive_control(pc_values, voided=False, precondition_met=True) == "PC_PASSED"
    assert rt.positive_control([{"N": -1.0, "S": 1.0}] * 36, voided=False, precondition_met=True) == "PC_FAILED"
    assert rt.positive_control(pc_values, voided=True, precondition_met=True) == "PC_NOT_EVALUABLE"
    cells = [{"F_rem": 0.05, "F_ins": 0.95}] * 400
    assert rt.per_item(cells, {"n": {"median_F_ins": 0.95, "upper": 0.99}}, 0.8) == "PER_ITEM_COMPLETE"
    assert rt.per_item(cells[:299], {}, None) == "NOT_EVALUABLE"
    assert rt.per_item(cells, {f"n{i}": {"median_F_ins": 0.5, "upper": 0.6} for i in range(5)}, None) == "PER_ITEM_INCOMPLETE"
    for stop, expected in (("CONSUMPTION_NOT_CONCENTRATED", "MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED"),
                           ("NO_COMPACT_READ", "MD1_DISCOVERY_STOPPED_NO_COMPACT_READ"),
                           ("DISCOVERY_NOT_REPLICATED", "MD1_DISCOVERY_STOPPED_NOT_REPLICATED")):
        verdict = rt.verdict_160m(None, discovery_stop=stop, behavior_absent=False, incident=False, pc="PC_FAILED")
        assert verdict["verdict"] == expected and "appended" not in verdict  # PC never qualifies a stop
    assert rt.verdict_160m(None, discovery_stop=None, behavior_absent=True, incident=False, pc=None)["verdict"] == "BEHAVIOR_ABSENT_160M"
    assert rt.verdict_160m(None, discovery_stop=None, behavior_absent=False, incident=True, pc=None)["verdict"] == "NOT_INTERPRETABLE"
    removal_only = _label(values=[{**value, "S": -1.0} for value in _values()])
    assert rt.verdict_160m(removal_only, discovery_stop=None, behavior_absent=False, incident=False, pc=None)["verdict"] == \
        "MD1_READ_EFFECTS_NOT_ESTABLISHED_160M_REMOVAL_ONLY"


# ---------------------------------------------------------------------------
# Plan revision 4 (review 3): k > 1 rules, the calibration stop, the discovery path, raw-token runs and the contract.


def test_collinearity_and_the_principal_cosine_at_k_1_and_k_2():
    space1 = _space(48, k=1)
    w_hat = space1.w_hat
    x_ref = torch.zeros(48, dtype=torch.float64)
    pairs = [rt.pair_geometry(x_ref, 3.0 * w_hat + 0.1 * rt.iso_direction("p70", f"f{i}", 1, space1), space1) for i in range(5)]
    record = rt.collinearity(pairs, space1)
    assert record["collinear"] and record["median"] == pytest.approx(float(pairs[0].dx_hat @ w_hat))
    space2 = _space(48, k=2)
    inside = space2.basis[0] + space2.basis[1]
    pairs2 = [rt.pair_geometry(x_ref, inside + 2.0 * rt.iso_direction("p160", f"f{i}", 2, space2), space2) for i in range(5)]
    record2 = rt.collinearity(pairs2, space2)
    expected = float(torch.linalg.vector_norm(space2.basis @ pairs2[0].dx_hat))
    assert record2["median"] == pytest.approx(expected) and not record2["collinear"]
    assert rt.principal_cosine(space2, space2)["cosine"] == pytest.approx(1.0) and rt.principal_cosine(space2, space2)["near_redundant"]
    other = rt.ReadSpace.from_covectors([space2.covectors[0], rt.centre(rt.iso_direction("p160", "g", 3, space2))], list(space2.write_axes))
    assert rt.principal_cosine(space2, other)["cosine"] < 0.98


def test_the_calibration_stop_labels_and_the_160m_verdict_row():
    assert rt.calibration_stop([]) is None
    gate = rt.calibration_stop(["gate:G2", "gate:GG"])
    assert gate == {"trigger": "GATE_G2", "triggers": ["gate:G2", "gate:GG"], "clearable": True}
    mixed = rt.calibration_stop(["gate:G3", "nonfinite:f1:NEC-READ", "overshoot:9"])
    assert mixed["trigger"] == "OVERSHOOT" and not mixed["clearable"]
    assert rt.calibration_stop(["nonfinite:f1:NEC-READ"])["trigger"] == "NONFINITE"
    with pytest.raises(ValueError):
        rt.calibration_stop(["bogus"])
    label = rt.stopped_label("OVERSHOOT", pc="PC_NOT_EVALUABLE")
    assert label["PRIMARY"] == "CALIBRATION_STOPPED_OVERSHOOT" and label["PER_ITEM"] == "NOT_EVALUABLE" and label["PC"] == "PC_NOT_EVALUABLE"
    assert all(label[name] == "NOT_REACHED" for name in ("MAGNITUDE", "POSITION", "DIRECTION", "B", "H", "PS", "PT"))
    verdict = rt.verdict_160m(None, discovery_stop=None, behavior_absent=False, incident=False, pc="PC_NOT_EVALUABLE", calibration_stop="GATE_G2")
    assert verdict["verdict"] == "CALIBRATION_STOPPED_160M_GATE_G2" and "appended" not in verdict
    after_70m_stop = rt.verdict_160m(_label(), discovery_stop=None, behavior_absent=False, incident=False, pc="PC_NOT_EVALUABLE")
    assert after_70m_stop["appended"] == "METHOD_POSITIVE_CONTROL_NOT_EVALUABLE"


def test_the_discovery_path_is_the_transitive_closure_of_its_entry_points():
    digests = rt.discovery_path_digests({"run.Runner._round": rt.run_patch})
    assert {"md1", "run.Runner._round", *(f"rt.{name}" for name in rt.DISCOVERY_PATH)} <= set(digests)
    # reached transitively from the entry points (implementation reviews 1 S3, 3 S5): helpers, classes and constants
    assert {"rt.centre", "rt.projector", "rt.realized_rho", "rt.TOLERANCES_70M", "rt.PairGeometry", "rt.definition_of", "rt.ARM_TABLE"} <= set(digests)
    assert not any(name in digests for name in ("rt.torch", "rt.pm", "rt.md1", "rt.replace", "rt.Fraction"))  # modules and imports are not
    assert digests["md1"] == rt.rc.file_sha256(Path(md1.__file__)) and digests["run.Runner._round"] == digests["rt.run_patch"]
    assert digests == rt.discovery_path_digests({"run.Runner._round": rt.run_patch})
    assert rt.source_digest(rt.ARM_TABLE) == rt.pm.sha256_text(repr(rt.ARM_TABLE))


def test_rho_v_is_the_fraction_of_the_read_part_moved_at_k_2():
    state, reads, directions = _world(k=2)
    arm = next(arm for arm in rt.arm_schedule(model="p160", k=2, layer=5, n_layers=12, n_heads=12, read_set=reads.read_set, naive={})
               if arm.tag == "NEC-READ@two")
    plan = rt.arm_edit(arm, state, reads, directions, model_tag="p160")
    pair = rt.pair_geometry(state.vector("ref", "RESID_PRE.L5", "p_c"), state.vector("two", "RESID_PRE.L5", "p_c"), reads.primary)
    values = rt.g2_values_102(plan, plan.replacements[plan.site], reads, pair)
    assert values["rho_V"] == pytest.approx(1.0, abs=1e-5) and "rho" not in values


def _raw_world(n_layers: int = 3, n_heads: int = 4, d_model: int = 16):
    model, _, _, nouns = _fake_world(n_layers=n_layers, n_heads=n_heads, d_model=d_model)
    model.cfg.d_head = d_model // n_heads
    config = rt.ModelConfig("fake", rt.PYTHIA_70M, n_layers, n_heads, d_model, d_model // n_heads)
    prompts = {f"neutral-{i}": rt.pm.Prompt(rt._raw_frame(f"neutral-{i}", (40 + i, 41, 42 + i, 43), "t"), 43, "raw") for i in range(1, 5)}
    prompts["l0-a"] = rt.pm.Prompt(rt._raw_frame("l0-a", (50, 51, 52, 53), "a"), 53, "raw")
    prompts["l0-b"] = rt.pm.Prompt(rt._raw_frame("l0-b", (50, 54, 52, 53), "b"), 53, "raw")
    return model, config, prompts, nouns


def test_run_tokens_accepts_only_the_allowed_raw_sequences():
    model, _, prompts, _ = _raw_world()
    allowed = rt.raw_sequences(prompts)
    run = rt.run_tokens(model, prompts["neutral-1"], allowed=allowed, capture_sites=[("RESID_PRE.L1", 3)])
    assert run.slice(("RESID_PRE.L1", 3)).shape[-1] == 16
    stranger = rt.pm.Prompt(rt._raw_frame("x", (60, 61, 62), "x"), 62, "raw")
    with pytest.raises(rt.PhaseError, match="not a neutral"):
        rt.run_tokens(model, stranger, allowed=allowed)
    numbered = rt.pm.Prompt(rt._raw_frame("n", (60, 767, 62), "n"), 62, "raw")
    with pytest.raises(rt.PhaseError, match="number cue"):
        rt.run_tokens(model, numbered, allowed={**allowed, tuple(numbered.token_ids): "n"})


def test_the_contract_measurements_on_the_fake_hold_and_set_the_tolerances():
    model, config, prompts, nouns = _raw_world()
    ticks = iter(range(1000))
    record = rt.contract_measure(model, config, prompts, nouns=nouns, scorable=range(5), clock=lambda: float(next(ticks)))
    assert record["stops"] == [] and record["noop_bitwise"] and record["l0"] == {"positions": [1], "bitwise": True}
    assert record["maxima"]["parallel_block"] < 1e-5 and record["maxima"]["g5_row"] < 1e-5 and record["maxima"]["g5_output"] < 1e-4
    assert record["maxima"]["g2_floor"] < 1e-5 and set(record["g2_floors"]) == {"L0", "L1", "L2"}
    assert record["backward"]["ok"] and record["backward"]["c_bar_gap"] < 1e-4
    assert record["tolerances"]["G3"] == rt.TOLERANCES_70M["G3"] and record["timing"]["forward_seconds"] == [1.0] * 4
    unit = rt.g2_floor_direction(16, 1)
    assert abs(float(unit.sum())) < 1e-12 and float(torch.linalg.vector_norm(unit)) == pytest.approx(1.0)
    wrong = rt.ModelConfig("fake", rt.PYTHIA_70M, 2, 4, 16, 4)
    with pytest.raises(rt.PhaseError):
        rt.contract_measure(model, wrong, prompts, nouns=nouns, scorable=range(5))
    assert rt.contract_tolerances({"parallel_block": 1e-3, "g5_row": 0.0, "g5_output": 1e-3})["G3"] == pytest.approx(1e-2)


def test_the_noun_margin_and_noun_level_ps():
    cells = [_fractions() for _ in range(20)]
    record = rt.epsilon_noun(cells)
    errors = [rt.leave_one_rung_out_error(rt.ladder(_fractions(), removal=removal)) for removal in (True, False)]
    assert record["e90"] == pytest.approx(max(errors)) and record["epsilon"] == pytest.approx(max(0.10, max(errors) / 4))
    assert record["informative"] == (record["epsilon"] <= 0.20)
    fractions = {**_fractions(), "NEC-DX": 0.0, "SUF-DX": 0.0}
    rho, lam = {"NEC-DX": 1.0, "SUF-DX": 0.0}, {"NEC-DX": 0.0, "SUF-DX": 0.0}
    fractions["SUF-DX"] = rt.interpolate(rt.ladder(fractions, removal=False), 0.0)
    assert rt.noun_ps_share([{"fractions": fractions, "rho": rho, "lambda": lam}] * 4, 0.1) == 1.0
    assert rt.noun_ps_share([{"fractions": {**fractions, "NEC-DX": 0.5}, "rho": rho, "lambda": lam}], 0.1) == 0.0
    assert rt.noun_ps_share([], 0.1) is None
    assert _label(precondition_count=7, precondition=6)["PRIMARY"] == "READ_EFFECTS_ESTABLISHED"


def test_only_the_160m_contract_file_names_160m_and_its_skip_reads_only_its_own_variable():
    needle = "PYTHIA_" + "160M"
    for name in ("test_read_transfer.py", "test_read_discovery.py", "test_experiment_102_runner.py", "test_read_transfer_pythia.py"):
        assert needle not in (ROOT / "tests" / name).read_text(encoding="utf-8"), name
    contract = (ROOT / "tests" / "test_pythia_160m_contract.py").read_text(encoding="utf-8")
    assert needle in contract and "NEURAL_DECOMPILER_RUN_160M_CONTRACT" in contract and "NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE\")" not in contract
    assert 'os.environ.get("NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE")' not in contract


@pytest.mark.slow
def test_the_session_refuses_a_160m_load_without_the_contract_variable(monkeypatch):
    monkeypatch.delenv("NEURAL_DECOMPILER_RUN_160M_CONTRACT", raising=False)
    from transformer_lens.model_bridge import TransformerBridge
    assert getattr(TransformerBridge, "_neural_decompiler_160m_guard", False)  # never call the loader unless the guard is installed
    with pytest.raises(RuntimeError, match="refused: Pythia-160M"):
        TransformerBridge.boot_transformers("EleutherAI/pythia-160m-deduped", revision=rt.P160.spec.revision)
    with pytest.raises(RuntimeError, match="refused: Pythia-160M"):
        rt.models_module.load_model(rt.P160.spec)


def test_the_implementation_reviews_fixes_in_rt():
    # Stratum arms are secondary (implementation reviews 2 S5, 3 B1).
    schedule = rt.arm_schedule(model="p70", k=1, layer=3, n_layers=6, n_heads=8, read_set=("L03.H04",), naive={})
    stratum = [arm for arm in schedule if arm.cue in ("three", "many")]
    assert len(stratum) == 10 and all(arm.cls == "secondary" and arm.definition.families == ("stratum",) for arm in stratum)
    assert next(arm for arm in schedule if arm.tag == "NEC-READ@two").cls == "verdict"
    # READ's planned ρ of 1 + 2e-16 is 1 (review 2 S1); beyond the slack it is outside the ladder.
    points = rt.ladder(_fractions(), removal=True)
    assert rt.interpolate(points, 1.0 + 2.2e-16) == rt.interpolate(points, 1.0) and math.isnan(rt.interpolate(points, 1.0 + 1e-6))
    # NaN propagates through the frame statistics (review 2 N4).
    assert math.isnan(rt.nan_min(0.5, math.nan)) and math.isnan(rt.nan_min(math.nan, 0.5)) and rt.nan_min(0.5, 0.2) == 0.2
    nan_frame = rt.frame_values({**_good_fractions(), "SUF-DX": math.nan}, 0.9, weak=False)
    assert math.isnan(nan_frame["B"])
    # PC is appended on the specificity verdict and never on C's precondition (review 2 S6, N5).
    specific = _label(values=[{**value, "A_neg": -1.0} for value in _values()])
    verdict = rt.verdict_160m(specific, discovery_stop=None, behavior_absent=False, incident=False, pc="PC_FAILED")
    assert verdict["verdict"] == "MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M" and verdict["appended"] == "METHOD_POSITIVE_CONTROL_FAILED"
    unmet = rt.verdict_160m(_label(precondition_count=1), discovery_stop=None, behavior_absent=False, incident=False, pc="PC_FAILED")
    assert unmet["verdict"] == "BEHAVIOR_PRECONDITION_NOT_MET_ON_C" and "appended" not in unmet


def test_g2_judges_a_short_swap_on_the_reads_scale():
    """Re-review A, NOTE A: a genuinely short swap (the other head's covector nearly orthogonal to the cue change) fails
    G2 on its own scale from float32 landing alone, and passes on the read's scale ``max(‖e‖, s)``."""
    state, reads, directions = _world()
    pair = rt.pair_geometry(state.vector("ref", "RESID_PRE.L5", "p_c"), state.vector("two", "RESID_PRE.L5", "p_c"), reads.primary)
    dxc = rt.centre(pair.dx)
    raw = rt.centre(torch.randn(48, generator=torch.Generator().manual_seed(7), dtype=torch.float64))
    covector = raw - float(raw @ dxc) / float(dxc @ dxc) * dxc + 1e-6 * dxc / float(torch.linalg.vector_norm(dxc))
    frozen = rt.FrozenDirections(directions.directions, {"WS-L05.H03": covector}, directions.naive_reads)
    arm = rt.Arm("NEC-WS-L05.H03", "two", rt.definition_of("NEC-WS-L05.H03"), head="L05.H03")
    plan = rt.arm_edit(arm, state, reads, frozen, model_tag="p160")
    assert float(torch.linalg.vector_norm(rt.centre(plan.edit))) < 1e-5 * pair.s  # a short swap
    after = plan.replacements[plan.site]
    own_scale = rt.g2_values_102(plan, after, reads)
    read_scale = rt.g2_values_102(plan, after, reads, reference_length=pair.s)
    assert own_scale["length_error"] > 1e-4  # 208f59f's measure would have failed this landing
    assert read_scale["length_error"] < 1e-4 and read_scale["direction_error"] < 1e-4


def test_the_human_check_texts_must_be_the_candidates():
    record = _human_check()
    record["decisions"]["37"] = {"decision": "keep", "text": "Nate and Olive fed {cue} sick"}
    rt.validate_human_check(record)
    record["decisions"]["37"] = {"decision": "keep", "text": "Nate and Olive fed {cue} well"}
    with pytest.raises(rt.PhaseError, match="not the candidate's"):
        rt.validate_human_check(record)
