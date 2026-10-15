"""Experiment 102's discovery procedure (``read_discovery``, MD-1): tier A (unit) on synthetic measurement tables only.
No model, no prompt."""

from __future__ import annotations

import math

import pytest
import torch

from neural_decompiler import read_discovery as md1

D_IDS = (["coordinated-adjective-1", "coordinated-adjective-2", "coordinated-adjective-new-1", "coordinated-adjective-new-2",
          "coordinated-adjective-fresh-1", "coordinated-adjective-fresh-2"]
         + [f"coordinated-adjective-{e}-{i}" for e in ("009", "011", "012", "013", "014", "015") for i in (1, 2)]
         + [f"coordinated-adjective-{e}-{i}" for e, n in (("016", 4), ("017", 4), ("018", 4), ("019", 6)) for i in range(1, n + 1)])


# ---------------------------------------------------------------------------
# Constants, labels and the split.


def test_the_thresholds_are_the_designs():
    assert md1.THRESHOLDS == {"behavior_min": 30, "weak_shift": -1.0, "concentration_delta": 0.5, "concentration_level": 0.7,
                              "attention_min": 0.1, "joint_d1": 0.70, "joint_d2": 0.60, "k_max": 3, "p1_r2": 0.80,
                              "not_evaluable_ratio": 0.5, "robustness_step": 0.1, "robustness_attention": [0.0, 0.1, 0.2],
                              "read_check_count": 30, "read_check_median": 0.5, "revision_cap": 1,
                              "d_split_tag": "102|split|{frame_id}", "d_split_size": 18}
    assert md1.STOPS == ("BEHAVIOR_ABSENT", "CONSUMPTION_NOT_CONCENTRATED", "NO_COMPACT_READ", "DISCOVERY_NOT_REPLICATED")


def test_head_labels_are_canonical_at_both_sizes():
    assert md1.head_label(3, 4) == "L03.H04" and md1.head_label(10, 11) == "L10.H11"
    assert md1.label_parts("L10.H03") == (10, 3)
    for bad in ("L010.H011", "L3.H4", "MLP"):
        with pytest.raises(ValueError):
            md1.label_parts(bad)
    every = md1.all_heads(12, 12)
    assert len(every) == 144 and every[0] == "L00.H00" and every[-1] == "L11.H11"
    assert md1.heads_of_layer(11, 12)[-1] == "L11.H11" and len(md1.all_heads(6, 8)) == 48


def test_the_d_split_is_the_rule_and_reproduces_the_independent_computation():
    assert len(D_IDS) == 36 and len(set(D_IDS)) == 36
    d1, d2 = md1.split_d(D_IDS)
    assert len(d1) == len(d2) == 18 and set(d1) | set(d2) == set(D_IDS) and not set(d1) & set(d2)
    # Computed independently by the API map (docs/superpowers/plans/2026-10-15-experiment-102-api-map.md §2).
    assert [frame.replace("coordinated-adjective-", "") for frame in d1] == [
        "017-3", "019-2", "019-6", "018-2", "009-2", "016-2", "019-4", "016-4", "013-1", "018-1", "011-1", "017-2", "019-5",
        "fresh-1", "2", "016-1", "014-2", "015-1"]
    assert md1.split_d(list(reversed(D_IDS))) == (d1, d2)  # order-free
    with pytest.raises(ValueError):
        md1.split_d(D_IDS[:35])


# ---------------------------------------------------------------------------
# Recovery and behavior.


def test_recovery_and_the_weak_rule():
    assert md1.recovery(-4.0, 0.0, -4.0) == 1.0  # full installation, full blocking
    assert md1.recovery(0.0, -4.0, -4.0) == 0.0  # nothing installed, nothing blocked
    assert md1.recovery(-2.0, -2.0, -4.0) == 0.5
    assert math.isnan(md1.recovery(0.0, 0.0, 0.0))
    assert not md1.weak(-1.0) and md1.weak(-0.99) and md1.weak(0.5)
    full = {f"f{i}": (-3.0 if i < 30 else -0.5) for i in range(36)}
    frames = list(full)
    assert md1.behavior(full, frames) == {"count": 30, "frames": 36, "threshold": 30, "passes": True}
    full["f0"] = -0.2
    assert not md1.behavior(full, frames)["passes"]
    values = {frame: float(i) for i, frame in enumerate(frames)}
    assert md1.median_over(values, full, frames) == md1.ri.median([float(i) for i in range(1, 30)])


# ---------------------------------------------------------------------------
# The profile and the layer.


def test_the_layer_profile_on_005s_values_and_its_ties():
    profile = md1.layer_profile({0: 1.0, 1: 0.965, 2: 0.938, 3: 0.956, 4: 0.125, 5: 0.125}, 6)
    assert profile["layer"] == 3 and profile["concentrated"] and profile["deltas"][3] == pytest.approx(0.831)
    assert profile["deltas"][5] == pytest.approx(0.125)  # R_c(n_layers) := 0
    tie = md1.layer_profile({0: 1.0, 1: 1.0, 2: 0.4, 3: 0.4, 4: 0.0}, 5)
    assert tie["deltas"] == [0.0, 0.6, 0.0, 0.4, 0.0] and tie["layer"] == 1
    flat = md1.layer_profile({0: 1.0, 1: 0.75, 2: 0.5, 3: 0.25}, 4)  # every Δ is 0.25 exactly: the lowest layer, too small
    assert flat["deltas"] == [0.25, 0.25, 0.25, 0.25] and flat["layer"] == 0 and not flat["concentrated"]
    low_level = md1.layer_profile({0: 0.65, 1: 0.05}, 2)  # Δ 0.6 but R_c(L*) 0.65 < 0.7
    assert low_level["layer"] == 0 and not low_level["concentrated"]
    undefined = md1.layer_profile({0: 1.0, 1: None, 2: 0.1}, 3)
    assert undefined["undefined"] and not undefined["concentrated"] and undefined["layer"] is None
    last = md1.layer_profile({0: 1.0, 1: 0.95, 2: 0.9}, 3)  # consumption at the last layer is allowed
    assert last["layer"] == 2 and last["concentrated"]


# ---------------------------------------------------------------------------
# The heads.


ATTENTION = {"L03.H00": 0.05, "L03.H01": 0.12, "L03.H02": 0.30, "L03.H03": 0.12, "L03.H04": 0.75, "L03.H05": None,
             "L05.H07": 0.999}
SINGLETON = {"L03.H01": 0.10, "L03.H02": 0.20, "L03.H03": 0.20, "L03.H04": 0.80, "L03.H00": 0.9}


def test_candidates_rank_by_singleton_with_canonical_ties_and_undefined_last():
    pool = md1.candidates(ATTENTION, 3, 8)
    assert pool == ("L03.H01", "L03.H02", "L03.H03", "L03.H04")  # H00 below 0.1, H05 undefined, L05 another layer
    ranked = md1.rank_candidates(pool, SINGLETON)
    assert ranked == ("L03.H04", "L03.H02", "L03.H03", "L03.H01")  # H02 before H03 on the tie
    assert md1.rank_candidates(("L03.H01", "L03.H06"), {"L03.H01": 0.1}) == ("L03.H01", "L03.H06")
    assert md1.prefixes(ranked) == (("L03.H04",), ("L03.H04", "L03.H02"), ("L03.H04", "L03.H02", "L03.H03"))
    assert md1.prefixes(("L03.H04",)) == (("L03.H04",),)


def test_the_read_set_is_the_shortest_prefix_reaching_the_threshold():
    ranked = ("L03.H04", "L03.H02", "L03.H03", "L03.H01")
    joint = {("L03.H04",): 0.65, ("L03.H04", "L03.H02"): 0.71, ("L03.H04", "L03.H02", "L03.H03"): 0.9}
    assert md1.select_read_set(ranked, joint) == ("L03.H04", "L03.H02")
    assert md1.select_read_set(ranked, {**joint, ("L03.H04",): 0.70}) == ("L03.H04",)  # ≥, not >
    none = {("L03.H04",): 0.1, ("L03.H04", "L03.H02"): 0.2, ("L03.H04", "L03.H02", "L03.H03"): 0.69}
    assert md1.select_read_set(ranked, none) is None  # never a fourth head
    with pytest.raises(KeyError):
        md1.select_read_set(ranked, {("L03.H04",): 0.1})


def test_the_required_prefixes_cover_every_attention_threshold_of_the_map():
    needed = md1.required_prefixes(ATTENTION, SINGLETON, 3, 8)
    # threshold 0: H00 joins (s 0.9 ranks first); 0.1: H01–H04; 0.2: H02, H04.
    assert ("L03.H00",) in needed and ("L03.H00", "L03.H04") in needed
    assert ("L03.H04",) in needed and ("L03.H04", "L03.H02") in needed and ("L03.H04", "L03.H02", "L03.H03") in needed
    assert len(needed) == len(set(needed))


def _decide(**overrides):
    base = dict(behavior_record={"passes": True}, profile={"concentrated": True, "layer": 3},
                attention=ATTENTION, singleton_d1=SINGLETON,
                joint_d1={("L03.H04",): 0.80, ("L03.H04", "L03.H02"): 0.9, ("L03.H04", "L03.H02", "L03.H03"): 0.95},
                joint_d2={("L03.H04",): 0.75}, n_heads=8)
    base.update(overrides)
    return md1.decide(**base)


def test_every_stop_and_the_found_path():
    found = _decide()
    assert found.found and found.layer == 3 and found.read_set == ("L03.H04",) and found.to_json()["read_set"] == ["L03.H04"]
    assert _decide(behavior_record={"passes": False}).stop == "BEHAVIOR_ABSENT"
    assert _decide(profile={"concentrated": False, "layer": 2}).stop == "CONSUMPTION_NOT_CONCENTRATED"
    assert _decide(attention={"L03.H04": 0.05}).stop == "NO_COMPACT_READ"  # no candidate
    low = {("L03.H04",): 0.2, ("L03.H04", "L03.H02"): 0.3, ("L03.H04", "L03.H02", "L03.H03"): 0.4}
    assert _decide(joint_d1=low).stop == "NO_COMPACT_READ"
    replicated = _decide(joint_d2={("L03.H04",): 0.59})
    assert replicated.stop == "DISCOVERY_NOT_REPLICATED" and replicated.read_set == ("L03.H04",)
    assert _decide(joint_d2={("L03.H04",): 0.60}).found


def test_the_robustness_map_marks_unmeasured_prefixes_not_computable():
    r_c = {0: 1.0, 1: 0.965, 2: 0.938, 3: 0.956, 4: 0.125, 5: 0.125}
    joint_d1 = {prefix: 0.8 for prefix in md1.required_prefixes(ATTENTION, SINGLETON, 3, 8)}
    joint_d2 = dict(joint_d1)
    cells = md1.robustness_map(behavior_record={"passes": True}, r_c=r_c, n_layers=6, attention=ATTENTION, singleton_d1=SINGLETON,
                               joint_d1=joint_d1, joint_d2=joint_d2, n_heads=8)
    assert len(cells) == 11 and all(cell["computable"] for cell in cells)
    by = {(cell["threshold"], cell["value"]): cell for cell in cells}
    assert by[("attention", 0.0)]["read_set"] == ["L03.H00"]  # H00 enters at threshold 0
    assert by[("attention", 0.1)]["read_set"] == ["L03.H04"]
    assert by[("delta", 0.6)]["layer"] == 3 and by[("level", 0.8)]["stop"] is None
    partial = md1.robustness_map(behavior_record={"passes": True}, r_c=r_c, n_layers=6, attention=ATTENTION, singleton_d1=SINGLETON,
                                 joint_d1={("L03.H04",): 0.8}, joint_d2={("L03.H04",): 0.8}, n_heads=8)
    assert not next(cell for cell in partial if cell["threshold"] == "attention" and cell["value"] == 0.0)["computable"]


# ---------------------------------------------------------------------------
# The read.


def test_the_output_axis_the_covector_and_the_span():
    changes = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([3.0, 0.0, 0.0]), torch.tensor([2.0, 0.0, 0.0])]
    assert torch.equal(md1.output_axis(changes), torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        md1.output_axis([torch.zeros(3)])
    torch.manual_seed(0)
    d, d_head = 12, 4
    ln_w, w_v, w_o, axis = torch.rand(d) + 0.5, torch.randn(d, d_head), torch.randn(d_head, d), md1.unit(torch.randn(d))
    w_c = md1.read_covector(ln_w, w_v, w_o, axis)
    expected = ln_w.double() * (w_v.double() @ (w_o.double() @ axis))
    assert torch.allclose(w_c, expected - expected.mean(), atol=1e-12) and abs(float(w_c.mean())) < 1e-12
    basis = md1.orthonormal_span([w_c, md1.read_covector(ln_w, w_v, w_o, md1.unit(torch.randn(d)))])
    assert torch.allclose(basis @ basis.T, torch.eye(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(basis[0], md1.unit(w_c), atol=1e-12)  # canonical order kept
    with pytest.raises(ValueError):
        md1.orthonormal_span([w_c, 2.0 * w_c])


def test_the_p1_r_squared_is_about_the_identity_line():
    assert md1.r_squared([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert md1.r_squared([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == 0.0
    assert md1.r_squared([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) < 0.0  # a fitted line would give 1; the identity does not
    assert math.isnan(md1.r_squared([1.0, 1.0], [1.0, 1.0]))
    assert md1.p1_label(0.80) == "P1_SUFFICIENT" and md1.p1_label(0.79) == "P1_NOT_ESTABLISHED"
    assert md1.p1_label(math.nan) == "P1_NOT_ESTABLISHED"


def test_the_position_geometry_and_its_evaluability():
    w_c = torch.tensor([3.0, 4.0, 0.0], dtype=torch.float64)  # ‖w_c‖ = 5
    axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)  # cos 0.6
    record = md1.position_geometry(w_c=w_c, axis=axis, attention_c=0.75, sigma_c=0.5, attention_t=0.2, sigma_t=0.4)
    assert record["cos_w_dT"] == pytest.approx(0.6)
    assert record["g_w"] == pytest.approx(0.6 * 0.5 / (0.75 * 5.0))
    assert record["g_s"] == pytest.approx((0.2 / 0.4) / (0.75 / 0.5)) and record["A_tt"] == 0.2
    assert md1.position_evaluable([0.98] * 36)["evaluable"]
    assert not md1.position_evaluable([0.49] * 36)["evaluable"]
    assert md1.position_evaluable([0.5] * 36)["evaluable"]  # ≥


# ---------------------------------------------------------------------------
# Naive selections and the retrodiction.


def test_naive_selections_break_ties_canonically():
    picks = md1.naive_selections(attention_all={"L05.H07": 0.999, "L02.H07": 0.893, "L03.H04": 0.747},
                                 dla={"L04.H01": 0.3, "L03.H04": 0.3, "L01.H00": None}, singleton_all={"L03.H04": 0.816, "L05.H07": 0.12})
    assert picks == {"ATTN": "L05.H07", "DLA": "L03.H04", "TOP": "L03.H04"}
    assert md1.naive_selections(attention_all={}, dla={}, singleton_all={})["ATTN"] is None


def test_the_read_check_and_the_retrodiction_pass_rule():
    good = [1.0] * 30 + [-1.0] * 6
    assert md1.read_check(good, good)["passes"]
    assert not md1.read_check([1.0] * 29 + [-1.0] * 7, good)["passes"]
    assert not md1.read_check([0.4] * 36, good)["passes"]  # median below 0.5
    assert not md1.read_check([-math.inf] * 7 + [1.0] * 29, good)["passes"]  # weak frames fail
    found = md1.Discovery(None, 3, ("L03.H04",), {})
    check = md1.read_check(good, good)
    assert md1.retrodiction_passes(found, read_check_record=check)["passes"]
    assert not md1.retrodiction_passes(md1.Discovery(None, 3, ("L03.H04", "L03.H02"), {}), read_check_record=check)["passes"]
    assert not md1.retrodiction_passes(md1.Discovery("NO_COMPACT_READ", 3, None, {}), read_check_record=check)["passes"]
    assert not md1.retrodiction_passes(found, read_check_record={"passes": False})["passes"]


# ---------------------------------------------------------------------------
# The rounds, the tag grammar and the aggregation (plan § MD-1's execution).


def test_the_tag_grammar_round_trips_and_refuses_malformed_tags():
    value = md1.tag("R1", "HEAD", "L10.H03", "INS")
    assert value == "MD1|R1|HEAD|L10.H03|INS" and md1.parse_tag(value)["detail"] == "L10.H03"
    assert md1.tag("R2", "JOINT", "L03.H04+L03.H02", "BLK") == "MD1|R2|JOINT|L03.H04+L03.H02|BLK"
    for bad in ("MD1|R9|HEAD|L03.H04|INS", "MD1|R1|HEAD|L03.H04", "XX|R1|HEAD|L03.H04|INS", "MD1|R1|NOPE|x|INS"):
        with pytest.raises(ValueError):
            md1.parse_tag(bad)
    with pytest.raises(ValueError):
        md1.tag("R1", "HEAD", "a|b", "INS")


def test_the_round_specifications_at_both_sizes():
    d1, _ = md1.split_d(D_IDS)
    plain = md1.round0_specs(D_IDS)
    assert len(plain) == 144 and {spec.prompt for spec in plain} == {"ref", "two", "three", "many"}
    for n_layers, n_heads, expected in ((12, 12, 2 * 12 * 2 * 36 + 144 * 2 * 36 + 18), (6, 8, 2 * 6 * 2 * 36 + 48 * 2 * 36 + 18)):
        specs = md1.round1_specs(D_IDS, d1, n_layers, n_heads)
        assert len(specs) == expected and len({(spec.frame_id, spec.tag) for spec in specs}) == expected
        for spec in specs:
            direction = md1.parse_tag(spec.tag)["direction"]
            assert spec.prompt == {"INS": "ref", "BLK": "two", "-": "ref"}[direction]
        grads = [spec for spec in specs if spec.kind == "GRAD"]
        assert len(grads) == 18 and {spec.frame_id for spec in grads} == set(d1)
    joints = md1.round2_specs(D_IDS[:2], [("L03.H04",), ("L03.H04", "L03.H02")])
    assert [spec.tag for spec in joints] == ["MD1|R2|JOINT|L03.H04+L03.H02|INS", "MD1|R2|JOINT|L03.H04+L03.H02|BLK"] * 2
    assert joints[0].sites == (("L03.H04", "p_t"), ("L03.H02", "p_t"))


def _shift_table(frames, n_layers=4, heads=("L01.H00", "L01.H01")):
    """A synthetic world: Δc_full −4; the profile recovers 1, 1, 0.2, 0.2; head L01.H00 carries 0.8, L01.H01 0.1."""
    table = {}
    for frame in frames:
        row = {md1.tag("R0", "PLAIN", "two", "-"): -4.0}
        for layer, level in enumerate([1.0, 1.0, 0.2, 0.2][:n_layers]):
            for kind in ("PROFc", "PROFt"):
                row[md1.tag("R1", kind, f"L{layer:02d}", "INS")] = -4.0 * level
                row[md1.tag("R1", kind, f"L{layer:02d}", "BLK")] = -4.0 * (1.0 - level)
        for label, level in zip(heads, (0.8, 0.1)):
            row[md1.tag("R1", "HEAD", label, "INS")] = -4.0 * level
            row[md1.tag("R1", "HEAD", label, "BLK")] = -4.0 * (1.0 - level)
        row[md1.tag("R2", "JOINT", "+".join(heads), "INS")] = -3.6
        row[md1.tag("R2", "JOINT", "+".join(heads), "BLK")] = -0.4
        table[frame] = row
    return table


def test_the_aggregation_from_measured_shifts():
    frames = [f"f{i}" for i in range(6)]
    table = _shift_table(frames)
    prof = md1.profiles(table, frames, 4)
    assert prof["r_c"] == {0: 1.0, 1: 1.0, 2: pytest.approx(0.2), 3: pytest.approx(0.2)}
    assert md1.layer_profile(prof["r_c"], 4)["layer"] == 1
    heads = md1.head_recoveries(table, frames, ("L01.H00", "L01.H01"))
    assert heads == {"L01.H00": pytest.approx(0.8), "L01.H01": pytest.approx(0.1)}
    joints = md1.joint_recoveries(table, frames, [("L01.H00",), ("L01.H00", "L01.H01")])
    assert joints[("L01.H00",)] == pytest.approx(0.8) and joints[("L01.H00", "L01.H01")] == pytest.approx(0.9)
    table["f0"][md1.tag("R0", "PLAIN", "two", "-")] = -0.5  # a weak frame drops out of every median
    assert md1.head_recoveries(table, frames, ("L01.H00",))["L01.H00"] == pytest.approx(0.8)


def test_contributions_are_signed_in_the_direction_of_the_shift():
    # A head whose contribution to Δc is −2 nats of a −4 shift carries half the plural shift: +0.5.
    assert md1.signed_by_shift(-2.0, -4.0) == 0.5
    assert md1.signed_by_shift(1.0, -4.0) == -0.25  # pushes against the shift
    per_frame = {"f0": {"L03.H04": 0.5, "L05.H07": -0.1}, "f1": {"L03.H04": 0.7, "L05.H07": 0.0}}
    medians = md1.head_medians(per_frame, {"f0": -4.0, "f1": -3.0}, ["f0", "f1"])
    assert medians == {"L03.H04": pytest.approx(0.6), "L05.H07": pytest.approx(-0.05)}
    assert md1.argmax_label(medians) == "L03.H04"
