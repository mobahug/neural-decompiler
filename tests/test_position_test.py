"""Experiment 106's pure pieces (``neural_decompiler.position_test``): the gap frame, the source split and its identity,
the attention summaries and §6's labels and qualifiers."""
from __future__ import annotations

import math
import random

import pytest
import torch

from neural_decompiler import attention_patterns as atp
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import position_test as ptest
from neural_decompiler import read_chain as md2

CUES = {"sg": 581, "pl": 767}


def d1_frame(frame_id: str = "pos-106-d1-1") -> pm.Frame:
    return pm.Frame(pm.COORDINATED_TEMPLATE, frame_id, (10, 11, 12, 13), (20,), dict(CUES), "A and B verb {cue} lovely", origin="extension")


def test_the_gap_frame_has_the_inserted_word_between_the_cue_and_the_adjective() -> None:
    d2 = ptest.gap_frame(d1_frame(), 1077, "pos-106-d2-1", "A and B verb {cue} very lovely")
    assert (d2.p_c, d2.p_m, d2.p_t) == (4, 5, 6)
    assert d2.prompt_ids(767) == (10, 11, 12, 13, 767, 1077, 20)
    assert d2.to_dict()["template_id"] == ptest.GAP_TEMPLATE and d2.to_dict()["p_m"] == 5
    assert isinstance(d2, pm.Frame) and ptest.frame_from_entry(d2.to_dict()) == d2
    assert type(ptest.frame_from_entry(d1_frame().to_dict())) is pm.Frame
    with pytest.raises(ValueError, match="gap frame's template"):
        ptest.GapFrame(pm.COORDINATED_TEMPLATE, "x", (1,), (2, 3), dict(CUES), "t", origin="extension")
    with pytest.raises(ValueError, match="exactly two tokens"):
        ptest.GapFrame(ptest.GAP_TEMPLATE, "x", (1,), (2,), dict(CUES), "t", origin="extension")
    with pytest.raises(ValueError, match="extension"):
        ptest.GapFrame(ptest.GAP_TEMPLATE, "x", (1,), (2, 3), dict(CUES), "t", origin="manifest")
    with pytest.raises(ValueError, match="unknown template"):
        pm.Frame(ptest.GAP_TEMPLATE, "x", (1,), (2, 3), dict(CUES), "t", origin="extension")  # pm.Frame never admits it
    with pytest.raises(ValueError, match="distance-1 form"):
        ptest.gap_frame(d2, 1077, "y", "t")


class WordTokenizer:
    """One token per space-separated word; a word after the first carries its leading space."""

    def __init__(self, vocabulary: dict[str, int]) -> None:
        self.ids = dict(vocabulary)
        self.words = {value: key for key, value in vocabulary.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        words = text.split(" ")
        head = [] if words[0] == "" else [self.ids[words[0]]]  # a leading space belongs to the next word
        return head + [self.ids[" " + word] for word in words[1:]]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.words[int(i)] for i in ids)


def test_the_tokenizer_check_of_the_distance_2_form() -> None:
    tokenizer = WordTokenizer({"A": 10, " and": 11, " B": 12, " verb": 13, " one": 581, " two": 767, " very": 1077, " lovely": 20, " most": 21})
    d2 = ptest.gap_frame(d1_frame(), 1077, "pos-106-d2-1", "A and B verb {cue} very lovely")
    assert ptest.gap_reasons(tokenizer, d2, CUES) == []
    wrong = ptest.gap_frame(d1_frame(), 21, "pos-106-d2-1", "A and B verb {cue} most lovely")
    assert any("inserted word" in reason for reason in ptest.gap_reasons(tokenizer, wrong, CUES))
    other = ptest.GapFrame(ptest.GAP_TEMPLATE, "z", (10, 11, 12, 13), (1077, 20), dict(CUES), "A and B verb {cue} lovely", origin="extension")
    assert any("does not encode" in reason for reason in ptest.gap_reasons(tokenizer, other, CUES))


def test_the_capture_sites() -> None:
    d2 = ptest.gap_frame(d1_frame(), 1077, "pos-106-d2-1", "t {cue}")
    sites = ptest.capture_sites(d2, n_layers=3, n_heads=2, value_layers=[1], profile=True)
    assert ("L00.H01", 6) in sites and ("ATTN_PATTERN.L2", 6) in sites
    assert [(key, k) for key, k in sites if key == "RESID_PRE.L1"] == [("RESID_PRE.L1", k) for k in range(7)]
    assert ("RESID_PRE.L0", 4) in sites and ("RESID_PRE.L2", 5) in sites and len(sites) == len(set(sites))


def make_program(seed: int = 0, d_model: int = 8, n_heads: int = 2, d_head: int = 4) -> atp.LayerProgram:
    g = torch.Generator().manual_seed(seed)

    def r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    return atp.LayerProgram(0, 1 + 0.1 * r(d_model), 0.1 * r(d_model), 1e-5, r(n_heads, d_model, d_head), r(n_heads, d_head), r(n_heads, d_model, d_head),
                            r(n_heads, d_head), r(n_heads, d_model, d_head) / 3, r(n_heads, d_head) / 3, r(n_heads, d_head, d_model) / 2, 0, 10000.0)


def make_inputs(program: atp.LayerProgram, head: int, keys: int, seed: int) -> ptest.HeadInputs:
    g = torch.Generator().manual_seed(seed)
    residuals = tuple(torch.randn(program.W_V.shape[1], generator=g, dtype=torch.float64) for _ in range(keys))
    row = torch.randn(keys, generator=g, dtype=torch.float64).softmax(dim=0)
    partial = ptest.HeadInputs(torch.zeros(1, 1, 1, program.W_O.shape[2]), row, residuals)
    result = ptest.contributions(program, head, partial).sum(dim=0).to(torch.float32).reshape(1, 1, 1, -1)
    return ptest.HeadInputs(result, row, residuals)


def test_the_split_replacement_and_its_identity() -> None:
    program = make_program()
    frame = ptest.gap_frame(d1_frame(), 1077, "pos-106-d2-1", "t {cue}")
    keys = frame.p_t + 1
    recipient, donor = make_inputs(program, 1, keys, 1), make_inputs(program, 1, keys, 2)
    assert ptest.reconstruction_error(program, 1, recipient) < 1e-5
    every = ptest.split_replacement(program, 1, recipient, donor, ptest.part_spec(frame, "all")[1])
    assert every.dtype == torch.float32 and every.shape == recipient.result.shape
    assert torch.allclose(every, donor.result, atol=1e-5)  # S = every key gives the donor's result, up to rounding
    base = recipient.result.double().reshape(-1)
    parts = [ptest.split_replacement(program, 1, recipient, donor, ptest.part_spec(frame, part)[1]).double().reshape(-1) - base
             for part in ("cue", "mid", "self", "prefix")]
    assert torch.allclose(sum(parts), every.double().reshape(-1) - base, atol=1e-5)  # the four joint parts partition the keys
    mode, sources = ptest.part_spec(frame, "midV")
    value = ptest.split_replacement(program, 1, recipient, donor, sources, mode=mode).double().reshape(-1)
    expected = recipient.row[frame.p_m] * ((ptest.values_of(program, 1, donor)[frame.p_m] - ptest.values_of(program, 1, recipient)[frame.p_m]) @ program.W_O[1])
    assert torch.allclose(value - base, expected, atol=1e-5)
    with pytest.raises(ValueError, match="at least one source"):
        ptest.split_replacement(program, 1, recipient, donor, [])
    with pytest.raises(ValueError, match="outside the keys"):
        ptest.split_replacement(program, 1, recipient, donor, [keys])
    with pytest.raises(ValueError, match="needs a gap frame"):
        ptest.part_spec(d1_frame(), "mid")
    assert ptest.part_spec(frame, "prefix") == ("joint", [0, 1, 2, 3]) and ptest.part_spec(frame, "self") == ("joint", [6])
    assert ptest.part_spec(d1_frame(), "cueV") == ("value", [4])


def test_head_inputs_from_captured_slices() -> None:
    p_t, d = 3, 5
    slices = {"ATTN_PATTERN.L2@3": torch.arange(2 * 4, dtype=torch.float32).reshape(1, 2, 1, 4) / 10, "L02.H01@3": torch.ones(1, 1, 1, d)}
    slices.update({f"RESID_PRE.L2@{k}": torch.full((1, 1, d), float(k)) for k in range(p_t + 1)})
    inputs = ptest.HeadInputs.from_slices(slices, "L02.H01", p_t)
    assert torch.equal(inputs.row, torch.tensor([0.4, 0.5, 0.6, 0.7], dtype=torch.float32).double())
    assert [float(x[0]) for x in inputs.residuals] == [0.0, 1.0, 2.0, 3.0] and inputs.result.shape == (1, 1, 1, d)


def test_the_attention_summaries() -> None:
    rows = {"L0": {"ref": torch.tensor([[0.1, 0.9], [0.5, 0.5]]), "two": torch.tensor([[0.3, 0.7], [0.4, 0.6]])},
            "L1": {"ref": torch.tensor([[1.0, 0.0], [0.0, 1.0]]), "two": torch.tensor([[1.0, 0.0], [0.0, 1.0]])}}
    assert ptest.attention_to(rows["L0"], 0, 1) == pytest.approx(0.8)
    assert ptest.mean_attention(rows, ["L00.H00", "L01.H01"], 1) == pytest.approx((0.8 + 1.0) / 2)
    assert ptest.median_over({"a": 1.0, "b": 3.0, "c": 10.0}, ["a", "b"]) == 2.0 and ptest.median_over({}, ["a"]) is None


def test_the_thresholds() -> None:
    assert [ptest.count_threshold(n) for n in (36, 19, 20, 4)] == [27, 15, 15, 3]
    assert [ptest.precondition_threshold(n) for n in (36, 19, 18)] == [30, 16, 15]
    assert ptest.count_threshold(36) == md2.CARRIES_COUNT and ptest.precondition_threshold(36) == md2.PRECONDITION


def test_the_scaled_carries_equals_md2_s_on_36_frames() -> None:
    rng = random.Random(0)
    for trial in range(200):
        frames = [f"f{i}" for i in range(36)]
        rec = {f: rng.uniform(-0.2, 1.2) for f in frames}
        ins = {f: rng.uniform(-0.2, 1.2) for f in frames}
        blk = {f: rng.uniform(-0.2, 1.2) for f in frames}
        weak = {f: rng.random() < 0.1 for f in frames}
        ours = ptest.carries_scaled(rec, ins, blk, weak, frames)
        assert {k: v for k, v in ours.items() if k != "threshold"} == md2.carries(rec, ins, blk, weak, frames)


def labels(cue: list[float], mid: list[float], weak: list[bool] | None = None, carries: str | None = None) -> str:
    frames = [f"f{i}" for i in range(len(cue))]
    weak_map = {f: bool(weak[i]) if weak else False for i, f in enumerate(frames)}
    return ptest.source_label(dict(zip(frames, cue)), dict(zip(frames, mid)), weak_map, frames, carries=carries)["label"]


def test_the_source_label_rows() -> None:
    assert labels([0.6] * 36, [0.1] * 36) == "CUE_READ"
    assert labels([0.1] * 36, [0.6] * 36) == "RELAY_READ"
    assert labels([0.2] * 36, [0.1] * 36, carries="CARRIES") == "READ_VIA_OTHER_SOURCES"
    assert labels([0.2] * 36, [0.1] * 36, carries="NOT_CARRIES") == "READ_LOST"
    assert labels([0.6] * 18 + [0.1] * 18, [0.1] * 18 + [0.6] * 18) == "SPLIT"
    assert labels([0.35] * 36, [0.3] * 36) == "SPLIT"  # neither dominates by the margin
    # 27 wins exactly is enough; 26 is not
    assert labels([0.6] * 27 + [0.1] * 9, [0.1] * 36) == "CUE_READ"
    assert labels([0.6] * 26 + [0.1] * 10, [0.1] * 36) == "SPLIT"
    # weak frames lose counts and take the worst value in the guarded median, but READ_LOST uses the non-weak medians
    weak = [True] * 6 + [False] * 30
    assert labels([0.4] * 36, [0.4] * 36, weak=weak) == "SPLIT"
    assert labels([0.2] * 36, [0.2] * 36, weak=weak) == "READ_LOST"
    every_weak = [True] * 36
    assert labels([0.2] * 36, [0.2] * 36, weak=every_weak) == "SPLIT"


def test_the_qualifiers() -> None:
    pairs = [(f"d2-{i}", f"d1-{i}") for i in range(10)]
    weak2 = {f2: False for f2, _ in pairs}
    weak1 = {f1: False for _, f1 in pairs}
    content = ptest.cue_qualifier({f2: 0.5 for f2, _ in pairs}, {f2: 0.2 for f2, _ in pairs}, {f1: 0.05 for _, f1 in pairs}, weak2, weak1, pairs)
    assert content["qualifier"] == "content"
    positional = ptest.cue_qualifier({f2: 0.12 for f2, _ in pairs}, {f2: 0.6 for f2, _ in pairs}, {f1: 0.1 for _, f1 in pairs}, weak2, weak1, pairs)
    assert positional["qualifier"] == "positional"
    near = ptest.cue_qualifier({f2: 0.5 for f2, _ in pairs}, {f2: 0.2 for f2, _ in pairs}, {f1: 0.45 for _, f1 in pairs}, weak2, weak1, pairs)
    assert near["qualifier"] == "positional"  # no more than the offset-2 baseline plus 0.10
    frames = [f2 for f2, _ in pairs]
    assert ptest.relay_qualifier({f: 0.3 for f in frames}, {f: 0.5 for f in frames}, weak2, frames)["qualifier"] == "value"
    assert ptest.relay_qualifier({f: 0.1 for f in frames}, {f: 0.5 for f in frames}, weak2, frames)["qualifier"] == "attention"


def test_the_paired_difference_skips_weak_frames() -> None:
    pairs = [(f"b{i}", f"a{i}") for i in range(5)]
    d2 = {f"b{i}": 0.5 + i / 10 for i in range(5)}
    d1 = {f"a{i}": 0.9 for i in range(5)}
    out = ptest.paired_difference(d2, d1, {f"b{i}": i == 0 for i in range(5)}, {f"a{i}": False for i in range(5)}, pairs)
    assert out["n"] == 4 and out["median"] == pytest.approx(md2.median([0.5 + i / 10 - 0.9 for i in range(1, 5)]))
    assert ptest.paired_difference(d2, d1, {f: True for f in d2}, {f: False for f in d1}, pairs) == {"n": 0, "median": None, "interval": None}
    assert math.isfinite(out["interval"][0])
