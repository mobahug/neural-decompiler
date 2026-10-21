"""Experiment 106, the position test: its pure pieces (design ``docs/superpowers/specs/2026-10-21-experiment-106-position-test-design.md``).

- ``GapFrame``: a coordinated frame with one inserted token between the cue and the adjective (``p_m = p_c + 1``,
  ``p_t = p_c + 2``). It subclasses ``pm.Frame``, which admits one token after the cue and is a bound file, so the
  existing run path (``pm.capture_prompt``, ``pm.run_patched``) runs it unchanged (design §5.1).
- ``gap_frame`` and ``gap_reasons``: a distance-1 frame's distance-2 form and its tokenizer check.
- ``capture_sites``: a plain run's captures (§5.2).
- ``ValueProgram``, ``HeadInputs``, ``contributions``, ``split_replacement`` and ``reconstruction_error``: the
  source-split patch of a head's result at ``p_t`` (joint, or value only) and its identity check (§5.4, §5.6).
- ``attention_to`` and ``mean_attention``: §5.5's attention summaries.
- ``carries_scaled``, ``source_label``, ``cue_qualifier``, ``relay_qualifier`` and ``distance_label``: §6's labels.

Everything here is pure: the runner measures, these functions compute and decide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from neural_decompiler import attention_patterns as atp
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import read_chain as md2
from neural_decompiler import read_discovery as md1

GAP_TEMPLATE = "coordinated-adjective-gap"  # not one of pm's templates: a gap frame never passes for a frame of 102–105
INSERT_WORD = " very"
SOURCE_MEDIAN = 0.30  # §6: a part "carries" when its median rec is at least this
SOURCE_MARGIN = md2.MARGIN  # 0.10
COUNT_FRACTION = 0.75  # 27 of 36 (md2.CARRIES_COUNT); E₆'s threshold is ⌈0.75 n⌉ of n frames
PRECONDITION_FRACTION = (30, 36)  # md2.PRECONDITION of 36; ⌈(30/36) n⌉ of n frames
CONTENT_MARGIN = 0.10  # §6: the cue's offset-1-excluded share at d2 exceeds the offset-2 share at d1 by at least this (paired median)
VALUE_SHARE = 0.5  # §6: RELAY_READ is "value" when rec_midV is at least this share of rec_mid (non-weak medians)
LEFTOVER_MIN = 0.02  # §5.5: a share is undefined when the median attention left beside the offset-1 key is below this
SOURCE_LABELS = ("CUE_READ", "RELAY_READ", "READ_VIA_OTHER_SOURCES", "READ_LOST", "SPLIT")


# ---------------------------------------------------------------------------
# The gap frame (design §5.1).


@dataclass(frozen=True)
class GapFrame(pm.Frame):
    """A frame "A and B <verb> {cue} <inserted word> <adjective>": the cue at ``p_c``, the inserted word at ``p_m``, the
    adjective at ``p_t`` (where the noun is predicted)."""

    def __post_init__(self) -> None:
        if self.template_id != GAP_TEMPLATE:
            raise ValueError(f"a gap frame's template is {GAP_TEMPLATE}, not {self.template_id}")
        if set(self.cue_ids) != {"sg", "pl"}:
            raise ValueError("cue_ids must map sg and pl")
        if self.origin != "extension":
            raise ValueError("a gap frame is an extension frame")
        object.__setattr__(self, "prefix_ids", tuple(self.prefix_ids))
        object.__setattr__(self, "suffix_ids", tuple(self.suffix_ids))
        object.__setattr__(self, "cue_ids", dict(self.cue_ids))
        if len(self.suffix_ids) != 2:
            raise ValueError("a gap frame carries exactly two tokens after the cue: the inserted word and the adjective")

    @property
    def p_m(self) -> int:
        return self.p_c + 1

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "p_m": self.p_m}


def frame_from_entry(entry: Mapping[str, Any]) -> pm.Frame:
    """A frame from its record: a ``GapFrame`` for the gap template, else ``pm.Frame`` (103's rule)."""
    kind = GapFrame if entry["template_id"] == GAP_TEMPLATE else pm.Frame
    return kind(entry["template_id"], entry["frame_id"], tuple(entry["prefix_ids"]), tuple(entry["suffix_ids"]), dict(entry["cue_ids"]),
                entry["text_template"], origin=entry.get("origin", "extension"))


def gap_frame(d1: pm.Frame, insert_id: int, frame_id: str, text_template: str) -> GapFrame:
    """The distance-2 form of a distance-1 frame: the same prefix and cues, the inserted token, then the adjective."""
    if len(d1.suffix_ids) != 1 or d1.p_t != d1.p_c + 1:
        raise ValueError(f"{d1.frame_id}: the distance-1 form must carry exactly the adjective after the cue")
    return GapFrame(GAP_TEMPLATE, frame_id, d1.prefix_ids, (int(insert_id), int(d1.suffix_ids[0])), dict(d1.cue_ids), text_template,
                    origin="extension")


def gap_reasons(tokenizer: Any, d2: GapFrame, cue_ids: Mapping[str, int]) -> list[str]:
    """The tokenizer check of a distance-2 form (design §2): for each cue, the sentence's own encoding equals the frame's
    prompt, so the inserted word is one token at ``p_c + 1`` and the adjective's token is unchanged at ``p_t``."""
    reasons = []
    insert = pm._encode(tokenizer, INSERT_WORD)
    if len(insert) != 1 or int(d2.suffix_ids[0]) != insert[0]:
        reasons.append(f"the inserted word {INSERT_WORD!r} is not the single token {insert}")
    if "{cue}" not in d2.text_template or d2.text_template.count("{cue}") != 1:
        reasons.append("the text has no single {cue} slot")
        return reasons
    for label in ("sg", "pl"):
        cue_text = pm._decode(tokenizer, [int(cue_ids[label])]).strip()
        encoded = pm._encode(tokenizer, d2.text_template.replace("{cue}", cue_text))
        if tuple(encoded) != tuple(d2.prompt_ids(int(cue_ids[label]))):
            reasons.append(f"the {label} sentence does not encode to the frame's prompt")
    return reasons


# ---------------------------------------------------------------------------
# Captures (design §5.2).


def capture_sites(frame: pm.Frame, *, n_layers: int, n_heads: int, value_layers: Sequence[int], profile: bool = False) -> list[tuple[str, int]]:
    """A plain run's captures: every head's result at ``p_t``; every layer's attention row at ``p_t``; the input of each
    value layer (T's layers) at every position ``0…p_t``; with ``profile``, every layer's input at ``p_c`` (and ``p_m`` in a
    gap frame)."""
    p_t = frame.p_t
    sites: list[tuple[str, int]] = [(md1.head_label(layer, head), p_t) for layer in range(int(n_layers)) for head in range(int(n_heads))]
    sites += [(f"ATTN_PATTERN.L{layer}", p_t) for layer in range(int(n_layers))]
    sites += [(f"RESID_PRE.L{layer}", k) for layer in sorted({int(layer) for layer in value_layers}) for k in range(p_t + 1)]
    if profile:
        positions = (frame.p_c, frame.p_m) if isinstance(frame, GapFrame) else (frame.p_c,)
        sites += [(f"RESID_PRE.L{layer}", k) for layer in range(int(n_layers)) for k in positions]
    return list(dict.fromkeys(sites))


# ---------------------------------------------------------------------------
# The source split (design §5.4) and its identity check (§5.6).


@dataclass(frozen=True)
class ValueProgram:
    """A layer's attention LayerNorm and, for the given heads only, ``W_V``, ``b_V`` and ``W_O``, in float64: what the
    split needs (``atp.LayerProgram`` holds every head's Q, K, V and O, about four times the memory)."""

    layer: int
    ln_w: torch.Tensor
    ln_b: torch.Tensor
    eps: float
    W_V: Mapping[int, torch.Tensor]  # head -> [d_model, d_head]
    b_V: Mapping[int, torch.Tensor]  # head -> [d_head]
    W_O: Mapping[int, torch.Tensor]  # head -> [d_head, d_model]

    @classmethod
    def from_model(cls, model: Any, layer: int, heads: Sequence[int]) -> "ValueProgram":
        """The same tensors ``atp.LayerProgram.from_model`` reads (the block's ``ln1``, the attention's ``W_V``, ``b_V`` and
        ``W_O``), for the given heads."""
        block = model.blocks[int(layer)]
        attn = block.attn

        def grab(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.detach().to("cpu", torch.float64).clone()

        W_V, W_O = attn.W_V, attn.W_O
        b_V = getattr(attn, "b_V", None)
        chosen = sorted({int(head) for head in heads})
        return cls(int(layer), grab(block.ln1.w), grab(block.ln1.b), float(model.cfg.eps), {h: grab(W_V[h]) for h in chosen},
                   {h: grab(b_V[h]) if b_V is not None else torch.zeros(W_V.shape[2], dtype=torch.float64) for h in chosen},
                   {h: grab(W_O[h]) for h in chosen})

    @classmethod
    def from_layer_program(cls, program: atp.LayerProgram, heads: Sequence[int]) -> "ValueProgram":
        chosen = sorted({int(head) for head in heads})
        return cls(program.layer, program.ln_w, program.ln_b, program.eps, {h: program.W_V[h] for h in chosen}, {h: program.b_V[h] for h in chosen},
                   {h: program.W_O[h] for h in chosen})

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return pm.exact_layer_norm(x.double(), self.ln_w, self.ln_b, self.eps)

    def value(self, normed: torch.Tensor, head: int) -> torch.Tensor:
        return normed @ self.W_V[int(head)] + self.b_V[int(head)]

    def out(self, head: int) -> torch.Tensor:
        return self.W_O[int(head)]


@dataclass(frozen=True)
class HeadInputs:
    """What one plain run gives for one head at ``p_t``: its captured result, its attention row over the keys ``0…p_t``
    and the residuals entering its layer at those keys."""

    result: torch.Tensor  # the captured hook_result slice, float32, shape as captured
    row: torch.Tensor  # [keys]
    residuals: tuple[torch.Tensor, ...]  # one [d_model] per key position 0…p_t

    @classmethod
    def from_slices(cls, slices: Mapping[str, torch.Tensor], label: str, p_t: int) -> "HeadInputs":
        layer, head = md1.label_parts(label)
        pattern = slices[f"ATTN_PATTERN.L{layer}@{p_t}"].double().squeeze(0).squeeze(1)  # [heads, keys]
        residuals = tuple(slices[f"RESID_PRE.L{layer}@{k}"].double().reshape(-1) for k in range(int(p_t) + 1))
        return cls(slices[f"{label}@{p_t}"], pattern[head, : int(p_t) + 1].clone(), residuals)


def values_of(program: ValueProgram, head: int, inputs: HeadInputs) -> torch.Tensor:
    """``v_h(s) = LN1(x(s)) W_V^h + b_V^h`` for every key ``s`` (float64, ``[keys, d_head]``)."""
    values = torch.stack([program.value(program.normalize(x), head) for x in inputs.residuals])
    if values.shape[0] != inputs.row.numel():
        raise ValueError("the attention row and the residuals cover different keys")
    return values


def contributions(program: ValueProgram, head: int, inputs: HeadInputs) -> torch.Tensor:
    """``A[p_t, s] · v_h(s) · W_O^h`` for every key ``s`` (float64, ``[keys, d_model]``)."""
    return inputs.row.double().reshape(-1, 1) * (values_of(program, head, inputs) @ program.out(head))


def reconstruction_error(program: ValueProgram, head: int, inputs: HeadInputs) -> float:
    """``‖Σ_s A[p_t, s] v_h(s) W_O^h − r_h‖₂``: the recomputed result against the captured one (§5.6)."""
    recomputed = contributions(program, head, inputs).sum(dim=0)
    return float(torch.linalg.vector_norm(recomputed - inputs.result.double().reshape(-1)))


def split_replacement(program: ValueProgram, head: int, recipient: HeadInputs, donor: HeadInputs, sources: Sequence[int], *,
                      mode: str = "joint") -> torch.Tensor:
    """The recipient's captured result with the sources' contributions replaced by the donor's (§5.4), formed in float64
    and cast to the captured result's dtype and shape:
    - ``joint``: ``r_h^R + Σ_{s ∈ S} [A^D[p_t, s] v^D(s) − A^R[p_t, s] v^R(s)] W_O^h`` (weight and value);
    - ``value``: ``r_h^R + Σ_{s ∈ S} A^R[p_t, s] [v^D(s) − v^R(s)] W_O^h`` (the recipient's weight, the donor's value)."""
    positions = sorted({int(s) for s in sources})
    if not positions:
        raise ValueError("a split names at least one source position")
    keys = recipient.row.numel()
    if donor.row.numel() != keys or positions[0] < 0 or positions[-1] >= keys:
        raise ValueError("the sources lie outside the keys, or the runs differ in length")
    if mode == "joint":
        delta = (contributions(program, head, donor)[positions] - contributions(program, head, recipient)[positions]).sum(dim=0)
    elif mode == "value":
        change = values_of(program, head, donor)[positions] - values_of(program, head, recipient)[positions]
        delta = (recipient.row.double()[positions].reshape(-1, 1) * (change @ program.out(head))).sum(dim=0)
    else:
        raise ValueError(f"unknown split mode {mode}")
    out = recipient.result.double().reshape(-1) + delta
    return out.to(recipient.result.dtype).reshape(recipient.result.shape)


def part_spec(frame: pm.Frame, part: str) -> tuple[str, list[int]]:
    """§5.4's parts as (mode, key positions): ``cue`` {p_c}; ``mid`` {p_m}; ``self`` {p_t}; ``prefix`` {0…p_c − 1};
    ``all`` every key; ``cueV``, ``midV`` and ``prefixV`` the value-only parts at p_c, at p_m and over the prefix (the
    last changes nothing, the prefix preceding the cue: the rehearsal's bit-for-bit check). ``mid``, ``self``, ``prefix``,
    ``midV`` and ``prefixV`` need a gap frame."""
    keys = list(range(frame.p_t + 1))
    if part == "cue":
        return "joint", [frame.p_c]
    if part == "cueV":
        return "value", [frame.p_c]
    if part == "all":
        return "joint", keys
    if not isinstance(frame, GapFrame):
        raise ValueError(f"the part {part} needs a gap frame")
    if part == "mid":
        return "joint", [frame.p_m]
    if part == "midV":
        return "value", [frame.p_m]
    if part == "self":
        return "joint", [frame.p_t]
    if part == "prefix":
        return "joint", list(range(frame.p_c))
    if part == "prefixV":
        return "value", list(range(frame.p_c))
    raise ValueError(f"unknown part {part}")


# ---------------------------------------------------------------------------
# Attention (design §5.5).


def attention_to(rows: Mapping[str, torch.Tensor], head: int, position: int) -> float:
    """``½(A^one[p_t, s] + A^two[p_t, s])`` for one head (103's rule); ``rows`` maps ``ref``/``two`` to ``[heads, keys]``."""
    return 0.5 * (float(rows["ref"][int(head), int(position)]) + float(rows["two"][int(head), int(position)]))


def mean_attention(rows_by_layer: Mapping[str, Mapping[str, torch.Tensor]], heads: Sequence[str], position: int) -> float:
    """A set's attention in a frame: the mean over its heads of ``attention_to`` (§5.5); ``rows_by_layer`` maps ``L{l}``
    to the frame's rows."""
    values = []
    for label in heads:
        layer, head = md1.label_parts(label)
        values.append(attention_to(rows_by_layer[f"L{layer}"], head, position))
    return sum(values) / len(values)


def median_over(values: Mapping[str, float], frames: Sequence[str]) -> float | None:
    """The plain median over the given frames (None for none); used for the descriptive attention summaries."""
    chosen = [float(values[frame]) for frame in frames if frame in values]
    return md2.median(chosen) if chosen else None


# ---------------------------------------------------------------------------
# The labels (design §6).


def count_threshold(n: int) -> int:
    """``⌈0.75 n⌉`` frames: 27 of 36 (``md2.CARRIES_COUNT``), scaled for E₆."""
    return -(-3 * int(n) // 4)


def precondition_threshold(n: int) -> int:
    """``⌈(30/36) n⌉`` frames: 30 of 36 (``md2.PRECONDITION``), scaled for E₆."""
    numerator, denominator = PRECONDITION_FRACTION
    return -(-numerator * int(n) // denominator)


def nonweak_median(values: Mapping[str, float], weak: Mapping[str, bool], frames: Sequence[str]) -> float | None:
    """The median over the frames that are not weak (§6's READ_LOST rows and qualifiers); None if every frame is weak."""
    chosen = [float(values[frame]) for frame in frames if not weak[frame]]
    return md2.median(chosen) if chosen else None


def carries_scaled(rec: Mapping[str, float], ins: Mapping[str, float], blk: Mapping[str, float], weak: Mapping[str, bool], frames: Sequence[str]) -> dict[str, Any]:
    """``md2.carries`` with the count threshold scaled to the frames (``count_threshold``): equal to ``md2.carries`` on 36
    frames; E₆'s predictions use it on fewer."""
    rec_values = md2.guarded(rec, weak, frames)
    count = sum(1 for frame in frames if not weak[frame] and float(rec[frame]) >= md2.CARRIES_FRAME)
    med_rec, med_ins, med_blk = md2.median(rec_values), md2.median(md2.guarded(ins, weak, frames)), md2.median(md2.guarded(blk, weak, frames))
    rec_ok = med_rec >= md2.CARRIES_MEDIAN and count >= count_threshold(len(frames))  # 27 of 36, as md2.carries
    if rec_ok and med_ins >= md2.SHARE_MEDIAN and med_blk >= md2.SHARE_MEDIAN:
        label = "CARRIES"
    elif rec_ok and med_ins >= md2.SHARE_MEDIAN:
        label = "CARRIES_SUFFICIENCY_ONLY"
    elif rec_ok and med_blk >= md2.SHARE_MEDIAN:
        label = "CARRIES_NECESSITY_ONLY"
    else:
        label = "NOT_CARRIES"
    return {"label": label, "median_rec": med_rec, "median_ins": med_ins, "median_blk": med_blk, "count": count, "n": len(frames),
            "threshold": count_threshold(len(frames))}


def source_label(parts: Mapping[str, Mapping[str, float]], weak: Mapping[str, bool], frames: Sequence[str], *, carries: str | None) -> dict[str, Any]:
    """§6's source label at distance 2, the first matching row (``parts`` maps ``cue``, ``mid``, ``self``, ``prefix`` and
    ``whole`` to each frame's ``rec``; ``carries`` is T's ``md2.carries`` label at distance 2):
    - ``CUE_READ``: ``rec_cue − rec_mid > 0.10`` in at least ``⌈0.75 n⌉`` frames and median ``rec_cue ≥ 0.30`` (weak frames lose
      every count and take the worst value in the median);
    - ``RELAY_READ``: the symmetric condition;
    - ``READ_VIA_OTHER_SOURCES``: T meets ``md2.carries``' rec criterion (any CARRIES label), the non-weak medians of
      ``rec_cue`` and ``rec_mid`` are both below 0.30, and the non-weak median of ``rec_self`` or of ``rec_prefix`` is at least
      0.30 (``via`` names which);
    - ``READ_LOST``: the non-weak medians of ``rec_cue``, ``rec_mid`` and ``rec(T)`` are all below 0.30;
    - ``SPLIT``: otherwise."""
    rec_cue, rec_mid = parts["cue"], parts["mid"]
    threshold = count_threshold(len(frames))
    cue_over_mid = md2.beats(rec_cue, rec_mid, weak, frames, SOURCE_MARGIN)
    mid_over_cue = md2.beats(rec_mid, rec_cue, weak, frames, SOURCE_MARGIN)
    med_cue = md2.median(md2.guarded(rec_cue, weak, frames))
    med_mid = md2.median(md2.guarded(rec_mid, weak, frames))
    nonweak = {name: nonweak_median(values, weak, frames) for name, values in parts.items()}
    low = all(nonweak[name] is not None and nonweak[name] < SOURCE_MEDIAN for name in ("cue", "mid"))
    via = [name for name in ("self", "prefix") if nonweak.get(name) is not None and nonweak[name] >= SOURCE_MEDIAN]
    if cue_over_mid["wins"] >= threshold and med_cue >= SOURCE_MEDIAN:
        label = "CUE_READ"
    elif mid_over_cue["wins"] >= threshold and med_mid >= SOURCE_MEDIAN:
        label = "RELAY_READ"
    elif low and str(carries or "").startswith("CARRIES") and via:
        label = "READ_VIA_OTHER_SOURCES"
    elif low and nonweak.get("whole") is not None and nonweak["whole"] < SOURCE_MEDIAN:
        label = "READ_LOST"
    else:
        label = "SPLIT"
    return {"label": label, "via": via if label == "READ_VIA_OTHER_SOURCES" else None, "threshold": threshold, "n": len(frames),
            "median_cue": med_cue, "median_mid": med_mid, "nonweak_medians": nonweak,
            "cue_over_mid": {**cue_over_mid, "p": str(cue_over_mid["p"])}, "mid_over_cue": {**mid_over_cue, "p": str(mid_over_cue["p"])},
            "p_values": {"CUE_OVER_MID": cue_over_mid["p"], "MID_OVER_CUE": mid_over_cue["p"]}}


def share(attention: float, offset_one: float) -> float:
    """The attention to a key as a share of the attention not given to the offset-1 key (§5.5): ``a / (1 − a_1)``; a softmax
    share that a purely positional head keeps whatever stands at offset 1."""
    rest = 1.0 - float(offset_one)
    return float(attention) / rest if rest > 1e-9 else 0.0


def cue_qualifier(att_c2: Mapping[str, float], att_m2: Mapping[str, float], att_c1: Mapping[str, float], att_b1: Mapping[str, float],
                  weak_d2: Mapping[str, bool], weak_d1: Mapping[str, bool], pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """§6, over the frames weak at neither distance (``pairs`` of a ``d2`` and a ``d1`` frame id), with
    ``s_c(d2) = att_c(d2) / (1 − att_m(d2))`` and ``s_b(d1) = att_b(d1) / (1 − att_c(d1))`` (the offset-2 key's share once the
    offset-1 key is set aside):
    - ``content``: the paired median of ``s_c(d2) − s_b(d1)`` is at least 0.10 and that of ``att_c(d2) − att_m(d2)`` is above 0;
    - ``mixed``: the share condition holds, but the heads still attend more to " very" (``att_c(d2) − att_m(d2)`` at most 0);
    - ``positional``: the share condition fails;
    - ``undefined``: the median attention left beside the offset-1 key (``1 − att_c(d1)`` or ``1 − att_m(d2)``) is below 0.02,
      so a share divides by almost nothing.
    The raw ``att_c(d2) − att_b(d1)`` and the leftovers are reported, descriptive."""
    used = [(f2, f1) for f2, f1 in pairs if not weak_d2[f2] and not weak_d1[f1]]
    if not used:
        return {"qualifier": None, "n": 0}
    over_mid = md2.median([float(att_c2[f2]) - float(att_m2[f2]) for f2, _ in used])
    shares = md2.median([share(att_c2[f2], att_m2[f2]) - share(att_b1[f1], att_c1[f1]) for f2, f1 in used])
    raw = md2.median([float(att_c2[f2]) - float(att_b1[f1]) for f2, f1 in used])
    leftover_d1 = md2.median([1.0 - float(att_c1[f1]) for _, f1 in used])
    leftover_d2 = md2.median([1.0 - float(att_m2[f2]) for f2, _ in used])
    if min(leftover_d1, leftover_d2) < LEFTOVER_MIN:
        qualifier = "undefined"
    elif shares >= CONTENT_MARGIN:
        qualifier = "content" if over_mid > 0 else "mixed"
    else:
        qualifier = "positional"
    return {"qualifier": qualifier, "n": len(used), "median_cue_minus_mid": over_mid, "median_share_cue_minus_share_offset2": shares,
            "median_cue_minus_offset2_raw": raw, "median_leftover_d1": leftover_d1, "median_leftover_d2": leftover_d2}


def relay_qualifier(rec_mid_value: Mapping[str, float], rec_mid: Mapping[str, float], att_m2: Mapping[str, float], att_c2: Mapping[str, float],
                    weak: Mapping[str, bool], frames: Sequence[str]) -> dict[str, Any]:
    """§6: RELAY_READ is ``value`` when the non-weak median of ``rec_midV`` is at least half the non-weak median of
    ``rec_mid``; otherwise ``attention``. ``mid_over_cue`` (the non-weak median of ``att_m(d2) − att_c(d2)`` above 0) decides
    §8's wording of a *value* relay: previous-token heads, or heads that do not attend mostly to " very"."""
    value, joint = nonweak_median(rec_mid_value, weak, frames), nonweak_median(rec_mid, weak, frames)
    if value is None or joint is None:
        return {"qualifier": None}
    difference = nonweak_median({frame: float(att_m2[frame]) - float(att_c2[frame]) for frame in frames}, weak, frames)
    return {"qualifier": "value" if value >= VALUE_SHARE * joint else "attention", "nonweak_median_mid_value": value, "nonweak_median_mid": joint,
            "median_mid_minus_cue_attention": difference, "mid_over_cue": difference is not None and difference > 0}


def distance_label(carries: Mapping[str, Any]) -> str:
    """§6's whole read at distance 2."""
    return "CARRIES_AT_DISTANCE" if carries.get("label") == "CARRIES" else "NOT_CARRIED_AT_DISTANCE"


def paired_difference(d2: Mapping[str, float], d1: Mapping[str, float], weak_d2: Mapping[str, bool], weak_d1: Mapping[str, bool],
                      pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """The paired ``d2 − d1`` difference over the frames weak at neither distance (``pairs`` of a ``d2`` and a ``d1`` frame id):
    its median and 95 % frame-bootstrap interval (descriptive, §6)."""
    used = [(f2, f1) for f2, f1 in pairs if not weak_d2[f2] and not weak_d1[f1] and math.isfinite(float(d2[f2])) and math.isfinite(float(d1[f1]))]
    differences = [float(d2[f2]) - float(d1[f1]) for f2, f1 in used]
    if not differences:
        return {"n": 0, "median": None, "interval": None}
    return {"n": len(differences), "median": md2.median(differences), "interval": list(md2.bootstrap_interval(differences))}
