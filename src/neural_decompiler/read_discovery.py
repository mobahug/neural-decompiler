"""Experiment 102's discovery procedure, MD-1 (design §4): pure functions over measurement tables.

Nothing here loads a model or runs a forward pass. The runner executes the patch specifications built here through
its sanctioned entry point and hands the measured noun-mean contrasts, attention weights and head results back; MD-1
turns them into the consumption layer ``L*``, the read set ``T``, the read covectors and the record that the user
commits. Every threshold is a module constant, pinned by a tier-A test and bound by the MD-1 record.

Conventions (design §4): patching is bidirectional on the ``one``/``two`` pair. *Installation* replaces a site of the
``one`` run with the ``two`` run's value; *blocking* replaces the ``two`` run's site with the ``one`` run's value. For a
patch ``π`` and frame ``f``, ``rec_f(π) = ½·[Δc(install π)/Δc_full + 1 − Δc(block π)/Δc_full]``; a statistic over
frames is the median of the per-frame values over the frames with ``Δc_full ≤ −1`` nat.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from neural_decompiler import read_intervention as ri
from neural_decompiler.candidate_screening import canonical_component_id
from neural_decompiler.components import ComponentKind, ComponentRef

VERSION = "MD-1 v1"

# The thresholds of design §4, chosen with knowledge of 70M's values (design §4, last column).
BEHAVIOR_MIN = 30  # frames of 36 with Δc_full ≤ −1 nat
WEAK_SHIFT = -1.0
CONCENTRATION_DELTA = 0.5  # Δ_{L*} ≥ 0.5
CONCENTRATION_LEVEL = 0.7  # R_c(L*) ≥ 0.7
ATTENTION_MIN = 0.1
JOINT_D1 = 0.70
JOINT_D2 = 0.60
K_MAX = 3
P1_R2 = 0.80
NOT_EVALUABLE_RATIO = 0.5  # median ‖R_⊥‖/‖R‖ below this: the position test is not evaluable (design §8.2)
ROBUSTNESS_STEP = 0.1
ROBUSTNESS_ATTENTION = (0.0, 0.1, 0.2)
READ_CHECK_COUNT = 30  # the retrodiction's read check: N_f > 0 and S_f > 0 in ≥ 30 of 36 D frames
READ_CHECK_MEDIAN = 0.5
REVISION_CAP = 1
RETRODICTION_EXPECTED = {"layer": 3, "read_set": ("L03.H04",)}  # design §4.4: 70M's known answer
D_SPLIT_TAG = "102|split|{frame_id}"
D_SPLIT_SIZE = 18

STOP_BEHAVIOR = "BEHAVIOR_ABSENT"
STOP_NOT_CONCENTRATED = "CONSUMPTION_NOT_CONCENTRATED"
STOP_NO_COMPACT_READ = "NO_COMPACT_READ"
STOP_NOT_REPLICATED = "DISCOVERY_NOT_REPLICATED"
STOPS = (STOP_BEHAVIOR, STOP_NOT_CONCENTRATED, STOP_NO_COMPACT_READ, STOP_NOT_REPLICATED)
P1_SUFFICIENT = "P1_SUFFICIENT"
P1_NOT_ESTABLISHED = "P1_NOT_ESTABLISHED"

THRESHOLDS = {"behavior_min": BEHAVIOR_MIN, "weak_shift": WEAK_SHIFT, "concentration_delta": CONCENTRATION_DELTA,
              "concentration_level": CONCENTRATION_LEVEL, "attention_min": ATTENTION_MIN, "joint_d1": JOINT_D1, "joint_d2": JOINT_D2,
              "k_max": K_MAX, "p1_r2": P1_R2, "not_evaluable_ratio": NOT_EVALUABLE_RATIO, "robustness_step": ROBUSTNESS_STEP,
              "robustness_attention": list(ROBUSTNESS_ATTENTION), "read_check_count": READ_CHECK_COUNT,
              "read_check_median": READ_CHECK_MEDIAN, "revision_cap": REVISION_CAP, "d_split_tag": D_SPLIT_TAG,
              "d_split_size": D_SPLIT_SIZE}


# ---------------------------------------------------------------------------
# Labels and the split.


def head_label(layer: int, head: int) -> str:
    """The canonical head label (``L03.H04``, ``L10.H11``), never an ``f"L0{layer}"`` format."""
    return canonical_component_id(ComponentRef(ComponentKind.ATTN_HEAD, layer=int(layer), head=int(head)))


def label_parts(label: str) -> tuple[int, int]:
    """``(layer, head)`` of a canonical head label."""
    layer, head = label.split(".")
    if not (layer.startswith("L") and head.startswith("H") and len(layer) == 3 and len(head) == 3):
        raise ValueError(f"not a canonical head label: {label!r}")
    return int(layer[1:]), int(head[1:])


def heads_of_layer(layer: int, n_heads: int) -> tuple[str, ...]:
    return tuple(head_label(layer, head) for head in range(int(n_heads)))


def all_heads(n_layers: int, n_heads: int) -> tuple[str, ...]:
    """Every head, layer by layer, in canonical order (the tie-break order)."""
    return tuple(head_label(layer, head) for layer in range(int(n_layers)) for head in range(int(n_heads)))


def split_d(frame_ids: Sequence[str], size: int = D_SPLIT_SIZE) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """D1 and D2: the frames sorted by ``sha256(D_SPLIT_TAG)`` hex digest, the first ``size`` (18) in D1 (design §3.3).
    Only a test world passes another size."""
    ids = list(frame_ids)
    if len(ids) != 2 * int(size) or len(set(ids)) != len(ids):
        raise ValueError(f"D must hold {2 * int(size)} distinct frames, got {len(ids)}")
    ordered = sorted(ids, key=lambda frame_id: hashlib.sha256(D_SPLIT_TAG.format(frame_id=frame_id).encode("utf-8")).hexdigest())
    return tuple(ordered[:int(size)]), tuple(ordered[int(size):])


# ---------------------------------------------------------------------------
# Recovery and its medians.


def weak(full_dc: float) -> bool:
    """A frame is weak when its ``Δc_full`` is above −1 nat (strict)."""
    return not (float(full_dc) <= WEAK_SHIFT)


def recovery(install_dc: float, block_dc: float, full_dc: float) -> float:
    """``rec_f(π) = ½·[Δc(install)/Δc_full + 1 − Δc(block)/Δc_full]`` with IEEE semantics at a zero shift."""
    return 0.5 * (ri.ratio(float(install_dc), float(full_dc)) + 1.0 - ri.ratio(float(block_dc), float(full_dc)))


def median_over(values: Mapping[str, float], full: Mapping[str, float], frames: Sequence[str]) -> float | None:
    """The median of the per-frame values over the frames of ``frames`` that are not weak (``None`` if none is)."""
    kept = [float(values[frame]) for frame in frames if not weak(full[frame])]
    return ri.median(kept)


def behavior(full: Mapping[str, float], frames: Sequence[str], minimum: int = BEHAVIOR_MIN) -> dict[str, Any]:
    """Step (a): ``Δc_full ≤ −1`` nat in at least 30 of the 36 frames (only a test world passes another minimum)."""
    count = sum(1 for frame in frames if not weak(full[frame]))
    return {"count": count, "frames": len(frames), "threshold": int(minimum), "passes": count >= int(minimum)}


# ---------------------------------------------------------------------------
# Steps (b) and (c): the residual profile and the consumption layer.


def layer_profile(r_c: Mapping[int, float | None], n_layers: int, *, delta: float = CONCENTRATION_DELTA,
                  level: float = CONCENTRATION_LEVEL) -> dict[str, Any]:
    """``Δ_L = R_c(L) − R_c(L+1)`` with ``R_c(n_layers) := 0`` (a difference of medians); ``L*`` the argmax, ties to the
    lower layer; CONCENTRATED if ``Δ_{L*} ≥ delta`` and ``R_c(L*) ≥ level``. An undefined median makes the profile
    undefined and the layer not concentrated."""
    values = [r_c.get(layer) for layer in range(int(n_layers))]
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return {"r_c": values, "deltas": None, "layer": None, "concentrated": False, "undefined": True}
    padded = [float(value) for value in values] + [0.0]
    deltas = [padded[layer] - padded[layer + 1] for layer in range(int(n_layers))]
    best = max(range(int(n_layers)), key=lambda layer: (deltas[layer], -layer))
    concentrated = deltas[best] >= delta and padded[best] >= level
    return {"r_c": padded[:-1], "deltas": deltas, "layer": best, "concentrated": bool(concentrated), "undefined": False}


# ---------------------------------------------------------------------------
# Step (d): the heads.


def candidates(attention: Mapping[str, float | None], layer: int, n_heads: int, threshold: float = ATTENTION_MIN) -> tuple[str, ...]:
    """The heads of ``layer`` whose median attention from ``p_t`` to ``p_c`` over D1 is at least ``threshold``, in
    canonical order."""
    out = []
    for label in heads_of_layer(layer, n_heads):
        value = attention.get(label)
        if value is not None and math.isfinite(float(value)) and float(value) >= threshold:
            out.append(label)
    return tuple(out)


def rank_candidates(heads: Sequence[str], singleton: Mapping[str, float | None]) -> tuple[str, ...]:
    """The candidates ranked by singleton recovery on D1, descending; ties and undefined values by canonical order
    (undefined last)."""
    def key(label: str) -> tuple[int, float, tuple[int, int]]:
        value = singleton.get(label)
        defined = value is not None and math.isfinite(float(value))
        return (0 if defined else 1, -float(value) if defined else 0.0, label_parts(label))
    return tuple(sorted(heads, key=key))


def prefixes(ranked: Sequence[str], k_max: int = K_MAX) -> tuple[tuple[str, ...], ...]:
    """The prefixes of the ranking, of at most ``k_max`` heads."""
    return tuple(tuple(ranked[:k]) for k in range(1, min(int(k_max), len(ranked)) + 1))


def select_read_set(ranked: Sequence[str], joint_d1: Mapping[tuple[str, ...], float | None], *, threshold: float = JOINT_D1,
                    k_max: int = K_MAX) -> tuple[str, ...] | None:
    """``T``: the shortest prefix (at most ``k_max`` heads) whose joint patch has median recovery ≥ ``threshold`` on D1;
    ``None`` when no candidate exists or no prefix reaches it (``NO_COMPACT_READ``)."""
    for prefix in prefixes(ranked, k_max):
        value = joint_d1.get(prefix)
        if value is None:
            raise KeyError(f"the joint patch of {prefix} on D1 was not measured")
        if math.isfinite(float(value)) and float(value) >= threshold:
            return prefix
    return None


def required_prefixes(attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None], layer: int, n_heads: int,
                      thresholds: Sequence[float] = ROBUSTNESS_ATTENTION, k_max: int = K_MAX) -> tuple[tuple[str, ...], ...]:
    """Every distinct prefix (at most ``k_max`` heads) that arises under the attention thresholds of the robustness map,
    in a fixed order: the joint patches MD-1 must run, on D1 and D2, so that the map is computable (design §4)."""
    seen: dict[tuple[str, ...], None] = {}
    for threshold in thresholds:
        ranked = rank_candidates(candidates(attention, layer, n_heads, threshold), singleton_d1)
        for prefix in prefixes(ranked, k_max):
            seen.setdefault(prefix, None)
    return tuple(seen)


@dataclass(frozen=True)
class Discovery:
    """The outcome of steps (a)–(d′): a stop label, or ``L*`` and ``T``."""

    stop: str | None
    layer: int | None
    read_set: tuple[str, ...] | None
    detail: Mapping[str, Any]

    @property
    def found(self) -> bool:
        return self.stop is None

    def to_json(self) -> dict[str, Any]:
        return {"stop": self.stop, "layer": self.layer, "read_set": None if self.read_set is None else list(self.read_set),
                "detail": dict(self.detail)}


def decide(*, behavior_record: Mapping[str, Any], profile: Mapping[str, Any], attention: Mapping[str, float | None],
           singleton_d1: Mapping[str, float | None], joint_d1: Mapping[tuple[str, ...], float | None],
           joint_d2: Mapping[tuple[str, ...], float | None], n_heads: int, attention_min: float = ATTENTION_MIN,
           joint_threshold_d1: float = JOINT_D1, joint_threshold_d2: float = JOINT_D2, k_max: int = K_MAX) -> Discovery:
    """Steps (a)–(d′) in order, each a possible stop (design §4)."""
    if not behavior_record["passes"]:
        return Discovery(STOP_BEHAVIOR, None, None, {"behavior": dict(behavior_record)})
    if not profile["concentrated"]:
        return Discovery(STOP_NOT_CONCENTRATED, profile.get("layer"), None, {"profile": dict(profile)})
    layer = int(profile["layer"])
    pool = candidates(attention, layer, n_heads, attention_min)
    ranked = rank_candidates(pool, singleton_d1)
    read_set = select_read_set(ranked, joint_d1, threshold=joint_threshold_d1, k_max=k_max) if ranked else None
    detail = {"candidates": list(pool), "ranking": list(ranked)}
    if read_set is None:
        return Discovery(STOP_NO_COMPACT_READ, layer, None, detail)
    d2 = joint_d2.get(read_set)
    if d2 is None:
        raise KeyError(f"the joint patch of {read_set} on D2 was not measured")
    detail["joint_d1"] = joint_d1[read_set]
    detail["joint_d2"] = d2
    if not (math.isfinite(float(d2)) and float(d2) >= joint_threshold_d2):
        return Discovery(STOP_NOT_REPLICATED, layer, read_set, detail)
    return Discovery(None, layer, read_set, detail)


def robustness_map(*, behavior_record: Mapping[str, Any], r_c: Mapping[int, float | None], n_layers: int,
                   attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None],
                   joint_d1: Mapping[tuple[str, ...], float | None], joint_d2: Mapping[tuple[str, ...], float | None],
                   n_heads: int) -> list[dict[str, Any]]:
    """``L*`` and ``T`` recomputed with each threshold moved by ±0.1 and the attention threshold at 0, 0.1 and 0.2, one at
    a time (design §4; no force). A prefix whose joint patch was not measured makes that cell ``not computable``."""
    base = {"delta": CONCENTRATION_DELTA, "level": CONCENTRATION_LEVEL, "attention": ATTENTION_MIN, "joint_d1": JOINT_D1,
            "joint_d2": JOINT_D2}
    variants: list[tuple[str, float]] = [("delta", CONCENTRATION_DELTA - ROBUSTNESS_STEP), ("delta", CONCENTRATION_DELTA + ROBUSTNESS_STEP),
                                         ("level", CONCENTRATION_LEVEL - ROBUSTNESS_STEP), ("level", CONCENTRATION_LEVEL + ROBUSTNESS_STEP),
                                         ("joint_d1", JOINT_D1 - ROBUSTNESS_STEP), ("joint_d1", JOINT_D1 + ROBUSTNESS_STEP),
                                         ("joint_d2", JOINT_D2 - ROBUSTNESS_STEP), ("joint_d2", JOINT_D2 + ROBUSTNESS_STEP)]
    variants += [("attention", value) for value in ROBUSTNESS_ATTENTION]
    cells = []
    for name, value in variants:
        settings = dict(base)
        settings[name] = round(float(value), 10)
        profile = layer_profile(r_c, n_layers, delta=settings["delta"], level=settings["level"])
        try:
            outcome = decide(behavior_record=behavior_record, profile=profile, attention=attention, singleton_d1=singleton_d1,
                             joint_d1=joint_d1, joint_d2=joint_d2, n_heads=n_heads, attention_min=settings["attention"],
                             joint_threshold_d1=settings["joint_d1"], joint_threshold_d2=settings["joint_d2"])
            cells.append({"threshold": name, "value": settings[name], "computable": True, "stop": outcome.stop,
                          "layer": outcome.layer, "read_set": None if outcome.read_set is None else list(outcome.read_set)})
        except KeyError as error:
            cells.append({"threshold": name, "value": settings[name], "computable": False, "reason": str(error)})
    return cells


# ---------------------------------------------------------------------------
# Step (e): the read.


def unit(vector: torch.Tensor) -> torch.Tensor:
    vector = vector.double()
    norm = float(torch.linalg.vector_norm(vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("cannot normalize a zero or non-finite vector")
    return vector / norm


def output_axis(changes: Sequence[torch.Tensor]) -> torch.Tensor:
    """``d̂_T^h``: the unit vector of the unweighted mean of the head's result changes at ``p_t`` (design §4 (e))."""
    if not changes:
        raise ValueError("no head-output changes")
    return unit(torch.stack([change.double().reshape(-1) for change in changes]).mean(dim=0))


def centred(vector: torch.Tensor) -> torch.Tensor:
    vector = vector.double()
    return vector - vector.mean()


def read_covector(ln_w: torch.Tensor, w_v: torch.Tensor, w_o: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """``w_c^h = C(γ_{L*} ⊙ W_V^h W_O^h d̂_T^h)`` in float64 (``ht.HeadWeights`` supplies ``ln_w``, ``W_V``, ``W_O``)."""
    return centred(ln_w.double() * (w_v.double() @ (w_o.double() @ axis.double())))


def orthonormal_span(vectors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Gram–Schmidt in the given (canonical) order: rows of an orthonormal basis of the span. A vector that adds no
    direction (relative residual below 1e-9) raises: the read set's covectors must be independent."""
    basis: list[torch.Tensor] = []
    for vector in vectors:
        residual = vector.double().clone()
        for row in basis:
            residual = residual - (residual @ row) * row
        norm = float(torch.linalg.vector_norm(residual))
        if norm <= 1e-9 * float(torch.linalg.vector_norm(vector.double())):
            raise ValueError("the read covectors are linearly dependent")
        basis.append(residual / norm)
    return torch.stack(basis)


def r_squared(measured: Sequence[float], predicted: Sequence[float]) -> float:
    """``1 − Σ(y − ŷ)²/Σ(y − ȳ)²`` about the identity line (design §4 (e″))."""
    y = torch.tensor([float(value) for value in measured], dtype=torch.float64)
    y_hat = torch.tensor([float(value) for value in predicted], dtype=torch.float64)
    if y.numel() != y_hat.numel() or y.numel() < 2:
        raise ValueError("R² needs two equal-length series of at least two values")
    total = float(((y - y.mean()) ** 2).sum())
    if total == 0.0:
        return math.nan
    return 1.0 - float(((y - y_hat) ** 2).sum()) / total


def p1_label(r2: float) -> str:
    return P1_SUFFICIENT if (math.isfinite(r2) and r2 >= P1_R2) else P1_NOT_ESTABLISHED


def position_geometry(*, w_c: torch.Tensor, axis: torch.Tensor, attention_c: float, sigma_c: float, attention_t: float,
                      sigma_t: float) -> dict[str, float]:
    """Design §4 (e‴) for one head: ``cos(ŵ, d̂_T)``, the write-axis share ``g_w = cos·σ_c/(A_c‖w_c‖)``, the self-attention
    ``A_tt`` and the self-read gain ``g_s = (A_tt/σ_t)/(A_c/σ_c)``."""
    norm = float(torch.linalg.vector_norm(w_c.double()))
    cosine = float(w_c.double() @ axis.double()) / (norm * float(torch.linalg.vector_norm(axis.double())))
    g_w = ri.ratio(cosine * float(sigma_c), float(attention_c) * norm)
    g_s = ri.ratio(ri.ratio(float(attention_t), float(sigma_t)), ri.ratio(float(attention_c), float(sigma_c)))
    return {"cos_w_dT": cosine, "g_w": g_w, "A_tt": float(attention_t), "g_s": g_s}


def position_evaluable(ratios: Sequence[float]) -> dict[str, Any]:
    """The position test is evaluable when the median ``‖R_⊥‖/‖R‖`` over D is at least 0.5 (design §8.2)."""
    value = ri.median([float(r) for r in ratios])
    return {"median_ratio": value, "threshold": NOT_EVALUABLE_RATIO,
            "evaluable": value is not None and math.isfinite(value) and value >= NOT_EVALUABLE_RATIO}


# ---------------------------------------------------------------------------
# Naive selections and the retrodiction's read check.


def argmax_label(scores: Mapping[str, float | None]) -> str | None:
    """The label with the highest defined score; ties by canonical order."""
    defined = [(float(value), label) for label, value in scores.items() if value is not None and math.isfinite(float(value))]
    if not defined:
        return None
    best = max(value for value, _ in defined)
    return min((label for value, label in defined if value == best), key=label_parts)


def naive_selections(*, attention_all: Mapping[str, float | None], dla: Mapping[str, float | None],
                     singleton_all: Mapping[str, float | None]) -> dict[str, str | None]:
    """The heads naive selections would pick (design §4, reported): the highest attention ``p_t → p_c`` in any layer
    (ATTN), the highest direct logit attribution (DLA) and the highest singleton recovery in any layer (TOP)."""
    return {"ATTN": argmax_label(attention_all), "DLA": argmax_label(dla), "TOP": argmax_label(singleton_all)}


def read_check(n_values: Sequence[float], s_values: Sequence[float], minimum: int = READ_CHECK_COUNT,
               median_floor: float = READ_CHECK_MEDIAN) -> dict[str, Any]:
    """The retrodiction's read check (design §4.4): ``N_f > 0`` and ``S_f > 0`` in at least 30 of 36 D frames each, with
    medians ≥ 0.5. A weak frame enters as −∞ (it can only fail). Only a test world passes another minimum or floor."""
    def side(values: Sequence[float]) -> dict[str, Any]:
        cleaned = [float(value) for value in values]
        count = sum(1 for value in cleaned if value > 0.0)
        middle = ri.median(cleaned)
        return {"count": count, "median": middle, "passes": count >= int(minimum) and middle is not None and middle >= float(median_floor)}
    removal, installation = side(n_values), side(s_values)
    return {"N": removal, "S": installation, "passes": removal["passes"] and installation["passes"]}


def retrodiction_passes(discovery: Discovery, *, read_check_record: Mapping[str, Any],
                        expected: Mapping[str, Any] = RETRODICTION_EXPECTED) -> dict[str, Any]:
    """Design §4.4's pass rule on 70M: no stop, ``L* = 3``, ``T = {L03.H04}`` as a set (``expected``; a test world passes its
    own), and the read check."""
    found_set = tuple(sorted(discovery.read_set or (), key=label_parts))
    structural = discovery.found and discovery.layer == expected["layer"] and found_set == tuple(sorted(expected["read_set"], key=label_parts))
    return {"structural": bool(structural), "read_check": bool(read_check_record["passes"]),
            "passes": bool(structural and read_check_record["passes"])}


# ---------------------------------------------------------------------------
# MD-1's execution in fixed rounds (plan § MD-1's execution): specifications and the key grammar. The runner executes
# each round's specifications through its sanctioned entry points, after writing that round's ledger.

ROUND_PLAIN = "R0"
ROUND_SCAN = "R1"
ROUND_JOINT = "R2"
INSTALL = "INS"  # the `ref` run with a site replaced by the `two` run's value
BLOCK = "BLK"  # the `two` run with a site replaced by the `ref` run's value
NO_DIRECTION = "-"
PLAIN_CUES = ("ref", "two", "three", "many")  # round 0's prompts; `ref` is the `one` prompt
KINDS = ("PLAIN", "PROFc", "PROFt", "HEAD", "JOINT", "GRAD")
_TAG_FIELDS = 5


@dataclass(frozen=True)
class PatchSpec:
    """One run of MD-1: a frame, the prompt it runs on, its tag and, for a patch, the sites replaced with the other run's
    captured values (``(site_key, position)``, position ``"p_c"`` or ``"p_t"``)."""

    frame_id: str
    prompt: str  # "ref", "two", "three" or "many"
    tag: str
    sites: tuple[tuple[str, str], ...] = ()

    @property
    def kind(self) -> str:
        return parse_tag(self.tag)["kind"]


def tag(round_name: str, kind: str, detail: str, direction: str) -> str:
    """``MD1|{round}|{kind}|{detail}|{direction}``, the pinned grammar of MD-1's run tags."""
    if round_name not in (ROUND_PLAIN, ROUND_SCAN, ROUND_JOINT) or kind not in KINDS or direction not in (INSTALL, BLOCK, NO_DIRECTION):
        raise ValueError(f"not an MD-1 tag: {round_name}, {kind}, {direction}")
    if "|" in detail or not detail:
        raise ValueError(f"an MD-1 tag's detail may not be empty or contain '|': {detail!r}")
    return f"MD1|{round_name}|{kind}|{detail}|{direction}"


def parse_tag(value: str) -> dict[str, str]:
    parts = value.split("|")
    if len(parts) != _TAG_FIELDS or parts[0] != "MD1":
        raise ValueError(f"not an MD-1 tag: {value!r}")
    parsed = {"round": parts[1], "kind": parts[2], "detail": parts[3], "direction": parts[4]}
    if tag(parsed["round"], parsed["kind"], parsed["detail"], parsed["direction"]) != value:
        raise ValueError(f"not a canonical MD-1 tag: {value!r}")
    return parsed


def _prompt_for(direction: str) -> str:
    return "ref" if direction == INSTALL else "two"


def round0_specs(frames: Sequence[str]) -> tuple[PatchSpec, ...]:
    """Round 0: the plain runs of every D frame, for the four prompts, in frame order."""
    return tuple(PatchSpec(frame, cue, tag(ROUND_PLAIN, "PLAIN", cue, NO_DIRECTION)) for frame in frames for cue in PLAIN_CUES)


def round1_specs(frames: Sequence[str], d1: Sequence[str], n_layers: int, n_heads: int) -> tuple[PatchSpec, ...]:
    """Round 1, run to completion whatever the profile shows: the profile patches at ``p_c`` and ``p_t`` for every layer
    and both directions, every head's singleton at ``p_t`` in both directions, on every frame; and one attribution
    gradient pass on each D1 frame's ``ref`` prompt."""
    specs: list[PatchSpec] = []
    for frame in frames:
        for layer in range(int(n_layers)):
            for kind, position in (("PROFc", "p_c"), ("PROFt", "p_t")):
                for direction in (INSTALL, BLOCK):
                    specs.append(PatchSpec(frame, _prompt_for(direction), tag(ROUND_SCAN, kind, f"L{layer:02d}", direction),
                                           ((f"RESID_PRE.L{layer}", position),)))
        for label in all_heads(n_layers, n_heads):
            for direction in (INSTALL, BLOCK):
                specs.append(PatchSpec(frame, _prompt_for(direction), tag(ROUND_SCAN, "HEAD", label, direction), ((label, "p_t"),)))
    d1_set = set(d1)
    for frame in frames:
        if frame in d1_set:
            specs.append(PatchSpec(frame, "ref", tag(ROUND_SCAN, "GRAD", "HEADS", NO_DIRECTION)))
    return tuple(specs)


def round2_specs(frames: Sequence[str], needed: Sequence[tuple[str, ...]]) -> tuple[PatchSpec, ...]:
    """Round 2: the joint patch of every needed prefix (``required_prefixes`` at ``L*``), on every frame, both
    directions. A single-head prefix is not repeated: round 1's singleton is its joint patch."""
    specs: list[PatchSpec] = []
    for frame in frames:
        for prefix in needed:
            if len(prefix) < 2:
                continue
            detail = "+".join(prefix)
            for direction in (INSTALL, BLOCK):
                specs.append(PatchSpec(frame, _prompt_for(direction), tag(ROUND_JOINT, "JOINT", detail, direction),
                                       tuple((label, "p_t") for label in prefix)))
    return tuple(specs)


# ---------------------------------------------------------------------------
# From measurements to MD-1's tables. ``shift[frame][tag]`` is the run's noun-mean contrast minus the frame's ``ref``
# contrast (so a plain ``two`` run gives Δc_full); every table is over frames, medians over non-weak frames.


def full_shift(shift: Mapping[str, Mapping[str, float]], frame: str) -> float:
    return float(shift[frame][tag(ROUND_PLAIN, "PLAIN", "two", NO_DIRECTION)])


def recovery_of(shift: Mapping[str, Mapping[str, float]], frame: str, kind: str, detail: str, round_name: str = ROUND_SCAN) -> float:
    """``rec_f`` of one patch (both directions) from the measured shifts."""
    install = shift[frame][tag(round_name, kind, detail, INSTALL)]
    block = shift[frame][tag(round_name, kind, detail, BLOCK)]
    return recovery(install, block, full_shift(shift, frame))


def profiles(shift: Mapping[str, Mapping[str, float]], frames: Sequence[str], n_layers: int) -> dict[str, dict[int, float | None]]:
    """``R_c(L)`` and ``R_t(L)``: medians over the non-weak frames."""
    full = {frame: full_shift(shift, frame) for frame in frames}
    out: dict[str, dict[int, float | None]] = {"r_c": {}, "r_t": {}}
    for name, kind in (("r_c", "PROFc"), ("r_t", "PROFt")):
        for layer in range(int(n_layers)):
            values = {frame: recovery_of(shift, frame, kind, f"L{layer:02d}") for frame in frames}
            out[name][layer] = median_over(values, full, frames)
    return out


def head_recoveries(shift: Mapping[str, Mapping[str, float]], frames: Sequence[str], heads: Sequence[str]) -> dict[str, float | None]:
    """Each head's singleton recovery at ``p_t``: the median over the non-weak frames of ``frames`` (D1 or D2)."""
    full = {frame: full_shift(shift, frame) for frame in frames}
    return {label: median_over({frame: recovery_of(shift, frame, "HEAD", label) for frame in frames}, full, frames) for label in heads}


def joint_recoveries(shift: Mapping[str, Mapping[str, float]], frames: Sequence[str],
                     prefixes_needed: Sequence[tuple[str, ...]]) -> dict[tuple[str, ...], float | None]:
    """Each needed prefix's joint recovery on ``frames``; a single head's is its singleton (round 1)."""
    full = {frame: full_shift(shift, frame) for frame in frames}
    out: dict[tuple[str, ...], float | None] = {}
    for prefix in prefixes_needed:
        if len(prefix) == 1:
            values = {frame: recovery_of(shift, frame, "HEAD", prefix[0]) for frame in frames}
        else:
            values = {frame: recovery_of(shift, frame, "JOINT", "+".join(prefix), ROUND_JOINT) for frame in frames}
        out[tuple(prefix)] = median_over(values, full, frames)
    return out


def head_medians(per_frame: Mapping[str, Mapping[str, float]], full: Mapping[str, float], frames: Sequence[str]) -> dict[str, float | None]:
    """Per head, the median over the non-weak frames of ``frames`` of a per-frame score (attention, or a signed DLA or
    attribution score already divided by the frame's ``Δc_full``)."""
    heads = sorted({label for frame in frames for label in per_frame[frame]}, key=label_parts)
    return {label: median_over({frame: per_frame[frame][label] for frame in frames}, full, frames) for label in heads}


def signed_by_shift(contribution: float, full_dc: float) -> float:
    """A head's contribution in the direction of the shift (plan computation 5): ``contribution/Δc_full``, positive for a
    head that carries the plural shift (``Δc_full`` is negative)."""
    return ri.ratio(float(contribution), float(full_dc))
