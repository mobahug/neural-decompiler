"""MD-2, a multi-depth read discovery, and Experiment 103's confirmation statistics (design revision 2,
``docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md``).

MD-2 keeps MD-1's measurements (``read_discovery``: behavior, the cue-position profile, the attention and the singleton
recoveries) and replaces its one-layer selection with one compact read per consumption step:
- the stages are the layers whose drop ``Δ_l`` is at least ``STAGE_FLOOR``, largest first;
- each stage takes its top candidates by D1 singleton, while their summed singleton recovery is below half its drop;
- the read set is the first greedy union of stages whose joint recovery reaches MD-1's thresholds on D1, replicated on
  D2.

Everything here is pure: the runner measures, these functions decide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Sequence

import torch

from neural_decompiler import read_discovery as md1

VERSION = "MD-2 v1"
STAGE_FLOOR = 0.05
ATTENTION_MIN = md1.ATTENTION_MIN  # 0.1
COVERAGE = 0.5  # a stage's heads are added while their summed singleton recovery is below COVERAGE · Δ_l
HEADS_PER_STAGE = 3
MAX_STAGES = 6
MAX_HEADS = 8
JOINT_D1 = md1.JOINT_D1  # 0.70
JOINT_D2 = md1.JOINT_D2  # 0.60
STOP_BEHAVIOR = "BEHAVIOR_ABSENT"
STOP_PROFILE = "PROFILE_UNDEFINED"
STOP_NO_STAGE = "NO_STAGE"
STOP_NO_COMPACT_READ = "NO_COMPACT_READ"
STOP_NOT_REPLICATED = "NOT_REPLICATED"
STOPS = (STOP_BEHAVIOR, STOP_PROFILE, STOP_NO_STAGE, STOP_NO_COMPACT_READ, STOP_NOT_REPLICATED)
THRESHOLDS = {"stage_floor": STAGE_FLOOR, "attention_min": ATTENTION_MIN, "coverage": COVERAGE, "heads_per_stage": HEADS_PER_STAGE,
              "max_stages": MAX_STAGES, "max_heads": MAX_HEADS, "joint_d1": JOINT_D1, "joint_d2": JOINT_D2,
              "behavior_min": md1.BEHAVIOR_MIN, "weak_shift": md1.WEAK_SHIFT, "d_split_size": md1.D_SPLIT_SIZE}
SCOPE = ("MD-2 v1; coordinated one/two noun-number agreement; one template; developed on Pythia-70M/160M-deduped → "
         "Pythia-410M-deduped blind; joint head-output patching at the target position; the read-discovery recipe, not the "
         "model's algorithm; no claim of composition between the heads")


# ---------------------------------------------------------------------------
# Steps 2–4: the drops, the stages and each stage's heads.


def drops(r_c: Mapping[int, float | None], n_layers: int) -> list[float] | None:
    """``Δ_l = R_c(l) − R_c(l+1)`` with ``R_c(L) := 0`` (``md1.layer_profile``'s rule); ``None`` when the profile is
    undefined."""
    profile = md1.layer_profile(r_c, n_layers)
    return None if profile["undefined"] else [float(value) for value in profile["deltas"]]


def stages(r_c: Mapping[int, float | None], n_layers: int, floor: float = STAGE_FLOOR) -> list[tuple[int, float]]:
    """The layers with ``Δ_l ≥ floor``, the largest drop first, ties to the lower layer."""
    deltas = drops(r_c, n_layers)
    if deltas is None:
        return []
    chosen = [(layer, value) for layer, value in enumerate(deltas) if value >= floor]
    return sorted(chosen, key=lambda item: (-item[1], item[0]))


def _value(table: Mapping[str, float | None], label: str) -> float | None:
    value = table.get(label)
    return float(value) if value is not None and math.isfinite(float(value)) else None


def stage_heads(layer: int, delta: float, attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None], n_heads: int, *,
                attention_min: float = ATTENTION_MIN, coverage: float = COVERAGE, per_stage: int = HEADS_PER_STAGE) -> dict[str, Any]:
    """A stage's record: its candidates (attention ≥ ``attention_min``, ranked by D1 singleton, ties canonical) and its
    heads: the top candidate, then the next ones while the summed singleton recovery is below ``coverage · Δ_l``, up to
    ``per_stage``, adding only heads with a positive singleton. A stage with no candidate, or whose top candidate's
    singleton is not positive, is skipped."""
    pool = md1.candidates(attention, layer, n_heads, attention_min)
    ranked = md1.rank_candidates(pool, singleton_d1)
    record: dict[str, Any] = {"layer": int(layer), "delta": float(delta), "candidates": list(ranked),
                              "attention": {label: _value(attention, label) for label in ranked},
                              "singleton_d1": {label: _value(singleton_d1, label) for label in ranked}, "heads": [], "skipped": None}
    if not ranked:
        record["skipped"] = "no candidate with attention ≥ %.2f" % attention_min
        return record
    top = _value(singleton_d1, ranked[0])
    if top is None or top <= 0:
        record["skipped"] = "the top candidate's singleton is not positive"
        return record
    heads, total = [ranked[0]], top
    for label in ranked[1:]:
        if len(heads) >= int(per_stage) or total >= coverage * float(delta):
            break
        value = _value(singleton_d1, label)
        if value is None or value <= 0:
            break
        heads.append(label)
        total += value
    record["heads"] = heads
    record["coverage"] = total / float(delta) if delta else None
    return record


def stage_records(r_c: Mapping[int, float | None], n_layers: int, attention: Mapping[str, float | None],
                  singleton_d1: Mapping[str, float | None], n_heads: int, *, floor: float = STAGE_FLOOR,
                  attention_min: float = ATTENTION_MIN) -> list[dict[str, Any]]:
    return [stage_heads(layer, delta, attention, singleton_d1, n_heads, attention_min=attention_min) for layer, delta in stages(r_c, n_layers, floor)]


def greedy_sets(records: Sequence[Mapping[str, Any]], *, max_stages: int = MAX_STAGES, max_heads: int = MAX_HEADS) -> list[tuple[str, ...]]:
    """``T_j``: the union of the first ``j`` non-skipped stages' heads, in canonical order; at most ``max_stages`` stages,
    and the path ends before a stage that would exceed ``max_heads`` heads."""
    out: list[tuple[str, ...]] = []
    heads: list[str] = []
    for record in records:
        if record["skipped"] is not None:
            continue
        if len(out) >= int(max_stages) or len(heads) + len(record["heads"]) > int(max_heads):
            break
        heads.extend(record["heads"])
        out.append(tuple(sorted(heads, key=md1.label_parts)))
    return out


@dataclass(frozen=True)
class Chain:
    """MD-2's outcome: a stop label, or the read set ``T`` and the number of stages it spans."""

    stop: str | None
    read_set: tuple[str, ...] | None
    stages: int | None
    detail: Mapping[str, Any]

    @property
    def found(self) -> bool:
        return self.stop is None

    def to_json(self) -> dict[str, Any]:
        return {"stop": self.stop, "read_set": None if self.read_set is None else list(self.read_set), "stages": self.stages,
                "detail": dict(self.detail)}


def decide(*, behavior_record: Mapping[str, Any], r_c: Mapping[int, float | None], n_layers: int, records: Sequence[Mapping[str, Any]],
           joint_d1: Mapping[tuple[str, ...], float | None], joint_d2: Mapping[tuple[str, ...], float | None],
           threshold_d1: float = JOINT_D1, threshold_d2: float = JOINT_D2, max_stages: int = MAX_STAGES,
           max_heads: int = MAX_HEADS) -> Chain:
    """Design §4's steps 1–5 in order, each a possible stop: behavior, the profile, the stages, ``j*`` on D1 and its
    replication on D2 (MD-1's logic)."""
    if not behavior_record["passes"]:
        return Chain(STOP_BEHAVIOR, None, None, {"behavior": dict(behavior_record)})
    if drops(r_c, n_layers) is None:
        return Chain(STOP_PROFILE, None, None, {"r_c": [r_c.get(layer) for layer in range(int(n_layers))]})
    path = greedy_sets(records, max_stages=max_stages, max_heads=max_heads)
    if not path:
        return Chain(STOP_NO_STAGE, None, None, {"stages": [dict(record) for record in records]})
    for index, candidate in enumerate(path):
        value = joint_d1.get(candidate)
        if value is None:
            raise KeyError(f"the joint patch of {candidate} on D1 was not measured")
        if math.isfinite(float(value)) and float(value) >= threshold_d1:
            d2 = joint_d2.get(candidate)
            if d2 is None:
                raise KeyError(f"the joint patch of {candidate} on D2 was not measured")
            detail = {"j": index + 1, "joint_d1": float(value), "joint_d2": float(d2)}
            if not (math.isfinite(float(d2)) and float(d2) >= threshold_d2):
                return Chain(STOP_NOT_REPLICATED, candidate, index + 1, detail)
            return Chain(None, candidate, index + 1, detail)
    return Chain(STOP_NO_COMPACT_READ, None, None, {"path": [list(item) for item in path]})


# ---------------------------------------------------------------------------
# §6.3's comparison sets.


def top_k(scores: Mapping[str, float | None], k: int) -> tuple[str, ...]:
    """The ``k`` heads with the largest defined score; ties in canonical order; returned in canonical order."""
    defined = [(label, float(value)) for label, value in scores.items() if value is not None and math.isfinite(float(value))]
    ranked = sorted(defined, key=lambda item: (-item[1], md1.label_parts(item[0])))
    return tuple(sorted((label for label, _ in ranked[:int(k)]), key=md1.label_parts))


def one_layer_baseline(read_set: Sequence[str], first_layer: int, attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None],
                       n_heads: int, attention_min: float = ATTENTION_MIN) -> tuple[str, ...]:
    """B-1L: the top ``|T|`` heads of ``T``'s first stage layer by D1 singleton among those with attention ≥ the floor,
    filled from the layer's other heads by D1 singleton if there are too few (design §6.3)."""
    k = len(read_set)
    ranked = list(md1.rank_candidates(md1.candidates(attention, first_layer, n_heads, attention_min), singleton_d1))
    rest = [label for label in md1.rank_candidates(md1.heads_of_layer(first_layer, n_heads), singleton_d1) if label not in ranked]
    return tuple(sorted((ranked + rest)[:k], key=md1.label_parts))


def random_same_layer(read_set: Sequence[str], attention: Mapping[str, float | None], n_heads: int, *, sets: int = 10, seed: int = 20261017,
                      attention_min: float = ATTENTION_MIN) -> list[tuple[str, ...]]:
    """R: ``sets`` layer-matched random sets. For each head of ``T`` in canonical order, one other head of its layer,
    uniformly from that layer's heads with attention ≥ the floor not in ``T`` (all its other heads if none), without
    replacement within a set; one ``torch.Generator`` seeded once, drawn set by set (design §6.3)."""
    generator = torch.Generator().manual_seed(int(seed))
    members = set(read_set)
    out = []
    for _ in range(int(sets)):
        chosen: list[str] = []
        for label in sorted(read_set, key=md1.label_parts):
            layer = md1.label_parts(label)[0]
            pool = [h for h in md1.candidates(attention, layer, n_heads, attention_min) if h not in members and h not in chosen]
            if not pool:
                pool = [h for h in md1.heads_of_layer(layer, n_heads) if h not in members and h not in chosen]
            index = int(torch.randint(0, len(pool), (1,), generator=generator))
            chosen.append(pool[index])
        out.append(tuple(sorted(chosen, key=md1.label_parts)))
    return out


def comparison_sets(read_set: Sequence[str], stage_layers: Sequence[int], *, attention: Mapping[str, float | None],
                    singleton_d1: Mapping[str, float | None], dla: Mapping[str, float | None], n_heads: int) -> dict[str, Any]:
    """Every comparison set of §6.3 for one model, with each baseline's COINCIDES flag (a set equal to ``T``)."""
    t = tuple(sorted(read_set, key=md1.label_parts))
    k = len(t)
    baselines = {"B-DLA": top_k(dla, k), "B-ATTN": top_k(attention, k), "B-TOP": top_k(singleton_d1, k)}
    multi = len(set(stage_layers)) >= 2
    if multi:
        baselines["B-1L"] = one_layer_baseline(t, stage_layers[0], attention, singleton_d1, n_heads)
    return {"T": list(t), "random": [list(item) for item in random_same_layer(t, attention, n_heads)],
            "baselines": {name: list(value) for name, value in baselines.items()},
            "coincides": {name: set(value) == set(t) for name, value in baselines.items()}, "multi_stage": multi}


# ---------------------------------------------------------------------------
# §6's statistics.

WORST = -math.inf
ALPHA = Fraction(1, 40)  # one-sided 0.025 (102's level)
CARRIES_MEDIAN = 0.60
CARRIES_FRAME = 0.50
CARRIES_COUNT = 27
SHARE_MEDIAN = 0.50
MARGIN = 0.10
PRECONDITION = 30
BOOTSTRAP_SEED = 20261017


def shares(install_dc: float, block_dc: float, full_dc: float) -> dict[str, float]:
    """``ins = Δc(install)/Δc_full``, ``blk = 1 − Δc(block)/Δc_full``, ``rec = ½(ins + blk)`` (MD-1's recovery)."""
    ins = float(install_dc) / float(full_dc)
    blk = 1.0 - float(block_dc) / float(full_dc)
    return {"ins": ins, "blk": blk, "rec": md1.recovery(install_dc, block_dc, full_dc)}


def median(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    n = len(ordered)
    if n == 0:
        raise ValueError("no values")
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def guarded(values: Mapping[str, float], weak: Mapping[str, bool], frames: Sequence[str]) -> list[float]:
    """A frame's value, or WORST for a weak frame (design §6.1)."""
    return [WORST if weak[frame] else float(values[frame]) for frame in frames]


def carries(rec: Mapping[str, float], ins: Mapping[str, float], blk: Mapping[str, float], weak: Mapping[str, bool], frames: Sequence[str]) -> dict[str, Any]:
    """§6.2: the median ``rec`` ≥ 0.60 and ``rec ≥ 0.50`` in at least 27 frames (weak frames lose), and both shares' medians
    ≥ 0.50; with the ``rec`` criteria met but one share short, CARRIES_SUFFICIENCY_ONLY or CARRIES_NECESSITY_ONLY."""
    rec_values = guarded(rec, weak, frames)
    count = sum(1 for frame in frames if not weak[frame] and float(rec[frame]) >= CARRIES_FRAME)
    med_rec, med_ins, med_blk = median(rec_values), median(guarded(ins, weak, frames)), median(guarded(blk, weak, frames))
    rec_ok = med_rec >= CARRIES_MEDIAN and count >= CARRIES_COUNT
    if rec_ok and med_ins >= SHARE_MEDIAN and med_blk >= SHARE_MEDIAN:
        label = "CARRIES"
    elif rec_ok and med_ins >= SHARE_MEDIAN:
        label = "CARRIES_SUFFICIENCY_ONLY"
    elif rec_ok and med_blk >= SHARE_MEDIAN:
        label = "CARRIES_NECESSITY_ONLY"
    else:
        label = "NOT_CARRIES"
    return {"label": label, "median_rec": med_rec, "median_ins": med_ins, "median_blk": med_blk, "count": count, "n": len(frames)}


def binomial_tail(successes: int, n: int) -> Fraction:
    """``P(X ≥ successes)`` for ``X ~ Binomial(n, 1/2)``, exactly."""
    return Fraction(sum(math.comb(int(n), k) for k in range(int(successes), int(n) + 1)), 2 ** int(n))


def beats(rec_t: Mapping[str, float], rec_x: Mapping[str, float], weak: Mapping[str, bool], frames: Sequence[str], margin: float = MARGIN) -> dict[str, Any]:
    """§6.3: the frames where ``rec(T) − rec(X) > margin`` (ties, zero differences and weak frames lose), and the one-sided
    sign test's p."""
    wins = sum(1 for frame in frames if not weak[frame] and float(rec_t[frame]) - float(rec_x[frame]) > margin)
    differences = [WORST if weak[frame] else float(rec_t[frame]) - float(rec_x[frame]) for frame in frames]
    return {"wins": wins, "n": len(frames), "p": binomial_tail(wins, len(frames)), "median_difference": median(differences)}


def holm(p_values: Mapping[str, Fraction], alpha: Fraction = ALPHA) -> dict[str, bool]:
    """Holm's step-down at ``alpha``: sorted ascending, the i-th (0-based) passes if ``p ≤ alpha/(m−i)`` and every
    earlier one passed."""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    decisions: dict[str, bool] = {}
    alive = True
    m = len(ordered)
    for index, (name, value) in enumerate(ordered):
        alive = alive and value <= alpha / (m - index)
        decisions[name] = alive
    return decisions


def answer_410(*, chain: Chain | None, gate_incident: bool, precondition_met: bool | None, carries_label: str | None,
               beats_random: bool | None, multi_stage: bool | None, beats_one_layer: bool | None, positive_control_carries: bool) -> str:
    """§6.7's outcome table for the 410M answer, with the positive-control suffix."""
    if gate_incident:
        label = "NOT_EVALUABLE_GATE"
    elif chain is None or chain.stop in (STOP_BEHAVIOR, STOP_PROFILE):
        label = "NOT_EVALUABLE_BEHAVIOR"
    elif chain.stop is not None:
        label = f"MD2_STOPPED_{chain.stop}"
    elif not precondition_met:
        label = "NOT_EVALUABLE_PRECONDITION"
    elif carries_label != "CARRIES":
        label = "MD2_READ_NOT_CONFIRMED"
    elif not beats_random:
        label = "MD2_READ_NOT_SPECIFIC"
    elif not multi_stage:
        label = "SINGLE_STAGE_READ_TRANSFERS"
    elif not beats_one_layer:
        label = "MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER"
    else:
        label = "MULTI_STAGE_READ_TRANSFERS"
    return label if positive_control_carries else label + "_POSITIVE_CONTROL_FAILED"
