"""Experiment 102's module (``read_transfer``): the battery on both models (design §5–§9).

The design is ``docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md`` (revision 5)
and the plan ``docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md``. This module
holds the model configurations, the pins, the frame constants, the k-general geometry and edits, the baseline
directions, and (in later tasks) the arm schedules, the sanctioned entry points, calibration, the stage-1 table, the
statistics, the labels and the gates. MD-1 lives in ``read_discovery``.

Model-agnostic by construction: every shape, layer count, head count and label comes from a ``ModelConfig``; no
function here may route a 160M model through 70M-bound code (``ul.ModelPrograms``, ``rd.capture_frame_020``,
``ri.capture_reference``, ``ri.head_delta``, ``ri.capture_sites``, ``ri.run_arm``, ``rd.head_output_change``,
``rd.ReadoutProgram``); a tier-A test enforces that.
"""

from __future__ import annotations

import ast
import inspect
import math
import sys
import textwrap
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from neural_decompiler import attention_patterns as atp
from neural_decompiler import behavior as behavior_module
from neural_decompiler import block0_completion as b0c
from neural_decompiler import candidate_screening as cs_module
from neural_decompiler import capture as capture_module
from neural_decompiler import components as components_module
from neural_decompiler import cue_rotation as cr
from neural_decompiler import cue_suppression as cs
from neural_decompiler import encoding_read as er
from neural_decompiler import frame_channels as fch
from neural_decompiler import head_pattern as hp
from neural_decompiler import head_transport as ht
from neural_decompiler import interventions as interventions_module
from neural_decompiler import layer_correction as lc
from neural_decompiler import models as models_module
from neural_decompiler import plural_mechanism as pm
from neural_decompiler import provenance as provenance_module
from neural_decompiler import read_assembly as ra
from neural_decompiler import read_discovery as md1
from neural_decompiler import read_intervention as ri
from neural_decompiler import readout_calibration as rc
from neural_decompiler import readout_decompilation as rd
from neural_decompiler import readout_routing as rr
from neural_decompiler import upstream_localization as ul
from neural_decompiler import attention_paths as ap
from neural_decompiler.models import PYTHIA_70M, PYTHIA_160M, ModelSpec

EXPERIMENT = "102"
EXPERIMENT_DIR = "experiments/102-blind-read-discovery-transfer"
DESIGN = {"path": "docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md", "revision": 5,
          "commit": "6f22c20"}
PLAN = {"path": "docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md", "revision": 10,
        "commit": "dbc7364"}


class PhaseError(RuntimeError):
    """A refusal: nothing recorded; retryable once the cause is fixed."""


class IncidentError(RuntimeError):
    """An integrity failure after a ledger: recorded; the phase is refused from then on."""


# ---------------------------------------------------------------------------
# The pins: 101's twenty modules, 101's own module, and the helpers 101 left to the path rule (plan § Architecture).
# Blobs at c97b866, unchanged at 6f22c20 (sha1(b"blob <len>\0" + bytes)), written out literally.

FROZEN_BLOBS = {
    **ri.FROZEN_BLOBS,
    "read_intervention.py": "d7db6197140fe871da591b5c578cc675f05f7d69",
    "candidate_screening.py": "c691868faf900518de44c2a33cf7b040b8f4e354",
    "behavior.py": "45218ffb90b15140f948c023b9219ff85b11d672",
    "provenance.py": "28c4e5926fc4154d4b31ba9e5dde887e4f5aecaa",
}
_FROZEN_MODULES = {"upstream_localization.py": ul, "block0_completion.py": b0c, "readout_decompilation.py": rd, "readout_calibration.py": rc,
                   "plural_mechanism.py": pm, "readout_routing.py": rr, "cue_rotation.py": cr, "models.py": models_module, "layer_correction.py": lc,
                   "head_pattern.py": hp, "frame_channels.py": fch, "attention_patterns.py": atp, "encoding_read.py": er, "head_transport.py": ht,
                   "read_assembly.py": ra, "cue_suppression.py": cs, "attention_paths.py": ap, "interventions.py": interventions_module,
                   "components.py": components_module, "capture.py": capture_module, "read_intervention.py": ri,
                   "candidate_screening.py": cs_module, "behavior.py": behavior_module, "provenance.py": provenance_module}

# 70M-bound code a 160M model must never reach (plan § Reuse): ``(module alias, attribute)``. ``rt``, ``md1`` and the
# runner never use them; a tier-A test walks the syntax trees (attribute access and from-imports).
BANNED_ATTRIBUTES = (("ul", "ModelPrograms"), ("rd", "capture_frame_020"), ("ri", "capture_reference"), ("ri", "head_delta"),
                     ("ri", "capture_sites"), ("ri", "run_arm"), ("rd", "head_output_change"), ("rd", "ReadoutProgram"))
BANNED_NAMES = tuple(sorted({name for _, name in BANNED_ATTRIBUTES}))


def module_blobs() -> dict[str, str]:
    return {name: rc.program_blob_sha1(Path(module.__file__)) for name, module in _FROZEN_MODULES.items()}


def assert_frozen_blobs() -> dict[str, str]:
    """Every pinned module is byte for byte the one at the design commit."""
    actual = module_blobs()
    differing = sorted(name for name, blob in FROZEN_BLOBS.items() if actual.get(name) != blob)
    if differing:
        raise PhaseError(f"pinned modules changed: {differing}; Experiment 102 calls the pinned programs only")
    return actual


# ---------------------------------------------------------------------------
# The models.


@dataclass(frozen=True)
class ModelConfig:
    """One model's sizes; every shape, layer and head range in 102 comes from here."""

    tag: str
    spec: ModelSpec
    n_layers: int
    n_heads: int
    d_model: int
    d_head: int

    def check(self, model: Any) -> None:
        """The loaded model has this configuration's sizes (a refusal otherwise)."""
        cfg = model.cfg
        found = (int(cfg.n_layers), int(cfg.n_heads), int(cfg.d_model), int(cfg.d_head))
        if found != (self.n_layers, self.n_heads, self.d_model, self.d_head):
            raise PhaseError(f"{self.tag}: the model has sizes {found}, not {(self.n_layers, self.n_heads, self.d_model, self.d_head)}")

    def to_json(self) -> dict[str, Any]:
        return {"tag": self.tag, "model_id": self.spec.model_id, "revision": self.spec.revision, "n_layers": self.n_layers,
                "n_heads": self.n_heads, "d_model": self.d_model, "d_head": self.d_head}


P70 = ModelConfig("p70", PYTHIA_70M, 6, 8, 512, 64)
P160 = ModelConfig("p160", PYTHIA_160M, 12, 12, 768, 64)
MODELS = (P70, P160)
TOKENIZER_SHA256 = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"  # tokenizer.json, identical in both snapshots
# Every snapshot file's sha256 (plan § Constants), checked in each launcher's preflight.
SNAPSHOT_SHA256 = {
    "p70": {"config.json": "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
            "model.safetensors": "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd",
            "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
            "tokenizer.json": TOKENIZER_SHA256,
            "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f"},
    "p160": {"config.json": "76eb275107220e450d31258f792a2efcbee109d8b62ae0088260057dec06362f",
             "model.safetensors": "bbaae5c00917b163baa499fc8eb64859ee0c850c5fdecfc32f4d70dc07213575",
             "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
             "tokenizer.json": TOKENIZER_SHA256,
             "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f"},
}
LOCK_011_SHA256 = "769bfeacd7c49fc18bed2ff3c5cf8d5ea2be4231e9f8e9c493819b5d7ba69d0b"  # rc.LOCK_DIGESTS["lock_011"]: C004's variable
RETRODICTION_EXPECTED = md1.RETRODICTION_EXPECTED


def model_config(tag: str) -> ModelConfig:
    for config in MODELS:
        if config.tag == tag:
            return config
    raise PhaseError(f"no model configuration {tag!r}")


# ---------------------------------------------------------------------------
# Cues and frames (design §3, §15).

REF = ("one", 581)
PLURAL = ("two", 767)
STRATUM = (("three", 1264), ("many", 1142))
CUES = (PLURAL, *STRATUM)
TEMPLATE = ri.TEMPLATE  # "coordinated-adjective"
N_FRAMES = 36
C_FROM_101 = tuple(range(37, 61))  # 101's unused candidates, never executed (design §3.3)
N_NEW = 12
NEW_FRAME_ID_FORMAT = "coordinated-adjective-102-{number:02d}"
NEW_CANDIDATES = (
    (61, "Abe and Cara loaded {cue} bulky"), (62, "Bart and Della rinsed {cue} muddy"), (63, "Cody and Erin wiped {cue} dusty"),
    (64, "Drew and Fiona baked {cue} tasty"), (65, "Evan and Gail swept {cue} sandy"), (66, "Frank and Hazel roasted {cue} hot"),
    (67, "Glen and Ida raised {cue} lively"), (68, "Hal and Joy rescued {cue} loyal"), (69, "Ike and Kay crossed {cue} icy"),
    (70, "Jay and Lena climbed {cue} rocky"), (71, "Kirk and Mae hired {cue} bald"), (72, "Lars and Nora planted {cue} slender"),
    (73, "Milo and Opal groomed {cue} curly"), (74, "Nick and Pam fostered {cue} skinny"), (75, "Otto and Ruth kept {cue} cracked"),
    (76, "Pat and Rhea sanded {cue} scratched"), (77, "Reed and Sky stacked {cue} folded"), (78, "Sid and Tara tied {cue} rolled"),
    (79, "Toby and Vera fixed {cue} twisted"), (80, "Wade and Zoe hugged {cue} stuffed"), (81, "Yuri and Alma lifted {cue} solid"),
    (82, "Zane and Bess carried {cue} delicate"), (83, "Abel and Edna hired {cue} strong"), (84, "Boyd and Faith chose {cue} mild"),
    (85, "Chad and Iva picked {cue} tart"), (86, "Dale and Jean nursed {cue} weak"), (87, "Earl and Lily treated {cue} sore"),
    (88, "Ford and Nina adopted {cue} healthy"), (89, "Grant and Pearl bought {cue} compact"), (90, "Heath and Rae replaced {cue} dim"),
    (91, "Ivan and Sage painted {cue} spotted"), (92, "Joel and Tia sewed {cue} floral"), (93, "Kurt and Willa returned {cue} short"),
    (94, "Lane and Wren hushed {cue} noisy"), (95, "Mitch and Bree helped {cue} poor"), (96, "Noel and Cass met {cue} rich"),
    # Design revision 5 (frames only): a margin for the human linguistic check.
    (97, "Owen and Paige adopted {cue} playful"), (98, "Rhys and Tessa hosted {cue} grateful"), (99, "Sean and Ursula designed {cue} elegant"),
    (100, "Troy and Viola trained {cue} handsome"), (101, "Victor and Wanda planted {cue} lovely"),
    (102, "Wyatt and Xena interviewed {cue} hopeful"), (103, "Zeke and Amber spent {cue} sunny"), (104, "Brian and Clara spent {cue} rainy"),
    (105, "Colin and Daisy bought {cue} silly"), (106, "Derek and Elise hired {cue} tough"), (107, "Felix and Gemma fed {cue} tame"),
    (108, "George and Hilda visited {cue} elderly"), (109, "Henry and Irene scrubbed {cue} filthy"),
    (110, "Isaac and Julia mended {cue} ragged"), (111, "Jason and Kelly chased {cue} greedy"), (112, "Keith and Linda calmed {cue} restless"),
)
# Design §15: skipped by the selection and by the replacement rule (reciprocal readings, noun readings, arguable ones).
FLAGGED = frozenset({73, 80, 81, 82, 83, 85, 86, 87, 88, 89, 93, 95, 96, 74, 84, 92})
# Smoke only, never analysed (design §3.3; plan § Constants): no number cue, so no number-agreement prompt reaches 160M
# through a smoke. 70M's smokes may also use one spent D frame.
SMOKE_TEXTS = ("Ross and Una sorted {cue} dotted", "Seth and Ivy kept {cue} silent")
SMOKE_CUES = ((" red", 2502), (" blue", 4797))
NEUTRAL_PROMPTS = ("The river ran quietly past the old mill", "She opened the window and looked outside",
                   "Rain fell on the roof all night long", "The library closes early on Sundays")
L0_PAIR = ("The river ran quietly past the old mill", "The river ran slowly past the old mill")  # differ at one position
# D: the 36 exposed coordinated frames of 020's pool, in pool order (101's calibration set; API map §2).
D_IDS = (("coordinated-adjective-1", "coordinated-adjective-2", "coordinated-adjective-new-1", "coordinated-adjective-new-2",
          "coordinated-adjective-fresh-1", "coordinated-adjective-fresh-2")
         + tuple(f"coordinated-adjective-{e}-{i}" for e in ("009", "011", "012", "013", "014", "015") for i in (1, 2))
         + tuple(f"coordinated-adjective-{e}-{i}" for e, n in (("016", 4), ("017", 4), ("018", 4), ("019", 6)) for i in range(1, n + 1)))

# ---------------------------------------------------------------------------
# The statistics' constants (design §8; plan § Constants).

N = 36
WEAK_SHIFT = -1.0
PRECONDITION = 30
HOLM_ALPHA = Fraction(1, 40)
FLOOR_RI = 0.05
FLOOR_B = 0.10
FLOOR_POSITION = 0.10
FLOOR_H = 0.05
MAGNITUDE = 0.5
H_NONINFERIORITY = 0.10
H_NI_COUNT = 26
PS_BAND = 0.05
PS_COUNT = 27
PT_COUNT = 27
PER_ITEM_SHARE = 0.80
PER_ITEM_EXCEPTIONS = 4
PER_ITEM_PS_SHARE = 0.75
PER_ITEM_MIN_CELLS = 300
EPSILON_FLOOR = 0.05
EPSILON_DIVISOR = 4
EPSILON_CAP = 0.10
TAU_FLOOR = 0.02
TAU_CAP = 0.20
EPSILON_NOUN_FLOOR = 0.10
EPSILON_NOUN_CAP = 0.20
COLLINEARITY = 0.9
NEAR_REDUNDANT = 0.98
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20261015
K_ISO = 8
ISO_TAG = "102|iso|{model}|{frame_id}|{j}"
LADDER = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0)
LADDER_RUNGS = (-0.5, 0.25, 0.5, 0.75)  # the measured fractional rungs (q); −1 is NEC-AMP / SUF-NEG, 0 and 1 the plain and READ runs

TOLERANCES_70M = {"G1_weights": 1e-9, "G1_unit": 1e-12, "G2": 1e-4, "G2_unit": 1e-6, "G3": 1e-4, "G5_row": 1e-4, "G5_output": 1e-3}


def holm_thresholds(m: int, n: int = N, alpha: Fraction = HOLM_ALPHA) -> tuple[int, ...]:
    """The counts Holm needs by rank for ``m`` families of ``n`` frames: the smallest ``k`` with an exact tail at most
    ``alpha/(m − rank)`` (26/25; 26/26/25; 26/26/26/25)."""
    def smallest(level: Fraction) -> int:
        for k in range(int(n) + 1):
            if ri.binomial_tail(n, k) <= level:
                return k
        return int(n) + 1
    return tuple(smallest(alpha / (int(m) - rank)) for rank in range(int(m)))


# ---------------------------------------------------------------------------
# The k-general geometry (design §5; plan computation 6). Float64 throughout.


def centre(vector: torch.Tensor) -> torch.Tensor:
    """``C v``: the centring projector applied to one vector (never across samples)."""
    vector = vector.double()
    return vector - vector.mean()


def unit(vector: torch.Tensor) -> torch.Tensor:
    return md1.unit(vector)


def projector(basis: torch.Tensor) -> torch.Tensor:
    """``P = Bᵀ B`` for orthonormal rows ``B``."""
    basis = basis.double()
    return basis.T @ basis


@dataclass(frozen=True)
class ReadSpace:
    """The read subspace ``V`` (orthonormal rows), the read covectors ``w_c^h``, and the heads' write axes ``d̂_T^h``."""

    covectors: torch.Tensor  # [k, d], each w_c^h (centred)
    basis: torch.Tensor  # [k, d], orthonormal rows spanning V
    write_axes: torch.Tensor  # [k, d], each d̂_T^h

    @classmethod
    def from_covectors(cls, covectors: Sequence[torch.Tensor], write_axes: Sequence[torch.Tensor]) -> "ReadSpace":
        rows = torch.stack([vector.double() for vector in covectors])  # kept bit for bit: the digests bind these exact values
        if any(abs(float(row.mean())) > 1e-12 for row in rows):
            raise ValueError("read covectors must be centred")
        return cls(rows, md1.orthonormal_span(list(rows)), torch.stack([vector.double() for vector in write_axes]))

    @property
    def k(self) -> int:
        return int(self.basis.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.basis.shape[1])

    @property
    def w_c(self) -> torch.Tensor:
        """The single read covector (k = 1 only)."""
        if self.k != 1:
            raise ValueError("w_c is defined for k = 1 only")
        return self.covectors[0]

    @property
    def w_hat(self) -> torch.Tensor:
        return unit(self.w_c)

    def write_basis(self) -> torch.Tensor:
        """An orthonormal basis of the span of the **centred** write axes ``C d̂_T^h`` (design §5)."""
        return md1.orthonormal_span([centre(axis) for axis in self.write_axes])


@dataclass(frozen=True)
class PairGeometry:
    """One frame's pair quantities at ``RESID_PRE.L*``, ``p_c`` (design §5)."""

    dx: torch.Tensor  # Δx = x_pl − x_ref (uncentred)
    read: torch.Tensor  # R = P_V Δx
    s: float  # ‖R‖
    off_c: torch.Tensor  # C Δx − R
    u_off: torch.Tensor  # off_c/‖off_c‖
    overshoot: bool  # ‖off_c‖ < s
    dr: float | None  # Δr = ⟨Δx, w_c⟩ (k = 1), else None
    read_perp: torch.Tensor  # R_⊥ = R − P_W R
    read_perp_scaled: torch.Tensor  # R̃_⊥ = s·R_⊥/‖R_⊥‖
    perp_ratio: float  # ‖R_⊥‖/‖R‖
    dx_hat: torch.Tensor  # Δx̂_c = C Δx/‖C Δx‖


def pair_geometry(x_ref: torch.Tensor, x_pl: torch.Tensor, space: ReadSpace) -> PairGeometry:
    """Design §5's quantities for one frame, k-general. For k = 1 they equal ``ri.pair_quantities``' (a tier-A test)."""
    dx = x_pl.double().reshape(-1) - x_ref.double().reshape(-1)
    centred = centre(dx)
    read = projector(space.basis) @ centred
    s = float(torch.linalg.vector_norm(read))
    off_c = centred - read
    off_norm = float(torch.linalg.vector_norm(off_c))
    if not (math.isfinite(s) and s > 0.0 and off_norm > 0.0):
        raise ValueError("the pair has no read part or no off-read part")
    perp = read - projector(space.write_basis()) @ read
    perp_norm = float(torch.linalg.vector_norm(perp))
    perp_scaled = s * perp / perp_norm if perp_norm > 0.0 else torch.zeros_like(perp)
    dr = float(dx @ space.w_c) if space.k == 1 else None
    return PairGeometry(dx, read, s, off_c, off_c / off_norm, off_norm < s, dr, perp, perp_scaled, perp_norm / s,
                        centred / float(torch.linalg.vector_norm(centred)))


def realized_rho(edit: torch.Tensor, dr: float, *, removal: bool, w_c: torch.Tensor) -> float:
    """``ρ(e)``: the fraction of ``Δr`` an edit removes (on the ``two`` prompt) or installs (on the ``one`` prompt)."""
    moved = float(edit.double() @ w_c.double())
    return ri.ratio(-moved if removal else moved, float(dr))


def off_read_coefficient(direction: torch.Tensor, pair: PairGeometry) -> float:
    """``λ_{u,f} = ⟨u, û_off⟩`` for a unit direction ``u`` (for DX, ``√(1 − ρ²)``)."""
    return float(direction.double() @ pair.u_off)


def orient(direction: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """A centred unit direction with ``⟨u, reference⟩ > 0`` (design §5's orientation rule)."""
    vector = unit(centre(direction))
    dot = float(vector @ reference.double())
    if dot == 0.0:
        raise ValueError("the direction is orthogonal to its orientation reference")
    return vector if dot > 0.0 else -vector


def iso_direction(model_tag: str, frame_id: str, j: int, space: ReadSpace) -> torch.Tensor:
    """``v_j``: a mean-zero unit direction orthogonal to ``V``, from SHA-256 counter-mode Gaussians with 102's tag."""
    d = space.d_model
    ones = torch.full((d,), 1.0 / math.sqrt(d), dtype=torch.float64)
    tag = ISO_TAG.format(model=model_tag, frame_id=frame_id, j=int(j))
    return cr.unit(cr.project_off(cr.sha_gaussians(tag, d), (ones, *list(space.basis))))


# ---------------------------------------------------------------------------
# Each model's reads (plan § Each model's reads; review B1).

W_C_101_SHA256 = "253a4733d71243bb003c320cfe7fe0b183149294caee7bb2451c1be7c7a08bd8"  # 101's lock: rc.tensor_digest(w_c)
D_T_101_SHA256 = "ec1c0dfb8224b95a3666ece3f93b89c7d24889e1d99851f6027525215fcae81d"  # 101's lock: rc.tensor_digest(d̂_T)


@dataclass(frozen=True)
class ModelReads:
    """One model's reads: the primary read (C004's for 70M, MD-1's for 160M), the held-out read and, for 70M, the positive
    control (MD-1's 70M read)."""

    model: str
    layer: int  # L*
    read_set: tuple[str, ...]  # T, canonical labels
    primary: ReadSpace
    held_out: ReadSpace
    positive_control: ReadSpace | None
    primary_source: str  # "lock_011" or "md1"

    @property
    def k(self) -> int:
        return self.primary.k


def space_to_json(space: ReadSpace) -> dict[str, Any]:
    """A read space as float64 lists with digests (records, the lock)."""
    return {"covectors": [row.tolist() for row in space.covectors], "write_axes": [row.tolist() for row in space.write_axes],
            "covector_digests": [rc.tensor_digest(row) for row in space.covectors],
            "write_axis_digests": [rc.tensor_digest(row) for row in space.write_axes], "basis_digest": rc.tensor_digest(space.basis)}


def space_from_json(record: Mapping[str, Any]) -> ReadSpace:
    """The inverse of ``space_to_json``; refuses a record whose digests do not reproduce."""
    covectors = [torch.tensor(row, dtype=torch.float64) for row in record["covectors"]]
    axes = [torch.tensor(row, dtype=torch.float64) for row in record["write_axes"]]
    if [rc.tensor_digest(row) for row in covectors] != list(record["covector_digests"]) or \
            [rc.tensor_digest(row) for row in axes] != list(record["write_axis_digests"]):
        raise PhaseError("a read space's vectors do not reproduce their digests")
    space = ReadSpace.from_covectors(covectors, axes)
    if rc.tensor_digest(space.basis) != record["basis_digest"]:
        raise PhaseError("a read space's basis does not reproduce its digest")
    return space


def space_from_lock_011(lock_011: Mapping[str, Any]) -> ReadSpace:
    """C004's variable (70M's primary read): 011's ``w_c`` and ``d̂_T``, through ``ri.read_geometry``; both must equal
    101's lock digests (G1)."""
    geometry = ri.read_geometry(lock_011)
    if rc.tensor_digest(geometry.w_c) != W_C_101_SHA256 or rc.tensor_digest(geometry.d_T) != D_T_101_SHA256:
        raise PhaseError("011's read does not reproduce 101's locked w_c and d̂_T digests")
    return ReadSpace.from_covectors([geometry.w_c], [geometry.d_T])


def g1_space(model: Any, space: ReadSpace, layer: int, read_set: Sequence[str]) -> dict[str, float]:
    """G1 for one read space: every covector recomputed from the model's weights and its write axis within 1e-9; the
    basis orthonormal within 1e-12 (float64)."""
    worst = 0.0
    for covector, axis, label in zip(space.covectors, space.write_axes, read_set):
        head_layer, head = md1.label_parts(label)
        if head_layer != int(layer):
            raise PhaseError(f"{label} is not a head of layer {layer}")
        weights = ht.HeadWeights.from_model(model, head_layer, head)
        recomputed = md1.read_covector(weights.ln_w, weights.W_V, weights.W_O, axis)
        worst = max(worst, float((recomputed - covector).abs().max()))
    gram = space.basis @ space.basis.T
    orthonormality = float((gram - torch.eye(space.k, dtype=torch.float64)).abs().max())
    return {"weights_max_abs": worst, "orthonormality_max_abs": orthonormality,
            "passes": worst <= TOLERANCES_70M["G1_weights"] and orthonormality <= TOLERANCES_70M["G1_unit"]}


# ---------------------------------------------------------------------------
# The literal arm table (plan § The arm tables; review S7). Sites: "pre" = RESID_PRE.L*, "pre-1" = RESID_PRE.(L*−1),
# "post" = RESID_POST.L*, "pre-naive" = the naive head's own layer input, "heads" = T's results. Positions: "p_c", "p_t",
# "p_c-1". ``k1`` marks the arms of the k = 1 table that change at k > 1: dropped, or, with ``multi``, kept in that class
# (plan revision 4: MD and GRAD stay as secondary arms for §8.9's B^u); ``condition`` the arms that exist only sometimes.


@dataclass(frozen=True)
class ArmDef:
    name: str
    prompt: str  # "cue" (the cue's prompt) or "ref"
    site: str | None
    position: str | None
    edit: str
    cls: str  # "verdict", "qualifier" or "secondary"
    families: tuple[str, ...]
    k1: bool = False
    condition: str | None = None
    clamp: bool = False
    multi: str | None = None  # the class at k > 1 of a ``k1`` arm that is kept (with §8.9's family); None: dropped


def _pair(name: str, nec_edit: str, suf_edit: str, cls: str, families: tuple[str, ...], *, site: str = "pre", position: str = "p_c",
          k1: bool = False, condition: str | None = None, clamp: bool = False, multi: str | None = None) -> tuple[ArmDef, ArmDef]:
    return (ArmDef(f"NEC-{name}", "cue", site, position, nec_edit, cls, families, k1, condition, clamp, multi),
            ArmDef(f"SUF-{name}", "ref", site, position, suf_edit, cls, families, k1, condition, clamp, multi))


ARM_TABLE: tuple[ArmDef, ...] = (
    ArmDef("REF", "ref", None, None, "none", "verdict", ("references",)),
    ArmDef("PL", "cue", None, None, "none", "verdict", ("references",)),
    ArmDef("NOOP", "cue", "pre", "p_c", "identity", "verdict", ("G3",)),
    *_pair("READ", "-R", "+R", "verdict", ("R", "I", "M")),
    *_pair("OFF", "-s*u_off", "+s*u_off", "verdict", ("R", "I")),
    *_pair("PTX", "-R_tilde", "+R_tilde", "verdict", ("position",), position="p_t", clamp=True),
    ArmDef("SUF-NEG", "ref", "pre", "p_c", "-R", "verdict", ("direction", "PS", "PT")),
    ArmDef("NEC-LM50", "cue", "pre", "p_c", "-q*R:-0.5", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("NEC-L25", "cue", "pre", "p_c", "-q*R:0.25", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("NEC-L50", "cue", "pre", "p_c", "-q*R:0.5", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("NEC-L75", "cue", "pre", "p_c", "-q*R:0.75", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("SUF-LM50", "ref", "pre", "p_c", "+q*R:-0.5", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("SUF-L25", "ref", "pre", "p_c", "+q*R:0.25", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("SUF-L50", "ref", "pre", "p_c", "+q*R:0.5", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("SUF-L75", "ref", "pre", "p_c", "+q*R:0.75", "qualifier", ("PS", "PT"), k1=True),
    ArmDef("NEC-AMP", "cue", "pre", "p_c", "+R", "qualifier", ("PS", "PT"), k1=True),
    *_pair("DX", "-s*u:DX", "+s*u:DX", "qualifier", ("B", "PS", "PT")),
    *_pair("MD", "-s*u:MD", "+s*u:MD", "qualifier", ("PS", "PT"), k1=True, multi="secondary"),
    *_pair("GRAD", "-s*u:GRAD", "+s*u:GRAD", "qualifier", ("PS", "PT"), k1=True, multi="secondary"),
    *_pair("HREAD", "-R:held_out", "+R:held_out", "qualifier", ("H",)),
    *_pair("HOFF", "-s*u_off:held_out", "+s*u_off:held_out", "qualifier", ("H",)),
    *_pair("BREAD", "-R:positive_control", "+R:positive_control", "qualifier", ("PC",), condition="p70"),
    *_pair("BOFF", "-s*u_off:positive_control", "+s*u_off:positive_control", "qualifier", ("PC",), condition="p70"),
    *_pair("PT", "-R", "+R", "secondary", ("8.9",), position="p_t"),
    *_pair("ABH-PT", "-R", "+R", "secondary", ("8.9",), position="p_t", clamp=True),
    *_pair("WPT", "-P_W*R", "+P_W*R", "secondary", ("8.9",), site="post", position="p_t"),
    ArmDef("PC-SWAP-PL", "cue", "pre", "p_c", "swap", "secondary", ()),
    ArmDef("PC-SWAP-REF", "ref", "pre", "p_c", "swap", "secondary", ()),
    *_pair("PC1", "-s*u:PC1", "+s*u:PC1", "secondary", ("8.9",)),
    *_pair("LDA", "-s*u:LDA", "+s*u:LDA", "secondary", ("8.9",)),
    *_pair("IX-MD", "-ix:MD", "+ix:MD", "secondary", ("8.9",)),
    *_pair("IX-PC1", "-ix:PC1", "+ix:PC1", "secondary", ("8.9",)),
    *_pair("IX-LDA", "-ix:LDA", "+ix:LDA", "secondary", ("8.9",)),
    *_pair("IX-GRAD", "-ix:GRAD", "+ix:GRAD", "secondary", ("8.9",)),
    *_pair("DX-FP", "-fp:DX", "+fp:DX", "secondary", ("8.9",)),
    *_pair("NAT", "-nat", "+nat", "secondary", ("PS-secondary",), k1=True),
    *_pair("DORM", "-s*u:DORM", "+s*u:DORM", "secondary", ("PS-secondary",), k1=True),
    *(arm for j in range(1, K_ISO + 1) for arm in _pair(f"ISO-{j}", f"-s*u:ISO-{j}", f"+s*u:ISO-{j}", "secondary", ("PS-secondary",))),
    # Expanded per other head of L* by ``arm_schedule``: NEC/SUF-W-{label} (equal length) and NEC-WS-{label} (the swap).
    *_pair("W-{h}", "-s*u:W-{h}", "+s*u:W-{h}", "secondary", ("8.9",), condition="other-heads"),
    ArmDef("NEC-WS-{h}", "cue", "pre", "p_c", "-swap:W-{h}", "secondary", ("8.9",), condition="other-heads"),
    # Expanded per distinct naive head outside T.
    *_pair("{naive}", "-swap:{naive}", "+swap:{naive}", "secondary", ("8.9",), site="pre-naive", condition="naive"),
    ArmDef("HEAD-NEC", "cue", "heads", "p_t", "head-from:NEC-READ", "secondary", ("head-share",)),
    ArmDef("HEAD-SUF", "ref", "heads", "p_t", "head-from:SUF-READ", "secondary", ("head-share",)),
    ArmDef("HEAD-NEC-V", "cue", "heads", "p_t", "head-value:-R", "secondary", ("head-share",)),
    ArmDef("HEAD-SUF-V", "ref", "heads", "p_t", "head-value:+R", "secondary", ("head-share",)),
    *_pair("ABH", "-R", "+R", "secondary", ("other-readers",), clamp=True),
    *_pair("SITE", "-R", "+R", "secondary", ("layer-control",), site="post", condition="not-last-layer"),
    *_pair("PREV", "-R", "+R", "secondary", ("attention-gain",), position="p_c-1"),
    ArmDef("NEC-UP", "cue", "pre-1", "p_c", "-R", "secondary", ("mediation",), condition="not-first-layer"),
)
STRATUM_ARMS = ("PL", "NEC-READ", "SUF-READ", "NEC-OFF", "SUF-OFF")
NAIVE_NAMES = ("ATTN", "DLA", "TOP")


@dataclass(frozen=True)
class Arm:
    """One concrete arm of a model's schedule."""

    name: str
    cue: str  # "two", "three" or "many"
    definition: ArmDef
    head: str | None = None  # W^h's head, or the naive head's
    naive: str | None = None  # "ATTN", "DLA" or "TOP"

    @property
    def tag(self) -> str:
        return f"{self.name}@{self.cue}"

    @property
    def prompt(self) -> str:
        return "ref" if self.definition.prompt == "ref" else self.cue

    @property
    def cls(self) -> str:
        return self.definition.cls


def arm_schedule(*, model: str, k: int, layer: int, n_layers: int, n_heads: int, read_set: Sequence[str],
                 naive: Mapping[str, str | None]) -> tuple[Arm, ...]:
    """A model's runs per frame, in order: the ``two`` arms of ``ARM_TABLE`` (k-filtered: at k > 1 a ``k1`` arm is dropped,
    or kept as a ``multi``-class arm with §8.9's family; conditions resolved; W^h over the other heads of ``L*`` in
    canonical order; the naive heads de-duplicated against ``T`` and each other), then the stratum arms for ``three`` and
    ``many``."""
    others = [label for label in md1.heads_of_layer(layer, n_heads) if label not in set(read_set)]
    seen: set[str] = set(read_set)
    naive_heads: list[tuple[str, str]] = []
    for name in NAIVE_NAMES:
        label = naive.get(name)
        if label is not None and label not in seen:
            naive_heads.append((name, label))
            seen.add(label)
    arms: list[Arm] = []
    for definition in ARM_TABLE:
        if definition.k1 and k != 1:
            if definition.multi is None:
                continue
            definition = replace(definition, cls=definition.multi, families=("8.9",))
        condition = definition.condition
        if condition == "p70" and model != "p70":
            continue
        if condition == "not-last-layer" and layer >= n_layers - 1:
            continue
        if condition == "not-first-layer" and layer < 1:
            continue
        if condition == "other-heads":
            for label in others:
                arms.append(Arm(definition.name.replace("{h}", label), "two", definition, head=label))
            continue
        if condition == "naive":
            for name, label in naive_heads:
                arms.append(Arm(definition.name.replace("{naive}", name), "two", definition, head=label, naive=name))
            continue
        arms.append(Arm(definition.name, "two", definition))
    by_name = {definition.name: definition for definition in ARM_TABLE}
    for cue in ("three", "many"):  # the stratum (design §6): secondary arms, a gate failure voids that arm alone
        for name in STRATUM_ARMS:
            arms.append(Arm(name, cue, replace(by_name[name], cls="secondary", families=("stratum",))))
    tags = [arm.tag for arm in arms]
    if len(set(tags)) != len(tags):
        raise ValueError("duplicate arm tags in a schedule")
    return tuple(arms)


# ---------------------------------------------------------------------------
# Every arm's edit (plan computation 6): one function, driven by the arm table.

POSITION_NAMES = ("p_c", "p_t", "p_c-1")


@dataclass(frozen=True)
class PlainState:
    """A frame's plain captures: per prompt label (``ref``, ``two``, ``three``, ``many``), the captured slices
    (``"KEY@POS"`` → the float32 tensor as captured)."""

    frame: pm.Frame
    runs: Mapping[str, Mapping[str, torch.Tensor]]

    def position(self, name: str) -> int:
        return {"p_c": self.frame.p_c, "p_t": self.frame.p_t, "p_c-1": self.frame.p_c - 1}[name]

    def raw(self, prompt: str, key: str, position: str) -> torch.Tensor:
        return self.runs[prompt][f"{key}@{self.position(position)}"]

    def vector(self, prompt: str, key: str, position: str) -> torch.Tensor:
        return self.raw(prompt, key, position).double().reshape(-1)


@dataclass(frozen=True)
class FrozenDirections:
    """The directions frozen at calibration (design §7): unit, centred, oriented ``directions`` (MD, PC1, LDA, GRAD, NAT,
    DORM, ``W-{label}``), the other heads' centred covectors (``WS-{label}``), and the naive heads' reads
    (``ATTN``/``DLA``/``TOP`` → (layer, centred covector))."""

    directions: Mapping[str, torch.Tensor]
    covectors: Mapping[str, torch.Tensor]
    naive_reads: Mapping[str, tuple[int, torch.Tensor]]


@dataclass(frozen=True)
class EditPlan:
    """What one arm replaces, and what G2 checks: ``replacements`` maps ``(site_key, position_index)`` to the float32
    tensor of the captured shape; ``edit`` is the intended float64 change at ``site`` (``None`` for NOOP, PC-SWAP and the
    head arms), added to ``base``."""

    arm: Arm
    replacements: Mapping[tuple[str, int], torch.Tensor]
    site: tuple[str, int] | None
    base: torch.Tensor | None
    edit: torch.Tensor | None
    kind: str  # "identity", "swap", "read", "orthogonal", "along", "head"
    direction: torch.Tensor | None  # the unit direction of an "along" edit
    space_name: str  # "primary", "held_out" or "positive_control"
    clamped: tuple[str, ...] = ()


def attention_rows(state: PlainState, prompt: str, layer: int) -> torch.Tensor:
    """``[n_heads, n_keys]``: every head's attention row at ``p_t`` (``pm.PromptRun.vector``'s squeeze of the captured
    ``[1, n_heads, 1, n_keys]`` pattern)."""
    return state.raw(prompt, f"ATTN_PATTERN.L{layer}", "p_t").double().squeeze(0).squeeze(1)


def _site_key(site: str, layer: int, naive_layer: int | None = None) -> str:
    if site == "pre":
        return f"RESID_PRE.L{layer}"
    if site == "pre-1":
        return f"RESID_PRE.L{layer - 1}"
    if site == "post":
        return f"RESID_POST.L{layer}"
    if site == "pre-naive":
        if naive_layer is None:
            raise ValueError("a naive arm needs its head's layer")
        return f"RESID_PRE.L{naive_layer}"
    raise ValueError(f"no residual site {site!r}")


def _space(reads: ModelReads, name: str) -> ReadSpace:
    space = {"primary": reads.primary, "held_out": reads.held_out, "positive_control": reads.positive_control}[name]
    if space is None:
        raise ValueError(f"{reads.model} has no {name} read")
    return space


def _as_replacement(vector: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return vector.to(torch.float32).reshape(like.shape)


def footprint_length(base: torch.Tensor, direction: torch.Tensor, gamma: torch.Tensor, eps: float, target: float, sign: float) -> float | None:
    """DX-FP's length (plan § Statistics, definitions): the smallest positive ``t`` with ``‖γ ⊙ (t·u)‖/σ(x + sign·t·u) =
    target``, ``σ²`` LayerNorm's population variance plus ``eps``; ``None`` (the arm is void) without a positive root."""
    x_c = centre(base)
    u = direction.double()
    d = float(u.numel())
    g2 = float(torch.linalg.vector_norm(gamma.double() * u) ** 2)
    t2 = target * target
    a = g2 - t2 * float(u @ u) / d
    b = -2.0 * t2 * sign * float(x_c @ u) / d
    c = -t2 * (float(x_c @ x_c) / d + float(eps))
    if a == 0.0:
        roots = [-c / b] if b != 0.0 else []
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return None
        root = math.sqrt(disc)
        roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    positive = sorted(value for value in roots if value > 0.0 and math.isfinite(value))
    return positive[0] if positive else None


def arm_edit(arm: Arm, state: PlainState, reads: ModelReads, directions: FrozenDirections, *, model_tag: str,
             head_weights: Mapping[str, ht.HeadWeights] | None = None,
             dependencies: Mapping[str, Mapping[str, torch.Tensor]] | None = None, gamma_eps: tuple[torch.Tensor, float] | None = None,
             fp_target: float | None = None) -> EditPlan:
    """The replacement(s) of one arm in one frame (plan computation 6; design §6). ``head_weights`` maps each head of ``T``
    to its ``HeadWeights`` (the -V variants); ``dependencies`` maps an arm tag to its captured slices (the HEAD arms use the
    READ runs' head results); ``gamma_eps`` and ``fp_target`` serve DX-FP (the edited block's attention-LN gain and eps,
    and READ's footprint)."""
    definition = arm.definition
    edit_name = definition.edit
    prompt = arm.prompt
    other_prompt = "ref" if prompt != "ref" else arm.cue
    layer = reads.layer
    if edit_name == "none":
        return EditPlan(arm, {}, None, None, None, "identity", None, "primary")

    space_name = "primary"
    for suffix in ("held_out", "positive_control"):
        if edit_name.endswith(f":{suffix}"):
            space_name, edit_name = suffix, edit_name.rsplit(":", 1)[0]
    space = _space(reads, space_name)
    pair = pair_geometry(state.vector("ref", f"RESID_PRE.L{layer}", "p_c"), state.vector(arm.cue, f"RESID_PRE.L{layer}", "p_c"), space)
    sign = -1.0 if edit_name.startswith("-") else 1.0

    if definition.site == "heads":
        if edit_name.startswith("head-from:"):
            source = dependencies[f"{edit_name.split(':', 1)[1]}@{arm.cue}"] if dependencies else None
            if source is None:
                raise ValueError(f"{arm.tag} needs the captures of its READ run")
            replacements = {(label, state.frame.p_t): source[f"{label}@{state.frame.p_t}"] for label in reads.read_set}
            return EditPlan(arm, replacements, None, None, None, "head", None, space_name)
        if edit_name.startswith("head-value:"):
            if head_weights is None:
                raise ValueError(f"{arm.tag} needs the read heads' weights")
            e = (-1.0 if edit_name.endswith("-R") else 1.0) * pair.read
            x = state.vector(prompt, f"RESID_PRE.L{layer}", "p_c")
            rows = attention_rows(state, prompt, layer)
            replacements = {}
            for label in reads.read_set:
                weights = head_weights[label]
                _, head = md1.label_parts(label)
                attention = float(rows[head, state.frame.p_c])
                delta = attention * ((weights.normalize(x + e) - weights.normalize(x)) @ weights.W_V @ weights.W_O)
                captured = state.raw(prompt, label, "p_t")
                replacements[(label, state.frame.p_t)] = _as_replacement(captured.double().reshape(-1) + delta, captured)
            return EditPlan(arm, replacements, None, None, None, "head", None, space_name)
        raise ValueError(f"unknown head edit {edit_name!r}")

    naive_layer, naive_covector = (None, None)
    if definition.site == "pre-naive":
        naive_layer, naive_covector = directions.naive_reads[arm.naive]
    key = _site_key(definition.site, layer, naive_layer)
    position = state.position(definition.position)
    captured = state.raw(prompt, key, definition.position)
    base = captured.double().reshape(-1)

    def done(edit: torch.Tensor, kind: str, direction: torch.Tensor | None = None) -> EditPlan:
        replacements = {(key, position): _as_replacement(base + edit, captured)}
        clamped: tuple[str, ...] = ()
        if definition.clamp:
            for label in reads.read_set:
                replacements[(label, state.frame.p_t)] = state.raw(prompt, label, "p_t")
            clamped = tuple(reads.read_set)
        return EditPlan(arm, replacements, (key, position), base, edit, kind, direction, space_name, clamped)

    if edit_name == "identity":
        return EditPlan(arm, {(key, position): captured}, (key, position), base, None, "identity", None, space_name)
    if edit_name == "swap":
        other = state.raw(other_prompt, key, definition.position)
        return EditPlan(arm, {(key, position): other}, (key, position), base, other.double().reshape(-1) - base, "swap", None, space_name)
    if edit_name in ("-R", "+R"):
        return done(sign * pair.read, "read")
    if edit_name in ("-s*u_off", "+s*u_off"):
        return done(sign * pair.s * pair.u_off, "orthogonal", pair.u_off)
    if edit_name in ("-R_tilde", "+R_tilde"):
        return done(sign * pair.read_perp_scaled, "along", unit(pair.read_perp_scaled))
    if edit_name.startswith(("-q*R:", "+q*R:")):
        return done(sign * float(edit_name.split(":", 1)[1]) * pair.read, "read")
    if edit_name in ("-P_W*R", "+P_W*R"):
        projected = projector(space.write_basis()) @ pair.read
        return done(sign * projected, "along", unit(projected))
    if edit_name in ("-nat", "+nat"):
        w_nat = directions.directions["NAT"]
        return done(sign * (float(pair.dr) / float(w_nat @ space.w_c)) * w_nat, "along", w_nat)
    name = edit_name.split(":", 1)[1] if ":" in edit_name else ""
    if arm.head is not None:
        name = name.replace("{h}", arm.head)
    if arm.naive is not None:
        name = name.replace("{naive}", arm.naive)
    if edit_name.startswith(("-s*u:", "+s*u:")):
        if name == "DX":
            direction = pair.dx_hat
        elif name.startswith("ISO-"):
            direction = iso_direction(model_tag, state.frame.frame_id, int(name.split("-", 1)[1]), reads.primary)
        else:
            direction = directions.directions[name]
        kind = "orthogonal" if name.startswith("ISO-") else "along"
        return done(sign * pair.s * direction, kind, direction)
    if edit_name.startswith(("-ix:", "+ix:")):
        direction = directions.directions[name]
        return done(sign * float(centre(pair.dx) @ direction) * direction, "along", direction)
    if edit_name.startswith(("-fp:", "+fp:")):
        if gamma_eps is None or fp_target is None:
            raise ValueError(f"{arm.tag} needs the edited block's LayerNorm and READ's footprint")
        length = footprint_length(base, pair.dx_hat, gamma_eps[0], gamma_eps[1], fp_target, sign)
        if length is None:
            raise ValueError(f"{arm.tag}: no positive footprint-matched length (the arm is void)")
        return done(sign * length * pair.dx_hat, "along", pair.dx_hat)
    if edit_name.startswith(("-swap:", "+swap:")):
        if definition.site == "pre-naive":
            covector = naive_covector
            dx = state.vector(arm.cue, key, "p_c") - state.vector("ref", key, "p_c")
        else:
            covector = directions.covectors[name.replace("W-", "WS-")]
            dx = pair.dx
        coefficient = float(dx @ covector) / float(covector @ covector)
        return done(sign * coefficient * covector, "along", unit(covector))
    raise ValueError(f"unknown edit {edit_name!r}")


def g2_values_102(plan: EditPlan, after: torch.Tensor, reads: ModelReads, pair: PairGeometry | None = None,
                  reference_length: float | None = None) -> dict[str, float]:
    """G2 for one residual edit, from the captured slice after the edit (float64): the realized change against the
    intended (max-abs); the read change against the intended (``⟨·, w_c⟩`` for k = 1, ``‖P_V C·‖`` otherwise); the centred
    length; the direction (the realized change's component perpendicular to the intended one for "read", "along" and
    "swap" edits; ``‖P_V Ce‖`` for orthogonal edits) — the length and the direction relative to ``max(‖Ce‖, s)`` with
    ``s = reference_length`` (implementation review 2, S3/N1: a short swap is judged on the read's scale, and the
    direction like 101's sine); and the realized ``ρ`` (k = 1, edits at ``RESID_PRE.L*``, ``p_c``)."""
    if plan.kind in ("identity", "head") or plan.edit is None or plan.base is None:
        return {}
    space = _space(reads, plan.space_name)
    realized = after.double().reshape(-1) - plan.base
    intended = plan.edit
    out = {"edit_max_abs_error": float((realized - intended).abs().max())}
    difference = realized - intended
    if space.k == 1:
        out["read_error"] = abs(float(difference @ space.w_c))
    else:
        out["read_error"] = float(torch.linalg.vector_norm(projector(space.basis) @ centre(difference)))
    realized_c, intended_c = centre(realized), centre(intended)
    intended_norm = float(torch.linalg.vector_norm(intended_c))
    realized_norm = float(torch.linalg.vector_norm(realized_c))
    scale = max(intended_norm, float(reference_length or 0.0), 1e-12)
    out["length_error"] = abs(realized_norm - intended_norm) / scale
    if plan.kind in ("read", "along", "swap") and intended_norm > 0.0:
        unit_intended = intended_c / intended_norm
        perpendicular = realized_c - float(realized_c @ unit_intended) * unit_intended
        out["direction_error"] = float(torch.linalg.vector_norm(perpendicular)) / scale
    if plan.kind == "orthogonal":
        out["direction_error"] = float(torch.linalg.vector_norm(projector(space.basis) @ realized_c)) / scale
    if pair is not None and space.k == 1 and pair.dr is not None and plan.site is not None:
        out["rho"] = realized_rho(realized, pair.dr, removal=plan.arm.prompt != "ref", w_c=space.w_c)
    if pair is not None and space.k > 1 and plan.site is not None:
        moved = float((projector(space.basis) @ centre(realized)) @ pair.read) / (pair.s * pair.s)
        out["rho_V"] = -moved if plan.arm.prompt != "ref" else moved  # ρ_V (plan revision 4, k > 1)
    return out


# ---------------------------------------------------------------------------
# The baseline directions, frozen at calibration from D (plan computation 7; design §5). Inputs are float64 vectors at
# RESID_PRE.L*, p_c, per D frame; every output direction is centred, unit and oriented by δ_D (DORM by ŵ).

NAT_VARIANCE = 0.95


def mean_cue_change(x_ref: Sequence[torch.Tensor], x_two: Sequence[torch.Tensor]) -> torch.Tensor:
    """``δ_D``: the mean over D of ``C(x_two − x_ref)``."""
    return torch.stack([centre(two.double() - ref.double()) for ref, two in zip(x_ref, x_two)]).mean(dim=0)


def stacked_changes(x_ref: Sequence[torch.Tensor], x_cues: Mapping[str, Sequence[torch.Tensor]]) -> torch.Tensor:
    """The 108 (or ``3·n``) per-vector-centred cue changes, ``two``, ``three`` and ``many`` against ``ref``, stacked as rows
    without subtracting their mean."""
    rows = [centre(x_cues[cue][i].double() - x_ref[i].double()) for cue in ("two", "three", "many") for i in range(len(x_ref))]
    return torch.stack(rows)


def direction_md(delta: torch.Tensor) -> torch.Tensor:
    return orient(delta, delta)


def direction_pc1(changes: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """The first right-singular vector of the stacked changes, oriented by ``δ_D``."""
    _, _, vh = torch.linalg.svd(changes.double(), full_matrices=False)
    return orient(vh[0], delta)


def direction_lda(x_ref: Sequence[torch.Tensor], x_cues: Mapping[str, Sequence[torch.Tensor]], delta: torch.Tensor) -> torch.Tensor:
    """``(Σ_W + λI)⁻¹(μ_pl − μ_sg)`` with the classes the centred ``x(p_c)`` of the ``ref`` runs and of the plural runs,
    ``Σ_W`` the pooled within-class covariance and ``λ = tr(Σ_W)/d``; centred, unit, oriented by ``δ_D``."""
    singular = torch.stack([centre(x.double()) for x in x_ref])
    plural = torch.stack([centre(x.double()) for cue in ("two", "three", "many") for x in x_cues[cue]])
    mu_sg, mu_pl = singular.mean(dim=0), plural.mean(dim=0)
    scatter = (singular - mu_sg).T @ (singular - mu_sg) + (plural - mu_pl).T @ (plural - mu_pl)
    sigma_w = scatter / float(singular.shape[0] + plural.shape[0] - 2)
    d = sigma_w.shape[0]
    shrink = float(torch.trace(sigma_w)) / d
    solution = torch.linalg.solve(sigma_w + shrink * torch.eye(d, dtype=torch.float64), mu_pl - mu_sg)
    return orient(solution, delta)


def direction_grad(gradients: Sequence[torch.Tensor], delta: torch.Tensor) -> torch.Tensor:
    """GRAD: the centred mean of ``∇_x c̄`` over D's frames and both prompts, oriented by ``δ_D`` (``∇c̄`` points toward
    singular; the orientation makes it plural-ward like every baseline)."""
    return orient(torch.stack([g.double() for g in gradients]).mean(dim=0), delta)


def natural_span(changes: torch.Tensor, w_hat: torch.Tensor, share: float = NAT_VARIANCE) -> dict[str, Any]:
    """``P_nat`` (the top-k right-singular vectors reaching ``share`` of the summed squared singular values), ``ŵ_nat`` and
    the out-of-span ``u_dorm`` (oriented by ``ŵ``), with ``k`` and ``‖P_nat ŵ‖`` (design §5)."""
    _, values, vh = torch.linalg.svd(changes.double(), full_matrices=False)
    energy = (values ** 2).cumsum(dim=0) / float((values ** 2).sum())
    k = int(torch.searchsorted(energy, torch.tensor(share, dtype=energy.dtype)).item()) + 1
    basis = vh[:k]
    inside = basis.T @ (basis @ w_hat.double())
    outside = centre(w_hat.double() - inside)
    return {"k": k, "norm_inside": float(torch.linalg.vector_norm(inside)), "NAT": unit(centre(inside)),
            "DORM": orient(outside, w_hat), "basis": basis}


def head_read(weights: ht.HeadWeights, changes: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """A head's read by MD-1's recipe (design §4 (e)): its output axis ``d̂_T^h`` from its result changes at ``p_t`` over D,
    and its centred covector ``w_c^h``."""
    axis = md1.output_axis(changes)
    return axis, md1.read_covector(weights.ln_w, weights.W_V, weights.W_O, axis)


def freeze_directions(*, x_ref: Sequence[torch.Tensor], x_cues: Mapping[str, Sequence[torch.Tensor]], gradients: Sequence[torch.Tensor],
                      w_hat: torch.Tensor | None, other_heads: Mapping[str, tuple[ht.HeadWeights, Sequence[torch.Tensor]]],
                      naive_heads: Mapping[str, tuple[int, ht.HeadWeights, Sequence[torch.Tensor]]]) -> tuple[FrozenDirections, dict[str, Any]]:
    """Every direction calibration freezes for one model, with a report (cosines with ``ŵ``, NAT's ``k`` and inside
    norm). ``w_hat`` is ``None`` for k > 1 (no NAT/DORM)."""
    delta = mean_cue_change(x_ref, x_cues["two"])
    changes = stacked_changes(x_ref, x_cues)
    directions: dict[str, torch.Tensor] = {"MD": direction_md(delta), "PC1": direction_pc1(changes, delta),
                                           "LDA": direction_lda(x_ref, x_cues, delta), "GRAD": direction_grad(gradients, delta)}
    report: dict[str, Any] = {}
    if w_hat is not None:
        nat = natural_span(changes, w_hat)
        directions["NAT"], directions["DORM"] = nat["NAT"], nat["DORM"]
        report["nat_k"], report["nat_norm_inside"] = nat["k"], nat["norm_inside"]
    covectors: dict[str, torch.Tensor] = {}
    for label, (weights, head_changes) in other_heads.items():
        _, covector = head_read(weights, head_changes)
        covectors[f"WS-{label}"] = covector
        directions[f"W-{label}"] = orient(covector, delta)
    naive: dict[str, tuple[int, torch.Tensor]] = {}
    for name, (layer, weights, head_changes) in naive_heads.items():
        _, covector = head_read(weights, head_changes)
        naive[name] = (int(layer), covector)
    if w_hat is not None:
        report["cosines_with_w_hat"] = {name: float(vector @ w_hat.double()) for name, vector in directions.items()}
    report["digests"] = {name: rc.tensor_digest(vector) for name, vector in sorted(directions.items())}
    return FrozenDirections(directions, covectors, naive), report


# ---------------------------------------------------------------------------
# The freeze (plan § The freeze; design §15) and G7's token-sequence isolation. Tokenizer only.

CONFIRMATION_RELATIVE_PATH = f"{EXPERIMENT_DIR}/confirmation-v1.json"
HUMAN_CHECK_RELATIVE_PATH = f"{EXPERIMENT_DIR}/human-linguistic-check.json"
CONFIRMATION_SCHEMA_VERSION = 1
CONFIRMATION_101_FILE_SHA256 = "6da26cd7d137510bef384af3a581e857244376c0b5825f071c069ebaabc10922"  # 101's committed confirmation-v1.json (the reproduction target)
FREEZE_RULES_102 = {
    "from_101": "candidates 37–60 are 101's, rebuilt with pm._build_new_frame and checked by ri.candidate_status under ri.PRODUCTION "
                "with the running taken map over 1–60 in order, exactly as 101's freeze; their eligibility must reproduce 101's record",
    "new": "candidates 61–112 are checked the same way, the taken map continuing, frames named coordinated-adjective-102-{nn}; their text "
           "may equal no 101 candidate's text, and their adjective no 101 candidate's adjective (the taken map)",
    "flagged": "the design's flagged candidates are never selected",
    "human_check": "the committed human check covers, in one pass, every candidate that could enter C (37–60 and the unflagged of 61–112); "
                   "a candidate is selected only if it is eligible, unflagged and marked keep; the first 36 such form C",
    "shortfall": "fewer than 36 selectable frames writes nothing and stops for review",
}


class FreezeShortfall(RuntimeError):
    """Fewer selectable frames than C needs: nothing is written; the design is revised (exit 3)."""


def checkable_candidates() -> tuple[int, ...]:
    """Every candidate that could enter C, in selection order: 37–60, then the unflagged of 61–112."""
    return tuple(C_FROM_101) + tuple(number for number, _ in NEW_CANDIDATES if number not in FLAGGED)


def validate_human_check(record: Mapping[str, Any]) -> dict[int, str]:
    """The committed human check (plan § The freeze): ``experiment`` 102, a checker and a date, and one decision
    (``keep`` or ``flag``, with a reason) for exactly every checkable candidate."""
    if record.get("experiment") != EXPERIMENT or record.get("kind") != "human linguistic check":
        raise PhaseError("not Experiment 102's human linguistic check")
    if not str(record.get("checker", "")).strip() or not str(record.get("date", "")).strip():
        raise PhaseError("the human check names no checker or no date")
    decisions = record.get("decisions")
    if not isinstance(decisions, Mapping):
        raise PhaseError("the human check has no decisions")
    numbers = {int(key) for key in decisions}
    expected = set(checkable_candidates())
    if numbers != expected:
        raise PhaseError(f"the human check must cover exactly the {len(expected)} checkable candidates; missing "
                         f"{sorted(expected - numbers)}, extra {sorted(numbers - expected)}")
    texts = {**dict(enumerate(ri.FRAME_CANDIDATES, start=1)), **dict(NEW_CANDIDATES)}
    out: dict[int, str] = {}
    for key, entry in decisions.items():
        if isinstance(entry, Mapping) and "text" in entry and entry["text"] != texts[int(key)]:
            raise PhaseError(f"candidate {key}: the check's text is not the candidate's")
        decision = entry.get("decision") if isinstance(entry, Mapping) else None
        if decision not in ("keep", "flag"):
            raise PhaseError(f"candidate {key}: the decision must be keep or flag")
        if decision == "flag" and not str(entry.get("reason", "")).strip():
            raise PhaseError(f"candidate {key}: a flag needs a reason")
        out[int(key)] = decision
    return out


def select_frames(eligible: set[int] | frozenset[int], decisions: Mapping[int, str], n_frames: int = N_FRAMES) -> list[int]:
    """The first ``n_frames`` checkable candidates, in order, that are eligible and kept (never a flagged one)."""
    selected: list[int] = []
    for number in checkable_candidates():
        if number in FLAGGED:
            continue
        if number in eligible and decisions.get(number) == "keep" and len(selected) < n_frames:
            selected.append(number)
    if len(selected) < n_frames:
        raise FreezeShortfall(f"{len(selected)} selectable frames of the {n_frames} C needs")
    return selected


def _renamed(frame: pm.Frame, number: int) -> pm.Frame:
    return pm.Frame(frame.template_id, NEW_FRAME_ID_FORMAT.format(number=int(number)), frame.prefix_ids, frame.suffix_ids, dict(frame.cue_ids),
                    frame.text_template, origin=frame.origin)


def freeze_payload_102(tokenizer: Any, *, exclusions: Any, human_check: Mapping[str, Any], record_101: Mapping[str, Any],
                       n_frames: int = N_FRAMES) -> dict[str, Any]:
    """``confirmation-v1.json``'s content: 101's candidates reproduced, the new candidates checked, the human check applied,
    and the first ``n_frames`` selectable frames, in order. A shortfall raises before anything exists to write."""
    decisions = validate_human_check(human_check)
    candidate_ids_025 = frozenset(ids[0] for word in exclusions.candidate_words_025 if len(ids := pm._encode(tokenizer, " " + word)) == 1)
    taken: dict[int, int] = {}
    statuses_101: list[dict[str, Any]] = []
    frames_by_number: dict[int, pm.Frame] = {}
    for number, text in enumerate(ri.FRAME_CANDIDATES, start=1):
        entry, frame = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, candidate_ids_025, taken)
        statuses_101.append(entry)
        if entry["eligible"] and frame is not None:
            taken[int(entry["adjective_id"])] = number
            frames_by_number[number] = frame
    if statuses_101 != list(record_101["candidates"]):
        raise PhaseError("101's candidates do not reproduce 101's committed eligibility record")
    texts_101 = {entry["text"] for entry in record_101["candidates"]}
    statuses_new: list[dict[str, Any]] = []
    for number, text in NEW_CANDIDATES:
        entry, frame = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, candidate_ids_025, taken)
        entry = dict(entry, frame_id=NEW_FRAME_ID_FORMAT.format(number=number), reasons=list(entry["reasons"]))
        if text in texts_101:
            entry["reasons"].append("the text equals a 101 candidate's text")
            entry["eligible"] = False
        statuses_new.append(entry)
        if entry["eligible"] and frame is not None:
            taken[int(entry["adjective_id"])] = number
            frames_by_number[number] = _renamed(frame, number)
    eligible = {status["number"] for status in (*statuses_101, *statuses_new) if status["eligible"]}
    selected = select_frames(eligible, decisions, n_frames)
    frames = [frames_by_number[number] for number in selected]
    payload = {
        "experiment": EXPERIMENT, "schema_version": CONFIRMATION_SCHEMA_VERSION,
        "kind": "Experiment 102's confirmation frames C, frozen from the tokenizer, the text rules and the committed human check alone; "
                "no model output",
        "design": dict(DESIGN), "plan": dict(PLAN), "rules": dict(FREEZE_RULES_102), "exclusions": dict(exclusions.record),
        "candidates_101_sha256": pm.sha256_text(pm.canonical_json(statuses_101)), "candidates_new": statuses_new,
        "human_check_sha256": pm.sha256_text(pm.canonical_json(dict(human_check))),
        "flagged": sorted(FLAGGED), "selected": selected,
        "frames": [{**frame.to_dict(), "number": number} for frame, number in zip(frames, selected)],
        # the reserve: every other eligible candidate of 37–112, guarded by token sequence like C until the report
        "reserve": [{**frames_by_number[number].to_dict(), "number": number} for number in sorted(frames_by_number)
                    if number >= C_FROM_101[0] and number not in set(selected)],
        "cues": {"ref": list(REF), "cues": [list(cue) for cue in CUES]},
    }
    payload["content_sha256"] = rc.content_digest(payload)
    return payload


def _payload_frames(entries: Sequence[Mapping[str, Any]]) -> tuple[pm.Frame, ...]:
    return tuple(pm.Frame(entry["template_id"], entry["frame_id"], tuple(entry["prefix_ids"]), tuple(entry["suffix_ids"]),
                          dict(entry["cue_ids"]), entry["text_template"], origin=entry["origin"]) for entry in entries)


def reserve_from_payload(payload: Mapping[str, Any]) -> tuple[pm.Frame, ...]:
    """The reserve's frames (every other eligible candidate of 37–112), guarded like C."""
    return _payload_frames(payload.get("reserve", ()))


def frames_from_payload(payload: Mapping[str, Any], n_frames: int = N_FRAMES) -> tuple[pm.Frame, ...]:
    """C's frames from a verified confirmation payload, in order (only a test world passes another ``n_frames``)."""
    if payload.get("experiment") != EXPERIMENT or payload.get("schema_version") != CONFIRMATION_SCHEMA_VERSION:
        raise PhaseError("not an Experiment 102 confirmation file")
    if payload.get("content_sha256") != rc.content_digest(payload):
        raise PhaseError("the confirmation file's content digest does not verify")
    frames = _payload_frames(payload["frames"])
    for frame in frames:
        if frame.template_id != TEMPLATE or frame.p_t != frame.p_c + 1 or dict(frame.cue_ids) != {"sg": REF[1], "pl": PLURAL[1]}:
            raise PhaseError(f"{frame.frame_id}: the frozen frame breaks the template's structure")
    if len(frames) != int(n_frames) or len({frame.frame_id for frame in frames}) != int(n_frames):
        raise PhaseError(f"C must hold {int(n_frames)} distinct frames")
    return frames


def prompt_sequences(frames: Sequence[pm.Frame], cue_ids: Sequence[int] = (REF[1], PLURAL[1], STRATUM[0][1], STRATUM[1][1])) -> dict[tuple[int, ...], str]:
    """Every prompt of these frames with these cues, by token-id sequence (→ ``frame_id|cue``)."""
    return {frame.prompt_ids(int(cue)): f"{frame.frame_id}|{int(cue)}" for frame in frames for cue in cue_ids}


def executed_sequences(ledger_keys: Sequence[str], frames_by_id: Mapping[str, pm.Frame], *, what: str) -> set[tuple[int, ...]]:
    """The token-id sequences of a ledger's executed prompts (keys ``frame_id|word|token_id[|tag]``). A key whose frame is
    in no source fails closed (plan § The freeze, review N5)."""
    out: set[tuple[int, ...]] = set()
    for key in ledger_keys:
        parts = str(key).split("|")
        if len(parts) < 3:
            raise PhaseError(f"{what}: malformed ledger key {key!r}")
        frame = frames_by_id.get(parts[0])
        if frame is None:
            raise PhaseError(f"{what}: ledger key {key!r} names a frame in no source")
        out.add(frame.prompt_ids(int(parts[2])))
    return out


def assert_fresh(candidates: Mapping[tuple[int, ...], str], executed: set[tuple[int, ...]], *, what: str) -> None:
    """G7: no C or reserve prompt's token-id sequence was executed in the given ledger (a refusal before any ledger of
    the phase; an incident after)."""
    overlap = sorted(candidates[sequence] for sequence in candidates.keys() & executed)
    if overlap:
        raise PhaseError(f"{what}: {len(overlap)} C or reserve prompts were already executed: {overlap[:5]}")


# ---------------------------------------------------------------------------
# Measurement: the sanctioned entry points (plan § One-shot protections; computations 8–10; § The capture set). The
# guarded launchers wrap ``run_arm``, ``capture_plain``, ``run_patch`` and ``grad_at_sites`` by identity and refuse
# every other forward path.

CUE_TOKENS = {"ref": REF[1], "two": PLURAL[1], "three": STRATUM[0][1], "many": STRATUM[1][1]}
PLAIN_TAGS = ("REF", "PL")


def definition_of(name: str) -> ArmDef:
    """The table row of a concrete arm name (``NEC-W-L10.H03`` → ``NEC-W-{h}``; ``NEC-ATTN`` → ``NEC-{naive}``)."""
    by_name = {definition.name: definition for definition in ARM_TABLE}
    if name in by_name:
        return by_name[name]
    for prefix in ("NEC-WS-", "NEC-W-", "SUF-W-"):
        if name.startswith(prefix):
            md1.label_parts(name[len(prefix):])
            return by_name[f"{prefix}{{h}}"]
    for side in ("NEC", "SUF"):
        for naive in NAIVE_NAMES:
            if name == f"{side}-{naive}":
                return by_name[f"{side}-{{naive}}"]
    raise PhaseError(f"unknown arm {name!r}")


def parse_arm_tag(tag: str) -> tuple[str, str]:
    name, separator, cue = tag.partition("@")
    if not separator or cue not in ("two", "three", "many") or not name:
        raise PhaseError(f"the run tag {tag!r} is not ARM@cue")
    definition_of(name)
    return name, cue


def _check_prompt(prompt: pm.Prompt, label: str, tag: str) -> None:
    if int(prompt.cue_token_id) != CUE_TOKENS[label]:
        raise PhaseError(f"the tag {tag} needs the {label} prompt, not {prompt.key}")


def run_arm(model: Any, prompt: pm.Prompt, tag: str, *, replacements: Mapping[tuple[str, int], torch.Tensor] | None = None,
            capture_sites: Sequence[tuple[str, int]] = ()) -> pm.PromptRun:
    """The only function that runs a 102 arm: a plain run through ``pm.capture_prompt``, an edited one through
    ``pm.run_patched`` (whose landing and zero-outside-change checks raise). The tag must fit the prompt: a
    reference-prompt arm runs the ``one`` prompt, every other arm its cue's prompt (checked by token id)."""
    name, cue = parse_arm_tag(tag)
    definition = definition_of(name)
    _check_prompt(prompt, "ref" if definition.prompt == "ref" else cue, tag)
    if not replacements:
        if name not in PLAIN_TAGS:
            raise PhaseError(f"{tag} is an edited arm and needs its replacements")
        return pm.capture_prompt(model, prompt, list(dict.fromkeys(capture_sites)))
    if name in PLAIN_TAGS:
        raise PhaseError(f"{tag} is a plain run and takes no replacement")
    return pm.run_patched(model, prompt, dict(replacements), {site: pm.ReplacementSource.DIRECT for site in replacements},
                          capture_sites=list(dict.fromkeys(capture_sites)))


def run_patch(model: Any, prompt: pm.Prompt, spec: md1.PatchSpec, *, replacements: Mapping[tuple[str, int], torch.Tensor] | None = None,
              capture_sites: Sequence[tuple[str, int]] = ()) -> pm.PromptRun:
    """The only function that runs an MD-1 plain run or patch (plan § MD-1's execution): the spec's tag must parse, a
    plain run takes no replacement, and an installation runs the ``one`` prompt, a blocking the ``two`` prompt."""
    parsed = md1.parse_tag(spec.tag)
    if parsed["kind"] == "GRAD":
        raise PhaseError("a gradient pass runs through grad_at_sites")
    _check_prompt(prompt, spec.prompt, spec.tag)
    if parsed["kind"] == "PLAIN":
        if replacements:
            raise PhaseError(f"{spec.tag} is a plain run and takes no replacement")
        return pm.capture_prompt(model, prompt, list(dict.fromkeys(capture_sites)))
    if not replacements:
        raise PhaseError(f"{spec.tag} is a patch and needs its replacements")
    return pm.run_patched(model, prompt, dict(replacements), {site: pm.ReplacementSource.DIRECT for site in replacements},
                          capture_sites=list(dict.fromkeys(capture_sites)))


def grad_at_sites(model: Any, prompt: pm.Prompt, sites: Sequence[tuple[str, int]], nouns: rd.NounSet, *,
                  scorable: Sequence[int]) -> dict[str, Any]:
    """Total derivatives of ``c̄`` (the mean over the scorable nouns of ``logp[sg] − logp[pl]`` at ``p_t``, float64) with
    respect to zero-valued additive leaves ``δ`` at every site (plan computation 9; review R2-S4): one forward and one
    backward pass, outside inference mode, with ``use_attn_result``. A head site's activation is ``[1, pos, heads, d]``,
    a residual's ``[1, pos, d]``; the activation itself is not detached, so every later path is kept."""
    tokens = torch.tensor([prompt.token_ids], dtype=torch.long)
    deltas: dict[tuple[str, int], torch.Tensor] = {}
    per_hook: dict[str, list[tuple[tuple[str, int], int | None, int]]] = {}
    for key, position in sites:
        ref = pm.component_ref(key)
        hook_name = components_module.resolve_component(ref, model).hook_name
        head = ref.head if ref.kind is components_module.ComponentKind.ATTN_HEAD else None
        per_hook.setdefault(hook_name, []).append(((key, int(position)), head, int(position)))
    hooks = []
    for hook_name, entries in per_hook.items():
        def hook(activation: torch.Tensor, hook: Any = None, entries: list = entries) -> torch.Tensor:  # noqa: ARG001
            out = activation.clone()
            for site, head, position in entries:
                index = (0, position, head) if head is not None else (0, position)
                delta = torch.zeros(out[index].shape, dtype=out.dtype, requires_grad=True)
                deltas[site] = delta
                out[index] = out[index] + delta
            return out
        hooks.append((hook_name, hook))
    model.eval()
    with torch.inference_mode(False), torch.enable_grad():
        with capture_module.scoped_hook_settings(model, capture_module.InstrumentationSettings(use_attn_result=True)):
            logits = model.run_with_hooks(tokens, fwd_hooks=hooks, prepend_bos=False)
        log_probs = logits[0, prompt.p_t].double().log_softmax(dim=-1)
        values = [log_probs[nouns.nouns[i].sg_ids[0]] - log_probs[nouns.nouns[i].pl_ids[0]] for i in scorable]
        c_bar = torch.stack(values).mean()
        ordered = list(deltas)
        grads = torch.autograd.grad(c_bar, [deltas[site] for site in ordered])
    return {"c_bar": float(c_bar.detach()), "gradients": {site: grad.detach().double().reshape(-1).clone() for site, grad in zip(ordered, grads)}}


def plain_capture_sites(frame: pm.Frame, *, n_layers: int, n_heads: int, layer: int | None, all_patterns: bool = False) -> list[tuple[str, int]]:
    """A plain run's captures (plan § The capture set): every layer's input at ``p_c`` and ``p_t``, the last layer's
    output at ``p_t``, every head's result at ``p_t``; with ``layer`` (``L*``) its input at every position ``0…p_t``, its
    output at ``p_c`` and ``p_t``, its heads and MLP at ``p_c`` and ``p_t``, and its attention at ``p_t``; with
    ``all_patterns`` every layer's attention at ``p_t`` (MD-1's round 0)."""
    p_c, p_t = frame.p_c, frame.p_t
    sites: list[tuple[str, int]] = []
    for l in range(int(n_layers)):
        sites += [(f"RESID_PRE.L{l}", p_c), (f"RESID_PRE.L{l}", p_t)]
        sites += [(md1.head_label(l, h), p_t) for h in range(int(n_heads))]
        if all_patterns:
            sites.append((f"ATTN_PATTERN.L{l}", p_t))
    sites.append((f"RESID_POST.L{int(n_layers) - 1}", p_t))
    if layer is not None:
        sites += [(f"RESID_PRE.L{layer}", k) for k in range(p_t + 1)]
        sites += [(f"RESID_POST.L{layer}", p_c), (f"RESID_POST.L{layer}", p_t), (f"ATTN_PATTERN.L{layer}", p_t)]
        sites += [(md1.head_label(layer, h), p) for h in range(int(n_heads)) for p in (p_c, p_t)]
        sites += [(f"L{layer:02d}.MLP", p_c), (f"L{layer:02d}.MLP", p_t)]
        if p_c - 1 >= 0:
            sites.append((f"RESID_PRE.L{layer}", p_c - 1))
    return list(dict.fromkeys(sites))


def arm_capture_sites(plan: EditPlan, frame: pm.Frame, *, layer: int, n_layers: int, n_heads: int,
                      read_set: Sequence[str]) -> list[tuple[str, int]]:
    """An arm's captures, derived from its edit (plan § The capture set): the edited site (the landing), and for G3 the
    block that follows the edit at that position; ``L*``'s inputs at ``p_c`` and ``p_t``, ``T``'s results and ``L*``'s
    attention at ``p_t`` (the manipulation check)."""
    p_c, p_t = frame.p_c, frame.p_t
    sites: list[tuple[str, int]] = [(f"RESID_PRE.L{layer}", p_c), (f"RESID_PRE.L{layer}", p_t), (f"ATTN_PATTERN.L{layer}", p_t)]
    sites += [(label, p_t) for label in read_set]
    if plan.site is not None:
        key, position = plan.site
        sites.append((key, position))
        block = int(key.rsplit("L", 1)[1]) if key.startswith("RESID_PRE.") else int(key.rsplit("L", 1)[1]) + 1
        if block < int(n_layers):
            sites += [(f"RESID_POST.L{block}", position), (f"L{block:02d}.MLP", position)]
            sites += [(md1.head_label(block, h), position) for h in range(int(n_heads))]
            if key.startswith("RESID_POST."):
                sites.append((f"RESID_PRE.L{block}", position))
    return list(dict.fromkeys(sites))


def g3_value(run: pm.PromptRun, plan: EditPlan, weights: pm.Weights, *, n_heads: int) -> float | None:
    """G3's pass-through at the block that follows an edit: ``RESID_POST.l(p) = x′ + Σ_h L{l}.H{h}(p) + b_O[l] +
    L{l}.MLP(p)`` (max-abs); ``None`` when no block follows (an edit of the last layer's output)."""
    if plan.site is None:
        return None
    key, position = plan.site
    block = int(key.rsplit("L", 1)[1]) if key.startswith("RESID_PRE.") else int(key.rsplit("L", 1)[1]) + 1
    if f"RESID_POST.L{block}@{position}" not in run.slices:
        return None
    x_prime = run.slice((f"RESID_PRE.L{block}", position) if key.startswith("RESID_POST.") else (key, position)).double().reshape(-1)
    total = x_prime + weights.attn_b_O[block].double().reshape(-1) + run.slice((f"L{block:02d}.MLP", position)).double().reshape(-1)
    for h in range(int(n_heads)):
        total = total + run.slice((md1.head_label(block, h), position)).double().reshape(-1)
    return float((run.slice((f"RESID_POST.L{block}", position)).double().reshape(-1) - total).abs().max())


def run_record(run: pm.PromptRun, nouns: rd.NounSet, scorable: Sequence[int], plain_log_probs: torch.Tensor | None) -> dict[str, Any]:
    """Per-run records (plan computation 10): the scorable nouns' contrasts (float64), ``KL(P_plain ‖ P_arm)`` against the
    arm's own plain run, the change in the scorable noun forms' total probability, and the logits' digest."""
    contrasts = nouns.contrasts(run.logits)[list(scorable)]
    log_probs = run.logits.double().log_softmax(dim=-1)
    forms = sorted({nouns.nouns[i].sg_ids[0] for i in scorable} | {nouns.nouns[i].pl_ids[0] for i in scorable})
    record: dict[str, Any] = {"contrasts": contrasts, "contrast_mean": float(contrasts.mean()), "logits_digest": rc.tensor_digest(run.logits.double()),
                              "noun_mass": float(log_probs[forms].exp().sum())}
    if plain_log_probs is not None:
        record["kl_from_plain"] = float((plain_log_probs.exp() * (plain_log_probs - log_probs)).sum())
        record["noun_mass_change"] = record["noun_mass"] - float(plain_log_probs[forms].exp().sum())
    return record


# ---------------------------------------------------------------------------
# Fractions, ladders and calibration's frozen quantities (plan computations 11–12; design §7, §8.3–§8.4).

REMOVAL_RUNGS = (("NEC-AMP", -1.0), ("NEC-LM50", -0.5), (None, 0.0), ("NEC-L25", 0.25), ("NEC-L50", 0.5), ("NEC-L75", 0.75), ("NEC-READ", 1.0))
INSTALL_RUNGS = (("SUF-NEG", -1.0), ("SUF-LM50", -0.5), (None, 0.0), ("SUF-L25", 0.25), ("SUF-L50", 0.5), ("SUF-L75", 0.75), ("SUF-READ", 1.0))
PT_ARMS = ("NEC-READ", "SUF-READ", "NEC-DX", "SUF-DX", "NEC-MD", "SUF-MD", "NEC-GRAD", "SUF-GRAD")


def fraction(arm_shift: float, full_shift: float) -> float:
    """``F(arm) = Δc(arm)/Δc_full`` with IEEE semantics."""
    return ri.ratio(float(arm_shift), float(full_shift))


def ladder(fractions: Mapping[str, float], *, removal: bool) -> tuple[tuple[float, float], ...]:
    """A frame's dose–response: ``(ρ, F)`` on {−1, −0.5, 0, 0.25, 0.5, 0.75, 1} (removal: ``F(ρ=0) = 1``; installation:
    ``F(ρ=0) = 0``)."""
    rungs = REMOVAL_RUNGS if removal else INSTALL_RUNGS
    return tuple((rho, (1.0 if removal else 0.0) if name is None else float(fractions[name])) for name, rho in rungs)


RHO_SLACK = 1e-9  # a planned ρ within this of a ladder end is that end (implementation review 2, S1: READ's ρ is 1 + 2e-16)


def interpolate(points: Sequence[tuple[float, float]], rho: float) -> float:
    """Linear interpolation of a ladder at ``ρ``; ``nan`` beyond [−1, 1] (with ``RHO_SLACK``) or at a non-finite rung."""
    rho = float(rho)
    if not math.isfinite(rho):
        return math.nan
    low, high = points[0][0], points[-1][0]
    if low - RHO_SLACK <= rho < low:
        rho = low
    elif high < rho <= high + RHO_SLACK:
        rho = high
    if rho < low or rho > high:
        return math.nan
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= rho <= x1:
            if not (math.isfinite(y0) and math.isfinite(y1)):
                return math.nan
            return y0 if x1 == x0 else y0 + (y1 - y0) * (rho - x0) / (x1 - x0)
    return math.nan


def leave_one_rung_out_error(points: Sequence[tuple[float, float]]) -> float:
    """``|F(0.5) − interpolation of {0, 0.25, 0.75, 1} at 0.5|`` = ``|F(0.5) − (F(0.25) + F(0.75))/2|``."""
    by = dict(points)
    return abs(by[0.5] - 0.5 * (by[0.25] + by[0.75]))


def nearest_rank_value(values: Sequence[float], percentile: int = 90) -> float:
    """The nearest-rank percentile of the finite values (the kept count sets the rank)."""
    kept = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not kept:
        return math.nan
    return kept[ri.nearest_rank(len(kept), percentile) - 1]


def ps_margins(removal_ladders: Sequence[Sequence[tuple[float, float]]], install_ladders: Sequence[Sequence[tuple[float, float]]]) -> dict[str, Any]:
    """PS's fixed margins from D's non-weak frames: ``ε = max(0.05, e₉₀/4)`` per side; uninformative when ``e₉₀/4 > 0.10``."""
    out: dict[str, Any] = {}
    for side, ladders in (("rem", removal_ladders), ("ins", install_ladders)):
        e90 = nearest_rank_value([leave_one_rung_out_error(points) for points in ladders])
        quarter = e90 / EPSILON_DIVISOR
        out[f"e90_{side}"] = e90
        out[f"epsilon_{side}"] = max(EPSILON_FLOOR, quarter) if math.isfinite(quarter) else math.nan
        out[f"informative_{side}"] = math.isfinite(quarter) and quarter <= EPSILON_CAP
    out["informative"] = out["informative_rem"] and out["informative_ins"]
    return out


def pooled_ladder(ladders: Sequence[Sequence[tuple[float, float]]]) -> tuple[tuple[float, float], ...]:
    """PT's pooled dose–response: the median over D's non-weak frames at each rung."""
    rungs = [rho for rho, _ in ladders[0]]
    return tuple((rho, ri.median([dict(points)[rho] for points in ladders])) for rho in rungs)


def spread_tolerance(ladders: Sequence[Sequence[tuple[float, float]]], rho: float) -> float:
    """``τ(ρ)``: the nearest-rank 90th percentile over D's non-weak frames of ``|ladder_f(ρ) − pooled_{−f}(ρ)|``, floor
    0.02 (design §7; the predicted arms' own errors never enter it)."""
    errors = []
    for index, points in enumerate(ladders):
        others = [other for j, other in enumerate(ladders) if j != index]
        errors.append(abs(interpolate(points, rho) - interpolate(pooled_ladder(others), rho)))
    return max(TAU_FLOOR, nearest_rank_value(errors))


@dataclass(frozen=True)
class Calibration:
    """One model's frozen calibration quantities (design §7)."""

    removal_ladders: tuple[tuple[tuple[float, float], ...], ...]  # D's non-weak frames, in D order
    install_ladders: tuple[tuple[tuple[float, float], ...], ...]
    margins: Mapping[str, Any]
    off_median_rem: float  # median of F(NEC-OFF) − 1
    off_median_ins: float  # median of F(SUF-OFF)
    weak_frames: tuple[str, ...]

    def pooled(self, removal: bool) -> tuple[tuple[float, float], ...]:
        return pooled_ladder(self.removal_ladders if removal else self.install_ladders)

    def tau(self, rho: float, removal: bool) -> float:
        return spread_tolerance(self.removal_ladders if removal else self.install_ladders, rho)

    def to_json(self) -> dict[str, Any]:
        return {"removal_ladders": [list(map(list, points)) for points in self.removal_ladders],
                "install_ladders": [list(map(list, points)) for points in self.install_ladders], "margins": dict(self.margins),
                "off_median_rem": self.off_median_rem, "off_median_ins": self.off_median_ins, "weak_frames": list(self.weak_frames)}


def calibrate_model(fractions_by_frame: Mapping[str, Mapping[str, float]], full_by_frame: Mapping[str, float], frames: Sequence[str]) -> Calibration:
    """Calibration's frozen quantities for one model (k = 1) from D's per-frame fractions; weak frames are excluded, with
    their count (plan § Statistics)."""
    kept = [frame for frame in frames if not md1.weak(full_by_frame[frame])]
    removal = tuple(ladder(fractions_by_frame[frame], removal=True) for frame in kept)
    install = tuple(ladder(fractions_by_frame[frame], removal=False) for frame in kept)
    off_rem = ri.median([fractions_by_frame[frame]["NEC-OFF"] - 1.0 for frame in kept])
    off_ins = ri.median([fractions_by_frame[frame]["SUF-OFF"] for frame in kept])
    weak = tuple(frame for frame in frames if md1.weak(full_by_frame[frame]))
    return Calibration(removal, install, ps_margins(removal, install), float(off_rem), float(off_ins), weak)


def calibration_triggers(*, overshoot_frames: int, fractions_by_frame: Mapping[str, Mapping[str, float]], gate_failures: Sequence[str],
                         gradient_gaps: Sequence[float]) -> list[str]:
    """Design §7's revision triggers for one model, plus gate GG (plan § Phases): a gate failure; overshoot in more than 6
    of 36 D frames; a non-finite fraction; a gradient gap above 1e-3."""
    triggers = [f"gate:{name}" for name in gate_failures]
    if overshoot_frames > 6:
        triggers.append(f"overshoot:{overshoot_frames}")
    for frame, values in fractions_by_frame.items():
        bad = sorted(name for name, value in values.items() if not math.isfinite(float(value)))
        if bad:
            triggers.append(f"nonfinite:{frame}:{bad[0]}")
    if any(abs(float(gap)) > 1e-3 for gap in gradient_gaps):
        triggers.append("gate:GG")
    return triggers


def pt_prediction(calibration: Calibration, *, arm: str, rho: float, lam: float) -> dict[str, float]:
    """PT's prediction of one arm in one fresh frame (design §8.4): the pooled curve at ``ρ`` plus ``λ`` times D's median
    OFF effect; and its tolerance ``τ(ρ)`` (uninformative above 0.20)."""
    removal = arm.startswith("NEC-")
    predicted = interpolate(calibration.pooled(removal), rho) + lam * (calibration.off_median_rem if removal else calibration.off_median_ins)
    tau = calibration.tau(rho, removal)
    return {"rho": float(rho), "lambda": float(lam), "prediction": predicted, "tau": tau,
            "informative": math.isfinite(tau) and tau <= TAU_CAP}  # from τ alone (design §7); a non-finite prediction disagrees


def ps_prediction(fractions: Mapping[str, float], *, arm: str, rho: float, lam: float) -> float:
    """PS's prediction of one arm in its own frame (design §8.3): the frame's own ladder at ``ρ`` plus ``λ`` times the
    frame's own OFF effect."""
    removal = arm.startswith("NEC-")
    own_off = (float(fractions["NEC-OFF"]) - 1.0) if removal else float(fractions["SUF-OFF"])
    return interpolate(ladder(fractions, removal=removal), rho) + lam * own_off


# ---------------------------------------------------------------------------
# Statistics, gatekeeping, labels and the verdict (plan § Statistics; design §8).

INF = math.inf
WORST = {"N": -INF, "S": -INF, "Z": -INF, "A_neg": -INF, "B": -INF, "H": -INF, "NI_rem": INF, "NI_ins": INF, "F_rem": INF, "F_ins": -INF}
FAMILY_FLOORS = {"R": FLOOR_RI, "I": FLOOR_RI, "position": FLOOR_POSITION, "direction": None, "B": FLOOR_B, "H": FLOOR_H}
FAMILY_STATISTIC = {"R": "N", "I": "S", "position": "Z", "direction": "A_neg", "B": "B", "H": "H"}
QUALIFIER_FAMILIES = {"NEC-LM50": ("PS", "PT"), "NEC-L25": ("PS", "PT"), "NEC-L50": ("PS", "PT"), "NEC-L75": ("PS", "PT"),
                      "SUF-LM50": ("PS", "PT"), "SUF-L25": ("PS", "PT"), "SUF-L50": ("PS", "PT"), "SUF-L75": ("PS", "PT"),
                      "NEC-AMP": ("PS", "PT"), "NEC-DX": ("B", "PS", "PT"), "SUF-DX": ("B", "PS", "PT"), "NEC-MD": ("PS", "PT"),
                      "SUF-MD": ("PS", "PT"), "NEC-GRAD": ("PS", "PT"), "SUF-GRAD": ("PS", "PT"), "NEC-HREAD": ("H",), "SUF-HREAD": ("H",),
                      "NEC-HOFF": ("H",), "SUF-HOFF": ("H",), "NEC-BREAD": ("PC",), "SUF-BREAD": ("PC",), "NEC-BOFF": ("PC",),
                      "SUF-BOFF": ("PC",)}
SCOPE_STRING = ("MD-1 v{version}; coordinated one/two noun-number agreement; one template; Pythia-70M-deduped → Pythia-160M-deduped; "
                "the read-discovery recipe, not the decompiled programs")


def nan_min(*values: float) -> float:
    """``min`` that propagates NaN (Python's ``min`` drops a NaN in second place; implementation review 2, N4)."""
    floats = [float(value) for value in values]
    return math.nan if any(math.isnan(value) for value in floats) else min(floats)


def frame_values(fractions: Mapping[str, float], a_neg: float, *, weak: bool) -> dict[str, float]:
    """One frame's statistics for the cue ``two`` (design §8.2); a weak frame takes ``WORST`` everywhere; a void arm's
    NaN propagates (its family is voided by class)."""
    if weak:
        return dict(WORST)
    f = fractions
    f_rem, f_ins = float(f["NEC-READ"]), float(f["SUF-READ"])
    out = {"F_rem": f_rem, "F_ins": f_ins, "N": f["NEC-OFF"] - f_rem, "S": f_ins - f["SUF-OFF"], "A_neg": float(a_neg)}
    if "NEC-PTX" in f:
        out["Z"] = nan_min((1.0 - f_rem) - 2.0 * (1.0 - f["NEC-PTX"]), f_ins - 2.0 * f["SUF-PTX"])
    if "NEC-DX" in f:
        out["B"] = nan_min(f["NEC-DX"] - f_rem, f_ins - f["SUF-DX"])
    if "NEC-HREAD" in f:
        out["H"] = nan_min(f["NEC-HOFF"] - f["NEC-HREAD"], f["SUF-HREAD"] - f["SUF-HOFF"])
        out["NI_rem"], out["NI_ins"] = f["NEC-HREAD"] - f_rem, f_ins - f["SUF-HREAD"]
    return {name: float(value) for name, value in out.items()}


def count_positive(values: Sequence[float]) -> int:
    """Strict: ties and weak frames fail."""
    return sum(1 for value in values if float(value) > 0.0)


def family_summary(name: str, values: Sequence[float]) -> dict[str, Any]:
    statistic = [float(value) for value in values]
    count = count_positive(statistic)
    return {"family": name, "count": count, "n": len(statistic), "p_value": ri.binomial_tail(len(statistic), count),
            "median": ri.median(statistic), "floor": FAMILY_FLOORS[name]}


def holm_stage(summaries: Sequence[Mapping[str, Any]], *, extra: Mapping[str, bool] | None = None) -> dict[str, bool]:
    """One Holm stage at 0.025 over the families present (by rank); a family passes if Holm rejects its count and its floor
    (and, for H, non-inferiority, passed in ``extra``) holds."""
    if not summaries:
        return {}
    decisions = ri.holm_decisions({summary["family"]: summary["p_value"] for summary in summaries}, HOLM_ALPHA)
    out = {}
    for summary in summaries:
        floor = summary["floor"]
        floor_ok = floor is None or (summary["median"] is not None and summary["median"] >= floor)
        out[summary["family"]] = bool(decisions[summary["family"]] and floor_ok and (extra or {}).get(summary["family"], True))
    return out


def noninferiority(values: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """H's non-inferiority (design §8.2): ``F(NEC-HREAD) − F_rem ≤ 0.10`` and ``F_ins − F(SUF-HREAD) ≤ 0.10`` in at least
    26 of 36 frames, with both median differences ≤ 0.10 (weak frames at +∞)."""
    both = sum(1 for value in values if value["NI_rem"] <= H_NONINFERIORITY and value["NI_ins"] <= H_NONINFERIORITY)
    medians = (ri.median([value["NI_rem"] for value in values]), ri.median([value["NI_ins"] for value in values]))
    passes = both >= H_NI_COUNT and all(m is not None and m <= H_NONINFERIORITY for m in medians)
    return {"frames": both, "median_rem": medians[0], "median_ins": medians[1], "passes": passes}


def magnitude(values: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """M: median ``F_rem ≤ 0.5`` and median ``F_ins ≥ 0.5`` (weak frames at their worst)."""
    rem, ins = ri.median([value["F_rem"] for value in values]), ri.median([value["F_ins"] for value in values])
    return {"median_F_rem": rem, "median_F_ins": ins, "passes": rem is not None and ins is not None and rem <= MAGNITUDE and ins >= MAGNITUDE}


def projection_sufficiency(per_frame: Sequence[Mapping[str, Any]], margins: Mapping[str, Any]) -> dict[str, Any]:
    """PS (design §8.3): per frame and edit ``u ∈ {DX, MD, GRAD}``, ``deviation_rem``/``deviation_ins`` (``F − F̂``; ``None``
    for a frame that cannot be evaluated). A frame agrees if both are within ``ε``; PS passes if, for each ``u``, at least
    27 frames agree and each side's signed median, with non-evaluable frames entered once as +∞ and once as −∞, lies
    within ±0.05."""
    if not margins.get("informative", False):
        return {"label": "PROJECTION_SUFFICIENCY_NOT_EVALUABLE"}
    results = {}
    for u in ("DX", "MD", "GRAD"):
        rows = [frame[u] for frame in per_frame]
        agree = sum(1 for row in rows if row["deviation_rem"] is not None and row["deviation_ins"] is not None
                    and abs(row["deviation_rem"]) <= margins["epsilon_rem"] and abs(row["deviation_ins"]) <= margins["epsilon_ins"])
        signed_ok = True
        signed = {}
        for side in ("rem", "ins"):
            for fill in (INF, -INF):
                values = [fill if row[f"deviation_{side}"] is None else float(row[f"deviation_{side}"]) for row in rows]
                middle = ri.median(values)
                signed[f"{side}_{'plus' if fill > 0 else 'minus'}"] = middle
                signed_ok = signed_ok and middle is not None and math.isfinite(middle) and abs(middle) <= PS_BAND
        results[u] = {"agree": agree, "signed_medians": signed, "passes": agree >= PS_COUNT and signed_ok}
    passes = all(result["passes"] for result in results.values())
    return {"label": "PROJECTION_SUFFICIENT" if passes else "PROJECTION_SUFFICIENCY_NOT_SUPPORTED", "edits": results}


def frames_within_spread(table: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """PT (design §8.4): per predicted arm, the frames whose measured ``F`` lies within ``τ`` of the committed
    prediction; passes if every informative arm has at least 27; not evaluable if more than half the arms are
    uninformative (``table[arm]`` lists per frame ``measured``, ``prediction``, ``tau``, ``informative``)."""
    informative = {arm: rows for arm, rows in table.items() if all(row["informative"] for row in rows)}
    if len(informative) * 2 < len(table):
        return {"label": "PT_NOT_EVALUABLE", "informative_arms": sorted(informative)}
    counts = {arm: sum(1 for row in rows if row["measured"] is not None and math.isfinite(row["measured"])
                       and abs(row["measured"] - row["prediction"]) <= row["tau"]) for arm, rows in informative.items()}
    passes = all(count >= PT_COUNT for count in counts.values())
    return {"label": "FRAMES_WITHIN_SPREAD" if passes else "FRAMES_NOT_WITHIN_SPREAD", "counts": counts, "informative_arms": sorted(informative)}


def voided_families(voided_arms: Sequence[str]) -> set[str]:
    """The qualifiers a set of voided qualifier arms make ``NOT_EVALUABLE`` (per arm, for every frame: O1)."""
    out: set[str] = set()
    for name in voided_arms:
        out.update(QUALIFIER_FAMILIES.get(name.split("@", 1)[0], ()))
    return out


def model_label(*, model: str, values: Sequence[Mapping[str, float]], precondition_count: int, verdict_voided: bool,
                voided_qualifiers: set[str], k: int, position_evaluable: bool, ps: Mapping[str, Any] | None,
                pt: Mapping[str, Any] | None, per_item: str, collinear: bool, near_redundant: bool,
                pc: str | None = None, precondition: int = PRECONDITION) -> dict[str, Any]:
    """One model's compound label (design §8.6) with both gatekeeping orders (plan § Statistics): 160M serial; 70M
    stage 1 then one Holm stage over position, direction, B and H."""
    components: dict[str, Any] = {"MAGNITUDE": "NOT_REACHED", "POSITION": "NOT_REACHED", "DIRECTION": "NOT_REACHED", "B": "NOT_REACHED",
                                  "H": "NOT_REACHED", "PS": "NOT_REACHED", "PT": "NOT_REACHED", "PER_ITEM": per_item}
    detail: dict[str, Any] = {}
    if verdict_voided:
        return {"PRIMARY": "NOT_INTERPRETABLE", **components, **({"PC": pc} if pc else {}), "detail": detail}
    if precondition_count < int(precondition):
        return {"PRIMARY": "BEHAVIOR_PRECONDITION_NOT_MET", **components, "PER_ITEM": "NOT_EVALUABLE", **({"PC": pc} if pc else {}), "detail": detail}
    summary = {name: family_summary(name, [value[FAMILY_STATISTIC[name]] for value in values]) for name in ("R", "I")}
    stage1 = holm_stage([summary["R"], summary["I"]])
    detail["stage1"] = {"summaries": summary, "decisions": stage1}
    primary = {(True, True): "READ_EFFECTS_ESTABLISHED", (True, False): "READ_REMOVAL_ONLY", (False, True): "READ_INSTALLATION_ONLY",
               (False, False): "READ_EFFECTS_NOT_ESTABLISHED"}[(stage1["R"], stage1["I"])]
    out = {"PRIMARY": primary}
    if primary != "READ_EFFECTS_ESTABLISHED":
        return {**out, **components, **({"PC": pc} if pc else {}), "detail": detail}
    m = magnitude(values)
    components["MAGNITUDE"] = "READ_CARRIES_HALF_OR_MORE" if m["passes"] else "READ_PARTIAL"
    detail["magnitude"] = m
    summaries = {name: family_summary(name, [value[FAMILY_STATISTIC[name]] for value in values]) for name in ("position", "direction")}
    ni = None
    if "H" not in voided_qualifiers:
        summaries["H"] = family_summary("H", [value["H"] for value in values])
        ni = noninferiority(values)
    if "B" not in voided_qualifiers:
        summaries["B"] = family_summary("B", [value["B"] for value in values])
    gate_families = ["direction"] + (["position"] if position_evaluable else [])
    qualifier_families = [name for name in ("B", "H") if name in summaries]
    extra = {"H": bool(ni and ni["passes"])}
    if model == "p160":
        stage2 = holm_stage([summaries[name] for name in gate_families])
        if not position_evaluable:
            stage2["position"] = True  # counts as passed for gatekeeping only (design §8.2)
        reached3 = all(stage2.values())
        stage3 = holm_stage([summaries[name] for name in qualifier_families], extra=extra) if reached3 else {}
    else:
        stage2 = holm_stage([summaries[name] for name in gate_families + qualifier_families], extra=extra)
        reached3 = True
        stage3 = {name: stage2.pop(name) for name in qualifier_families}
    detail["stage2"], detail["stage3"], detail["noninferiority"] = stage2, stage3, ni
    components["POSITION"] = ("NOT_EVALUABLE_AS_SITE_TEST" if not position_evaluable
                              else "POSITION_SPECIFIC" if stage2.get("position") else "POSITION_SPECIFICITY_NOT_ESTABLISHED")
    components["DIRECTION"] = "REVERSAL_DIRECTIONAL" if stage2.get("direction") else "REVERSAL_NOT_ESTABLISHED"
    suffix = "_NEAR_REDUNDANT" if near_redundant else ""
    for name, positive, negative in (("B", "PER_LENGTH_ADVANTAGE", "NO_ADVANTAGE"), ("H", "HELD_OUT_AXIS_NONINFERIOR", "HELD_OUT_AXIS_NOT_ESTABLISHED")):
        if name in voided_qualifiers:
            components[name] = "NOT_EVALUABLE"
        elif not reached3:
            components[name] = "NOT_REACHED"
        elif stage3.get(name):
            components[name] = positive + (suffix if name == "H" else "")
        else:
            components[name] = ("NO_ADVANTAGE_COLLINEAR" if name == "B" and collinear else negative + (suffix if name == "H" else ""))
    if k != 1:
        components["PS"] = components["PT"] = "NOT_TESTED_MULTI_HEAD"
    else:
        components["PS"] = "PROJECTION_SUFFICIENCY_NOT_EVALUABLE" if ("PS" in voided_qualifiers or ps is None) else ps["label"]
        components["PT"] = "PT_NOT_EVALUABLE" if ("PT" in voided_qualifiers or pt is None) else pt["label"]
    return {**out, **components, **({"PC": pc} if pc else {}), "detail": detail}


def verdict_160m(label: Mapping[str, Any] | None, *, discovery_stop: str | None, behavior_absent: bool, incident: bool,
                 pc: str | None, version: str = md1.VERSION, calibration_stop: str | None = None) -> dict[str, Any]:
    """The 160M verdict (design §8.6), always with the scope string; a failed or unevaluable 70M PC is appended to every
    verdict that involves a read, never to a stop. A calibration stop (plan revision 4, O8) is
    ``CALIBRATION_STOPPED_160M_<trigger>``."""
    scope = SCOPE_STRING.format(version=version.split(" ")[-1].lstrip("v"))
    if incident:
        return {"verdict": "NOT_INTERPRETABLE", "scope": scope}
    if behavior_absent:
        return {"verdict": "BEHAVIOR_ABSENT_160M", "scope": scope}
    if discovery_stop is not None:
        return {"verdict": f"MD1_DISCOVERY_STOPPED_{discovery_stop.replace('CONSUMPTION_', '').replace('DISCOVERY_', '')}", "scope": scope,
                "answers": "H1 is answered negatively for MD-1 as frozen"}
    if calibration_stop is not None:
        return {"verdict": f"CALIBRATION_STOPPED_160M_{calibration_stop}", "scope": scope,
                "answers": "the read could not be calibrated on D; nothing about MD-1's read on C"}
    assert label is not None
    primary = label["PRIMARY"]
    if primary == "NOT_INTERPRETABLE":
        verdict = "NOT_INTERPRETABLE"
    elif primary == "BEHAVIOR_PRECONDITION_NOT_MET":
        verdict = "BEHAVIOR_PRECONDITION_NOT_MET_ON_C"
    elif primary != "READ_EFFECTS_ESTABLISHED":
        verdict = "MD1_READ_EFFECTS_NOT_ESTABLISHED_160M" + {"READ_REMOVAL_ONLY": "_REMOVAL_ONLY", "READ_INSTALLATION_ONLY": "_INSTALLATION_ONLY"}.get(primary, "")
    elif label["MAGNITUDE"] != "READ_CARRIES_HALF_OR_MORE":
        verdict = "MD1_READ_PARTIAL_160M"
    elif label["DIRECTION"] != "REVERSAL_DIRECTIONAL" or label["POSITION"] == "POSITION_SPECIFICITY_NOT_ESTABLISHED":
        failing = [name for name, bad in (("POSITION", label["POSITION"] == "POSITION_SPECIFICITY_NOT_ESTABLISHED"),
                                          ("DIRECTION", label["DIRECTION"] != "REVERSAL_DIRECTIONAL")) if bad]
        out = {"verdict": "MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M", "failing": failing, "scope": scope}
        if pc and pc != "PC_PASSED":
            out["appended"] = "METHOD_POSITIVE_CONTROL_FAILED" if pc == "PC_FAILED" else "METHOD_POSITIVE_CONTROL_NOT_EVALUABLE"
        return out
    elif label["POSITION"] == "NOT_EVALUABLE_AS_SITE_TEST":
        verdict = "MD1_READ_TRANSFERS_TO_160M_POSITION_UNTESTED"
    else:
        verdict = "MD1_READ_TRANSFERS_TO_160M"
    out = {"verdict": verdict, "scope": scope}
    if pc and pc != "PC_PASSED" and verdict not in ("NOT_INTERPRETABLE", "BEHAVIOR_PRECONDITION_NOT_MET_ON_C"):
        out["appended"] = "METHOD_POSITIVE_CONTROL_FAILED" if pc == "PC_FAILED" else "METHOD_POSITIVE_CONTROL_NOT_EVALUABLE"
    return out


def positive_control(values: Sequence[Mapping[str, float]], *, voided: bool, precondition_met: bool) -> str:
    """PC (design §8.5): MD-1's 70M read scored by stage 1's rules on its own arms (``N``, ``S`` from BREAD/BOFF)."""
    if voided or not precondition_met:
        return "PC_NOT_EVALUABLE"
    stage = holm_stage([family_summary("R", [value["N"] for value in values]), family_summary("I", [value["S"] for value in values])])
    return "PC_PASSED" if stage["R"] and stage["I"] else "PC_FAILED"


def per_item(cells: Sequence[Mapping[str, Any]], noun_medians: Mapping[str, Mapping[str, float]], noun_ps_share: float | None) -> str:
    """The per-noun component (design §8.7; no force): over cells with the noun's PL shift ≤ −1, the shares with
    ``|F_fn(NEC-READ)| ≤ 0.2`` and ``|F_fn(SUF-READ) − 1| ≤ 0.2`` each ≥ 0.80; at most 4 exception nouns (median
    ``F_fn(SUF-READ)`` < 0.8 with an upper bound < 0.9); noun-level PS ≥ 0.75. ``NOT_EVALUABLE`` below 300 cells."""
    if len(cells) < PER_ITEM_MIN_CELLS:
        return "NOT_EVALUABLE"
    removal = sum(1 for cell in cells if abs(cell["F_rem"]) <= 0.2) / len(cells)
    install = sum(1 for cell in cells if abs(cell["F_ins"] - 1.0) <= 0.2) / len(cells)
    exceptions = sum(1 for medians in noun_medians.values() if medians["median_F_ins"] < 0.8 and medians["upper"] < 0.9)
    ok = removal >= PER_ITEM_SHARE and install >= PER_ITEM_SHARE and exceptions <= PER_ITEM_EXCEPTIONS
    ok = ok and (noun_ps_share is None or noun_ps_share >= PER_ITEM_PS_SHARE)
    return "PER_ITEM_COMPLETE" if ok else "PER_ITEM_INCOMPLETE"


def stopped_label(trigger: str, *, pc: str | None = None) -> dict[str, Any]:
    """A model whose calibration stopped (plan revision 4, O8): PRIMARY ``CALIBRATION_STOPPED_<trigger>``, every other
    component ``NOT_REACHED``, PER_ITEM ``NOT_EVALUABLE``."""
    components = {name: "NOT_REACHED" for name in ("MAGNITUDE", "POSITION", "DIRECTION", "B", "H", "PS", "PT")}
    return {"PRIMARY": f"CALIBRATION_STOPPED_{trigger}", **components, "PER_ITEM": "NOT_EVALUABLE", **({"PC": pc} if pc else {}),
            "detail": {}}


# ---------------------------------------------------------------------------
# Plan revision 4 (review 3): the k > 1 rules, the calibration stop, the discovery path, raw-token runs and the
# contract's measurements.


def collinearity(pairs: Sequence[PairGeometry], space: ReadSpace) -> dict[str, Any]:
    """B's collinearity over D (design §5, §8.6; plan revision 4): the median of ``cos(CΔx, ŵ)`` at k = 1 and of
    ``‖P_V Δx̂_c‖`` at k > 1; collinear (``NO_ADVANTAGE_COLLINEAR``) at 0.9 or more."""
    if space.k == 1:
        values = [float(pair.dx_hat @ space.w_hat) for pair in pairs]
    else:
        values = [float(torch.linalg.vector_norm(space.basis @ pair.dx_hat)) for pair in pairs]
    middle = ri.median(values)
    return {"k": space.k, "frames": len(values), "median": middle, "collinear": middle is not None and middle >= COLLINEARITY}


def principal_cosine(space: ReadSpace, other: ReadSpace) -> dict[str, Any]:
    """``cos(V, V^(−))``: the smallest principal cosine, the smallest singular value of ``Q_Vᵀ Q_{V^(−)}`` (at k = 1,
    ``|cos(w_c, w_c^(−))|``); H carries ``_NEAR_REDUNDANT`` at 0.98 or more."""
    value = float(torch.linalg.svdvals(space.basis @ other.basis.T).min())
    return {"cosine": value, "near_redundant": value >= NEAR_REDUNDANT}


def calibration_stop(triggers: Sequence[str]) -> dict[str, Any] | None:
    """The stop a model's calibration triggers make (plan § Phases, ``calibrate``; O8): ``None`` without a trigger; else
    the label's trigger, ``OVERSHOOT``, ``NONFINITE`` or ``GATE_<gate>`` in that order of precedence, and whether a
    reviewed code fix may clear it (only a stop made of gate triggers alone)."""
    if not triggers:
        return None
    kinds = [str(trigger).split(":", 1) + [""] for trigger in triggers]
    overshoot = any(kind[0] == "overshoot" for kind in kinds)
    nonfinite = any(kind[0] == "nonfinite" for kind in kinds)
    gates = [kind[1].split(":", 1)[0] for kind in kinds if kind[0] == "gate"]
    if not (overshoot or nonfinite or gates):
        raise ValueError(f"unknown calibration triggers {list(triggers)}")
    trigger = "OVERSHOOT" if overshoot else "NONFINITE" if nonfinite else f"GATE_{gates[0]}"
    return {"trigger": trigger, "triggers": [str(value) for value in triggers], "clearable": not (overshoot or nonfinite)}


# The discovery path (plan § Global constraints; plan review 3 S-2; implementation reviews 1 S3 and 3 S5): the MD-1 and
# discovery records hold the sha256 of every function, class and constant the discovery's code reaches — ``md1``
# whole, and, transitively from the runner's discovery functions, the runner's own functions and methods and every
# ``rt`` object they use (``DISCOVERY_PATH`` lists the ``rt`` entry points the closure must contain, pinned in tier A);
# a calibration fix refuses if any digest differs.
DISCOVERY_PATH = ("_check_prompt", "run_patch", "run_arm", "grad_at_sites", "plain_capture_sites", "arm_capture_sites", "g3_value",
                  "arm_edit", "g2_values_102", "pair_geometry", "ReadSpace", "g1_space", "principal_cosine", "space_to_json")


def source_digest(obj: Any) -> str:
    if inspect.isfunction(obj) or inspect.isclass(obj) or inspect.ismethod(obj):
        return pm.sha256_text(inspect.getsource(obj))
    return pm.sha256_text(repr(obj))


def _own(obj: Any, module_name: str) -> bool:
    return getattr(obj, "__module__", None) == module_name


_REPOSITORY = str(Path(__file__).resolve().parents[2])


def _pinnable(value: Any) -> bool:
    """A constant the closure may digest: never a module, and never a value whose repr names the checkout's path (the
    digests must not depend on where the repository lives; final re-check, SHOULD-1)."""
    return not inspect.ismodule(value) and _REPOSITORY not in repr(value)


def discovery_closure(roots: Mapping[str, Any], *, runner_globals: Mapping[str, Any] | None = None, runner_class: type | None = None,
                      shallow: Sequence[str] = (), opaque: Sequence[str] = ()) -> dict[str, Any]:
    """Every object the discovery's code reaches from ``roots`` (the runner's discovery functions): the runner's
    functions and methods it calls by name or through ``self``, and every ``rt`` function, class and constant reached
    through ``rt.X`` or, inside ``rt``, by bare name — transitively. Modules, imported names and path-valued constants are
    excluded (the pinned modules are bound by their blobs, ``md1`` by its file digest); the runner class itself is never
    queued whole (its methods are reached one by one, and a dataclass field's default never is); a ``shallow`` root is
    digested but not walked, and an ``opaque`` method is neither digested nor walked (the closure's own bookkeeping)."""
    module = sys.modules[__name__]
    rt_names = {name: value for name, value in vars(module).items() if not name.startswith("__") and _pinnable(value)
                and (_own(value, __name__) or not (inspect.isfunction(value) or inspect.isclass(value)))}
    runner_module = getattr(runner_class, "__module__", None)
    runner_names = {name: value for name, value in (runner_globals or {}).items() if not name.startswith("__") and _pinnable(value)
                    and value is not runner_class
                    and (_own(value, runner_module) or not (inspect.isfunction(value) or inspect.isclass(value) or callable(value)))}
    out: dict[str, Any] = {}
    queue = list(roots.items())
    while queue:
        name, obj = queue.pop()
        if name in out:
            continue
        out[name] = obj
        if name in shallow or not (inspect.isfunction(obj) or inspect.isclass(obj) or inspect.ismethod(obj)):
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
        except (OSError, TypeError, SyntaxError):
            continue
        inside_rt = _own(obj, __name__)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "rt" and node.attr in rt_names:
                    queue.append((f"rt.{node.attr}", rt_names[node.attr]))
                elif node.value.id == "self" and runner_class is not None and node.attr not in opaque:
                    member = inspect.getattr_static(runner_class, node.attr, None)
                    function = getattr(member, "__func__", member)
                    # A method only, never a field's default (the injectables are fixed by the production guard, and their
                    # git and loader defaults are not the measurement; re-check of 7984872, NOTE-A).
                    if (inspect.isfunction(function) and _own(function, runner_module)
                            and function.__qualname__ == f"{runner_class.__name__}.{node.attr}"):
                        queue.append((f"run.{runner_class.__name__}.{node.attr}", function))
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if inside_rt and node.id in rt_names:
                    queue.append((f"rt.{node.id}", rt_names[node.id]))
                elif not inside_rt and node.id in runner_names:
                    queue.append((f"run.{node.id}", runner_names[node.id]))
    return out


def discovery_path_digests(roots: Mapping[str, Any] | None = None, *, runner_globals: Mapping[str, Any] | None = None,
                           runner_class: type | None = None, shallow: Sequence[str] = (), opaque: Sequence[str] = ()) -> dict[str, str]:
    """``{name: sha256}`` over ``md1``'s file and the discovery closure of ``roots`` (with ``DISCOVERY_PATH``'s entry
    points always included)."""
    module = sys.modules[__name__]
    start = {f"rt.{name}": getattr(module, name) for name in DISCOVERY_PATH}
    start.update(dict(roots or {}))
    closure = discovery_closure(start, runner_globals=runner_globals, runner_class=runner_class, shallow=shallow, opaque=opaque)
    out = {"md1": rc.file_sha256(Path(md1.__file__))}
    out.update({name: source_digest(obj) for name, obj in sorted(closure.items())})
    return out


RAW_TEMPLATE = "cardinal"  # a cue-final frame: the raw prompt's last token sits in the slot, p_c = p_t = the last position
G2_FLOOR_TAG = "102|g2floor|{layer}"
CONTRACT_LIMITS = {"parallel_block": 1e-2, "g2_floor": 1e-5}
CONTRACT_STOPS = ("NOOP_NOT_BITWISE", "HEAD_NOOP_NOT_BITWISE", "CLAMP_DID_NOT_LAND", "L0_IDENTITY_FAILED", "PARALLEL_BLOCK_IDENTITY",
                  "G2_FLOOR", "BACKWARD_FAILED")


def _raw_frame(name: str, token_ids: Sequence[int], text: str) -> pm.Frame:
    ids = tuple(int(token) for token in token_ids)
    return pm.Frame(RAW_TEMPLATE, f"102-raw-{name}", ids[:-1], (), {"sg": ids[-1], "pl": ids[-1]}, text, origin="extension")


def raw_prompts(tokenizer: Any) -> dict[str, pm.Prompt]:
    """The only prompts 102 runs outside its frames, by name: ``neutral-1``…``neutral-4`` and ``l0-a``/``l0-b`` (cue-final
    frames: the last token in the slot), and ``smoke-{i}-{sg|pl}`` (the smoke texts as coordinated frames with the smoke
    cues). None of them holds a number cue."""
    out: dict[str, pm.Prompt] = {}
    for index, text in enumerate(NEUTRAL_PROMPTS, start=1):
        frame = _raw_frame(f"neutral-{index}", pm._encode(tokenizer, text), text)
        out[f"neutral-{index}"] = pm.Prompt(frame, frame.cue_ids["sg"], "raw")
    for suffix, text in zip(("a", "b"), L0_PAIR):
        frame = _raw_frame(f"l0-{suffix}", pm._encode(tokenizer, text), text)
        out[f"l0-{suffix}"] = pm.Prompt(frame, frame.cue_ids["sg"], "raw")
    cue_ids = {"sg": SMOKE_CUES[0][1], "pl": SMOKE_CUES[1][1]}
    for index, text in enumerate(SMOKE_TEXTS, start=1):
        frame = pm._build_new_frame(tokenizer, TEMPLATE, text, cue_ids, f"102-smoke-{index}")
        for label in ("sg", "pl"):
            out[f"smoke-{index}-{label}"] = pm.Prompt(frame, cue_ids[label], label)
    for name, prompt in out.items():
        if set(prompt.token_ids) & set(CUE_TOKENS.values()):
            raise PhaseError(f"the raw prompt {name} holds a number cue")
    return out


def raw_sequences(prompts: Mapping[str, pm.Prompt]) -> dict[tuple[int, ...], str]:
    return {tuple(prompt.token_ids): name for name, prompt in prompts.items()}


def run_tokens(model: Any, prompt: pm.Prompt, *, allowed: Mapping[tuple[int, ...], str],
               replacements: Mapping[tuple[str, int], torch.Tensor] | None = None, capture_sites: Sequence[tuple[str, int]] = ()) -> pm.PromptRun:
    """The only function that runs a raw prompt (plan § One-shot protections; review 3 N-d): a neutral prompt, the L0
    pair or a smoke text, identified by its token sequence in ``allowed`` (``raw_sequences(raw_prompts(tokenizer))``);
    never a sequence with a number cue."""
    sequence = tuple(int(token) for token in prompt.token_ids)
    if sequence not in allowed:
        raise PhaseError(f"{prompt.key}: not a neutral, L0 or smoke sequence")
    if set(sequence) & set(CUE_TOKENS.values()):
        raise PhaseError(f"{prompt.key}: a raw run may not hold a number cue")
    sites = list(dict.fromkeys(capture_sites))
    if not replacements:
        return pm.capture_prompt(model, prompt, sites)
    return pm.run_patched(model, prompt, dict(replacements), {site: pm.ReplacementSource.DIRECT for site in replacements}, capture_sites=sites)


def g2_floor_direction(d_model: int, layer: int) -> torch.Tensor:
    """The contract's fixed unit, mean-zero direction for the G2 floor at ``RESID_PRE.layer`` (review 3 N-d)."""
    d = int(d_model)
    ones = torch.full((d,), 1.0 / math.sqrt(d), dtype=torch.float64)
    return cr.unit(cr.project_off(cr.sha_gaussians(G2_FLOOR_TAG.format(layer=int(layer)), d), (ones,)))


def contract_tolerances(maxima: Mapping[str, float]) -> dict[str, float]:
    """160M's G3/G5 tolerances (design §9): the larger of 70M's and 10× the contract's largest discrepancy for the same
    identity; G1 and G2 as 70M's."""
    return {**TOLERANCES_70M,
            "G3": max(TOLERANCES_70M["G3"], 10.0 * float(maxima["parallel_block"])),
            "G5_row": max(TOLERANCES_70M["G5_row"], 10.0 * float(maxima["g5_row"])),
            "G5_output": max(TOLERANCES_70M["G5_output"], 10.0 * float(maxima["g5_output"]))}


def contract_measure(model: Any, config: ModelConfig, prompts: Mapping[str, pm.Prompt], *, nouns: rd.NounSet, scorable: Sequence[int],
                     clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """The contract's measurements (plan § Phases, ``contract``; design §10 step 3) on the neutral prompts and the L0 pair,
    through ``run_tokens`` and ``grad_at_sites`` only: the architecture; NOOP at every layer's input; the L0 identity;
    the parallel-block identity; G5's rows and head outputs recomputed from the inputs (max-abs and max ‖Δ‖₂); the G2
    floors along unit directions with ``‖x‖``; timed forward and backward passes; the tolerances; and the stops (empty
    when the contract holds)."""
    config.check(model)
    allowed = raw_sequences(prompts)
    weights = pm.Weights.from_model(model)
    n_layers, n_heads, d_model = config.n_layers, config.n_heads, config.d_model
    cfg = model.cfg
    record: dict[str, Any] = {"architecture": {name: getattr(cfg, name, None) for name in (
        "n_layers", "n_heads", "d_model", "d_head", "d_mlp", "parallel_attn_mlp", "positional_embedding_type", "normalization_type", "eps")}}
    noop_bitwise, head_noop_bitwise, clamp_lands, parallel, row_max, output_max = True, True, True, 0.0, 0.0, 0.0
    floors: dict[str, dict[str, float]] = {}
    forward_seconds: list[float] = []
    plain_logits: dict[str, torch.Tensor] = {}
    neutral = [name for name in prompts if name.startswith("neutral-")]
    for name in neutral:
        prompt = prompts[name]
        p = prompt.p_t
        sites = [(f"RESID_PRE.L{l}", k) for l in range(n_layers) for k in range(p + 1)]
        sites += [(f"RESID_POST.L{l}", p) for l in range(n_layers)] + [(f"L{l:02d}.MLP", p) for l in range(n_layers)]
        sites += [(md1.head_label(l, h), p) for l in range(n_layers) for h in range(n_heads)]
        sites += [(f"ATTN_PATTERN.L{l}", p) for l in range(n_layers)]
        start = clock()
        run = run_tokens(model, prompt, allowed=allowed, capture_sites=sites)
        forward_seconds.append(clock() - start)
        plain_logits[name] = run.logits
        for l in range(n_layers):
            heads = sum(run.slice((md1.head_label(l, h), p)).double().reshape(-1) for h in range(n_heads))
            total = run.slice((f"RESID_PRE.L{l}", p)).double().reshape(-1) + heads + weights.attn_b_O[l].double().reshape(-1)
            total = total + run.slice((f"L{l:02d}.MLP", p)).double().reshape(-1)
            parallel = max(parallel, float((run.slice((f"RESID_POST.L{l}", p)).double().reshape(-1) - total).abs().max()))
            program = atp.LayerProgram.from_model(model, l)
            reference = atp.ReferenceRow(program, [run.slice((f"RESID_PRE.L{l}", k)).double().reshape(-1) for k in range(p + 1)])
            captured_rows = run.vector((f"ATTN_PATTERN.L{l}", p)).double()[:, : p + 1]
            row_max = max(row_max, float((reference.A_ref - captured_rows).abs().max()))
            outputs = torch.einsum("hk,hkd->hd", reference.A_ref, program.output(reference.values))
            for h in range(n_heads):
                difference = outputs[h] - run.slice((md1.head_label(l, h), p)).double().reshape(-1)
                output_max = max(output_max, float(torch.linalg.vector_norm(difference)))
            x = run.slice((f"RESID_PRE.L{l}", p))
            noop = run_tokens(model, prompt, allowed=allowed, replacements={(f"RESID_PRE.L{l}", p): x.clone()})
            noop_bitwise = noop_bitwise and bool(torch.equal(noop.logits, run.logits))
            head = md1.head_label(l, 0)  # MD-1's discovery is mostly head patches: a head-result NOOP, and a clamp with an edit
            head_noop = run_tokens(model, prompt, allowed=allowed, replacements={(head, p): run.slice((head, p)).clone()})
            head_noop_bitwise = head_noop_bitwise and bool(torch.equal(head_noop.logits, run.logits))
            nudged = (x.double() + 0.5).to(torch.float32)
            clamped = run_tokens(model, prompt, allowed=allowed, replacements={(f"RESID_PRE.L{l}", p): nudged, (head, p): run.slice((head, p)).clone()},
                                 capture_sites=[(f"RESID_PRE.L{l}", p), (head, p)])
            clamp_lands = clamp_lands and bool(torch.equal(clamped.slice((head, p)), run.slice((head, p))))
            clamp_lands = clamp_lands and bool(torch.equal(clamped.slice((f"RESID_PRE.L{l}", p)), nudged))
            u = g2_floor_direction(d_model, l)
            moved = (x.double().reshape(-1) + u).to(torch.float32).reshape(x.shape)
            landed_run = run_tokens(model, prompt, allowed=allowed, replacements={(f"RESID_PRE.L{l}", p): moved},
                                    capture_sites=[(f"RESID_PRE.L{l}", p)])
            landed = landed_run.slice((f"RESID_PRE.L{l}", p)).double().reshape(-1)
            floor = abs(float((landed - x.double().reshape(-1)) @ u) - 1.0)
            entry = floors.setdefault(f"L{l}", {"floor_max": 0.0, "norm_max": 0.0})
            entry["floor_max"] = max(entry["floor_max"], floor)
            entry["norm_max"] = max(entry["norm_max"], float(torch.linalg.vector_norm(x.double())))
    a, b = prompts["l0-a"], prompts["l0-b"]
    differing = [i for i, (left, right) in enumerate(zip(a.token_ids, b.token_ids)) if left != right]
    l0 = {"positions": differing, "bitwise": False}
    if len(a.token_ids) == len(b.token_ids) and len(differing) == 1:
        i = differing[0]
        runs = {name: run_tokens(model, prompt, allowed=allowed, capture_sites=[("RESID_PRE.L0", i)]) for name, prompt in (("a", a), ("b", b))}
        ab = run_tokens(model, a, allowed=allowed, replacements={("RESID_PRE.L0", i): runs["b"].slice(("RESID_PRE.L0", i)).clone()})
        ba = run_tokens(model, b, allowed=allowed, replacements={("RESID_PRE.L0", i): runs["a"].slice(("RESID_PRE.L0", i)).clone()})
        l0["bitwise"] = bool(torch.equal(ab.logits, runs["b"].logits) and torch.equal(ba.logits, runs["a"].logits))
    backward: dict[str, Any] = {"ok": False}
    try:
        prompt = prompts[neutral[0]]
        middle = n_layers // 2
        sites = [(f"RESID_PRE.L{middle}", prompt.p_t), (md1.head_label(middle, 0), prompt.p_t)]
        start = clock()
        result = grad_at_sites(model, prompt, sites, nouns, scorable=scorable)
        seconds = clock() - start
        plain_mean = float(nouns.contrasts(plain_logits[neutral[0]])[list(scorable)].mean())
        finite = all(bool(torch.isfinite(gradient).all()) for gradient in result["gradients"].values())
        backward = {"ok": finite, "seconds": seconds, "c_bar": result["c_bar"], "c_bar_gap": abs(result["c_bar"] - plain_mean),
                    "sites": [f"{key}@{position}" for key, position in sites]}
    except Exception as error:  # noqa: BLE001 - a failed backward pass is a stop for review, recorded
        backward = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    maxima = {"parallel_block": parallel, "g5_row": row_max, "g5_output": output_max,
              "g2_floor": max((entry["floor_max"] for entry in floors.values()), default=0.0)}
    stops = [name for name, failed in (("NOOP_NOT_BITWISE", not noop_bitwise), ("HEAD_NOOP_NOT_BITWISE", not head_noop_bitwise),
                                       ("CLAMP_DID_NOT_LAND", not clamp_lands), ("L0_IDENTITY_FAILED", not l0["bitwise"]),
                                       ("PARALLEL_BLOCK_IDENTITY", parallel > CONTRACT_LIMITS["parallel_block"]),
                                       ("G2_FLOOR", maxima["g2_floor"] > CONTRACT_LIMITS["g2_floor"]),
                                       ("BACKWARD_FAILED", not backward["ok"])) if failed]
    record.update({"noop_bitwise": noop_bitwise, "head_noop_bitwise": head_noop_bitwise, "clamp_lands": clamp_lands, "l0": l0, "maxima": maxima, "g2_floors": floors, "backward": backward,
                   "timing": {"forward_seconds": forward_seconds, "forward_median": ri.median(forward_seconds)},
                   "tolerances": contract_tolerances(maxima), "limits": dict(CONTRACT_LIMITS), "stops": stops})
    return record


# ---------------------------------------------------------------------------
# The noun-level margin and PS (design §7, §8.7), and the snapshots' digests (plan § Constants).


def epsilon_noun(cell_fractions: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """``ε_noun = max(0.10, e₉₀^noun/4)`` from the cell-level leave-one-rung-out error over D's qualifying cells (a noun's
    PL shift ≤ −1 in a non-weak frame), both sides pooled; uninformative above 0.20."""
    errors = [leave_one_rung_out_error(ladder(fractions, removal=removal)) for fractions in cell_fractions for removal in (True, False)]
    e90 = nearest_rank_value(errors)
    epsilon = max(EPSILON_NOUN_FLOOR, e90 / EPSILON_DIVISOR) if math.isfinite(e90) else math.nan
    return {"cells": len(cell_fractions), "e90": e90, "epsilon": epsilon, "informative": math.isfinite(epsilon) and epsilon <= EPSILON_NOUN_CAP}


def noun_ps_share(cells: Sequence[Mapping[str, Any]], epsilon: float) -> float | None:
    """Noun-level PS on DX (design §8.7): the share of cells whose ``F_fn(NEC-DX)`` and ``F_fn(SUF-DX)`` lie within
    ``ε_noun`` of the cell's own ladder at the arm's realized ``ρ`` plus ``λ`` times the cell's own OFF effect. Each cell
    holds ``fractions`` (per arm), ``rho`` and ``lambda`` (per arm)."""
    if not cells:
        return None
    agree = 0
    for cell in cells:
        ok = True
        for arm in ("NEC-DX", "SUF-DX"):
            predicted = ps_prediction(cell["fractions"], arm=arm, rho=cell["rho"][arm], lam=cell["lambda"][arm])
            measured = float(cell["fractions"][arm])
            ok = ok and math.isfinite(predicted) and math.isfinite(measured) and abs(measured - predicted) <= float(epsilon)
        agree += int(ok)
    return agree / len(cells)


def snapshot_directory(config: ModelConfig) -> Path:
    """The local Hugging Face snapshot of a model's pinned revision (offline; no download)."""
    from huggingface_hub import constants as hf_constants

    org, name = config.spec.model_id.split("/", 1)
    return Path(hf_constants.HF_HUB_CACHE) / f"models--{org}--{name}" / "snapshots" / config.spec.revision


def verify_snapshot(config: ModelConfig, directory: Path | None = None) -> dict[str, str]:
    """Every pinned snapshot file's sha256 equals ``SNAPSHOT_SHA256`` (a refusal otherwise; checked in every launcher's
    preflight before a model is loaded)."""
    root = Path(directory) if directory is not None else snapshot_directory(config)
    expected = SNAPSHOT_SHA256[config.tag]
    found = {}
    for name in sorted(expected):
        path = root / name
        if not path.exists():
            raise PhaseError(f"{config.tag}: the snapshot file {name} is missing from {root}")
        found[name] = rc.file_sha256(path)
    differing = sorted(name for name in expected if found[name] != expected[name])
    if differing:
        raise PhaseError(f"{config.tag}: snapshot files differ from the pins: {differing}")
    return found
