"""Experiment 102's module (``read_transfer``): the battery on both models (design §5–§9).

The design is ``docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md`` (revision 4)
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

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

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
PLAN = {"path": "docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md", "revision": 3,
        "commit": "a61d3ce"}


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

# Names a 160M model must never reach (plan § Reuse). ``rt`` and ``md1`` never use them, and never use 101's ``ri.run_arm``;
# a tier-A test checks the syntax trees.
BANNED_NAMES = ("ModelPrograms", "capture_frame_020", "capture_reference", "head_delta", "capture_sites", "head_output_change",
                "ReadoutProgram")
BANNED_ATTRIBUTES = (("ri", "run_arm"),)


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
# "p_c-1". ``k1`` marks the arms that exist only when T has one head; ``condition`` the arms that exist only sometimes.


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


def _pair(name: str, nec_edit: str, suf_edit: str, cls: str, families: tuple[str, ...], *, site: str = "pre", position: str = "p_c",
          k1: bool = False, condition: str | None = None, clamp: bool = False) -> tuple[ArmDef, ArmDef]:
    return (ArmDef(f"NEC-{name}", "cue", site, position, nec_edit, cls, families, k1, condition, clamp),
            ArmDef(f"SUF-{name}", "ref", site, position, suf_edit, cls, families, k1, condition, clamp))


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
    *_pair("MD", "-s*u:MD", "+s*u:MD", "qualifier", ("PS", "PT"), k1=True),
    *_pair("GRAD", "-s*u:GRAD", "+s*u:GRAD", "qualifier", ("PS", "PT"), k1=True),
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
    """A model's runs per frame, in order: the ``two`` arms of ``ARM_TABLE`` (k-filtered, conditions resolved, W^h over
    the other heads of ``L*`` in canonical order, the naive heads de-duplicated against ``T`` and each other), then the
    stratum arms for ``three`` and ``many``."""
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
            continue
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
    for cue in ("three", "many"):
        for name in STRATUM_ARMS:
            arms.append(Arm(name, cue, by_name[name]))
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


def g2_values_102(plan: EditPlan, after: torch.Tensor, reads: ModelReads, pair: PairGeometry | None = None) -> dict[str, float]:
    """G2 for one residual edit, from the captured slice after the edit (float64): the realized change against the
    intended (max-abs), the read change against the intended (``⟨·, w_c⟩`` for k = 1, ``‖P_V ·‖`` otherwise), the centred
    length (relative), the direction (1 − cos for "along" and "read" edits; ``‖P_V Ce‖/‖Ce‖`` for orthogonal edits), and
    the realized ``ρ`` (k = 1, edits at ``RESID_PRE.L*``, ``p_c``)."""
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
    out["length_error"] = abs(realized_norm - intended_norm) / max(intended_norm, 1e-12)
    if plan.kind in ("read", "along", "swap") and intended_norm > 0.0 and realized_norm > 0.0:
        out["direction_error"] = 1.0 - float(realized_c @ intended_c) / (realized_norm * intended_norm)
    if plan.kind == "orthogonal" and realized_norm > 0.0:
        out["direction_error"] = float(torch.linalg.vector_norm(projector(space.basis) @ realized_c)) / realized_norm
    if pair is not None and space.k == 1 and pair.dr is not None and plan.site is not None:
        out["rho"] = realized_rho(realized, pair.dr, removal=plan.arm.prompt != "ref", w_c=space.w_c)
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
