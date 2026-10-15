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
        rows = torch.stack([centre(vector) for vector in covectors])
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
