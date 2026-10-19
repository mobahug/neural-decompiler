#!/usr/bin/env python3
"""Run Experiment 104 through isolated phases (design revision 4:
``docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md``).

- **``validate``** checks the pins, 103's committed records and their digests, the measurement modules' digests (equal to
  103's discovery record), G7's sources and the 46 new candidates' tokenizer eligibility; it writes nothing.
- **``freeze``** builds C₄ (tokenizer only) from the committed human checks: 103's spares 186–188, then the kept new
  candidates, in number order, each fresh under G7: ``confirmation-104.json``.
- **``reproduce``** runs, per model, T's install and block on the 36 spent D frames through confirm's own measure code:
  the plain contrasts and T's head results must equal the archives' bit for bit (else an environment mismatch), and each
  frame's recovery must equal 103's committed one within 1e-9 (else a code defect); plus U-OUT's smoke test on two
  frames: ``reproduction.json``.
- **``lock``** (no forward pass) binds the reads, every null set and arm, the predictions and the manifests:
  ``preregistration-lock.json`` and ``preregistration.md``.
- **``confirm``** runs every C₄ patch once (70M, then 410M, then 160M): ``confirm-result.json``.
- **``report``** recomputes every score and the answer from the saved contrasts and renders ``report.md``.

Integrity: 102's and 103's machinery (the Executor's ledgers and exact-once accounting, the guards, atomic records, the
run lock, run ids, records before the state, the recovery of an interrupted run), reused from their runners.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import itertools
import json
import math
import sys
import uuid
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = ROOT
EXPERIMENT = "104"
EXPERIMENT_DIR = "experiments/104-read-specificity-controls"
RUNNER_PATH = f"{EXPERIMENT_DIR}/run.py"
EXP103 = "experiments/103-multi-stage-read-discovery"
RUN103_PATH = ROOT / EXP103 / "run.py"


def _load_103() -> Any:
    """103's runner as a library (its helpers and, through it, 102's); 103 is closed, so it is frozen at its last commit."""
    name = "experiment_103_run"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RUN103_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


run103 = _load_103()
run102 = run103.run102
from neural_decompiler import cue_rotation as cr  # noqa: E402
from neural_decompiler import plural_mechanism as pm  # noqa: E402
from neural_decompiler import read_chain as md2  # noqa: E402
from neural_decompiler import read_discovery as md1  # noqa: E402
from neural_decompiler import read_intervention as ri  # noqa: E402
from neural_decompiler import read_transfer as rt  # noqa: E402
from neural_decompiler import readout_calibration as rc  # noqa: E402
from neural_decompiler import readout_decompilation as rd  # noqa: E402
from neural_decompiler.models import ModelSpec, load_model, seed_runtime, validate_runtime  # noqa: E402
from neural_decompiler.provenance import collect_versions  # noqa: E402

PhaseError = rt.PhaseError
IncidentError = rt.IncidentError
DESIGN = {"path": "docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md", "revision": 4, "commit": "70e7642"}
SCOPE = ("104 v2; the reads MD-2 v1 locked in 103 (no new discovery); coordinated one/two noun-number agreement; one template; "
         "Pythia-70M/160M/410M-deduped; joint head-output patching at the target position; specificity of each read as a set against "
         "random, cue-attending and best-ranked other heads, each head's necessity within its read, and selection against DLA and "
         "singleton rankings; not the model's algorithm; no claim of composition between the heads")
MODELS = run103.MODELS
MODEL_ORDER = ("p70", "p410", "p160")  # the positive control first, then the primary model (design §8)
FILES = {"human_check": "human-linguistic-check.json", "confirmation": "confirmation-104.json", "reproduction": "reproduction.json",
         "lock": "preregistration-lock.json", "preregistration": "preregistration.md", "confirm": "confirm-result.json", "report": "report.md"}
DURABLE = ("confirmation", "reproduction", "lock", "confirm")
PHASES = ("validate", "freeze", "reproduce", "lock", "confirm", "report")
MODEL_PHASES = ("reproduce", "confirm")
RECORDS_103 = {"md2": "md2-record.json", "discovery": "discovery-410m.json", "confirmation": "confirmation-103.json",
               "human_check": "human-linguistic-check.json", "lock": "preregistration-lock.json", "confirm": "confirm-result.json"}
LOCK_103_FILES = {"confirmation": "84f9908d8228873d179f3dd6600d6a8bd3b4263a4c1af967ee313db389a1ccc0",
                  "md2": "7cfc95a3e97782e63980c9ac2790c4b30da1c4eaecb7a2a9b3ba053a1119c3ec",
                  "discovery": "f46cecb4f0d4171693bcd1d7a6aa55b87047f66975ceac03f7eb29c67c61b86a"}
NULL_DIGESTS = {("p70", "N-ALL"): "246f65650739a32658f170c08c345aec4a92ad5a3fdf4b18809fb44d327cc335",
                ("p70", "N-CUE"): "e66443ea99845ba6368b3583643abfe2b30b28f836b41f43e47fe722e8029d38",
                ("p160", "N-ALL"): "70f907028b59627c20094e39010b1ee20a84f57833c9bd33003738b836f61279",
                ("p160", "N-CUE"): "223d0c6ec4802fe4517e4be55511a1d72a68bdc5f5392ad86ef57f700e29df5c",
                ("p410", "N-ALL"): "472a32be9da2a6bf6fa2cf25debd4c53bdff4a3a4c33e29129a276bce534aaf0",
                ("p410", "N-CUE"): "a6a34b0459e67ced8f2efee61afefb88972afdc1af419c53573b48db23c9b0f1"}  # design §4, pinned
SPARES = (186, 187, 188)
CANDIDATES = (
    (190, "Barnaby and Cornelia unpacked {cue} expensive"), (191, "Desmond and Eloise sealed {cue} unused"),
    (192, "Ferdinand and Henrietta stacked {cue} damaged"), (193, "Horace and Jeremiah polished {cue} imported"),
    (194, "Katrina and Marianne folded {cue} woven"), (195, "Leopold and Nathaniel brewed {cue} homemade"),
    (196, "Winston and Sebastian rewired {cue} electric"), (197, "Beatrix and Theodore deflated {cue} inflated"),
    (198, "Cassius and Valentina mended {cue} ripped"), (199, "Felicity and Gilbert recycled {cue} discarded"),
    (200, "Juliet and Kenneth sanded {cue} unfinished"), (201, "Lucinda and Mortimer shredded {cue} printed"),
    (202, "Nicola and Oswald untangled {cue} tangled"), (203, "Quentin and Rebecca chilled {cue} sparkling"),
    (204, "Solomon and Veronica emptied {cue} filled"), (205, "Yvette and Augustus baked {cue} layered"),
    (206, "Clarence and Edmund welded {cue} reinforced"), (207, "Gregory and Isaiah glued {cue} flawed"),
    (208, "Josephine and Lawrence varnished {cue} painted"), (209, "Matilda and Norbert sharpened {cue} pointed"),
    (210, "Penelope and Raymond swallowed {cue} coated"), (211, "Cyrus and Wendell ironed {cue} colorful"),
    (212, "Franklin and Abraham stapled {cue} dotted"), (213, "Harrison and Bridget laced {cue} durable"),
    (214, "Imogen and Dominic boiled {cue} fibrous"), (215, "Jonathan and Geraldine coiled {cue} flexible"),
    (216, "Leonora and Kathleen chiseled {cue} hardened"), (217, "Montgomery and Nicholas parked {cue} loaded"),
    (218, "Patricia and Benedict laundered {cue} luxurious"), (219, "Samantha and Frederick filled {cue} opaque"),
    (220, "Victoria and Kimberly delivered {cue} polished"), (221, "Agatha and Natalie tumbled {cue} porous"),
    (222, "Charlotte and Philippa cataloged {cue} pristine"), (223, "Douglas and Stephanie bottled {cue} refined"),
    (224, "Eleanor and Beverly installed {cue} seamless"), (225, "Georgina and Mildred melted {cue} shredded"),
    (226, "Isabella and Pamela dammed {cue} swollen"), (227, "Jeffrey and Sylvia knotted {cue} synthetic"),
    (228, "Lillian and Clifford straightened {cue} tilted"), (229, "Ralph and Norma repotted {cue} trimmed"),
    (230, "Orlando and Eugene fitted {cue} tubular"), (231, "Richard and Vincent mashed {cue} baked"),
    (232, "Virginia and Lucas tightened {cue} dripping"), (233, "Brandon and Teresa heated {cue} freezing"),
    (234, "Caroline and Ernest split {cue} toasted"), (235, "Francis and Janet poured {cue} chilled"),
)
AI_FLAGS = {
    197: "arguable reciprocal reading ('deflated one another', figurative)", 209: "arguable reciprocal reading ('sharpened one another', figurative)",
    228: "arguable reciprocal reading ('straightened one another out', idiomatic)", 233: "arguable: 'freezing' reads also as an adverb ('freezing cold')",
    201: "comparable to 197: 'shredded one another' (in argument)", 203: "comparable to 233: 'sparkling' reads also as an adverb ('sparkling clean')",
    219: "comparable to 228: 'filled one another in' (idiomatic)",
}
SPARE_FLAGS = {188: "comparable to 209: 'sharpened one another' (figurative), the same verb"}  # raised by the AI implementation review
LEDGERS = {  # design §3: the ledgers of 102's and 103's states, pinned by name (a missing one would shrink G7)
    "102": ("calibrate|p70|r1|arms", "calibrate|p70|r1|grad", "calibrate|p70|r1|plain", "confirm|p70", "contract|p160|a1", "discover|p160|R0",
            "discover|p160|R1", "discover|p160|R2", "retrodict|p70|a1|R0", "retrodict|p70|a1|R1", "retrodict|p70|a1|R2", "retrodict|p70|a1|RC",
            "stage1|p70"),
    "103": ("confirm|p160", "confirm|p410", "confirm|p70", "contract|p410|a1", "discover|p410|J1", "discover|p410|JM", "discover|p410|R0",
            "discover|p410|R1", "retrodict|p160|a1|J1", "retrodict|p160|a1|JM", "retrodict|p70|a1|J1", "retrodict|p70|a1|JM"),
}
UNAUTHENTICATED_ALLOWED = {"102": frozenset({"contract|p160|a1"}), "103": frozenset()}  # design §9
FRAME_ID_FORMAT = "coordinated-adjective-104-{number}"
N_FRAMES = 36
N_ALL, N_CUE = 100, 50
SEED_ALL, SEED_CUE = 20261018, 20261019
PERCENTILE = Fraction(95, 100)
TOP_K = 6
MATCH_TOLERANCE = 1e-9
REPRODUCE_CAP = 2  # reproduce attempts ending in a mismatch; the second ends 104
_json = run102._json
_write_atomic = run102._write_atomic
_save_durably = run102._save_durably
_remove_durably = run102._remove_durably
jsonable = run102.jsonable
normalized = run102.normalized
one_at_a_time = run102.one_at_a_time
Executor = run102.Executor
canonical = run103.canonical
ledger_digest = run103.ledger_digest
frame_from_entry = run103.frame_from_entry
one_two_prompts = run103.one_two_prompts
all_cue_sequences = run103.all_cue_sequences
verify_snapshot = run103.verify_snapshot


class MismatchError(IncidentError):
    """The reproduction on spent D differs from 103's committed joints while the plain runs equal the archives: a code
    defect (design §8)."""


class EnvironmentMismatch(IncidentError):
    """The fresh plain runs on D differ from the archives (their contrasts or T's head results): not a code defect; 104
    stops for a review (design §8)."""


def scientific_changes(paths: Sequence[str]) -> list[str]:
    return sorted(path for path in paths if path.startswith("src/") or path in (RUNNER_PATH, f"{EXP103}/run.py", "experiments/102-blind-read-discovery-transfer/run.py"))


def module_digests(paths: Sequence[str]) -> dict[str, str]:
    """The sha256 of each of ``paths`` (the files 103's discovery record binds), from this checkout."""
    return {path: rc.file_sha256(CODE_ROOT / path) for path in sorted(paths)}


# ---------------------------------------------------------------------------
# The control sets (pure; design §4).


def canonical_heads(heads: Sequence[str]) -> list[str]:
    return sorted(heads, key=md1.label_parts)


def nearest_rank(values: Sequence[float], level: Fraction = PERCENTILE) -> float:
    """The ⌈level·n⌉-th smallest of ``values`` (exact arithmetic; design §4)."""
    ordered = sorted(float(value) for value in values)
    index = max(math.ceil(Fraction(level) * len(ordered)) - 1, 0)
    return ordered[index]


def draw_sets(pool: Sequence[str], k: int, n: int, seed: int) -> list[list[str]]:
    """Every distinct ``k``-set of ``pool`` once when there are at most ``n`` (canonical lexicographic order); otherwise ``n``
    sets, each of ``k`` sequential uniform draws without replacement from the remaining canonical pool, with one fresh
    ``torch.Generator().manual_seed(seed)``; each set stored sorted; sets may repeat."""
    ordered = canonical_heads(pool)
    if len(ordered) < k:
        raise PhaseError(f"a null pool has {len(ordered)} heads, fewer than |T| = {k}")
    if math.comb(len(ordered), k) <= n:
        return [list(combo) for combo in itertools.combinations(ordered, k)]
    generator = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(int(n)):
        remaining = list(ordered)
        chosen = []
        for _ in range(int(k)):
            index = int(torch.randint(0, len(remaining), (1,), generator=generator))
            chosen.append(remaining.pop(index))
        out.append(canonical_heads(chosen))
    return out


def control_plan(read_set: Sequence[str], *, attention: Mapping[str, float | None], singleton_d1: Mapping[str, float | None],
                 dla: Mapping[str, float | None], n_layers: int, n_heads: int, greedy: Sequence[Sequence[str]], b_attn: Sequence[str] | None) -> dict[str, Any]:
    """Every set of design §2–§4 for one model: T; N-ALL and N-CUE (pools and sets); N-BEST's two sets; the members T − {h};
    the selection sets B-DLA and B-TOP; the descriptive arms."""
    t = canonical_heads(read_set)
    k = len(t)
    heads = md1.all_heads(n_layers, n_heads)
    t_layers = {md1.label_parts(label)[0] for label in t}
    all_pool = [label for label in heads if label not in t]
    cue_pool = [label for label in heads if label not in t and md1.label_parts(label)[0] not in t_layers
                and attention.get(label) is not None and math.isfinite(float(attention[label])) and float(attention[label]) >= md2.ATTENTION_MIN]
    outside_s = {label: singleton_d1.get(label) for label in all_pool}
    outside_d = {label: dla.get(label) for label in all_pool}
    plan: dict[str, Any] = {
        "T": t, "k": k, "pools": {"N-ALL": all_pool, "N-CUE": cue_pool},
        "nulls": {"N-ALL": draw_sets(all_pool, k, N_ALL, SEED_ALL), "N-CUE": draw_sets(cue_pool, k, N_CUE, SEED_CUE)},
        "n_best": {"singleton": canonical_heads(md2.top_k(outside_s, k)), "dla": canonical_heads(md2.top_k(outside_d, k))},
        "members": {label: [h for h in t if h != label] for label in t} if k >= 2 else {},
        "selection": {"B-DLA": canonical_heads(md2.top_k(dla, k)), "B-TOP": canonical_heads(md2.top_k(singleton_d1, k))},
    }
    plan["selection_coincides"] = {name: set(heads_) == set(t) for name, heads_ in plan["selection"].items()}
    descriptive: dict[str, list[str]] = {}
    index = next((i for i, heads_ in enumerate(greedy) if set(heads_) == set(t)), None)
    if index is not None:
        for step, heads_ in enumerate(greedy[index + 1:], start=1):
            descriptive[f"GREEDY+{step}"] = canonical_heads(heads_)
    for kk in range(1, TOP_K + 1):
        descriptive[f"DLA-TOP{kk}"] = canonical_heads(md2.top_k(dla, kk))
        descriptive[f"SINGLETON-TOP{kk}"] = canonical_heads(md2.top_k(singleton_d1, kk))
    if b_attn:
        descriptive["B-ATTN"] = canonical_heads(b_attn)
    descriptive["ALL-LAYERS"] = [label for layer in sorted(t_layers) for label in md1.heads_of_layer(layer, n_heads)]
    descriptive["U-CUE"] = list(cue_pool)
    descriptive["U-OUT"] = list(all_pool)
    plan["descriptive"] = descriptive
    return plan


def plan_arms(plan: Mapping[str, Any]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The distinct head sets to measure (``S0`` = T, then each new set in a fixed order) and every named set's key."""
    named: list[tuple[str, list[str]]] = [("T", plan["T"])]
    for null in ("N-ALL", "N-CUE"):
        named += [(f"{null}-{i:03d}", heads) for i, heads in enumerate(plan["nulls"][null])]
    named += [(f"N-BEST-{name.upper()}", heads) for name, heads in plan["n_best"].items()]
    named += [(f"MEMBER-{label}", heads) for label, heads in plan["members"].items()]
    named += [(name, heads) for name, heads in plan["selection"].items()]
    named += list(plan["descriptive"].items())
    sets: dict[str, list[str]] = {}
    key_of: dict[tuple[str, ...], str] = {}
    names: dict[str, str] = {}
    for name, heads in named:
        heads_t = tuple(canonical_heads(heads))
        if not heads_t:
            raise PhaseError(f"{name} is an empty set")
        if heads_t not in key_of:
            key_of[heads_t] = f"S{len(key_of)}"
            sets[key_of[heads_t]] = list(heads_t)
        names[name] = key_of[heads_t]
    return sets, names


def proxy(heads: Sequence[str], singleton_d1: Mapping[str, float | None]) -> float:
    return float(sum(float(singleton_d1.get(label) or 0.0) for label in heads))


# ---------------------------------------------------------------------------
# The runner.


@dataclass(frozen=True)
class Setup:
    """What a phase reads besides its records (production's, or a test world's, which the real repository refuses)."""

    name: str
    models: Mapping[str, rt.ModelConfig]
    d_ids: tuple[str, ...]
    n_frames: int
    precondition: int

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "models": {tag: config.to_json() for tag, config in self.models.items()}, "d_ids": list(self.d_ids),
                "n_frames": int(self.n_frames), "precondition": int(self.precondition)}


PRODUCTION = Setup("production", MODELS, tuple(run102.PRODUCTION.d_ids), N_FRAMES, md2.PRECONDITION)


@dataclass
class Runner:
    root: Path = ROOT
    setup: Setup = PRODUCTION
    model_loader: Callable[[ModelSpec], Any] = load_model
    tokenizer_loader: Callable[[ModelSpec], Any] = run102._load_tokenizer
    inputs_loader: Callable[[Path, Callable[[Path], bool]], Any] | None = None
    snapshot_verifier: Callable[[rt.ModelConfig], Any] = verify_snapshot
    weights_loader: Callable[[Any], pm.Weights] = pm.Weights.from_model
    tracked: Callable[[Path], bool] = run102._git_tracked
    clean: Callable[[Path], bool] = run102._git_clean
    head: Callable[[], str] = run102._git_head
    changed_paths: Callable[[str], list[str] | None] = run102._git_changed_paths
    uncommitted: Callable[[], list[str]] = run102._git_uncommitted
    versions: Callable[[], Mapping[str, Any]] = collect_versions
    log: Callable[[str], None] = field(default_factory=lambda: lambda message: print(message, flush=True))

    def __post_init__(self) -> None:
        if Path(self.root).resolve() == ROOT.resolve():
            injected = ["setup"] if self.setup is not PRODUCTION else []
            injected += [name for name, value, default in (
                ("model_loader", self.model_loader, load_model), ("tokenizer_loader", self.tokenizer_loader, run102._load_tokenizer),
                ("snapshot_verifier", self.snapshot_verifier, verify_snapshot), ("weights_loader", self.weights_loader, pm.Weights.from_model),
                ("tracked", self.tracked, run102._git_tracked), ("clean", self.clean, run102._git_clean), ("head", self.head, run102._git_head),
                ("changed_paths", self.changed_paths, run102._git_changed_paths), ("uncommitted", self.uncommitted, run102._git_uncommitted),
                ("versions", self.versions, collect_versions)) if value != default]
            if self.inputs_loader is not None:
                injected.append("inputs_loader")
            if injected:
                raise PhaseError(f"a test world's {injected} may never run against the real repository")

    @property
    def production(self) -> bool:
        return self.setup is PRODUCTION

    # -- paths, records and state -------------------------------------------

    @property
    def experiment_dir(self) -> Path:
        return Path(self.root) / EXPERIMENT_DIR

    @property
    def output_dir(self) -> Path:
        return Path(self.root) / "outputs/experiment-104"

    @property
    def state_path(self) -> Path:
        return self.output_dir / "results.json"

    def file(self, name: str) -> Path:
        return self.experiment_dir / FILES[name]

    def file103(self, name: str) -> Path:
        return Path(self.root) / EXP103 / RECORDS_103[name]

    def committed(self, path: Path, what: str) -> dict[str, Any]:
        if not path.exists() or not self.tracked(path) or not self.clean(path):
            raise PhaseError(f"{what} must be committed, unchanged, before this phase")
        payload = _json(path)
        if "content_sha256" in payload and payload["content_sha256"] != rc.content_digest(payload):
            raise PhaseError(f"{what}'s content digest does not verify")
        return payload

    def write_file(self, name: str, payload: dict[str, Any]) -> Path:
        encoded = ri.encode_nonfinite(jsonable(payload))
        encoded["content_sha256"] = rc.content_digest(encoded)
        _write_atomic(self.file(name), pm.canonical_json(encoded) + "\n")
        return self.file(name)

    _verified = staticmethod(run103.Runner._verified)

    def setup_record(self) -> dict[str, Any]:
        return rc.json_safe(jsonable(self.setup.to_json()))

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                state = rd.load_results_state(self.state_path)
            except (json.JSONDecodeError, UnicodeDecodeError, rd.PhaseError) as error:
                raise PhaseError(f"{self.state_path.name} is unreadable or does not verify ({error}); restore it") from error
            if pm.canonical_json(state.get("setup")) != pm.canonical_json(self.setup_record()):
                raise PhaseError("the results state was written under another setup")
            return state
        records = [name for name in DURABLE if self.file(name).exists()]
        if records:
            raise PhaseError(f"the results state is missing while 104's records exist ({records}); a phase never starts afresh")
        return {"experiment": EXPERIMENT, "setup": self.setup_record(), "phases": {}, "ledgers": {}}

    def write_state(self, state: Mapping[str, Any]) -> str:
        payload = {key: value for key, value in rc.json_safe(jsonable(dict(state))).items() if key != "state_sha256"}
        digest = pm.sha256_text(pm.canonical_json(payload))
        _write_atomic(self.state_path, pm.canonical_json({**payload, "state_sha256": digest}) + "\n")
        return digest

    def write_ledger(self, state: dict[str, Any], name: str, keys: Sequence[str]) -> None:
        if name in state["ledgers"]:
            raise PhaseError(f"the ledger {name} already exists: a round runs once")
        if len(set(keys)) != len(keys):
            raise PhaseError(f"the ledger {name} repeats a key")
        state["ledgers"][name] = list(keys)
        self.write_state(state)

    def executor(self, state: dict[str, Any], ledger: str, keys: Sequence[str], *, model: Any, config: rt.ModelConfig,
                 forbidden: Mapping[tuple[int, ...], str], nouns: rd.NounSet, scorable: Sequence[int]) -> Any:
        self.write_ledger(state, ledger, keys)
        return Executor(model=model, config=config, keys=keys, forbidden=forbidden, nouns=nouns, scorable=scorable)

    def require_committed_code(self) -> None:
        dirty = scientific_changes(self.uncommitted())
        if dirty:
            raise PhaseError(f"commit the scientific paths first; uncommitted: {dirty[:5]}")

    def require_unchanged_since(self, record: Mapping[str, Any], what: str) -> None:
        commit = str(record.get("protocol_commit", ""))
        changed = self.changed_paths(commit) if commit else None
        if changed is None:
            raise PhaseError(f"{what}'s commit {commit!r} is not an ancestor of HEAD")
        scientific = scientific_changes(changed)
        if scientific:
            raise PhaseError(f"scientific paths changed since {what}'s commit: {scientific[:5]}")

    def require_review(self, review: str, since: str) -> None:
        path = Path(review)
        if path.is_absolute():
            try:
                path = path.resolve().relative_to(Path(self.root).resolve())
            except ValueError as error:
                raise PhaseError("the re-run's review must be inside the repository") from error
        full = Path(self.root) / path
        if not full.exists() or not self.tracked(full) or not self.clean(full):
            raise PhaseError("the re-run's review file must be committed")
        changed = self.changed_paths(since)
        if changed is None or path.as_posix() not in changed:
            raise PhaseError("the re-run's review must be committed after the last attempt")

    def provenance(self) -> dict[str, Any]:
        return {"experiment": EXPERIMENT, "protocol_commit": self.head(), "versions": dict(self.versions()), "design": dict(DESIGN), "scope": SCOPE,
                "setup_name": self.setup.name, "at": pm.utc_now()}

    def inputs(self) -> Any:
        loader = self.inputs_loader or run102.load_production_inputs
        inputs = loader(Path(self.root), self.tracked)
        if tuple(frame.frame_id for frame in inputs.d_frames) != tuple(self.setup.d_ids):
            raise PhaseError("D's frames are not the setup's in pool order")
        return inputs

    def check_runtime(self, inputs: Any, config: rt.ModelConfig) -> dict[str, Any]:
        return run103.Runner.check_runtime(self, inputs, config)  # 020's runtime and versions (a test world may lack the reference)

    def load(self, config: rt.ModelConfig) -> Any:
        self.snapshot_verifier(config)
        validate_runtime(config.spec)
        seed_runtime(rd.RUNTIME_SEED, config.spec.deterministic_algorithms)
        model = self.model_loader(config.spec)
        config.check(model)
        if hasattr(model, "eval"):
            model.eval()
        return model

    def nouns_for(self, model: Any, inputs: Any) -> tuple[rd.NounSet, tuple[int, ...]]:
        nouns = rd.NounSet.build(self.weights_loader(model), tuple(inputs.nouns), ())
        return nouns, tuple(nouns.exposed_scorable)

    # -- 103's committed records and the bindings ------------------------------

    def records_103(self) -> dict[str, Any]:
        """103's committed records, each bound by the digest 103's lock gave it, and the measurement modules' digests (§8)."""
        out = {}
        for name in ("md2", "discovery", "confirmation"):
            path = self.file103(name)
            out[name] = self.committed(path, f"103's {RECORDS_103[name]}")
            if self.production and rc.file_sha256(path) != LOCK_103_FILES[name]:
                raise PhaseError(f"103's {RECORDS_103[name]} is not the file 103's lock bound")
        out["human_check"] = self.committed(self.file103("human_check"), "103's human check")
        if self.production:
            recorded = out["discovery"]["code_sha256"]
            differing = sorted(path for path, digest in module_digests(list(recorded)).items() if recorded[path] != digest)
            if differing:
                raise PhaseError(f"files 103's discovery record binds have changed: {differing}")
        return out

    def code_binding(self, records: Mapping[str, Any]) -> dict[str, str]:
        """The digests of every file 103's discovery record binds (design §8), as they are now."""
        return module_digests(list(records["discovery"].get("code_sha256", {}))) if self.production else {}

    def reads(self, records: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Each model's T, its D1 tables, its greedy path, its D per-frame recovery and 103's B-ATTN, from 103's records."""
        sources = {"p70": records["md2"]["models"]["p70"], "p160": records["md2"]["models"]["p160"], "p410": records["discovery"]["md2"]}
        archives = {"p70": records["md2"]["archives"]["p70"], "p160": records["md2"]["archives"]["p160"],
                    "p410": {"path": records["discovery"]["md2"]["measurements"]["file"], "sha256": records["discovery"]["md2"]["measurements"]["sha256"]}}
        out = {}
        for tag, outcome in sources.items():
            if outcome["chain"]["stop"] is not None:
                raise PhaseError(f"{tag}: 103's record holds no read")
            t = list(outcome["chain"]["read_set"])
            key = "+".join(canonical_heads(t))
            out[tag] = {"T": t, "attention": outcome["attention"], "singleton_d1": outcome["singleton_d1"], "dla": outcome["dla"],
                        "greedy": [list(point["set"]) for point in outcome.get("greedy_curve", [])], "per_frame_d": outcome["per_frame"][key],
                        "b_attn": outcome["comparison_sets"]["baselines"].get("B-ATTN"), "archive": archives[tag]}
        return out

    # -- the frames and the guards ----------------------------------------------

    def tokenizer(self) -> Any:
        return self.tokenizer_loader(rt.P70.spec)

    def candidate_frames(self, tokenizer: Any, inputs: Any) -> tuple[list[dict[str, Any]], dict[int, pm.Frame], dict[int, pm.Frame]]:
        """103's candidates through 103's rules (their frames, the spares among them), then 104's, continuing the taken map;
        every earlier candidate's adjective and every D frame's excluded."""
        exclusions = inputs.exclusions
        ids025 = frozenset(ids[0] for word in exclusions.candidate_words_025 if len(ids := pm._encode(tokenizer, " " + word)) == 1)
        taken: dict[int, int] = {}
        frames103: dict[int, pm.Frame] = {}
        for number, text in [*enumerate(ri.FRAME_CANDIDATES, start=1), *rt.NEW_CANDIDATES]:
            entry, _ = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, ids025, taken)
            if entry["eligible"]:
                taken[int(entry["adjective_id"])] = number
        earlier_texts = set(ri.FRAME_CANDIDATES) | {text for _, text in rt.NEW_CANDIDATES}
        earlier_adjectives = {text.rsplit(" ", 1)[1].lower() for text in earlier_texts}
        d_adjective_ids = {int(frame.suffix_ids[0]) for frame in inputs.d_frames}

        def status(number: int, text: str, fmt: str) -> tuple[dict[str, Any], pm.Frame | None]:
            entry, frame = ri.candidate_status(tokenizer, number, text, exclusions, ri.PRODUCTION, ids025, taken)
            reasons = list(entry["reasons"])
            if text in earlier_texts:
                reasons.append("the text equals an earlier candidate's")
            if text.rsplit(" ", 1)[1].lower() in earlier_adjectives:
                reasons.append("the adjective is an earlier candidate's")
            if frame is not None and int(frame.suffix_ids[0]) in d_adjective_ids:
                reasons.append("the adjective is a D frame's")
            eligible = not reasons
            out = None
            if eligible and frame is not None:
                taken[int(entry["adjective_id"])] = number
                out = pm.Frame(frame.template_id, fmt.format(number=number), frame.prefix_ids, frame.suffix_ids, dict(frame.cue_ids),
                               frame.text_template, origin="extension")
            return {"number": number, "text": text, "eligible": eligible, "reasons": reasons}, out

        for number, text in run103.CANDIDATES:
            _, frame = status(number, text, run103.FRAME_ID_FORMAT)
            earlier_texts.add(text)
            earlier_adjectives.add(text.rsplit(" ", 1)[1].lower())
            if frame is not None:
                frames103[number] = frame
        statuses, frames = [], {}
        for number, text in CANDIDATES:
            entry, frame = status(number, text, FRAME_ID_FORMAT)
            statuses.append({**entry, "ai_flag": AI_FLAGS.get(number, "")})
            if frame is not None:
                frames[number] = frame
        return statuses, frames, {number: frames103[number] for number in SPARES if number in frames103}

    def state_103(self) -> dict[str, Any]:
        return rd.load_results_state(Path(self.root) / "outputs/experiment-103/results.json")

    def g7_sequences(self, inputs: Any, state: Mapping[str, Any] | None = None, *, exclude: Sequence[str] = ()) -> set[tuple[int, ...]]:
        """Every token sequence executed before (design §3): the earlier ledgers (005–025, 101), 102's and 103's ledgers, and
        104's own (with ``state``) except those excluded."""
        frames_by_id = dict(inputs.frames_by_id)
        conf102 = _json(Path(self.root) / run103.EXP102 / "confirmation-v1.json")
        state102 = rd.load_results_state(Path(self.root) / "outputs/experiment-102/results.json")
        state103 = self.state_103()
        frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state102.get("raw_frames", {}).items()})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in conf102["frames"]})
        frames_by_id.update({frame_id: frame_from_entry(entry) for frame_id, entry in state103.get("raw_frames", {}).items()})
        frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in _json(self.file103("confirmation"))["frames"]})
        executed: set[tuple[int, ...]] = set()
        for name, keys in inputs.executed.items():
            executed |= rt.executed_sequences(keys, frames_by_id, what=f"ledger {name}")
        for label, ledgers in (("102", state102.get("ledgers", {})), ("103", state103.get("ledgers", {}))):
            for name, keys in ledgers.items():
                executed |= rt.executed_sequences(keys, frames_by_id, what=f"{label} ledger {name}")
        if state is not None:
            if self.file("confirmation").exists():
                frames_by_id.update({entry["frame_id"]: frame_from_entry(entry) for entry in _json(self.file("confirmation"))["frames"]})
            for name, keys in state.get("ledgers", {}).items():
                if not any(name.startswith(prefix) for prefix in exclude):
                    executed |= rt.executed_sequences(keys, frames_by_id, what=f"104 ledger {name}")
        return executed

    def ledgers_authentication(self) -> dict[str, dict[str, list[str]]]:
        """102's and 103's ledgers whose sorted keys' sha256 is an accounting digest in their committed records."""
        out = {}
        for label, folder, state in (("102", run103.EXP102, rd.load_results_state(Path(self.root) / "outputs/experiment-102/results.json")),
                                     ("103", EXP103, self.state_103())):
            digests: set[str] = set()

            def walk(value: Any, accounting: bool) -> None:
                if isinstance(value, Mapping):
                    for key, item in value.items():
                        if key == "sha256" and accounting and isinstance(item, str):
                            digests.add(item)
                        walk(item, accounting or key in ("accounting", "ledgers"))
                elif isinstance(value, list):
                    for item in value:
                        walk(item, accounting)

            for path in sorted((Path(self.root) / folder).rglob("*.json")):
                if self.tracked(path) and self.clean(path):
                    payload = _json(path)
                    walk(payload, False)
                    for value in (payload.get("ledgers") or {}).values() if isinstance(payload.get("ledgers"), Mapping) else []:
                        if isinstance(value, str):
                            digests.add(value)
                    for value in ((payload.get("md2") or {}).get("ledgers") or {}).values() if isinstance(payload.get("md2"), Mapping) else []:
                        if isinstance(value, str):
                            digests.add(value)
            result: dict[str, list[str]] = {"authenticated": [], "unauthenticated": []}
            for name, keys in sorted(state.get("ledgers", {}).items()):
                result["authenticated" if ledger_digest(keys) in digests else "unauthenticated"].append(name)
            if label == "103":  # 103's contract ledger against contract-410m.json's raw prompts (design §3)
                contract = Path(self.root) / EXP103 / "contract-410m.json"
                if contract.exists() and self.tracked(contract) and self.clean(contract):
                    raw = {tuple(int(token) for token in ids) for ids in _json(contract).get("raw_prompts", {}).values()}
                    frames = {frame_id: frame_from_entry(entry) for frame_id, entry in state.get("raw_frames", {}).items()}
                    for name in [name for name in result["unauthenticated"] if name.startswith("contract|")]:
                        if rt.executed_sequences(state["ledgers"][name], frames, what=name) == raw:
                            result["unauthenticated"].remove(name)
                            result.setdefault("authenticated_by_raw_prompts", []).append(name)
            out[label] = result
        return out

    @staticmethod
    def require_authenticated(authentication: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
        """Design §3 and §9: 102's and 103's ledgers are exactly the pinned ones, each authenticated by its committed
        accounting (103's contract ledger by its raw prompts), except 102's contract ledger."""
        for label, expected in LEDGERS.items():
            result = authentication[label]
            names = set(result["authenticated"]) | set(result["unauthenticated"]) | set(result.get("authenticated_by_raw_prompts", []))
            if names != set(expected):
                raise PhaseError(f"{label}'s ledgers are not the {len(expected)} pinned: missing {sorted(set(expected) - names)}, extra {sorted(names - set(expected))}")
            unauthenticated = sorted(set(result["unauthenticated"]) - UNAUTHENTICATED_ALLOWED[label])
            if unauthenticated:
                raise PhaseError(f"{label}'s ledgers {unauthenticated} are not authenticated")

    def c4_frames(self, *, require_committed: bool = True) -> list[pm.Frame]:
        payload = self.committed(self.file("confirmation"), FILES["confirmation"]) if require_committed else _json(self.file("confirmation"))
        return [frame_from_entry(entry) for entry in payload["frames"]]

    def check_c4(self, frames: Sequence[pm.Frame]) -> None:
        ids = [frame.frame_id for frame in frames]
        if len(ids) != self.setup.n_frames or len(set(ids)) != len(ids):
            raise PhaseError(f"C₄ must hold {self.setup.n_frames} distinct frames")
        for frame in frames:
            if frame.p_t != frame.p_c + 1 or dict(frame.cue_ids) != {"sg": rt.REF[1], "pl": rt.PLURAL[1]}:
                raise PhaseError(f"{frame.frame_id}: not a coordinated one/two frame with p_t = p_c + 1")
        always = self.guarded(c4=False, include_c4_file=False)
        shared = sorted({always[seq] for seq in all_cue_sequences(frames) if seq in always})
        if shared:
            raise PhaseError(f"C₄ shares sequences with a guarded set: {shared[:3]}")

    def guarded(self, *, c4: bool = True, include_c4_file: bool = True) -> dict[tuple[int, ...], str]:
        """Never run: 102's C and reserve, 103's C₃; C₄ before ``confirm``."""
        conf102 = _json(Path(self.root) / run103.EXP102 / "confirmation-v1.json")
        out = {seq: f"102 reserve {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in conf102["reserve"]]).items()}
        out.update({seq: f"102 C {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in conf102["frames"]]).items()})
        out.update({seq: f"103 C3 {name}" for seq, name in all_cue_sequences([frame_from_entry(e) for e in _json(self.file103("confirmation"))["frames"]]).items()})
        if include_c4_file and self.file("confirmation").exists():
            sequences = all_cue_sequences(self.c4_frames(require_committed=False))
            if c4:
                out.update({seq: f"C4 {name}" for seq, name in sequences.items()})
            else:
                for seq in sequences:
                    out.pop(seq, None)
        return out

    # -- validate and freeze ------------------------------------------------------

    def validate(self) -> int:
        inputs = self.inputs()
        for config in self.setup.models.values():
            self.snapshot_verifier(config)
        records = self.records_103()
        reads = self.reads(records)
        statuses, frames, spares = self.candidate_frames(self.tokenizer(), inputs)
        executed = self.g7_sequences(inputs)
        authentication = self.ledgers_authentication()
        if self.production:
            self.require_authenticated(authentication)
        plans = {tag: self.plan_for(tag, reads[tag]) for tag in MODEL_ORDER}
        check_note = ""
        if self.file("human_check").exists():
            check = _json(self.file("human_check"))
            decisions = self.validate_human_check(check)
            committed = "committed" if self.tracked(self.file("human_check")) and self.clean(self.file("human_check")) else "NOT committed"
            check_note = (f"; the 104 check ({committed}): {sum(d == 'flag' for d in decisions.values())} flags, spares withdrawn "
                          f"{sorted(self.withdrawn_spares(check))}")
        self.log(f"pins and 103's records verified; every file 103's discovery binds is unchanged; candidates eligible {sum(s['eligible'] for s in statuses)}/"
                 f"{len(CANDIDATES)}; spares {sorted(spares)}; G7 {len(executed)} executed sequences; ledgers authenticated "
                 f"{ {k: len(v['authenticated']) for k, v in authentication.items()} }, unauthenticated { {k: v['unauthenticated'] for k, v in authentication.items()} }; "
                 f"distinct sets per model { {tag: len(plan_arms(plan)[0]) for tag, plan in plans.items()} }{check_note}")
        return 0

    @staticmethod
    def validate_human_check(record: Mapping[str, Any]) -> dict[int, str]:
        if record.get("experiment") != EXPERIMENT or record.get("kind") != "human linguistic check":
            raise PhaseError("not Experiment 104's human linguistic check")
        if not str(record.get("checker", "")).strip() or not str(record.get("date", "")).strip():
            raise PhaseError("the human check names no checker or no date")
        decisions = record.get("decisions", {})
        texts = dict(CANDIDATES)
        if {int(key) for key in decisions} != set(texts):
            raise PhaseError(f"the human check must cover exactly the {len(CANDIDATES)} new candidates")
        out = {}
        for key, entry in decisions.items():
            if entry.get("decision") not in ("keep", "flag"):
                raise PhaseError(f"row {key}: the decision must be keep or flag")
            if entry["decision"] == "flag" and not str(entry.get("reason", "")).strip():
                raise PhaseError(f"row {key}: a flag needs a reason")
            if "text" in entry and entry["text"] != texts[int(key)]:
                raise PhaseError(f"row {key}: the checked text is not the runner's")
            out[int(key)] = entry["decision"]
        spares = record.get("spares", {})
        if {int(key) for key in spares} - set(SPARES):
            raise PhaseError("the spares section may name only 186, 187 and 188")
        for key, entry in spares.items():
            if entry.get("decision") not in ("keep", "flag") or (entry["decision"] == "flag" and not str(entry.get("reason", "")).strip()):
                raise PhaseError(f"spare {key}: keep, or flag with a reason")
        return out

    @staticmethod
    def withdrawn_spares(record: Mapping[str, Any]) -> set[int]:
        return {int(key) for key, entry in record.get("spares", {}).items() if entry.get("decision") == "flag"}

    @one_at_a_time
    def freeze(self) -> int:
        if self.file("confirmation").exists():
            raise PhaseError(f"{FILES['confirmation']} already exists; the freeze never overwrites it")
        self.require_committed_code()
        state = self.load_state()
        if [phase for phase in state["phases"] if phase != "freeze"]:
            raise PhaseError("C₄ is never replaced after the freeze")
        check = self.committed(self.file("human_check"), FILES["human_check"])
        decisions = self.validate_human_check(check)
        withdrawn = self.withdrawn_spares(check)
        records = self.records_103()
        kept103 = {int(key) for key, entry in records["human_check"]["decisions"].items() if entry["decision"] == "keep"}
        used103 = {int(entry["number"]) for entry in records["confirmation"]["frames"]}
        inputs = self.inputs()
        statuses, candidates, spares = self.candidate_frames(self.tokenizer(), inputs)
        authentication = self.ledgers_authentication()
        if self.production:
            self.require_authenticated(authentication)
        executed = self.g7_sequences(inputs, state)
        chosen: list[tuple[int, pm.Frame]] = []
        rejected: dict[int, str] = {}
        for number in SPARES:
            frame = spares.get(number)
            fresh = frame is not None and not (set(rt.prompt_sequences([frame])) & executed)
            if frame is not None and number in kept103 and number not in used103 and number not in withdrawn and fresh:
                chosen.append((number, frame))
            else:
                rejected[number] = "withdrawn in the 104 check" if number in withdrawn else "not a kept, unused, fresh 103 spare"
        for number, _ in CANDIDATES:
            if len(chosen) == self.setup.n_frames:
                break
            if number not in candidates:
                rejected[number] = "not eligible"
            elif decisions[number] != "keep":
                rejected[number] = "flagged in the human check"
            elif set(rt.prompt_sequences([candidates[number]])) & executed:
                rejected[number] = "not fresh (G7)"
            else:
                chosen.append((number, candidates[number]))
        if len(chosen) < self.setup.n_frames:
            self.log(f"freeze shortfall: {len(chosen)} selectable frames of {self.setup.n_frames}; nothing was written (design §3: revise with a further batch)")
            return 3
        frames = [frame for _, frame in chosen]
        self.check_c4(frames)
        written = self.write_file("confirmation", {
            "kind": "Experiment 104's confirmation frames C₄, frozen from the tokenizer, the text rules and the committed human checks alone; no model output",
            "selected": [number for number, _ in chosen], "frames": [{**frame.to_dict(), "number": number} for number, frame in chosen],
            "candidates": statuses, "rejected": {str(k): v for k, v in rejected.items()}, "human_check_sha256": rc.file_sha256(self.file("human_check")),
            "human_check_103_sha256": rc.file_sha256(self.file103("human_check")), "g7_executed_sequences": len(executed),
            "ledgers": authentication, **self.provenance()})
        state["confirmation_sha256"] = rc.file_sha256(written)
        state["phases"]["freeze"] = {"status": "complete", "commit": self.head(), "confirmation_sha256": state["confirmation_sha256"]}
        self.write_state(state)
        self.log(f"froze C₄: {[number for number, _ in chosen]}; wrote {written.name} for review and commit")
        return 0

    def require_frozen(self, state: Mapping[str, Any]) -> dict[str, Any]:
        payload = self.committed(self.file("confirmation"), FILES["confirmation"])
        if state.get("confirmation_sha256") != rc.file_sha256(self.file("confirmation")):
            raise PhaseError("the confirmation file is not the one the freeze wrote")
        return payload

    # -- the plan, the arms and the measure -------------------------------------------

    def plan_for(self, tag: str, read: Mapping[str, Any]) -> dict[str, Any]:
        config = self.setup.models[tag]
        return control_plan(read["T"], attention=read["attention"], singleton_d1=read["singleton_d1"], dla=read["dla"], n_layers=config.n_layers,
                            n_heads=config.n_heads, greedy=read["greedy"], b_attn=read["b_attn"])

    @staticmethod
    def arm_specs(frame: pm.Frame, sets: Mapping[str, Sequence[str]]) -> list[tuple[str | None, str, md1.PatchSpec]]:  # noqa: D417
        """A frame's runs: the plain ``one`` and ``two`` runs, then each distinct set's install (on ``one``) and block (on ``two``)
        of every head of the set at ``p_t`` (MD-1's tag grammar, detail ``C4-<key>``)."""
        out: list[tuple[str | None, str, md1.PatchSpec]] = []
        for cue in ("ref", "two"):
            out.append((None, md1.NO_DIRECTION, md1.PatchSpec(frame.frame_id, cue, md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION))))
        for key, heads in sets.items():
            for direction in (md1.INSTALL, md1.BLOCK):
                out.append((key, direction, md1.PatchSpec(frame.frame_id, "ref" if direction == md1.INSTALL else "two",
                                                          md1.tag(md1.ROUND_JOINT, "JOINT", f"C4-{key}", direction), tuple((label, "p_t") for label in heads))))
        return out

    @classmethod
    def arm_keys(cls, frame: pm.Frame, sets: Mapping[str, Sequence[str]]) -> list[str]:
        prompts = one_two_prompts(frame)
        return [cr.tagged_key(prompts[spec.prompt], spec.tag) for _, _, spec in cls.arm_specs(frame, sets)]

    def measure(self, ex: Any, frames: Sequence[pm.Frame], sets: Mapping[str, Sequence[str]], config: rt.ModelConfig, *,
                keep: Sequence[str] = (), extra: Mapping[str, Mapping[str, Sequence[str]]] | None = None) -> dict[str, Any]:
        """103's measure (its ``measure_c3``): each frame's plain runs capture every head's result at ``p_t``; each set's
        install and block run once; every run's contrast vector is kept. ``keep`` returns those heads' plain results, and
        ``extra`` adds sets on some frames (the reproduction gate's checks and smoke test)."""
        out: dict[str, Any] = {"contrasts": {}, "plain": {}}
        for frame in frames:
            prompts = one_two_prompts(frame)
            sites = [(md1.head_label(layer, head), frame.p_t) for layer in range(config.n_layers) for head in range(config.n_heads)]
            plain: dict[str, pm.PromptRun] = {}
            contrasts: dict[str, torch.Tensor] = {}
            frame_sets = {**dict(sets), **dict((extra or {}).get(frame.frame_id, {}))}
            for key, direction, spec in self.arm_specs(frame, frame_sets):
                prompt = prompts[spec.prompt]
                if key is None:
                    plain[spec.prompt] = ex.patch(prompt, spec, capture_sites=sites)
                    contrasts[spec.tag] = ex.contrasts(plain[spec.prompt])
                    continue
                source = "two" if direction == md1.INSTALL else "ref"
                replacements = {(label, frame.p_t): plain[source].slices[f"{label}@{frame.p_t}"].clone() for label in frame_sets[key]}
                contrasts[spec.tag] = ex.contrasts(ex.patch(prompt, spec, replacements=replacements))
            out["contrasts"][frame.frame_id] = contrasts
            if keep:
                out["plain"][frame.frame_id] = {cue: {label: plain[cue].slices[f"{label}@{frame.p_t}"].clone() for label in keep} for cue in ("ref", "two")}
        if not keep:
            out.pop("plain")
        return out

    @staticmethod
    def recoveries(contrasts: Mapping[str, Mapping[str, torch.Tensor]], sets: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        """Per frame: ``Δc_full`` and each set's ``ins``, ``blk`` and ``rec`` (103's shares) from the saved contrasts alone."""
        plain = {cue: md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION) for cue in ("ref", "two")}
        out: dict[str, Any] = {"full": {}, "shares": {}}
        for f, values in contrasts.items():
            ref = float(values[plain["ref"]].mean())
            full = float(values[plain["two"]].mean()) - ref
            out["full"][f] = full
            out["shares"][f] = {}
            for key in sets:
                ins = float(values[md1.tag(md1.ROUND_JOINT, "JOINT", f"C4-{key}", md1.INSTALL)].mean()) - ref
                blk = float(values[md1.tag(md1.ROUND_JOINT, "JOINT", f"C4-{key}", md1.BLOCK)].mean()) - ref
                out["shares"][f][key] = md2.shares(ins, blk, full)
        return out

    # -- reproduce ------------------------------------------------------------------

    @one_at_a_time
    def reproduce(self, *, defect_review: str | None = None) -> int:
        """Design §8: per model, T's install and block on the 36 spent D frames through ``measure``. (a) The plain contrasts
        and (b) T's head results must equal the archives' bit for bit (else an environment mismatch: a stop for review);
        (c) T's recovery must equal 103's committed joints within 1e-9 (else a code defect; a second ends 104). U-OUT's
        install and block run on two frames (the smoke test). The measurements are saved, bound by sha256 in the record. A
        reviewed re-run removes an uncommitted lock and its rendering first; once the lock is tracked, or confirm has
        started, the reproduction never re-runs."""
        self.require_committed_code()
        state = self.load_state()
        self._recover(state)
        self.require_frozen(state)
        if any(self.tracked(self.file(name)) for name in ("lock", "preregistration")) or "confirm" in state["phases"]:
            raise PhaseError("the reproduction may not re-run once the lock is committed or confirm has started")
        block = state["phases"].get("reproduce", {})
        attempts = list(block.get("attempts", []))
        if not attempts and ("lock" in state["phases"] or any(self.file(name).exists() for name in ("lock", "preregistration"))):
            raise PhaseError("a lock or its rendering exists without a reproduction attempt")
        if attempts:
            if block.get("status") == "ended":
                raise PhaseError("104 has ended: a second reproduction mismatch")
            if defect_review is None:
                raise PhaseError("a reproduction re-run names --defect-review (a committed review or decision, written after the last attempt)")
            self.require_review(defect_review, attempts[-1]["commit"])
            if attempts[-1]["outcome"] == "environment_mismatch":
                changed = self.changed_paths(attempts[-1]["commit"])
                if changed is None or DESIGN["path"] not in changed:
                    raise PhaseError("after an environment mismatch, 104 goes on only by a reviewed design revision committed since that attempt (design §8)")
            if attempts[-1]["outcome"] in ("mismatch", "passed"):
                changed = self.changed_paths(attempts[-1]["commit"])
                if changed is None or not scientific_changes(changed):
                    raise PhaseError("a reproduction re-run after a code mismatch or a pass needs a committed fix since that attempt")
        records = self.records_103()
        reads = self.reads(records)
        inputs = self.inputs()
        frames = list(inputs.d_frames)
        for frame in frames:  # the same token sequences as 103's D prompts (design §8), before any run
            ours, theirs = one_two_prompts(frame), inputs.d_prompts(frame)
            for cue in ("ref", "two"):
                if tuple(ours[cue].token_ids) != tuple(theirs[cue].token_ids):
                    raise PhaseError(f"{frame.frame_id}: the {cue} prompt's tokens differ from D's")
        for tag in MODEL_ORDER:
            archive = reads[tag]["archive"]
            path = Path(self.root) / archive["path"]
            if not path.exists() or rc.file_sha256(path) != archive["sha256"]:
                raise PhaseError(f"{tag}: the archive {archive['path']} is missing or is not the committed record's")
        forbidden = self.guarded()
        runtimes = {tag: self.check_runtime(inputs, self.setup.models[tag]) for tag in MODEL_ORDER}
        for tag in MODEL_ORDER:
            self.snapshot_verifier(self.setup.models[tag])
        attempt = len(attempts) + 1
        for name in ("lock", "preregistration"):  # a reviewed re-run supersedes an uncommitted lock (design §8)
            if self.file(name).exists():
                _remove_durably(self.file(name))
        state["phases"].pop("lock", None)
        run_id = self._begin(state, "reproduce", {"attempt": attempt})
        provenance = self.provenance()
        results: dict[str, Any] = {}
        saved_all: dict[str, Any] = {}
        plain_tags = {cue: md1.tag(md1.ROUND_PLAIN, "PLAIN", cue, md1.NO_DIRECTION) for cue in ("ref", "two")}
        try:
            for tag in MODEL_ORDER:
                config = self.setup.models[tag]
                archive = torch.load(Path(self.root) / reads[tag]["archive"]["path"], weights_only=False)
                model = self.load(config)
                nouns, scorable = self.nouns_for(model, inputs)
                t = canonical_heads(reads[tag]["T"])
                sets = {"S0": t}
                u_out = [label for label in md1.all_heads(config.n_layers, config.n_heads) if label not in t]
                extra = {frame.frame_id: {"SMOKE": u_out} for frame in frames[:2]}
                keys = [key for frame in frames for key in self.arm_keys(frame, {**sets, **extra.get(frame.frame_id, {})})]
                ex = self.executor(state, f"reproduce|{tag}|a{attempt}", keys, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                measured = self.measure(ex, frames, sets, config, keep=t, extra=extra)
                accounting = ex.finish()
                plain_pairs = [(measured["contrasts"][f.frame_id][plain_tags[cue]], archive["contrasts"][f.frame_id][plain_tags[cue]])
                               for f in frames for cue in ("ref", "two")]
                head_pairs = [(measured["plain"][f.frame_id][cue][label], archive["plain"][f.frame_id][cue]["slices"][f"{label}@{f.p_t}"])
                              for f in frames for cue in ("ref", "two") for label in t]
                plain_equal = all(torch.equal(a, b) for a, b in plain_pairs)
                heads_equal = all(torch.equal(a, b) for a, b in head_pairs)
                magnitude = {"plain_contrasts": max(float((a.double() - b.double()).abs().max()) for a, b in plain_pairs),
                             "head_results": max(float((a.double() - b.double()).abs().max()) for a, b in head_pairs)}
                saved_all[tag] = {"contrasts": measured["contrasts"], "plain": measured["plain"]}
                shares = self.recoveries(measured["contrasts"], sets)["shares"]
                committed = reads[tag]["per_frame_d"]
                differences = {f: abs(float(shares[f]["S0"]["rec"]) - float(committed[f])) for f in committed}
                worst = max(differences.values())
                smoke = {f.frame_id: self.recoveries({f.frame_id: measured["contrasts"][f.frame_id]}, {"SMOKE": u_out})["shares"][f.frame_id]["SMOKE"]
                         for f in frames[:2]}
                results[tag] = {"T": t, "plain_contrasts_equal": plain_equal, "head_results_equal": heads_equal, "largest_differences": magnitude,
                                "max_difference": worst,
                                "frames": len(differences), "smoke_u_out": {"heads": len(u_out), "shares": smoke}, "accounting": accounting,
                                "runtime": runtimes[tag], "archive": dict(reads[tag]["archive"])}
                if not (plain_equal and heads_equal):
                    raise EnvironmentMismatch(f"{tag}: the fresh plain runs on D differ from the archive (contrasts equal {plain_equal}, T's head results equal "
                                              f"{heads_equal})")
                if set(differences) != {frame.frame_id for frame in frames} or worst > MATCH_TOLERANCE:
                    raise MismatchError(f"{tag}: T's recovery on D differs from 103's committed joints by up to {worst:.3g}")
                model = ex = archive = measured = None
                gc.collect()
        except BaseException as error:  # noqa: BLE001 - after a ledger, an incident
            ran = any(name.startswith("reproduce|") and name.endswith(f"|a{attempt}") for name in state["ledgers"])
            if not ran and not isinstance(error, (MismatchError, EnvironmentMismatch)):
                self._withdraw(state, "reproduce")
                raise
            outcome = ("mismatch" if isinstance(error, MismatchError) else "environment_mismatch" if isinstance(error, EnvironmentMismatch)
                       else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "incident")
            entry = {"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": outcome, "run": run_id,
                     "error": f"{type(error).__name__}: {error}", "results": normalized(results)}
            if saved_all:  # what this attempt measured, kept for the review
                try:
                    path = self.output_dir / "measurements" / f"reproduce-a{attempt}.pt"
                    _save_durably(saved_all, path)
                    entry["measurements"] = {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)}
                except Exception as save_error:  # noqa: BLE001 - the attempt is recorded whatever happens to its measurements
                    entry["measurements"] = {"error": f"{type(save_error).__name__}: {save_error}"}
            block = state["phases"]["reproduce"]
            block["attempts"] = attempts + [entry]
            mismatches = sum(1 for item in block["attempts"] if item["outcome"] == "mismatch")
            block["status"] = "ended" if mismatches >= REPRODUCE_CAP else ("environment_mismatch" if outcome == "environment_mismatch" else "incident")
            block.pop("running", None)
            self.write_state(state)
            self.log(f"{'STOP FOR REVIEW' if outcome == 'environment_mismatch' else 'INCIDENT'} (reproduce): {error}")
            return 2
        path = self.output_dir / "measurements" / f"reproduce-a{attempt}.pt"
        _save_durably(saved_all, path)
        self.write_file("reproduction", {"kind": "the reproduction gate: T's joint recovery on spent D through 104's measure (design §8)",
                                          "tolerance": MATCH_TOLERANCE, "models": results, "attempt": attempt,
                                          "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                          **provenance, "run": run_id})
        block = state["phases"]["reproduce"]
        block["attempts"] = attempts + [{"attempt": attempt, "commit": provenance["protocol_commit"], "outcome": "passed", "run": run_id}]
        block["status"] = "passed"
        block.pop("running", None)
        self.write_state(state)
        self.log(f"the reproduction passed: plain runs and T's head results equal the archives; max differences "
                 f"{ {tag: r['max_difference'] for tag, r in results.items()} }; U-OUT's smoke test landed; wrote {FILES['reproduction']}")
        return 0

    # -- lock -------------------------------------------------------------------

    def lock_models(self, confirmation: Mapping[str, Any], records: Mapping[str, Any]) -> dict[str, Any]:
        """Every model's plan, distinct sets, names, proxies and manifest, from the committed records alone."""
        frames = [frame_from_entry(entry) for entry in confirmation["frames"]]
        reads = self.reads(records)
        models = {}
        for tag in MODEL_ORDER:
            plan = self.plan_for(tag, reads[tag])
            sets, names = plan_arms(plan)
            manifest = sorted({key for frame in frames for key in self.arm_keys(frame, sets)})
            models[tag] = {"plan": plan, "sets": sets, "names": names, "proxies": {key: proxy(heads, reads[tag]["singleton_d1"]) for key, heads in sets.items()},
                           "manifest": manifest, "manifest_sha256": pm.sha256_text(pm.canonical_json(manifest))}
        return models

    @one_at_a_time
    def lock(self) -> int:
        state = self.load_state()
        self._recover(state)
        confirmation = self.require_frozen(state)
        reproduction = self.committed(self.file("reproduction"), FILES["reproduction"])
        self.require_committed_code()
        self.require_unchanged_since(reproduction, FILES["reproduction"])
        if state["phases"].get("reproduce", {}).get("status") != "passed" or reproduction.get("run") != state["phases"]["reproduce"]["attempts"][-1]["run"]:
            raise PhaseError("the lock needs the last reproduction attempt's pass")
        saved = reproduction.get("measurements") or {}
        if not saved.get("file") or not (Path(self.root) / saved["file"]).is_file() or rc.file_sha256(Path(self.root) / saved["file"]) != saved.get("sha256"):
            raise PhaseError("the reproduction's saved measurements are missing or are not its record's")
        if "confirm" in state["phases"] or any(self.tracked(self.file(name)) for name in ("lock", "preregistration")):
            raise PhaseError("the lock is committed (or confirm has started); it is never rewritten")
        records = self.records_103()
        frames = [frame_from_entry(entry) for entry in confirmation["frames"]]
        self.check_c4(frames)
        models = self.lock_models(confirmation, records)
        if self.production:
            for tag, model in models.items():
                for null in ("N-ALL", "N-CUE"):
                    if pm.sha256_text(pm.canonical_json(model["plan"]["nulls"][null])) != NULL_DIGESTS[(tag, null)]:
                        raise PhaseError(f"{tag}'s {null} sets are not the ones design §4 pins")
        inputs_sha256 = run102.inputs_digest(self.inputs())
        if self.production and inputs_sha256 != records["md2"].get("inputs_sha256"):
            raise PhaseError("D's frames, labels or nouns differ from 103's MD-2 record (inputs_sha256)")
        payload = {"kind": "Experiment 104's preregistration lock", "inputs_sha256": inputs_sha256,
                   "files": {"confirmation": rc.file_sha256(self.file("confirmation")), "reproduction": rc.file_sha256(self.file("reproduction"))},
                   "files_103": {name: rc.file_sha256(self.file103(name)) for name in ("md2", "discovery", "confirmation", "human_check")},
                   "modules": self.code_binding(records), "runner_sha256": rc.file_sha256(CODE_ROOT / RUNNER_PATH), "models": models,
                   "statistics": {"alpha": str(md2.ALPHA), "carries_median": md2.CARRIES_MEDIAN, "carries_frame": md2.CARRIES_FRAME,
                                  "carries_count": md2.CARRIES_COUNT, "share_median": md2.SHARE_MEDIAN, "margin": md2.MARGIN,
                                  "precondition": self.setup.precondition, "percentile": str(PERCENTILE), "n_all": N_ALL, "n_cue": N_CUE,
                                  "seed_all": SEED_ALL, "seed_cue": SEED_CUE, "bootstrap_seed": md2.BOOTSTRAP_SEED,
                                  "bootstrap_resamples": md2.BOOTSTRAP_RESAMPLES},
                   "frames": [frame.frame_id for frame in frames], **self.provenance()}
        written = self.write_file("lock", payload)
        _write_atomic(self.file("preregistration"), self.render_preregistration(_json(written)))
        state["phases"]["lock"] = {"status": "written", "commit": payload["protocol_commit"]}
        self.write_state(state)
        self.log(f"wrote the lock ({ {tag: len(m['sets']) for tag, m in models.items()} } distinct sets); it is committed after an AI integrity review")
        return 0

    @staticmethod
    def render_preregistration(lock: Mapping[str, Any]) -> str:
        lines = ["# Experiment 104: preregistration (rendered from the lock)", "",
                 f"Lock content sha256: `{lock['content_sha256']}`; protocol commit `{lock['protocol_commit']}`; design revision {lock['design']['revision']}.", "",
                 f"Scope: {lock['scope']}", ""]
        for tag, model in lock["models"].items():
            plan = model["plan"]
            lines += [f"## {tag}", "", f"- T = {plan['T']}.",
                      f"- N-ALL: {len(plan['nulls']['N-ALL'])} sets from a pool of {len(plan['pools']['N-ALL'])}; N-CUE: {len(plan['nulls']['N-CUE'])} sets from a pool of "
                      f"{len(plan['pools']['N-CUE'])}.",
                      f"- N-BEST: singleton {plan['n_best']['singleton']}, DLA {plan['n_best']['dla']}.",
                      f"- Members: { {h: s for h, s in plan['members'].items()} }.",
                      f"- Selection: {plan['selection']} (coincides {plan['selection_coincides']}).",
                      f"- {len(model['sets'])} distinct sets; manifest {len(model['manifest'])} keys (sha256 `{model['manifest_sha256']}`).", ""]
        lines += [f"Statistics: design revision {lock['design']['revision']} §5–§6, bound by the lock's digest.", ""]
        return "\n".join(lines)

    # -- run marks and recovery ------------------------------------------------------

    def _begin(self, state: dict[str, Any], phase: str, info: Mapping[str, Any]) -> str:
        run_id = uuid.uuid4().hex
        state["phases"].setdefault(phase, {})["running"] = {**dict(info), "commit": self.head(), "at": pm.utc_now(), "run": run_id}
        self.write_state(state)
        return run_id

    def _withdraw(self, state: dict[str, Any], phase: str) -> None:
        block = state["phases"].get(phase, {})
        block.pop("running", None)
        if phase == "confirm" or not block:
            state["phases"].pop(phase, None)
        self.write_state(state)

    def _recover(self, state: dict[str, Any]) -> None:
        """A model phase that died after its mark: withdrawn without a ledger; a reproduction is otherwise interrupted (it
        re-runs with a review); a confirm is restored from its record, or its result is written from the persisted models."""
        for phase in MODEL_PHASES:
            info = state["phases"].get(phase, {}).get("running")
            if not info:
                continue
            if phase == "reproduce":
                ran = any(name.startswith("reproduce|") and name.endswith(f"|a{info.get('attempt')}") for name in state["ledgers"])
            else:
                ran = any(name.startswith("confirm|") for name in state["ledgers"])
            if not ran:
                self._withdraw(state, phase)
                continue
            block = state["phases"][phase]
            if phase == "reproduce":
                record = self._verified(self.file("reproduction"))
                if record is not None and record.get("run") == info.get("run"):
                    block["attempts"] = list(block.get("attempts", [])) + [{"attempt": info["attempt"], "commit": info["commit"], "outcome": "passed", "run": info["run"]}]
                    block["status"] = "passed"
                else:
                    block["attempts"] = list(block.get("attempts", [])) + [{"attempt": info["attempt"], "commit": info["commit"], "outcome": "interrupted", "run": info["run"]}]
                    block["status"] = "incident"
            else:
                record = self._verified(self.file("confirm"))
                if record is None or record.get("run") != info.get("run"):
                    lock = self._verified(self.file("lock"))
                    if lock is None:
                        raise PhaseError("an interrupted confirm cannot be settled: the lock does not verify")
                    models = dict(block.get("models", {}))
                    for tag in MODEL_ORDER:
                        if models.get(tag, {}).get("status") != "complete":
                            models[tag] = {"status": "incident", "message": f"interrupted: the confirm run that started at {info.get('at')} never completed {tag}'s runs"}
                    block["models"] = models
                    self._write_confirm_result(lock, models, dict(info.get("base", {})), info["run"])
                block["status"] = "complete"
            block.pop("running", None)
            self.write_state(state)

    # -- confirm ----------------------------------------------------------------

    @one_at_a_time
    def confirm(self) -> int:
        lock = self.committed(self.file("lock"), FILES["lock"])
        self.require_committed_code()
        self.require_unchanged_since(lock, FILES["lock"])
        state = self.load_state()
        self._recover(state)
        if "confirm" in state["phases"] or self.file("confirm").exists():
            raise PhaseError("confirm runs once")
        confirmation = self.require_frozen(state)
        prereg = self.file("preregistration")
        if not prereg.exists() or not self.tracked(prereg) or not self.clean(prereg) or prereg.read_text(encoding="utf-8") != self.render_preregistration(lock):
            raise PhaseError("preregistration.md must be the lock's rendering, committed and unchanged")
        for name, digest in lock["files"].items():
            if rc.file_sha256(self.file(name)) != digest:
                raise PhaseError(f"{FILES[name]} is not the file the lock binds")
        records = self.records_103()
        for name, digest in lock["files_103"].items():
            if rc.file_sha256(self.file103(name)) != digest:
                raise PhaseError(f"103's {RECORDS_103[name]} is not the file the lock binds")
        if lock["modules"] != self.code_binding(records) or lock["runner_sha256"] != rc.file_sha256(CODE_ROOT / RUNNER_PATH):
            raise PhaseError("the code differs from the lock's digests")
        if canonical(lock["models"]) != canonical(self.lock_models(confirmation, records)):
            raise PhaseError("the lock's models are not the ones its records give")
        inputs = self.inputs()
        if run102.inputs_digest(inputs) != lock["inputs_sha256"]:
            raise PhaseError("D's frames, labels or nouns differ from the lock's (inputs_sha256)")
        if self.production:
            self.require_authenticated(self.ledgers_authentication())
        frames = self.c4_frames()
        self.check_c4(frames)
        runtimes = {}
        for tag in MODEL_ORDER:
            self.snapshot_verifier(self.setup.models[tag])
            runtimes[tag] = self.check_runtime(inputs, self.setup.models[tag])
        rt.assert_fresh(all_cue_sequences(frames), self.g7_sequences(inputs, state, exclude=("confirm|",)), what="the confirm barrier")
        forbidden = self.guarded(c4=False)
        base = {"kind": "Experiment 104's result (written once; the report recomputes it)", "lock_sha256": rc.file_sha256(self.file("lock")),
                "runtimes": runtimes, **self.provenance()}
        run_id = self._begin(state, "confirm", {"base": base})
        block = state["phases"]["confirm"]
        block["models"] = {}
        interrupted: BaseException | None = None
        for index, tag in enumerate(MODEL_ORDER):
            model_lock = lock["models"][tag]
            config = self.setup.models[tag]
            model = ex = None
            try:
                model = self.load(config)
                nouns, scorable = self.nouns_for(model, inputs)
                ordered = [key for frame in frames for key in self.arm_keys(frame, model_lock["sets"])]
                if sorted(ordered) != model_lock["manifest"] or len(ordered) != len(set(ordered)):
                    raise IncidentError(f"{tag}: the confirm keys are not the lock's manifest")
                ex = self.executor(state, f"confirm|{tag}", ordered, model=model, config=config, forbidden=forbidden, nouns=nouns, scorable=scorable)
                measured = self.measure(ex, frames, model_lock["sets"], config)
                accounting = ex.finish()
                path = self.output_dir / "confirm" / f"{tag}.pt"
                _save_durably(measured, path)
                score = self.score(self.recoveries(measured["contrasts"], model_lock["sets"]), model_lock, self.setup.precondition)
                block["models"][tag] = {"status": "complete", "measurements": {"file": str(path.relative_to(Path(self.root))), "sha256": rc.file_sha256(path)},
                                        "accounting": accounting, "score": normalized(score)}
                self.write_state(state)
            except BaseException as error:  # noqa: BLE001 - an incident voids this model's labels
                if not any(name.startswith("confirm|") for name in state["ledgers"]):
                    self._withdraw(state, "confirm")  # nothing ran yet: withdrawn, never spent
                    raise
                block["models"][tag] = {"status": "incident", "message": f"{type(error).__name__}: {error}", "at": pm.utc_now()}
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    for later in MODEL_ORDER[index + 1:]:
                        block["models"][later] = {"status": "incident", "message": "not run: the confirm run was interrupted", "at": pm.utc_now()}
                    interrupted = error
                self.write_state(state)
                if interrupted is not None:
                    break
            finally:
                model = ex = None
                gc.collect()
        written = self._write_confirm_result(lock, block["models"], base, run_id)
        block["status"] = "complete"
        block.pop("running", None)
        self.write_state(state)
        result = _json(written)
        self.log(f"confirm complete; the 410M answer: {result['answer']['p410']['label']}; wrote {written.name}")
        return 2 if interrupted is not None or any(entry["status"] != "complete" for entry in block["models"].values()) else 0

    def _write_confirm_result(self, lock: Mapping[str, Any], models: Mapping[str, Any], base: Mapping[str, Any], run: str | None) -> Path:
        results = {tag: {key: entry[key] for key in ("measurements", "accounting", "score")} for tag, entry in models.items() if entry["status"] == "complete"}
        incidents = {tag: entry["message"] for tag, entry in models.items() if entry["status"] != "complete"}
        return self.write_file("confirm", {**dict(base), "results": results, "incidents": incidents, "answer": self.answer(lock, results, incidents), "run": run})

    # -- the score and the answer (design §5–§6) ------------------------------------------

    @staticmethod
    def score(measured: Mapping[str, Any], model_lock: Mapping[str, Any], precondition: int = md2.PRECONDITION) -> dict[str, Any]:
        frames = sorted(measured["full"])
        weak = {f: md1.weak(measured["full"][f]) for f in frames}
        names = model_lock["names"]
        plan = model_lock["plan"]

        def rec(name: str) -> dict[str, float]:
            return {f: float(measured["shares"][f][names[name]]["rec"]) for f in frames}

        per_set = {key: {part: {f: float(measured["shares"][f][key][part]) for f in frames} for part in ("ins", "blk", "rec")} for key in model_lock["sets"]}
        medians = {key: {part: md2.median(md2.guarded(values[part], weak, frames)) for part in ("ins", "blk", "rec")} for key, values in per_set.items()}
        count = sum(1 for f in frames if not weak[f])
        out: dict[str, Any] = {"precondition": {"count": count, "threshold": int(precondition), "met": count >= int(precondition)},
                               "weak": [f for f in frames if weak[f]], "per_set": per_set, "medians": medians}
        null_values = {}
        for null in ("N-ALL", "N-CUE"):
            members = [f"{null}-{i:03d}" for i in range(len(plan["nulls"][null]))]
            null_values[null] = {f: nearest_rank([rec(name)[f] for name in members]) for f in frames}
        null_values["N-BEST"] = {f: max(rec("N-BEST-SINGLETON")[f], rec("N-BEST-DLA")[f]) for f in frames}
        out["null_values"] = null_values
        if not out["precondition"]["met"]:
            out["carries"] = None
            return out
        t = per_set[names["T"]]
        out["carries"] = md2.carries(t["rec"], t["ins"], t["blk"], weak, frames)
        carried = out["carries"]["label"] == "CARRIES"

        def family(comparisons: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
            tests = {name: md2.beats(t["rec"], values, weak, frames) for name, values in comparisons.items()}
            return {"tests": {name: {**value, "p": str(value["p"])} for name, value in tests.items()},
                    "holm": md2.holm({name: value["p"] for name, value in tests.items()}) if carried and tests else {}}

        out["specificity"] = family({"BEATS_RANDOM_HEADS": null_values["N-ALL"], "BEATS_CUE_ATTENDING_HEADS": null_values["N-CUE"],
                                     "BEATS_BEST_OTHER_HEADS": null_values["N-BEST"]})
        out["members"] = family({label: rec(f"MEMBER-{label}") for label in plan["members"]})
        out["members_margin0"] = {label: sum(1 for f in frames if not weak[f] and t["rec"][f] - rec(f"MEMBER-{label}")[f] > 0) for label in plan["members"]}
        out["selection"] = family({name: rec(name) for name in plan["selection"] if not plan["selection_coincides"][name]})
        out["selection_coincides"] = dict(plan["selection_coincides"])
        return out

    @staticmethod
    def model_answer(score: Mapping[str, Any] | None, model_lock: Mapping[str, Any], incident: str | None) -> dict[str, Any]:
        plan = model_lock["plan"]
        untested = {name: "COINCIDES" if plan["selection_coincides"][name] else "NOT_TESTED" for name in plan["selection"]}
        if incident is not None or score is None:
            return {"label": "NOT_EVALUABLE_INCIDENT", "selection": untested}
        if not score["precondition"]["met"]:
            return {"label": "CONFIRMATION_NOT_EVALUABLE", "selection": untested}
        carries = score["carries"]["label"]
        holm = score["specificity"]["holm"]
        if carries != "CARRIES":
            label = "READ_NOT_REPLICATED"
        elif not holm.get("BEATS_RANDOM_HEADS"):
            label = "READ_NOT_SPECIFIC_VS_RANDOM_HEADS"
        elif not holm.get("BEATS_CUE_ATTENDING_HEADS"):
            label = "READ_NOT_SPECIFIC_VS_CUE_ATTENDING_HEADS"
        elif not holm.get("BEATS_BEST_OTHER_HEADS"):
            label = "READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS"
        else:
            label = "READ_SET_SPECIFIC"
        tested = carries == "CARRIES"
        return {"label": label, "carries": carries,
                "nulls": {name: ("NOT_TESTED" if not tested else ("BEATS" if holm.get(name) else "NOT_BEATS"))
                          for name in ("BEATS_RANDOM_HEADS", "BEATS_CUE_ATTENDING_HEADS", "BEATS_BEST_OTHER_HEADS")},
                "members": ({label_h: ("NOT_TESTED" if not tested else ("NEEDED" if score["members"]["holm"].get(label_h) else "NOT_SHOWN_NEEDED"))
                             for label_h in plan["members"]} if plan["members"] else "NONE"),
                "selection": {name: ("COINCIDES" if plan["selection_coincides"][name] else
                                     ("NOT_TESTED" if not tested else ("BEATS" if score["selection"]["holm"].get(name) else "NOT_BEATS")))
                              for name in plan["selection"]}}

    def answer(self, lock: Mapping[str, Any], results: Mapping[str, Any], incidents: Mapping[str, str]) -> dict[str, Any]:
        out = {tag: self.model_answer((results.get(tag) or {}).get("score"), lock["models"][tag], incidents.get(tag)) for tag in MODEL_ORDER}
        p70 = out["p70"]
        if p70["label"] in ("NOT_EVALUABLE_INCIDENT", "CONFIRMATION_NOT_EVALUABLE"):
            suffix = "_POSITIVE_CONTROL_NOT_EVALUABLE"
        elif p70.get("carries") != "CARRIES":
            suffix = "_POSITIVE_CONTROL_FAILED"
        else:
            suffix = ""
        for tag in ("p410", "p160"):
            if out[tag]["label"] not in ("NOT_EVALUABLE_INCIDENT", "CONFIRMATION_NOT_EVALUABLE"):
                out[tag]["label"] += suffix
                if suffix:  # the suffix qualifies the tested member outcomes and selection verdicts too (design §6)
                    tested = ("NEEDED", "NOT_SHOWN_NEEDED", "BEATS", "NOT_BEATS")
                    if isinstance(out[tag].get("members"), Mapping):
                        out[tag]["members"] = {h: value + suffix if value in tested else value for h, value in out[tag]["members"].items()}
                    out[tag]["selection"] = {name: value + suffix if value in tested else value for name, value in out[tag].get("selection", {}).items()}
        for tag, prefix in (("p160", "T160_"), ("p70", "T70_")):
            out[tag]["label"] = prefix + out[tag]["label"]
        return out

    # -- report -----------------------------------------------------------------

    @one_at_a_time
    def report(self) -> int:
        state = self.load_state()
        self._recover(state)
        result = self._verified(self.file("confirm")) if self.file("confirm").exists() else None
        if self.file("confirm").exists() and result is None:
            raise PhaseError(f"{FILES['confirm']}'s content digest does not verify")
        lines = ["# Experiment 104: report", "", f"Scope: {SCOPE}", ""]
        if result is None:
            lines += ["No confirmation result exists yet.", ""]
        else:
            lock = self.committed(self.file("lock"), FILES["lock"])
            if rc.file_sha256(self.file("lock")) != result["lock_sha256"]:
                raise PhaseError("the result was not written under the committed lock")
            confirmation = _json(self.file("confirmation"))
            text_of = {entry["frame_id"]: entry["text_template"] for entry in confirmation["frames"]}
            scores = {}
            for tag, entry in result["results"].items():
                path = Path(self.root) / entry["measurements"]["file"]
                if rc.file_sha256(path) != entry["measurements"]["sha256"]:
                    raise PhaseError(f"{tag}: the saved measurements are not the result's")
                saved = torch.load(path, weights_only=False)
                score = self.score(self.recoveries(saved["contrasts"], lock["models"][tag]["sets"]), lock["models"][tag], int(lock["statistics"]["precondition"]))
                if canonical(score) != canonical(entry["score"]):
                    raise PhaseError(f"G0: {tag}'s score does not recompute from its saved contrasts")
                scores[tag] = score
            answer = self.answer(lock, {tag: {"score": score} for tag, score in scores.items()}, result["incidents"])
            if canonical(answer) != canonical(result["answer"]):
                raise PhaseError("G0: the answer does not recompute from the saved measurements")
            lines += self.render_result(result, lock, scores, text_of)
        lines += ["No label says that a head outside T has no causal role, or that T is the model's algorithm. \"Read\" means previous-token "
                  "attention to the cue: correlational, with no position test. Every review of this run is an AI review unless a human is named.", ""]
        _write_atomic(self.file("report"), "\n".join(lines))
        self.log("rendered report.md")
        return 0

    def render_result(self, result: Mapping[str, Any], lock: Mapping[str, Any], scores: Mapping[str, Any], text_of: Mapping[str, str]) -> list[str]:
        def num(value: Any) -> str:
            return "—" if value is None else (f"{value:.3f}" if isinstance(value, float) and math.isfinite(value) else str(value))

        answer = result["answer"]
        lines = [f"**The 410M answer:** `{answer['p410']['label']}`; members {answer['p410'].get('members')}; selection {answer['p410'].get('selection')}.", "",
                 f"- 160M: `{answer['p160']['label']}`; members {answer['p160'].get('members')}; selection {answer['p160'].get('selection')}.",
                 f"- 70M: `{answer['p70']['label']}`; selection {answer['p70'].get('selection')}.", ""]
        for tag in [tag for tag in MODEL_ORDER if tag in scores]:
            score, model_lock = scores[tag], lock["models"][tag]
            plan, names, sets = model_lock["plan"], model_lock["names"], model_lock["sets"]
            frames = sorted(score["per_set"][names["T"]]["rec"])
            weak = {f: f in score["weak"] for f in frames}
            lines += [f"## {tag}: T = {plan['T']}", "", f"- Precondition {score['precondition']['count']}/{len(frames)}; answer {answer[tag]}.", ""]
            if score.get("carries"):
                c = score["carries"]
                lines.append(f"- CARRIES: `{c['label']}`; median rec {num(c['median_rec'])}, ins {num(c['median_ins'])}, blk {num(c['median_blk'])}; frames ≥ 0.5: {c['count']}/{c['n']}.")
                for family in ("specificity", "members", "selection"):
                    tests = {name: (value["wins"], value["p"], num(value["median_difference"])) for name, value in score[family]["tests"].items()}
                    lines.append(f"- {family}: wins/p/median difference {tests}; Holm {score[family]['holm']}.")
                if plan["members"]:
                    lines.append(f"- members, margin-0 counts (frames with rec(T) − rec(T − {{h}}) > 0, weak frames lose; no force): {score['members_margin0']}.")
            for null in ("N-ALL", "N-CUE", "N-BEST"):
                values = [v for f, v in score["null_values"][null].items() if not weak[f]]
                lines.append(f"- {null} per-frame value (non-weak frames): median {num(md2.median(values) if values else None)}, max {num(max(values) if values else None)}.")
            t_rec = score["per_set"][names["T"]]["rec"]
            draws = {null: [names[f"{null}-{i:03d}"] for i in range(len(plan["nulls"][null]))] for null in ("N-ALL", "N-CUE")}
            lines += ["", "| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |", "|---|---|---|---|---|---|"]

            def row(name: str, key: str) -> str:
                cells = []
                for part in ("rec", "ins", "blk"):
                    values = md2.guarded(score["per_set"][key][part], weak, frames)
                    low, high = md2.bootstrap_interval(values)
                    cells.append(f"{num(md2.median(values))} [{num(low)}, {num(high)}]")
                return f"| {name} | {', '.join(sets[key])} | {num(model_lock['proxies'][key])} | {' | '.join(cells)} |"

            shown = ["T", "N-BEST-SINGLETON", "N-BEST-DLA", *[f"MEMBER-{h}" for h in plan["members"]], *plan["selection"], *plan["descriptive"]]
            lines += [row(name, names[name]) for name in shown]
            for null, keys in draws.items():  # the five distinct null sets with the largest measured median rec, and their proxies
                distinct = sorted(set(keys), key=lambda key: (-md2.median(md2.guarded(score["per_set"][key]["rec"], weak, frames)), int(key[1:])))
                lines += ["", f"{null}: the five distinct sets with the largest measured median rec ({len(set(keys))} distinct of {len(keys)} draws):", "",
                          "| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |", "|---|---|---|---|---|---|"]
                lines += [row(f"{keys.count(key)}", key) for key in distinct[:5]]
            lines += ["", "| frame | text | T rec | N-ALL median / 95th / max | T > N-ALL | N-CUE median / 95th / max | T > N-CUE | N-BEST |",
                      "|---|---|---|---|---|---|---|---|"]
            for f in frames:
                cells = []
                for null, keys in draws.items():
                    values = [float(score["per_set"][key]["rec"][f]) for key in keys]
                    cells += [f"{num(md2.median(values))} / {num(score['null_values'][null][f])} / {num(max(values))}",
                              f"{0 if weak[f] else sum(1 for value in values if float(t_rec[f]) > value)}/{len(values)}"]
                lines.append(f"| {f}{' (weak)' if weak[f] else ''} | {text_of.get(f, '')} | {num(t_rec[f])} | {' | '.join(cells)} | {num(score['null_values']['N-BEST'][f])} |")
            lines.append("")
        if result.get("incidents"):
            lines += ["## Incidents", "", *[f"- {tag}: {message}" for tag, message in result["incidents"].items()], ""]
        return lines


def main(argv: Sequence[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--defect-review", default=None, help="reproduce: the committed review of a re-run")
    args = parser.parse_args(argv)
    runner = runner or Runner()
    try:
        if args.phase == "reproduce":
            return runner.reproduce(defect_review=args.defect_review)
        if args.defect_review:
            raise PhaseError(f"{args.phase} takes no review")
        return getattr(runner, args.phase)()
    except PhaseError as error:
        runner.log(f"refused: {error}")
        return 1
    except IncidentError as error:
        runner.log(f"INCIDENT: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
