# Experiment 102 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Plan revision 2** (2026-10-15), **draft, under review.** It implements the design
`docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md`, revision 4 (`c97b866`).
Revision 1 (`b5bea0a`) had an independent AI plan review: **NOT READY**, one BLOCKER, eight SHOULDs and ten NOTEs.
Revision 2 applies all of them (§ Changes). The companion `2026-10-15-experiment-102-api-map.md` is a read-only survey of
the reusable code ("API map §n"). Every review cited is an AI review, not a human validation.

**Authorization basis, and what is not decided.**
- On 2026-10-15 the user answered "do it!" to the operator's recommendation "Approve 102 revision 4 and authorize only
  planning and implementation now". The operator reads this as authorizing phase 2 of the design's §10 (plan and
  implementation) and nothing else. **No model-running phase is authorized.**
- The design still reads "proposed, not decided": its §14 items are not decided by the user, and revision 4's own edits
  have not been re-reviewed. This plan assumes §14 as proposed (D12 "later": a third model now would change the code).
- The independent human expert review the operator recommended before anything is frozen has not taken place.
- § Operator defaults lists seven choices this plan makes where the design is silent or inconsistent. They are the
  operator's defaults, not the user's decisions; the user may change any of them before the freeze.
- **A process deviation.** The operator began drafting tasks 3–5 (MD-1's decision logic, the pins, part of the
  geometry, with tier-A tests) while review 1 was still open, against task 1's order. That code is uncommitted. It is
  checked against this revision before any commit, and the implementation review covers it.

## Goal

Implement the design for both models:
- MD-1 (design §4);
- the battery's geometry and every arm (§5–§6);
- calibration (§7);
- the statistics, labels and verdict (§8);
- the gates (§9);
- the phases (§10), with ledgers, isolation, incidents and one-shot protection.

## Architecture

- **`src/neural_decompiler/read_discovery.py`** (`md1`): MD-1's decision logic as pure functions over measurement
  tables, and MD-1's round specifications. It never loads a model and never runs a forward pass.
- **`src/neural_decompiler/read_transfer.py`** (`rt`): model configurations and reads; the freeze and G7; the k-general
  geometry; baselines; the literal arm tables; the sanctioned forward and gradient entry points; per-run records;
  calibration; the stage-1 table; statistics; labels, verdict and gates.
- **`experiments/102-blind-read-discovery-transfer/run.py`**: the phases `validate`, `freeze`, `contract`, `retrodict`,
  `discover`, `calibrate`, `lock`, `stage1`, `confirm`, `report`. Its loaders for D, the exclusions and the earlier
  ledgers are injectable for tests; production refuses injected loaders.
- **Tests:** `tests/test_read_discovery.py`, `tests/test_read_transfer.py` (tier A); `tests/test_experiment_102_runner.py`
  (tier B); 70M smoke tests on spent prompts (tier C); `tests/test_pythia_160m_contract.py` (run only in the authorized
  contract phase, § Testing).
- **The pins.** 102's `FROZEN_BLOBS` holds 101's twenty modules plus `read_intervention.py`, `candidate_screening.py`,
  `behavior.py` and `provenance.py`, at their blobs at `c97b866` (API map §7), checked by `rt.assert_frozen_blobs()`
  before anything is loaded. No pinned module is edited.

## Reuse (API map §1–§12)

| need | reused as is | 102's own code |
|---|---|---|
| models | `models.load_model`, `PYTHIA_70M`, `PYTHIA_160M` (loaded by SHA; the 160M cache has no `refs/`) | `ModelConfig.check`; a counted load per spec in each launcher |
| tokenizer | `AutoTokenizer.from_pretrained(model_id, revision=…)` | the tokenizer digest check |
| frames, prompts | `pm.Frame`, `pm.Prompt`, `pm._build_new_frame`; D from `ul.load_frozen_inputs(...).pool`, filtered by `ri.TEMPLATE`, with 101's labels (`ref`, `cardinal:pl`, `three`, `many`) | C's frames rebuilt from the tokenizer |
| forward with edits | `pm.run_patched`, `pm.capture_prompt` and their landing and zero-outside-change checks; sites `RESID_PRE.L{l}`, `RESID_POST.L{l}`, `L{ll}.H{hh}`, `L{ll}.MLP`, `ATTN_PATTERN.L{l}` | `rt.run_arm`, `rt.run_patch`, `rt.capture_plain` |
| gradients | none exist (API map §5) | `rt.grad_at_sites` (computation 9) |
| contrasts | `rd.NounSet.build(pm.Weights.from_model(model), exposed, ())`, `NounSet.contrasts` (float64), 79 scorable nouns | KL and noun mass at run time |
| head weights | `ht.HeadWeights.from_model(model, layer, head)` with **explicit** layer and head (an AST test); `atp.ReferenceRow`, `ht.reconstruct_head_result` (G5) | — |
| 70M's primary read | `ri.read_geometry(FrozenInputs.lock_011)`, pinned by `rc.LOCK_DIGESTS["lock_011"]` (`769bfeac…`) | — |
| k = 1 pair quantities | `ri.pair_quantities`, `ri.layer_norm_records` | k-general `rt.pair_geometry` (equal to `ri`'s for k = 1, a tier-A test) |
| ISO | `cr.sha_gaussians`, `cr.project_off`, `cr.unit` | 102's tag, projected off `𝟙` and `V` |
| statistics | `ri.binomial_tail`, `ri.holm_decisions`, `ri.median`, `ri.ratio`, `ri.bootstrap_index(…, seed=20261015)`, `ri.median_with_interval`, `ri.binomial_power`, `ri.encode_nonfinite` | the 102 families, PS, PT, labels |
| state, digests | `rr.write_state_atomic`, `rr.save_durably`, `rd.load_results_state`, `rc.content_digest`, `rc.tensor_digest`, `rc.file_sha256`, `rc.program_blob_sha1`, `pm.canonical_json` (NaN raises: encode first) | per-model ledgers |
| freeze | `ri.exclusions_from_committed`, `ri.candidate_status` with `ri.PRODUCTION` | the 101-adjective and 101-text rules for 61–96 only; `FLAGGED`; the human check |

**Never route 160M through 70M-bound code** (API map §13). `rt`, `md1` and `run.py` never use `ul.ModelPrograms`,
`rd.capture_frame_020`, `ri.capture_reference`, `ri.head_delta`, `ri.capture_sites`, `ri.run_arm`,
`rd.head_output_change` or `rd.ReadoutProgram`; a tier-A test walks their syntax trees.

## Each model's reads (review B1)

| model | role | read | `V` | write axes for `P_W` | source and check |
|---|---|---|---|---|---|
| 70M | **primary** (READ, OFF, PTX, NEG, the ladder, DX, MD, GRAD, B, PS, PT, every secondary arm) | **C004's variable**: 011's `w_c` at `RESID_PRE.L3` | span{`w_c`} | 011's `d̂_T` (`axes_vectors.T`), centred | `ri.read_geometry(lock_011)`; the lock's digest `769bfeac…`; G1: `w_c` equals 101's within 1e-9 and recomputes from the weights within 1e-9 |
| 70M | **positive control** (BREAD, BOFF; H's comparison against BREAD) | MD-1's 70M read | MD-1's `V` | MD-1's `d̂_T^h` | the committed MD-1 record; G1 from the weights within 1e-9 |
| 70M | H (held-out) | MD-1's (e′) axis for `L03.H04` on 70M's D | `V^(−)` | — | the committed MD-1 record |
| 160M | primary, and H | MD-1's 160M read and its (e′) axis | MD-1's `V`, `V^(−)` | MD-1's `d̂_T^h` | the committed discovery record; G1 from the weights within 1e-9 |

- `RETRODICTION_EXPECTED = {"layer": 3, "read_set": ["L03.H04"]}`; `cos(w_c^{MD-1}, w_c^{011})` is reported.
- 70M's `NOT_EVALUABLE_AS_SITE_TEST` is decided from 011's geometry on D (in calibration, before any C prompt); 160M's
  from MD-1's (e‴).
- Tier-A tests: 70M's READ arm is built from 011's `w_c`; BREAD from the MD-1 record's; 160M's READ from the discovery
  record's.

## Global constraints

- **Model-agnostic code.** Shapes, counts and labels come from `ModelConfig`; labels from
  `candidate_screening.canonical_component_id` (`md1.head_label`). Tier-A tests run labels, keys and schedules at
  12 × 12 × 768.
- **Numerics.** Float64 geometry from float32 captures; float32 replacements of the captured slice's shape (`[1,1,d]`
  for residuals, `[1,1,1,d]` for heads); `NounSet.contrasts` everywhere (G6 included); `rc` digests; non-finite numbers
  encoded before `canonical_json`.
- **The scientific-path rule** (review S2). Scientific paths: `src/` and `experiments/102-…/run.py`. Non-scientific: the
  phase files of § Phases, the experiment README and `evidence/`. Every phase record carries its protocol commit, and
  every dependent phase refuses to run if a scientific path changed since the record it depends on (101's
  `validate_lock(changed_paths=…)` pattern). The MD-1 record's protocol commit therefore binds `md1`, `rt` and `run.py`.
- **Phase discipline.** 101's three failure classes (refusal exit 1, stop for review exit 3, incident exit 2); a ledger
  on disk before any prompt of a round; atomic state; no incident with a result. Repeats only as § Phases allows.
- **No outcome before its phase.** No code, test or script runs a C or reserve prompt before `stage1`, or any 160M
  number-agreement prompt before `discover`. Guards identify prompts by token sequence.
- **Environment.** `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`, the repository's `.venv`, 4 threads; never `uv run`
  or `uv sync`; versions and runtime equal to 101's lock run's. Prerequisite: `outputs/experiment-020/results.json`
  restored from 023's committed archive (`69d726ac…`) for `ul.load_frozen_inputs`.

## Constants (a tier-A test pins every one)

- **Identity:** `EXPERIMENT = "102"`, `EXPERIMENT_DIR`, `DESIGN = {path, 4, c97b866}`, `PLAN = {path, revision, commit}`.
- **Models:** `P70 = ("p70", PYTHIA_70M, 6, 8, 512, 64)`, `P160 = ("p160", PYTHIA_160M, 12, 12, 768, 64)`; the fixed
  model order within every phase: 70M, then 160M.
- **Snapshots** (sha256 of each file, checked in every launcher's preflight):

  | file | 70M (`e93a9faa…`) | 160M (`582159a2…`) |
  |---|---|---|
  | `config.json` | `00205023…` | `76eb2751…` |
  | `model.safetensors` | `3da38833…` | `bbaae5c0…` |
  | `special_tokens_map.json` | `6f50ab5a…` | `6f50ab5a…` |
  | `tokenizer.json` | `c24618a1…` | `c24618a1…` |
  | `tokenizer_config.json` | `70e38394…` | `70e38394…` |

  (Full digests in `rt.SNAPSHOT_SHA256`.)
- **011's lock:** `LOCK_011_SHA256 = "769bfeac…"` (`rc.LOCK_DIGESTS["lock_011"]`).
- **Cues:** `REF = ("one", 581)`, `PLURAL = ("two", 767)`, `STRATUM = (("three", 1264), ("many", 1142))`.
- **Frames:** D's 36 ids in pool order (API map §2); `D_SPLIT_TAG`; `C_FROM_101 = 37…60`; `NEW_CANDIDATES` 61–96
  (design §15 verbatim; a tier-A test reads them back from the design); `FLAGGED = {73, 74, 80, 81, 82, 83, 84, 85, 86,
  87, 88, 89, 92, 93, 95, 96}`; `N_NEW = 12`.
- **Smoke and neutral inputs** (design §3.3; review S8):
  - `SMOKE_TEXTS = ("Ross and Una sorted {cue} dotted", "Seth and Ivy kept {cue} silent")` (`p_c` 5, single-token
    adjectives), with `SMOKE_CUES = ((" red", 2502), (" blue", 4797))`: no number cue, so no number-agreement prompt
    reaches 160M through a smoke; never analysed. 70M's smokes may also use one spent D frame, as 101's did.
  - `NEUTRAL_PROMPTS = ("The river ran quietly past the old mill", "She opened the window and looked outside", "Rain
    fell on the roof all night long", "The library closes early on Sundays")`, and for the L0 identity the pair
    `("The river ran quietly past the old mill", "The river ran slowly past the old mill")`.
- **MD-1:** the thresholds of `md1.THRESHOLDS`; `RETRODICTION_EXPECTED`; `md1.VERSION = "MD-1 v1"`.
- **Statistics:** `N = 36`; `WEAK_SHIFT = −1.0`; `PRECONDITION = 30`; `HOLM_ALPHA = 1/40`; thresholds by rank
  (`rt.holm_thresholds`: 25; 26/25; 26/26/25; 26/26/26/25); floors and criteria as design §8; `WORST` (§ Statistics);
  bootstrap 10,000, seed 20261015, ranks 250 and 9,750.
- **Tolerances:** 70M's G3 1e-4, G5 1e-4 (row) and 1e-3 (output along `d̂_T`) (101's); G1 1e-9 and 1e-12; G2 1e-4
  (1e-6 for unit vectors); the gradient's `c̄` gap 1e-4 (recorded; above 1e-3 a calibration trigger); 160M's G3 and G5
  from the committed contract record.

## The canonical computations (one implementation each)

1. **Recovery** (design §4). `md1.recovery`; statistics are `ri.median` over non-weak frames (`md1.median_over`).
2. **Profile and layer.** For `L = 0 … n_layers − 1`, patch `RESID_PRE.L` at `p_c` (and, separately, at `p_t`) with the
   other run's captured value; `R_c(n_layers) := 0`; `md1.layer_profile`. G0: the `L = 0` patch at `p_c` reproduces the
   other prompt's contrasts bit for bit.
3. **Heads.** Attention from every plain run's `ATTN_PATTERN.L@p_t` (every layer), mean of the `ref` and `two` runs,
   median over D1; singleton patches of every head's `L{l}.H{h}@p_t` on D1 and D2, both directions; joint patches of
   every distinct prefix under attention thresholds {0, 0.1, 0.2} (`md1.required_prefixes`) on D1 and D2;
   `md1.decide`; `md1.robustness_map`.
4. **The read.** `md1.output_axis` over D's `L{L*}.H{h}@p_t` changes (`two` run minus `ref` run); `md1.read_covector`
   with `ht.HeadWeights.from_model(model, L*, h)`; `md1.orthonormal_span`; the held-out axis over the 72 (`three`,
   `many`) pairs; P1's R² with `A_c` and `σ_c` from the `ref` run; the position geometry (`md1.position_geometry`,
   `md1.position_evaluable` of `‖R_⊥‖/‖R‖` over D).
5. **Naive selections, with signs** (review S1). Contributions are signed **in the direction of the shift**:
   - DLA: per D1 frame, `dla_h = ⟨γ_f ⊙ C(ΔT_h), ū⟩/σ_ref` with `ū` the mean of the scorable `NounSet.dw` rows (`dw = W_U[sg]
     − W_U[pl]`) and the final LayerNorm from `pm.Weights`; the score is the median of `dla_h/Δc_full` (positive for a
     head that carries the plural shift);
   - attribution patching: per D1 frame, `atp_h = ⟨ΔT_h, ∂c̄/∂T_h⟩` at the `ref` run, scored as the median of
     `atp_h/Δc_full`;
   - ATTN: the highest median attention `p_t → p_c` in any layer; TOP: the highest singleton recovery in any layer;
   - `md1.naive_selections`, ties canonical. A tier-A test pins the sign on a synthetic head that carries the shift.
6. **Pair quantities and edits** (design §5). `rt.pair_geometry`: `Δx`, `R`, `s`, `off_c`, `û_off`, `R_⊥`,
   `R̃_⊥ = s·R_⊥/‖R_⊥‖`, `Δx̂_c`; `rt.realized_rho`; `λ_{u,f} = ⟨u, û_off⟩`. Every arm's replacement, site, position,
   capture sites and G2 targets come from one function, `rt.arm_edit(arm, frame_state, reads)`, driven by the literal
   arm table.
7. **Baselines** (design §5), frozen at calibration from D: MD; PC1 (right-singular vector of the 108 stacked,
   per-vector-centred cue changes); LDA (`λ = tr(Σ_W)/d`, classes: centred `x(p_c)` of the 36 `ref` runs and the 108
   plural runs); GRAD (computation 9); NAT/DORM (`P_nat` at 95 %; k = 1 only); W^h for every other head of `L*` (its
   `d̂_T^h` from D); the naive heads' reads (each `d̂_T^{h'}` from D at its own layer). Each unit, centred, oriented by
   `δ_D` (DORM by `ŵ`; W^h by `δ_D`). ISO: `ISO_TAG = "102|iso|{model}|{frame_id}|{j}"`, projected off `𝟙` and `V`.
8. **Head arms and clamps** (any layer):
   - HEAD-NEC/SUF replace `T`'s results at `p_t` in the plain prompt with those captured in the same frame's
     NEC-READ/SUF-READ run. This computes 101's head arm exactly (the edit at `p_c` leaves `p_t`'s layer-`L*` input and
     query unchanged), in the model's float32 arithmetic rather than 101's float64 delta: a recorded deviation (N2).
   - The -V variants: `δ_h = A_meas[p_c]·(LN(x + e) − LN(x)) W_V^h W_O^h`, with the plain run's captured row.
   - ABH, ABH-PT and PTX clamp `T`'s results at `p_t` to the plain run's captures in the same pass as the residual edit
     (different hooks).
9. **Gradients** (`rt.grad_at_sites(model, prompt, sites, nouns)`; review S1). Outside `torch.inference_mode`, in eval,
   inside `capture.scoped_hook_settings(model, InstrumentationSettings(use_attn_result=True))`; one forward and **one
   backward pass per prompt**, with every requested site a leaf (`act[0, p].detach().clone().requires_grad_(True)`
   written into a cloned activation); `c̄` = the mean over scorable nouns of `logp[sg] − logp[pl]` at `p_t` in float64;
   `torch.autograd.grad(c̄, leaves)`. It records `c̄` against the plain run's contrast mean (the gap). Uses: GRAD at
   `RESID_PRE.L*@p_c` on D's `ref` and `two` prompts in `calibrate` (72 passes per model); attribution at every head's
   `L{l}.H{h}@p_t` on D1's `ref` prompts in `retrodict` and `discover` (18 passes per model). Each pass is a ledgered key.
10. **Per-run records.** The 79 contrasts; `KL(P_plain ‖ P_arm)` of the full next-token distribution at `p_t` against the
    arm's own plain run (`ref` or `two`), and the change in the total probability of the 158 scorable noun forms (the
    design's "non-noun probability change" is its negative), both computed at run time and saved as scalars; the
    captures of § The capture set; G2's values; the footprint `‖γ_l ⊙ e‖/σ(x′)` with `γ_l` the attention LayerNorm gain
    of the block whose input is edited (`ri.layer_norm_records`); the logits' digest.
11. **Calibration's frozen quantities** (design §7): `e₉₀` of the leave-one-rung-out error and `ε = max(0.05, e₉₀/4)`;
    the pooled curves on {−1, −0.5, 0, 0.25, 0.5, 0.75, 1}; `τ(ρ)`; D's median OFF effects; `ε_noun`; every frozen
    direction's float64 vector and digest; 70M's position evaluability from 011's geometry. Weak D frames are excluded
    from these, with their count (§ Statistics).
12. **The PT table** (design §8.4): per C frame and model, the `ρ`s, `λ`s, predictions (pooled curve at `ρ` plus `λ`
    times D's median OFF effect), tolerances, uninformative flags and the precondition; canonical JSON with
    `content_sha256`.
13. **The statistics** (design §8): § Statistics.

## MD-1's execution (review S1)

MD-1 runs in fixed rounds, each with its own ledger written before it runs, under a launcher that computes each round's
allowed keys itself, from the round specification and the saved measurements of earlier rounds:
- **Round 0 (plain):** `ref`, `two`, `three` and `many` on all 36 D frames (144 runs), capturing every layer's
  `ATTN_PATTERN@p_t`, every head's result at `p_t`, `RESID_PRE.L` at `p_c` and `p_t` for every `L`, and
  `RESID_PRE.L*`-candidate inputs at `0…p_t` (all layers' inputs at all positions, for G5 and P1). Step (a) is decided;
  if it fails, the phase records `BEHAVIOR_ABSENT` and stops: nothing else follows from a model without the behavior.
- **Round 1 (profile, singletons, attribution):** the profile patches at `p_c` and `p_t`, every layer, both directions
  (`2 × n_layers × 2 × 36`); every head's singleton at `p_t`, both directions, on D1 and D2 (`n_layers·n_heads × 2 × 36`);
  the 18 attribution backward passes. **Round 1 runs to completion whatever the profile shows**, so that the reports and
  the robustness map exist after any stop.
- **Round 2 (joints):** the joint patches of `md1.required_prefixes` at `L*` (the profile's argmax, which the map's
  thresholds cannot move: they decide only whether it is CONCENTRATED), on D1 and D2, both directions. Round 2 runs even
  after a (c) stop, so that the map's lower-threshold cells are computable.
- **Decision:** `md1.decide`, the read (computation 4), `md1.robustness_map`, the naive selections — all from the saved
  measurements, after the rounds. A stop is a completed result, written with its label (exit 0).
- **Keys** follow a pinned grammar: `MD1|{round}|{kind}|{detail}|{direction}` appended to the prompt key, e.g.
  `…|MD1|R1|PROFc|L03|INS`, `…|MD1|R1|HEAD|L03.H04|BLK`, `…|MD1|R2|JOINT|L03.H04+L03.H02|INS`, `…|MD1|R1|GRAD|HEADS|-`.
- **Passes:** 160M about 144 + 1,728 + 10,368 + 18 backward + ≤ 1,000 joints; 70M about 144 + 864 + 3,456 + 18 + ≤ 500,
  plus the retrodiction's read check (BREAD/BOFF and their plain runs on D, 144 runs).

## The capture set (review S3)

- **Every arm** captures the logits and, at each position it edits, the edited layer's input or output (the landing), and
  for G3 the block that follows the edit: for an edit at `RESID_PRE.l@p`, `RESID_POST.l@p`, every head of `l` at `p` and
  `L{ll}.MLP@p`; for an edit at `RESID_POST.L*@p` with `L* < n_layers − 1`, the same for block `L* + 1`. It also
  captures `T`'s results at `p_t` and `ATTN_PATTERN.L*@p_t` (the manipulation check). The sites are derived from
  `rt.arm_edit`, not listed by hand.
- **The plain `ref` and `PL@w` runs** also capture `RESID_PRE.l@p_c` for every layer (the naive reads, NEC-UP's realized
  `ρ`), every head's result at `p_t`, and `RESID_PRE.L*@0…p_t` (G5's recomputation, as 101).
- **Storage** (review N1): about 92 KB per arm run and 0.5 MB per plain run on 160M; about 0.5 GB per 160M phase and
  0.2 GB per 70M phase. Measurements are saved per frame durably (`rr.save_durably`) and digested, not held to the end.

## The freeze (review S6)

- **Tokenizer only.** 37–60 are rebuilt with `pm._build_new_frame` and checked by `ri.candidate_status` with
  `ri.PRODUCTION` and the running `taken` map over candidates 1–60 in order, exactly as 101's freeze; their eligibility
  must reproduce 101's committed record (a refusal otherwise). 61–96 are checked the same way, with frames named
  `coordinated-adjective-102-{nn}`, plus the 101-adjective rule and the 101-text rule (61–96 only).
- **Selection.** The candidate list is 37–60, then 61–96 in order. A candidate is selected if it is eligible, not in
  `FLAGGED` and marked **keep** in the human check; the first 36 such frames form C.
- **The human check** (`experiments/102-…/human-linguistic-check.json`): performed by the user or a person the user
  names, and committed by the user before the freeze; for each candidate it may cover, `keep` or `flag` with a reason,
  and the checker's name and date. **The freeze refuses unless every selected frame has an explicit `keep`**: a
  replacement can never enter unchecked. Fewer than 36 selectable frames is a `FreezeShortfall` (exit 3, nothing
  written). This is a new obligation for the user, created by the design's §15 (operator default O4).
- **`confirmation-v1.json`** holds the frames (ids, token ids, `p_c`, `p_t`, texts) in order, the eligibility of all 60
  candidates with each failed rule, the human check's sha256, the cue order and the exclusion sources' digests. **The S2
  manifests and arm schedules are not in it**: they depend on the discovery and are bound by the lock (review S5).
- **G7's token-sequence isolation** (`rt.assert_fresh`; review N5): every C and reserve prompt's token-id sequence (four
  cues) against every prompt executed before, reconstructed from the frame sources (the pool, the 006–020
  confirmations, 022's, 023's and 101's frames) and the local ledgers (whose committed digests are checked where they
  exist: 020–025 and 101), plus 102's own retrodiction, discovery, calibration and smoke ledgers. A ledger key whose
  frame is in no source fails closed. 005–019's ledgers have no committed digest; that is recorded.

## Phases and control flow (reviews S2, S5)

| phase | authorization | requires | runs | writes; who commits |
|---|---|---|---|---|
| `validate` | none | — | nothing; the real loaders (D's ids and order, the split, the ledger digests, 011's digest) | nothing |
| `freeze` | none | the committed human check | the tokenizer only | `confirmation-v1.json` (operator, after review) |
| `contract` | **0** | the freeze committed | 160M on the neutral prompts and the L0 pair only | `contract-v1.json` (operator, after review) |
| `retrodict` | **1** | the contract committed | 70M on D: MD-1's rounds, then the read check | the retrodiction record; on a pass, `md1-record.json` (**the user commits**) |
| `discover` | **2** | the MD-1 record committed, unchanged, no scientific path changed since | 160M on D: MD-1's rounds, once | `discovery-160m.json` (**the user commits**) |
| `calibrate` | **3** | the discovery record committed (or a 160M stop recorded) | each model on D, every arm, GRAD | `calibration-v1.json` (operator, after review) |
| `lock` | none | the calibration committed | no forward; the weights (G1) | `preregistration-lock.json`, `preregistration.md` (**the user commits**) |
| `stage1` | **4** | the lock committed | REF, PL, stratum PL on C, each model | stage-1 states and the PT table (**the user commits**) |
| `confirm` | **5** | the stage-1 files committed | the barrier; every stage-2 run once | measurements and the result |
| `report` | none | a completed confirm or an incident | no forward; the weights (G6) | `report.md` |

- **The user commits** are checked as "committed, unchanged, verifies, and no scientific path changed since" — one git
  identity cannot prove who committed (review N7); the phase README records the manual step. Commits are unsigned
  (operator default O7).
- **`contract`:** refusals (the freeze not committed; the model's sizes; the snapshot hashes); a **stop for review** if
  NOOP is not bit for bit, the L0 identity fails, the parallel-block identity exceeds 1e-2, or the backward pass fails;
  otherwise it records the architecture, the identities' maxima, the G2 float32 floor of a REPLACE edit, a timed forward
  and backward pass, and 160M's G3/G5 tolerances (the larger of 70M's and 10× the measured maximum). The runner's phase
  is the only producer of `contract-v1.json`; `tests/test_pythia_160m_contract.py` calls the same code.
- **`retrodict`:** refusals (preconditions, the scientific-path rule); incidents after a round's ledger (G0, a landing
  failure, an exception); a failed pass rule is recorded as a completed result `RETRODICTION_FAILED` (exit 3). Repeats,
  enforced by the phase rules:
  - **defect:** only after a recorded failure or incident, when a scientific path changed and `md1.THRESHOLDS` and
    `md1.VERSION` did not, with a review file named in the state;
  - **revision:** once, only after a recorded `RETRODICTION_FAILED`, with `md1.VERSION = "MD-1 v2"`, the changed rule,
    its principle, and a fresh authorization 1;
  - never once `discover` has started; a defect found after the discovery makes the 160M verdict `NOT_INTERPRETABLE`
    and is never fixed by a re-run.
- **`discover`:** refusals (the MD-1 record not committed or changed, a scientific path changed since it, the contract
  not committed); incidents after a ledger (→ 160M `NOT_INTERPRETABLE`); a stop is a completed result. **After a 160M
  stop** (`BEHAVIOR_ABSENT_160M` or an MD-1 stop) the 70M battery continues: `calibrate`, `lock`, `stage1`, `confirm`
  and `report` for 70M only; the 160M verdict is the stop label (operator default O3).
- **`calibrate`:** revision triggers (design §7): a gate failure on any arm; `‖off_c‖ < s` in more than 6 of 36 D frames;
  more than 6 weak D frames; a non-finite fraction in a non-weak frame; a gradient gap above 1e-3. A trigger stops the
  phase (exit 3, no file). **Re-run** (operator default O2): only after a recorded stop or incident, at a new commit, with
  MD-1, `T` and the discovery record untouched, and a fresh authorization 3.
- **`lock`** binds: the confirmation, contract, MD-1, discovery and calibration records with their sha256s; every frozen
  direction of each model; `ε`, `τ(ρ)`, the pooled curves, the OFF medians and `ε_noun`; each model's literal arm
  schedule with classes and its S1 and S2 manifests; the tolerances, labels, scope string and gatekeeping orders; the
  protocol commit. `stage1` and `confirm` validate the lock (digest, rendered preregistration, scientific paths).
- **The barrier before stage 2** follows 101's: refusals for files, tree, lock, runtime, pins and isolation; incidents
  for G1 and digests, the stage-1 record, the committed files, a stage-2 key already in a ledger.

## The arm tables (review S7)

`rt.ARM_TABLE` is a literal, pinned in tier A, with these columns: name, prompt (`ref` or the cue), site, position,
edit, class (verdict, qualifier, secondary), families, and order. Per frame and model the runs are, in this order (k = 1):

| order | arm | prompt | site, position | edit | class | families |
|---|---|---|---|---|---|---|
| 1–2 | REF, PL | ref, two | — | none | verdict | references |
| 3 | NOOP | two | `RESID_PRE.L*@p_c` | `x_pl` | verdict | G3 |
| 4–5 | NEC-READ, SUF-READ | two, ref | `RESID_PRE.L*@p_c` | `x_pl − R`, `x_ref + R` | verdict | R, I, M |
| 6–7 | NEC-OFF, SUF-OFF | two, ref | same | `∓ s·û_off` | verdict | R, I |
| 8–9 | NEC-PTX, SUF-PTX | two, ref | `RESID_PRE.L*@p_t` + clamp `T@p_t` | `∓ R̃_⊥` | verdict | position |
| 10 | SUF-NEG | ref | `RESID_PRE.L*@p_c` | `x_ref − R` | verdict | direction; ladder −1 |
| 11–18 | NEC/SUF-LM50, -L25, -L50, -L75 | two, ref | same | `x_pl − qR`, `x_ref + qR` | qualifier | PS, PT |
| 19 | NEC-AMP | two | same | `x_pl + R` | qualifier | PS, PT (ladder −1) |
| 20–25 | NEC/SUF-DX, -MD, -GRAD | two, ref | same | `∓ s·u` | qualifier | B (DX), PS, PT |
| 26–29 | NEC/SUF-HREAD, NEC/SUF-HOFF | two, ref | same | with `R^(−)`, `s^(−)`, `û_off^(−)` | qualifier | H |
| 30–33 | NEC/SUF-BREAD, NEC/SUF-BOFF (70M) | two, ref | same | with MD-1's 70M read | qualifier | PC |
| 34–35 | NEC-PT, SUF-PT | two, ref | `RESID_PRE.L*@p_t` | `∓ R` | secondary | §8.9 |
| 36–37 | NEC/SUF-ABH-PT | two, ref | `RESID_PRE.L*@p_t` + clamp | `∓ R` | secondary | §8.9 |
| 38–39 | NEC/SUF-WPT | two, ref | `RESID_POST.L*@p_t` | `∓ P_W R` | secondary | §8.9 |
| 40–41 | PC-SWAP-PL, PC-SWAP-REF | two, ref | `RESID_PRE.L*@p_c` | the other prompt's `x` | secondary | — |
| 42–45 | NEC/SUF-PC1, NEC/SUF-LDA | two, ref | same | `∓ s·u` | secondary | §8.9 |
| 46–53 | NEC/SUF-IX-{MD, PC1, LDA, GRAD} | two, ref | same | `∓ ⟨CΔx, u⟩u` | secondary | §8.9 |
| 54–55 | NEC/SUF-DX-FP | two, ref | same | DX at the footprint-matched length | secondary | §8.9 |
| 56–59 | NEC/SUF-NAT, NEC/SUF-DORM | two, ref | same | design §6 | secondary | PS (no force) |
| 60–75 | NEC/SUF-ISO-1…8 | two, ref | same | `∓ s·v_j` | secondary | PS (no force) |
| … | NEC/SUF-W-{h}, NEC-WS-{h}, per other head of `L*`, canonical order | two, ref | same | `∓ s·ŵ^h`; the swap of `h`'s coordinate | secondary | §8.9 |
| … | NEC/SUF-{ATTN, DLA, TOP} (if outside `T` and distinct) | two, ref | `RESID_PRE.l'@p_c` | that head's read swap | secondary | §8.9 |
| … | HEAD-NEC, HEAD-SUF, HEAD-NEC-V, HEAD-SUF-V | two, ref | `T@p_t` | computation 8 | secondary | head share |
| … | ABH-NEC, ABH-SUF | two, ref | `RESID_PRE.L*@p_c` + clamp | `∓ R` | secondary | other readers |
| … | NEC/SUF-SITE (if `L* < n_layers − 1`) | two, ref | `RESID_POST.L*@p_c` | `∓ R` | secondary | layer control |
| … | NEC/SUF-PREV | two, ref | `RESID_PRE.L*@p_c − 1` | `∓ R` | secondary | attention-gain law |
| … | NEC-UP (if `L* ≥ 1`) | two | `RESID_PRE.(L*−1)@p_c` | `−R` | secondary | mediation |
| … | stratum PL, NEC/SUF-READ, NEC/SUF-OFF | three, many (ref for SUF) | `RESID_PRE.L*@p_c` | as for `two` | secondary | stratum |

Tags are `ARM@cue`, with canonical head labels (`NEC-W-L10.H03@two`). `rt.run_arm` checks that the tag fits the prompt.
About 123 runs per frame for 70M and 131 for 160M.

## Statistics (reviews S3, S4)

- **Weak frames.** A frame is weak for a cue when that cue's `Δc_full > −1` (strict). A weak frame fails every count,
  takes the worst value in every one-sided median, and is excluded, with its count, from direction-free summaries.
  Ties fail (strict inequalities).
- **`WORST`:** −∞ for `N`, `S`, `Z′`, `A_neg`, `B`, `H` and the read check's `N`, `S`; +∞ for H's two non-inferiority
  differences (`F(NEC-HREAD) − F_rem`, `F_ins − F(SUF-HREAD)`); +∞ for `F_rem` and −∞ for `F_ins` in M; both +∞ and −∞
  for PS's signed median (design §8.3); a disagreement in PT and in every agreement count.
- **Calibration and weak D frames.** Their fractions are computed and flagged (101's `fractions_for_weak` on); they are
  excluded from `e₉₀`, `τ(ρ)`, the pooled curves, the OFF medians and `ε_noun`, with their count.
- **Voiding** (operator default O1, resolving design §8.3 against §9): voiding is **per arm, for every frame** — a gate
  failure of an arm in any frame voids that arm entirely; there is no per-frame exclusion. A voided verdict arm makes
  the model's label `NOT_INTERPRETABLE`; a voided qualifier arm makes every qualifier it serves `NOT_EVALUABLE`; a voided
  secondary arm is reported void. §8.3's "cannot be evaluated" then applies to weak frames only.
- **Gate map:**

  | gate | before a ledger | in `retrodict`/`discover` | in `calibrate` | in `confirm` |
  |---|---|---|---|---|
  | G0 | — | incident | — | — |
  | G1 | phase incident | phase incident | phase incident | phase incident |
  | G2, G3, G5 | — | landing failure: incident | revision trigger | voiding by class |
  | G6 | — | — | — | incident |
  | G7 | refusal | incident after the ledger | incident after the ledger | incident after the ledger |

- **Gatekeeping:** 160M serial (R, I; position, direction; B, H); 70M stage 1 then one Holm stage over position,
  direction, B and H; a family that is not evaluable is dropped and Holm runs over the rest (thresholds by rank). A family
  passes only if its count passes Holm and its floor (and H's non-inferiority) holds. Position and direction are tested
  whenever R and I pass, whatever M shows; PS and PT are evaluated whenever R and I pass (k = 1), and are `NOT_REACHED`
  otherwise. PC is `NOT_EVALUABLE` after a voided BREAD/BOFF arm, a failed 70M precondition, or a 70M verdict-arm failure.
- **Stratum:** each cue's weak status from its own `Δc_full`; R and I counts and medians per cue; no force.
- **Reported outputs** (review N4): `T`'s value-path share; every edit's Mahalanobis length; the natural ranges of `r`;
  160M's calibration by D1 and D2; the Spearman of `F(NEC-DX)` against PT; the KL and noun-mass records.

## Ledger, isolation and accounting (review N5)

- Per-model ledgers in 101's key format (`frame_id|label|token_id|tag`), each naming its model; the launchers key their
  allowed and done sets on `(model, key)`.
- Exact-once accounting per model and phase, and per MD-1 round.
- 70M's D keys must be spent: their **untagged** forms in 101's calibration ledger. 160M's D keys must be in no ledger
  before `discover`. Each phase names the model specs it may load.

## One-shot protections and guarded launchers (review N8)

101's pattern (API map §12): phase rules (`rt.assert_phase_allowed`, with the repeats above); the non-production
refusal; sanctioned entries `rt.run_arm`, `rt.run_patch`, `rt.capture_plain`, `rt.grad_at_sites`, wrapped by identity;
sealed models (class-level sealing once, instance-level per model); a counted load per spec; both snapshots' hashes in
preflight; `(model, key)` allowed sets; write allow-lists; O_EXCL sentinels; rehearsal and smoke modes on the smoke
texts. The launchers are written with their phases, under `evidence/`. Tier-A AST tests: the import ban covers
`run.py`; every `HeadWeights.from_model` call passes both layer and head.

## Testing (reviews S7, N6, N9)

- **Tier A:** pins and constants (`SNAPSHOT_SHA256`, `LOCK_011_SHA256`, the smoke and neutral inputs,
  `RETRODICTION_EXPECTED`); the import ban and the AST checks; MD-1 on synthetic tables (every stop, ties, prefixes, D2,
  the robustness map, P1, the position geometry, the naive selections' signs, the key grammar, 12 × 12 shapes); the
  literal arm tables for both models; each model's reads (70M READ from 011, BREAD from MD-1); the geometry and every
  arm's edit at d = 512 and 768; the freeze on a toy tokenizer (37–60 reproduced, the new rules on 61–96 only, `FLAGGED`,
  the explicit-keep refusal, shortfall); calibration's quantities and the weak-frame rule; every statistic, `WORST`,
  gatekeeping order, voiding and label; non-finite handling; a static guard that only the 160M contract file names
  `PYTHIA_160M` among the tests and that its skip reads only `NEURAL_DECOMPILER_RUN_160M_CONTRACT`.
- **Tier B:** the runner on `TinyPlural` worlds (6 × 8 and 12 × 12, d_model 48) under a **non-production
  configuration** (`rt.TestConfiguration`: small frame counts, thresholds and an expected retrodiction outcome the world
  can meet), which production refuses; one forced-stop world per stop label; refusals, stops, incidents, ledgers,
  accounting, the user-commit checks, the repeat rules, the 70M-only path after a 160M stop, the barrier, voiding by
  arm, GRAD on the differentiable fake; production refuses injected loaders.
- **Tier C (70M, spent prompts only):** a REPLACE at an arbitrary `RESID_PRE` and at `RESID_POST.L` lands, and the
  latter equals the next `RESID_PRE`; NOOP; head clamps with a residual edit in one pass; GRAD after an inference-mode
  forward on the same model instance, with its leaf and `c̄` gap; the real-tokenizer freeze in memory with a fake human
  check, writing nothing; `validate`'s real loaders; guards that refuse any C, reserve or 160M D prompt by token
  sequence on every entry, `rt.grad_at_sites` included, and every outcome function.
- **The 160M contract test** (`tests/test_pythia_160m_contract.py`): runs only with `NEURAL_DECOMPILER_RUN_160M_CONTRACT`
  (tier C sets `NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE`, not this), calls the contract phase's code, names its capture
  requests (not by index), and is never run before authorization 0.
- `CURRENT_EXPERIMENT = "102"`; tiers A, B and C (70M) pass before the implementation review.

## Runtime and storage (review N1)

- **MD-1:** 160M about 13k forward and 18 backward passes (an estimated 0.2–0.5 s each: 45–110 min); 70M about 5k
  (≈ 10 min). The contract measures the real per-pass times first.
- **Calibration and stage 2:** about 4,500 runs per model; 160M 15–40 min each; 70M about 8 min. Stage 1: 144 runs per
  model.
- **Storage:** about 0.5 GB per 160M phase, 0.2 GB per 70M phase, under `outputs/experiment-102/` (git-ignored).

## Deviations from the design (review N3)

- The freeze runs before the contract (the design lists the contract first): the freeze needs no model, and a frozen C
  is what the contract's guards protect.
- Ledgers are per model in 101's key format, instead of design G7's `model|frame|word|id|arm`; each names its model, and
  the launchers key on `(model, key)`.
- SITE and WPT edit `RESID_POST.L*`, which equals `RESID_PRE.(L* + 1)` below the last layer.
- The run records the change in the scorable nouns' probability mass; the design's "non-noun probability change" is its
  negative.
- HEAD-NEC/SUF use the READ runs' float32 head outputs rather than 101's float64 delta (computation 8).

## Operator defaults (the user may change any before the freeze)

- **O1. Voiding** is per arm, for every frame (§ Statistics), resolving design §8.3 against §9.
- **O2. Calibration may re-run** only after a recorded stop or incident, at a new commit, with MD-1, `T` and the discovery
  record untouched, and a fresh authorization 3.
- **O3. After a 160M stop the 70M battery continues** to its own confirmation.
- **O4. The human linguistic check** is performed by the user or a person the user names, and committed by the user.
- **O5. D12 is "later":** no third model in 102.
- **O6. The smoke and neutral inputs** of § Constants.
- **O7. User commits are unsigned;** the checks prove "committed and unchanged", not authorship.

## File map

- **New:** `src/neural_decompiler/read_discovery.py`, `src/neural_decompiler/read_transfer.py`,
  `experiments/102-blind-read-discovery-transfer/run.py` and `README.md`, `tests/test_read_discovery.py`,
  `tests/test_read_transfer.py`, `tests/test_experiment_102_runner.py`, `tests/test_pythia_160m_contract.py`.
- **Changed:** `tests/conftest.py` (`CURRENT_EXPERIMENT`), `.gitignore` (`outputs/experiment-102/*`).
- **Written by phases:** the files of § Phases, the human check (by the user), and `evidence/`.

## Tasks (small reviewable commits)

- [x] **1a. The plan review.** Revision 1: NOT READY (1 BLOCKER, 8 SHOULDs, 10 NOTEs).
- [ ] **1b. The re-check of revision 2;** revisions until READY TO IMPLEMENT.
- [x] **2. The API map.** Committed beside this plan.
- [ ] **3. Skeleton.** Constants, `ModelConfig`, pins, snapshot and lock digests, smoke and neutral inputs, the import
  ban and AST checks, labels and keys at both sizes, `TestConfiguration`. Tier A. (Drafted early, unreviewed.)
- [ ] **4. MD-1.** Computations 1–5, the round specifications and the key grammar. Tier A. (Decision logic drafted early,
  unreviewed.)
- [ ] **5. Reads, geometry, edits and baselines.** Each model's reads, computations 6–7, the literal arm tables, G1, G2.
  Tier A. (Geometry drafted early, unreviewed.)
- [ ] **6. The freeze and G7.** Tier A; tier C in memory.
- [ ] **7. Measurement.** The sanctioned entries, the capture set, clamps, MD-1's rounds, head arms, gradients. Tier B;
  tier C on spent 70M prompts.
- [ ] **8. Calibration and the PT table.** Computations 11–12, the weak-frame rule, the triggers. Tier A.
- [ ] **9. Statistics, labels and the verdict.** § Statistics. Tier A.
- [ ] **10. The runner.** All phases, repeats, the 70M-only path, the lock, the barrier. Tier B.
- [ ] **11. Integration.** `conftest`, `.gitignore`, the README, the 160M contract file (not run). Tiers A, B, C (70M).
- [ ] **12. The implementation review.** Independent and read-only; fix and re-review until it passes.

After task 12, and only with the user's authorization for each, the phases begin.

## Stopping conditions

A conflict with the design; any need to edit a pinned module; any code path that would run a C or reserve prompt, or a
160M number-agreement prompt, before its phase; a tier-C failure; an implementation-review BLOCKER that cannot be fixed
within the design.

## Changes

### Revision 2 (the review of revision 1)

| finding | change |
|---|---|
| B1: 70M's primary variable absent | § Each model's reads; `RETRODICTION_EXPECTED`; G1 for each read; tier-A tests |
| S1: the one-shot discovery under-specified | § MD-1's execution: fixed rounds run to completion after (a), a ledger per round, launcher-computed allowed keys, a key grammar; DLA and attribution signed in the shift's direction; one backward pass per prompt with every head a leaf |
| S2: commits and lock not bound to code | the scientific-path rule with a protocol commit in every record; enforced repeat rules; the lock's contents and validation |
| S3: gates and voiding | the capture set derived per arm (G3 at every edited site); `RESID_PRE.L*@0…p_t` in plain runs (G5); voiding per arm (O1); the gate map |
| S4: weak frames | `WORST`, strict ties, per-cue weak status, the calibration rule |
| S5: control flow | calibration triggers and re-run rule (O2); the 70M-only path (O3); manifests moved to the lock; failure classes for contract, retrodict and discover |
| S6: the freeze | explicit keep for every selected frame; `FLAGGED` literal; 37–60 reproduced with `ri.PRODUCTION` and 101's `taken`; the human check as a user obligation (O4) |
| S7: tests | `TestConfiguration` and forced-stop worlds; guards cover `rt.grad_at_sites`; the literal arm table; the `RESID_POST` and post-inference-mode GRAD checks |
| S8: inputs fixed | smoke texts and cues, neutral prompts, both snapshots' hashes, `RETRODICTION_EXPECTED`, 011's digest |
| N1 storage | corrected (0.5 GB per 160M phase), per-frame durable saves |
| N2 head-arm numerics | recorded as a deviation |
| N3 deviations | § Deviations from the design |
| N4 outputs and definitions | KL's direction and records; DX-FP's root; NAT/DORM k = 1 only; footprint γ per edited block; stratum class; PC's NOT_EVALUABLE; position/direction run regardless of M; PT's NOT_REACHED; the gradient gap |
| N5 isolation | 102's own ledgers in G7; fail closed; untagged spent check; model specs per phase |
| N6 contract | the runner is the sole producer; the L0 identity, a timed backward pass and the G2 floor measured there; a static test guards the 160M file |
| N7 user commits | unsigned (O7), with the limitation stated |
| N8 launchers | `(model, key)` sets; fixed model order; sealing once per class; AST checks |
| N9 injected loaders | production refuses them; `validate` and tier C run the real loaders |
| N10 authorization | § Authorization basis: §14 undecided, D12 assumed later, the human review not done, the early drafting recorded |
