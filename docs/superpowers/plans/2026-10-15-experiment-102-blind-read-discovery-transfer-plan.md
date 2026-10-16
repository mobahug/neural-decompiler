# Experiment 102 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Plan revision 10** (2026-10-16). It implements the design
`docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md`, revision 5 (`6f22c20`; revision
5 changed only the frames).
- Revision 1 (`b5bea0a`) had an independent AI plan review: **NOT READY**, one BLOCKER, eight SHOULDs and ten NOTEs.
- Revision 2 (`12eced1`) applied all of them. Its independent AI re-check: **READY WITH CHANGES**, no BLOCKER, four
  SHOULDs and twelve NOTEs.
- Revision 3 (`a61d3ce`) applied all of those. Its independent AI change check: **READY WITH CHANGES**, no BLOCKER, two
  SHOULDs and nine NOTEs; nothing blocks tasks 3–11, and the two SHOULDs must be settled before task 12.
- Revision 4 (`ceede84`) applied all of those.
- The implementation (tasks 3–11, through `208f59f`) had three independent AI implementation reviews (2026-10-15):
  the MD-1 path READY WITH CHANGES (three SHOULDs, five NOTEs); the battery and statistics READY WITH CHANGES (seven
  SHOULDs, seven NOTEs); phase control and integrity NOT READY (one BLOCKER, nine SHOULDs). Revision 5 records the
  rules those fixes change (§ Changes); they are verbatim in `2026-10-15-experiment-102-implementation-reviews.md`.
- Two independent AI re-reviews of the fixes (`3e6b49e`, 2026-10-16) each failed narrowly on one remaining SHOULD — the
  lock bound terminally stopped records, and the fix path could not calibrate a model without a record — with NOTEs.
  Revision 6 records those fixes (§ Changes); the re-reviews are appended to the implementation-reviews file.
- A final AI re-check of revision 6's fixes (`6f5e40c`) failed narrowly on two SHOULDs — the discovery closure had come
  to pin the whole runner (a regression), and an incident inside a fix run could strand a record from before the fix —
  with four NOTEs. Revision 7 records those fixes; the re-check is appended to the implementation-reviews file.
- A re-check of revision 7's fixes (`7984872`) found both fixed, and failed narrowly on one SHOULD — the interrupted-run
  rule was not crash-safe (an incident record written after the state that cleared the mark; records written in place;
  recovery trusting partly written records) — with four NOTEs. Revision 8 records those fixes; the re-check is appended
  to the implementation-reviews file.
- A re-check of revision 8's fixes (`a19a00f`) found every earlier finding fixed and failed narrowly on one SHOULD — a
  kill could drop an incident that stage 1 or the barrier records before its first ledger, after which the phase could
  run again — with four NOTEs. Revision 9 records those fixes; the re-check is appended to the implementation-reviews
  file.
- A re-check of revision 9's fixes (`5d3ba13`): **PASS**, no BLOCKER or SHOULD, with four NOTEs (a kill sweep over every
  durable write found no stranded state, dropped incident or repeated one-shot phase). Revision 10 settles the NOTEs
  before authorization 1, whose commit freezes `run.py`: the run lock moves into the phases, one recovery rewrite keeps
  its fields, `freeze` ignores an earlier `report`, and the durability helpers stay pinned (an operator default).

The user's answers in § Questions for the user are needed before the implementation review. The companion
`2026-10-15-experiment-102-api-map.md` is a read-only survey of the reusable code ("API map §n"). The reviews are
verbatim in `2026-10-15-experiment-102-plan-reviews.md`. Every review cited is an AI review, not a human validation.

**Authorization basis, and what is not decided.**
- On 2026-10-15 the user answered "do it!" to the operator's recommendation "Approve 102 revision 4 and authorize only
  planning and implementation now". The operator reads this as authorizing phase 2 of the design's §10 (plan and
  implementation) and nothing else. **No model-running phase is authorized.**
- The design still reads "proposed, not decided": its §14 items are not decided by the user, and revision 4's own edits
  have not been re-reviewed. This plan assumes §14 as proposed (D12 "later": a third model now would change the code).
- The independent human expert review the operator recommended before anything is frozen has not taken place.
- § Operator defaults lists nine choices this plan makes where the design is silent or inconsistent. They are the
  operator's defaults, not the user's decisions; the user may change any of them before the implementation review
  (§ Questions for the user).
- **A process deviation.** The operator began drafting tasks 3–5 (MD-1's decision logic, the pins, part of the
  geometry, with tier-A tests) while review 1 was still open, against task 1's order. That code was checked against
  revision 3 and committed in tasks 3–5; the implementation review covers it.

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
| forward with edits | `pm.run_patched`, `pm.capture_prompt` and their landing and zero-outside-change checks; sites `RESID_PRE.L{l}`, `RESID_POST.L{l}`, `L{ll}.H{hh}`, `L{ll}.MLP`, `ATTN_PATTERN.L{l}` | `rt.run_arm` (plain runs included), `rt.run_patch`, `rt.run_tokens` |
| gradients | none exist (API map §5) | `rt.grad_at_sites` (computation 9) |
| contrasts | `rd.NounSet.build(pm.Weights.from_model(model), exposed, ())`, `NounSet.contrasts` (float64), 79 scorable nouns | KL and noun mass at run time |
| head weights | `ht.HeadWeights.from_model(model, layer, head)` with **explicit** layer and head (an AST test); `atp.ReferenceRow`, `ht.reconstruct_head_result` (G5) | — |
| 70M's primary read | `ri.read_geometry(FrozenInputs.lock_011)`, pinned by `rc.LOCK_DIGESTS["lock_011"]` (`769bfeac…`) | — |
| k = 1 pair quantities | `ri.pair_quantities`, `ri.layer_norm_records` | k-general `rt.pair_geometry` (equal to `ri`'s for k = 1, a tier-A test) |
| ISO | `cr.sha_gaussians`, `cr.project_off`, `cr.unit` | 102's tag, projected off `𝟙` and `V` |
| statistics | `ri.binomial_tail`, `ri.holm_decisions`, `ri.median`, `ri.ratio`, `ri.bootstrap_index(…, seed=20261015)`, `ri.median_with_interval`, `ri.binomial_power`, `ri.encode_nonfinite` | the 102 families, PS, PT, labels |
| state, digests | `rr.write_state_atomic`, `rr.save_durably`, `rd.load_results_state`, `rc.content_digest`, `rc.tensor_digest`, `rc.file_sha256`, `rc.program_blob_sha1`, `pm.canonical_json` (NaN raises: encode first) | per-model ledgers |
| freeze | `ri.exclusions_from_committed`, `ri.candidate_status` with `ri.PRODUCTION` | the 101-adjective and 101-text rules for 61–112 only; `FLAGGED`; the human check |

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
- **The scientific-path rule and its binding table** (reviews S2, R2-S1). Scientific paths: `src/` and
  `experiments/102-…/run.py`; non-scientific: the phase files of § Phases, the human check, the experiment README and
  `evidence/`. Every phase record carries its protocol commit. What binds what:

  | phase | bound by | may re-run |
  |---|---|---|
  | `freeze` | nothing | after a stop, an incident or a reviewed fix, and only while no confirmation file is committed (a deviation from design §10); an earlier `report` does not block it (revision 10, NOTE-D) |
  | `contract` | nothing | after a stop, an incident or a reviewed fix, each time under authorization 0 (it exposes no outcome; a deviation from design §10) |
  | `retrodict` | nothing before the MD-1 record | under its defect and revision rules (§ Phases) |
  | `discover` | **the MD-1 record's protocol commit**: no scientific path changed since it, nor since the contract's commit (else the contract is re-run first, under authorization 0) | never |
  | `calibrate` | the committed discovery record's protocol commit (the record exists after a result, a stop or an incident) | per model, § Phases (`calibrate`) |
  | `lock`, `stage1`, `confirm` | each surviving model's latest calibration record by the scientific-path rule, a terminally stopped one by its digest alone (revision 6); then the lock's | `lock` after a refusal only; `stage1` and `confirm` never |
  | `report` | the lock's | may re-render |

  **This branch's `src/` is frozen from the MD-1 record's protocol commit until the report**, apart from a reviewed
  calibration fix (§ Phases), which may not touch the discovery path. There is no merge of `main` and no unrelated
  change in that window. Every path the discovery can take (k = 1, 2, 3; `L*` first or last) is therefore coded and
  tested before the retrodiction. **The discovery path is pinned by function** (review 3 S-2): the MD-1 and discovery
  records hold the sha256 of the source of every function named in `rt.DISCOVERY_PATH` (all of `md1`, and `rt`'s and
  `run.py`'s measurement and round functions). A calibration re-run refuses if any of them differs. **The discovery's
  data is pinned by digest** (revision 8, re-check of `7984872` NOTE-A): the MD-1 and discovery records hold
  `inputs_sha256` over D's frames, their labels and the exposed nouns; `discover` and `calibrate` refuse if it differs.
- **Phase discipline.** 101's three failure classes (refusal exit 1, stop for review exit 3, incident exit 2); a ledger
  on disk before any prompt of a round; atomic state, and every record, the state and every measurement file written
  atomically and durably (a temporary file, fsync, `os.replace`, a directory fsync; revision 8; with `F_FULLFSYNC` where
  the platform has it, revision 9); no incident with a result. Repeats only as § Phases allows. **One command at a
  time** (revision 9, re-check of `a19a00f` NOTE-1; revision 10, re-check of `5d3ba13` NOTE-A): every phase but
  `validate` holds an exclusive lock (`flock`) on `outputs/experiment-102/.run.lock` for its whole run — taken by the
  phase method itself, so a launcher that calls the method holds it too — which the system releases when the process
  dies; a second command, or a nested call, refuses (exit 1), as does a volume without locks, so no recovery ever takes
  a live run for an interrupted one. An unreadable or unverifiable
  results state is a refusal naming the file (revision 9, NOTE-4).
- **No outcome before its phase.** No code, test or script runs a C or reserve prompt before `stage1`, or any 160M
  number-agreement prompt before `discover`. Guards identify prompts by token sequence.
- **Environment.** `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`, the repository's `.venv`, 4 threads; never `uv run`
  or `uv sync`; versions and runtime equal to 101's lock run's. Prerequisite: `outputs/experiment-020/results.json`
  restored from 023's committed archive (`69d726ac…`) for `ul.load_frozen_inputs`.

## Constants (a tier-A test pins every one)

- **Identity:** `EXPERIMENT = "102"`, `EXPERIMENT_DIR`, `DESIGN = {path, 5, 6f22c20}`, `PLAN = {path, revision, commit}`.
- **The discovery path:** `rt.DISCOVERY_PATH`, the functions whose source digests the MD-1 and discovery records hold.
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
- **Frames:** D's 36 ids in pool order (API map §2); `D_SPLIT_TAG`; `C_FROM_101 = 37…60`; `NEW_CANDIDATES` 61–112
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
9. **Gradients** (`rt.grad_at_sites(model, prompt, sites, nouns)`; reviews S1, R2-S4). Outside `torch.inference_mode`,
   in eval, inside `capture.scoped_hook_settings(model, InstrumentationSettings(use_attn_result=True))`; one forward and
   **one backward pass per prompt**. At every requested site the hook writes `a + δ`, with `δ` a zero tensor that
   requires grad and `a` the activation itself (not detached), so the derivatives with respect to the `δ`s are **total**
   derivatives, through every later component, in the same single pass; detached leaves would cut the paths through
   later heads (review R2-S4). `c̄` = the mean over scorable nouns of `logp[sg] − logp[pl]` at `p_t` in float64;
   `torch.autograd.grad(c̄, δs)`. It records `c̄` against the plain run's contrast mean (the gap, gate GG). Tier B checks
   the δ-leaf gradients against single-site passes on `TinyPlural`. Uses: GRAD at `RESID_PRE.L*@p_c` on D's `ref` and
   `two` prompts in `calibrate` (72 passes per model); attribution at every head's `L{l}.H{h}@p_t` on D1's `ref`
   prompts in `retrodict` and `discover` (18 passes per model). Each pass is a ledgered key.
10. **Per-run records.** The 79 contrasts; `KL(P_plain ‖ P_arm)` of the full next-token distribution at `p_t` against the
    arm's own plain run (`ref`, or that cue's `PL` for the stratum arms), and the change in the total probability of the 158 scorable noun forms (the
    design's "non-noun probability change" is its negative), both computed at run time and saved as scalars; the
    captures of § The capture set; G2's values; the footprint `‖γ_l ⊙ e‖/σ(x′)` with `γ_l` the attention LayerNorm gain
    of the block whose input is edited (`γ_{L*+1}` for a `RESID_POST.L*` edit, `ln_final`'s gain at the last layer;
    `ri.layer_norm_records`); the logits' digest.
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
- **G5 per arm** (reviews S3, N-12): HEAD-NEC/SUF and every clamp — landing only (the replacement equals its source
  capture bit for bit); HEAD-NEC-V/SUF-V — the plain run's `T` row and output recomputed from `RESID_PRE.L*@0…p_t` with
  `atp.ReferenceRow` and `ht.reconstruct_head_result`, against the captures, within the model's G5 tolerances.
- **Storage** (review N1): about 92 KB per arm run and 0.5 MB per plain run on 160M; about 0.5 GB per 160M phase and
  0.2 GB per 70M phase. Measurements are saved per frame durably (`rr.save_durably`) and digested, not held to the end.

## The freeze (review S6)

- **Tokenizer only.** 37–60 are rebuilt with `pm._build_new_frame` and checked by `ri.candidate_status` with
  `ri.PRODUCTION` and the running `taken` map over candidates 1–60 in order, exactly as 101's freeze; their eligibility
  must reproduce 101's committed record (the file's sha256 is pinned; a refusal otherwise). 61–112 are checked the same
  way, with frames named `coordinated-adjective-102-{nn}`, the running `taken` map continuing through them and
  `candidate_ids_025` computed as in `ri.freeze_payload`, plus the 101-adjective rule and the 101-text rule (61–112
  only).
- **Selection.** The candidate list is 37–60, then 61–112 in order. A candidate is selected if it is eligible, not in
  `FLAGGED` and marked **keep** in the human check; the first 36 such frames form C.
- **The human check** (`experiments/102-…/human-linguistic-check.json`): performed by the user or a person the user
  names, and committed by the user before the freeze; it covers, in one pass, every candidate that could enter C (37–60
  and the unflagged of 61–112: 60 candidates for 36 slots, design revision 5); for each, `keep` or `flag` with a reason,
  and the checker's name and date. **The freeze refuses unless every selected frame has an explicit `keep`**: a
  replacement can never enter unchecked. Fewer than 36 selectable frames is a `FreezeShortfall` (exit 3, nothing
  written). This is a new obligation for the user, created by the design's §15 (operator default O4).
- **AI flags for the check** (review 3 N-i). These are an AI judgment and advisory; they are not a selection rule.
  - Beyond design §15's flags on 37–60: 102 `hopeful` and 106 `tough` (noun readings: "hopefuls", "hired two toughs");
    108 `elderly` (a noun reading, and "visited one another"); and 111 (`chased`, a reciprocal reading).
  - Arguably 103 and 104 ("spent {cue}", a money or duration reading).
  - These contest revision 5's note that 97–112 were pre-screened.
  - The experiment README lists every checkable candidate with its flags for the checker. If every firm and arguable
    flag were upheld, 43 candidates would remain for 36 slots.
- **`confirmation-v1.json`** holds the frames (ids, token ids, `p_c`, `p_t`, texts) in order, the eligibility of all 60
  candidates with each failed rule, the human check's sha256, the cue order and the exclusion sources' digests. **The S2
  manifests and arm schedules are not in it**: they depend on the discovery and are bound by the lock (review S5).
- **G7's token-sequence isolation** (`rt.assert_fresh`; review N5): every C and reserve prompt's token-id sequence (four
  cues) against every prompt executed before, reconstructed from the frame sources (the pool, the 006–020
  confirmations, 022's, 023's and 101's frames) and the local ledgers (whose committed digests are checked where they
  exist: 020–025 and 101), plus 102's own retrodiction, discovery, calibration and smoke ledgers. The neutral prompts and the smoke frames are
  registered as sources. A ledger key whose frame is in no source fails closed. 005–019's ledgers have no committed digest; that is recorded.

## Phases and control flow (reviews S2, S5)

| phase | authorization | requires | runs | writes; who commits |
|---|---|---|---|---|
| `validate` | none | — | nothing; the real loaders (D's ids and order, the split, the ledger digests, 011's digest) | nothing |
| `freeze` | none | the committed human check | the tokenizer only | `confirmation-v1.json` (operator, after review) |
| `contract` | **0** | the freeze committed | 160M on the neutral prompts and the L0 pair only | `contract-v1.json` (operator, after review) |
| `retrodict` | **1** | the contract committed | 70M on D: MD-1's rounds, then the read check | the retrodiction record; on a pass, `md1-record.json` (**the user commits**) |
| `discover` | **2** | the MD-1 record committed, unchanged, no scientific path changed since | 160M on D: MD-1's rounds, once | `discovery-160m.json` (**the user commits**) |
| `calibrate` | **3** | the discovery record committed (after a result, a stop or an incident) | each model on D, every arm, GRAD | `calibration-p70.json`, `calibration-p160.json` (operator, after review) |
| `lock` | none | each model's latest calibration record committed | no forward; the weights (G1) | `preregistration-lock.json`, `preregistration.md` (**the user commits**) |
| `stage1` | **4** | the lock committed | REF, PL, stratum PL on C, each model | stage-1 states and the PT table (**the user commits**) |
| `confirm` | **5** | the stage-1 files committed | the barrier; every stage-2 run once | measurements and the result |
| `report` | none | a completed confirm or an incident | no forward; the weights (G6) | `report.md` |

- **The user commits** are checked as "committed, unchanged, verifies, and no scientific path changed since" — one git
  identity cannot prove who committed (review N7); the phase README records the manual step. Commits are unsigned
  (operator default O7).
- **`contract`:**
  - **Refusals:** the freeze not committed; the model's sizes; the snapshot hashes.
  - **Stops for review:** NOOP is not bit for bit; the L0 identity fails; the parallel-block identity exceeds 1e-2; the
    G2 floor exceeds 1e-5 (a tenth of G2's tolerance); or the backward pass fails.
  - **The G2 floor** (review 3 N-d): on each neutral prompt, at its last position and at every `RESID_PRE.l`, apply the
    REPLACE `x′ = x + u` along a fixed unit, mean-zero direction `u` (tag `102|g2floor|{l}`). The floor is
    `|⟨x′_landed − x, u⟩ − 1|` in float64, recorded with `‖x‖`. Calibration reports the floor at `L*` against D's `s`.
  - **G5's output check:** before any `d̂_T` exists, it uses the maximum ‖Δ‖₂ of the recomputed head result, which bounds
    any unit-axis projection.
  - **The smoke** uses the neutral prompts; design §3.3 allows 160M smoke on the smoke texts only after the MD-1 commit.
    It goes through the raw-token sanctioned entry `rt.run_tokens`, which refuses any token sequence that is not a
    neutral prompt, the L0 pair or a smoke text.
  - **Records:** otherwise the phase records the architecture, the identities' maxima, the G2 floors, a timed forward
    and backward pass, and 160M's G3/G5 tolerances (the larger of 70M's and 10× the measured maximum).
  - The runner's phase is the only producer of `contract-v1.json`; `tests/test_pythia_160m_contract.py` calls the same
    code.
- **`retrodict`:** refusals (preconditions, the scientific-path rule); incidents after a round's ledger (G0, a landing
  failure, an exception); a failed pass rule is recorded as a completed result `RETRODICTION_FAILED` (exit 3). Repeats,
  enforced by the phase rules:
  - **defect** (design §4.4; implementation reviews 1 S2, 3 S9): after a recorded failure, incident **or pass**, before
    `discover` starts, when a committed scientific path changed since the last attempt and `md1.THRESHOLDS` and
    `md1.VERSION` did not, with a committed review file; a new pass supersedes the MD-1 record (the user re-commits it),
    a new failure removes the candidate record; the contract then re-runs at the fixed code before `discover` (the
    binding table);
  - **revision:** once, only after a recorded `RETRODICTION_FAILED`, with `md1.VERSION = "MD-1 v2"`, the changed rule,
    its principle, and a fresh authorization 1;
  - never once `discover` has started; a defect found after the discovery makes the 160M verdict `NOT_INTERPRETABLE`
    and is never fixed by a re-run;
  - every attempt writes `retrodiction-a<n>.json` (its kind, outcome, review, commit and summary), and the MD-1 record
    holds the whole attempt history (implementation reviews 1 N5, 3 S3).
- **Every record-writing phase** (`freeze` to `confirm`) refuses uncommitted scientific paths, so the recorded protocol
  commit holds the code that ran (implementation reviews 1 S2, 3 N2), and checks the runtime and the dependency versions
  against 020's explore, as 101 did.
- **MD-1's measurements are saved** after every round (`outputs/experiment-102/measurements/`, durably, with the file's
  sha256 in the record); the analysis runs on them in memory and again on the saved file, and the two must agree bit
  for bit, else an incident (design §9 G0; implementation reviews 1 S1, 3 S4). The read check likewise.
- **`discover`:**
  - **Refusals:** the MD-1 record not committed or changed; a scientific path changed since it or since the contract's
    commit.
  - **Incidents** after a ledger make 160M `NOT_INTERPRETABLE`. A stop is a completed result.
  - **The record** (review 3 N-f): once a ledger exists, the phase writes `discovery-160m.json` in every case, with
    `status` `result`, `stop` (with its label) or `incident` (with the incidents, the ledger's digest and the verdict
    `NOT_INTERPRETABLE`).
  - An **integrity-only AI review** follows (did MD-1 run as committed?). **The user commits the record** in every case
    (design §10), and `calibrate` is always bound by it.
  - **After a 160M stop or a discover incident** the 70M battery continues: `calibrate`, `lock`, `stage1`, `confirm` and
    `report` run for 70M only. The lock binds 70M and the committed discovery record. The 160M verdict is the stop label
    or `NOT_INTERPRETABLE` (O3).
- **Gates in `retrodict` and `discover`** (reviews N-5, 3 N-g):
  - Every patch and arm lands; otherwise an incident.
  - The profile patches capture G3's sites; a G3 value above the model's tolerance is an incident.
  - BREAD/BOFF's G2 targets are checked; a failure is an incident.
  - Gate GG on the 18 attribution passes is recorded only, since the attribution scores decide nothing.
  - The read check runs only when MD-1 returns `T`. It needs 144 runs and reuses round 0's plain runs.
- **`calibrate`** (review 3 S-2; O2, O8):
  - **Records.** There is one record per model, `calibration-p70.json` and `calibration-p160.json`, in the fixed model
    order. A re-run writes `calibration-<model>-r<n>.json`; earlier records stay. A model whose discovery stopped or had
    an incident has no record.
  - **Triggers** (design §7): a gate failure on any arm, gate GG included (a gradient gap above 1e-3); `‖off_c‖ < s` in
    more than 6 of 36 D frames; a non-finite fraction. A trigger stops that model's calibration. Its record is written
    with `status: "stopped"` and the triggers, and holds no frozen quantity; the other model continues. The phase exits
    3 if any model stopped, else 0.
  - **A stop is terminal by default.**
    - The model's label becomes `CALIBRATION_STOPPED_<OVERSHOOT | NONFINITE | GATE_<gate>>`. This is a PRIMARY value;
      every other component is `NOT_REACHED`, and PER_ITEM is `NOT_EVALUABLE`.
    - The 160M verdict is `CALIBRATION_STOPPED_160M_<trigger>`: the read could not be calibrated on D, and nothing is
      said about MD-1's read on C.
    - After a 70M stop, PC is `PC_NOT_EVALUABLE`, and every 160M verdict that involves a read carries
      `METHOD_POSITIVE_CONTROL_NOT_EVALUABLE`.
    - The lock binds only the surviving model. If both stop, `lock` refuses and `report` renders the stops.
  - **Clearing a gate stop.** Only a gate stop (or a code-caused incident) may be cleared, by a committed code fix, and
    only after an independent review confirms a code defect (`--fix-review`, committed).
    - The fix may not change the discovery path (its closure digests, below), nor `md1.THRESHOLDS` or `md1.VERSION`.
    - It needs a fresh authorization 3.
    - **The re-run calibrates every battery model that is not terminally stopped** at the fix's commit — a model with
      no record included (revision 6, re-review B NEW-1) — and `--model` may not narrow it (revision 6, re-review A)
      (revision 5; implementation reviews 2 S4, 3 S2: a re-run of the stopped model alone left the other model's record
      before the fix, and the lock could never bind both), under new ledger names (`calibrate|<model>|r<n>`) over the
      same spent D keys, and writes the next records; earlier records stay. The lock binds a terminally stopped record by
      its file digest alone (revision 6, re-reviews A and B); a clearable stop is bound by the scientific-path rule as
      well, so a stop from before a committed fix cannot be locked as a stop (revision 7).
    - **A fix run is atomic** (revision 7, final re-check SHOULD-2): it records `fix_pending` before its first model and
      clears it when every model it covers has a record. While it is pending, `lock` refuses and `calibrate` runs only
      as another reviewed fix run over every model that is not terminal (an incident inside a fix run therefore never
      leaves another model's record from before the fix).
    - **Continuing a pending fix** (revision 8, re-check of `7984872` NOTE-B) takes one of two forms. The same review
      continues the same fix only on its own code (no scientific path changed since the pending fix's commit) and,
      after an incident inside the fix run, only at a new commit (101's rule). A further code change is a further fix:
      a scientific change since the pending fix's commit, with its own review.
    - **A review is fresh** (revision 8): a fix's review file, and a retrodiction re-run's, must have been committed
      after what it clears (changed since the cleared record's, the pending fix's or the last attempt's commit).
    - Overshoot and non-finite stops are properties of the model and the read, and are never cleared.
  - **Voids are not triggers** (implementation reviews 2 S2, 3 S1): DX-FP without a positive root is void with no gate
    failure; any other undefined edit, a missing dependency (a HEAD arm whose READ run is void) or a failed landing is
    void with a G2 failure of its arm. A void run's fraction is never a non-finite trigger.
  - **Incidents** (an exception, G1, G7 after a ledger, an interruption) end the phase (exit 2), and records already
    written stand. They follow 101's rule — a re-run only at a new commit with no scientific path changed since the
    incident's commit, under a fresh authorization 3 and a new ledger name — or the fix path above. The re-run
    calibrates only the models without a record (or, on the fix path, every model that is not terminal).
  - **G1 at run time** (implementation reviews 2 N2, 3 N1): every read recomputes from the weights; every frozen and ISO
    direction is unit and mean-zero, ISO orthogonal to `V`; `R_⊥` orthogonal to the centred write axes (an incident).
  - Calibration also reports the G2 floor at `L*` against D's `s` (review 3 N-d).
- **`verify`** (revision 6; re-review A, NOTE B): the integrity review's entry point. It re-derives the MD-1 record's or the
  discovery record's numbers from their saved measurements (digest-checked) and the weights alone, in a fresh process,
  under a guard that refuses every forward pass; any difference is an incident (G0).
- **Interrupted runs** (revision 6; re-review B, NOTE b; revision 7, final re-check NOTE-1; revision 8, re-check of
  `7984872` SHOULD-A and NOTE-C; revision 9, re-check of `a19a00f` SHOULD-1 and NOTE-2): every model phase marks itself
  running before its first ledger, with a fresh run id
  that every record and incident file of the run carries. It writes its records — for an incident, the phase's own
  record (the attempt file, the incident discovery record) and then the incident file — and only then the state that
  clears the mark. The retrodiction writes its attempt file first, then the MD-1 record (a pass) or the candidate's
  removal (a failure). The next invocation of any model phase (and `lock` and `report`) inspects a mark left by a run
  that died:
  - with its incident written (stage 1's and the barrier's can precede the first ledger), the incident is restored
    first, ledger or not (revision 9);
  - without a ledger, the run is withdrawn (nothing ran, a refusal);
  - with its record written, it is restored from that record, only when the record's content digest verifies and it
    carries the run's id (a retrodiction pass only beside its MD-1 record; a failure completes the candidate's
    removal);
  - (a restored incident comes from the incident file, or the phase's own record of it; a phase record that already
    verifies with the run's id is kept, never rewritten — revision 9, NOTE-2; a retrodiction pass without its MD-1
    record, which must become an incident, keeps its summary and provenance under the incident — revision 10, NOTE-B);
  - otherwise it becomes an interrupted incident with its consequences — a failed attempt, an incident discovery
    record (with the run's own commit and cross-digests, carried in the mark), an incident calibration — so the
    70M-only path stays open.
  An unreadable record is a refusal (exit 1) naming the file, never a traceback.
- **The discovery closure** (revision 7, final re-check SHOULD-1): its roots are MD-1's measurement and analysis
  functions, `nouns_for`, `Inputs`, and (revision 8, NOTE-A) the inputs and model loaders (`load_production_inputs`,
  `Runner.inputs`, `Runner.load`) and (revision 9, NOTE-3) the snapshot check `rt.verify_snapshot` with its pinned
  digests, walked transitively (the durability helpers that `write_state` and `_save` reach are pinned with them:
  operator default O10, revision 10); `retrodict` and `discover` are digested as written but not
  walked; the runner class is never pinned whole, the closure's own bookkeeping is opaque, and no constant whose repr
  names the checkout's path is pinned. A tier-B test edits a copy's calibration-only method and finds the digests
  unchanged.
- **`verify`** reads the candidate record before the user commits it (its content digest verified), on committed code
  whose discovery-path digests equal the record's; the no-forward guard also refuses the model's own `forward`
  (revision 7, final re-check NOTE-2). It also checks the record's own status against its MD-1 section (the discovery
  record's `status` and `stop`; the MD-1 record's pass), an inconsistency being a G0 incident, and records the verified
  file's sha256; `calibrate` and `lock` refuse a discovery record whose status disagrees with its MD-1 section
  (revision 8, NOTE-D).
- **One-shot protection beyond the state** (implementation review 3, S3, S8):
  - every attempt, incident and stage-2 result leaves a file in the experiment folder (`retrodiction-a<n>.json`,
    `incident-<phase>-<n>.json`, `confirm-result.json`); with any such file or later phase file, a missing results state
    is a refusal, never a fresh start;
  - `freeze` refuses once any later phase exists; the confirmation's sha256 is recorded in the state and in every record,
    and every phase checks it and the records' cross-digests (MD-1, contract, discovery);
  - `discover`, `stage1` and `confirm` also refuse when their product exists.
- **`lock`** also checks the runtime and the versions and runs G1 on each surviving model's weights, under the no-forward
  guard (revision 6; re-review B, NOTE f); the barrier's digest checks at `confirm` are incidents (NOTE g); the
  `report` renders every path — incidents, stops, partial phases — and refuses only a completed stage 2 whose lock no
  longer verifies (NOTE a).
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
**At most** 123 runs per frame for 70M and 131 for 160M at k = 1 (117 and 125 without naive arms). A naive head that is in
`T`, or equals another naive head, gets no arm of its own; the record says which (operator default O9's de-duplication).

**k = 2 or 3** (reviews R2-S3, 3 S-1). The schedule is derived from the literal table by its `k1` and `multi`
columns, and pinned in tier A for k = 2 and 3.
- **Dropped:** the ladder rungs NEC/SUF-LM50, -L25, -L50 and -L75, and NEC-AMP, which need the ladder and so `ρ` on one
  axis; NAT and DORM. PS and PT are `NOT_TESTED_MULTI_HEAD`.
- **Kept, with the same class:**
  - REF, PL and NOOP;
  - NEC/SUF-READ and -OFF, with `R = P_V Δx`;
  - NEC/SUF-PTX, with `P_W` over every head of `T`;
  - SUF-NEG;
  - NEC/SUF-DX (B);
  - NEC/SUF-HREAD and -HOFF, with `V^(−)`;
  - 70M's BREAD and BOFF;
  - every secondary arm of the k = 1 table except NAT and DORM: PT, ABH-PT, WPT, PC-SWAP, PC1, LDA, IX-{MD, PC1, LDA,
    GRAD}, DX-FP, ISO-1…8 (orthogonal to `V`), W^h and WS^h over the `n_heads − k` other heads, the naive heads,
    HEAD-NEC/SUF and -V over all of `T`, ABH, SITE, PREV, NEC-UP, and the stratum arms.
- **Kept as secondary** (review 3 S-1): NEC/SUF-MD and NEC/SUF-GRAD, for §8.9's `B^u`, which the design preregisters
  at every k.
- **G2:** for read edits, `‖P_V(x′ − x) − P_V e‖ ≤ 1e-4`; for off-read and ISO edits, `‖P_V(x′ − x)‖ ≤ 1e-4·s`. The
  reported read change is `ρ_V(e) = −⟨P_V e, R⟩/s²` (removal) or `+⟨P_V e, R⟩/s²` (installation).
- **NEC-UP's mediation measure:** `⟨P_V(x′_{L*} − x_pl,L*), −R⟩/s²`.
- **B's collinearity** (design §5): at k > 1, the median over D of `‖P_V Δx̂_c‖`; at k = 1, the median of
  `cos(CΔx, ŵ)`. The threshold is 0.9.
- **H's `_NEAR_REDUNDANT`:** `cos(V, V^(−))` is the smallest principal cosine, the smallest singular value of
  `Q_Vᵀ Q_{V^(−)}`. The threshold is 0.98.
- **PER_ITEM at k > 1:** only the first two criteria, the shares and the exception nouns. Noun-level PS needs `ε_noun`,
  which needs the ladder; it is recorded as not tested.

**Edge layers:** `L* = n_layers − 1` — SITE is absent, WPT edits the final residual, and no block follows for G3 (WPT's
G3 is landing only); `L* = 0` — no NEC-UP.

## Statistics (reviews S3, S4)

- **Weak frames.** A frame is weak for a cue when that cue's `Δc_full > −1` (strict). A weak frame fails every count,
  takes the worst value in every one-sided median, and is excluded, with its count, from direction-free summaries.
  Ties fail (strict inequalities).
- **`WORST`:** −∞ for `N`, `S`, `Z′`, `A_neg`, `B`, `H` and the read check's `N`, `S`; +∞ for H's two non-inferiority
  differences (`F(NEC-HREAD) − F_rem`, `F_ins − F(SUF-HREAD)`); +∞ for `F_rem` and −∞ for `F_ins` in M; both +∞ and −∞
  for PS's signed median (design §8.3); a disagreement in PT and in every agreement count.
- **Calibration and weak D frames.** Their fractions are computed and flagged (101's `fractions_for_weak` on); they are
  excluded from `e₉₀`, `τ(ρ)`, the pooled curves, the OFF medians and `ε_noun`, with their count; the nearest ranks then
  use the kept count (`ri.nearest_rank(n_kept, 90)`). MD-1's attention, DLA and attribution medians are over non-weak
  frames too.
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
  direction, B and H; a family that is not evaluable is dropped and Holm runs over the rest (thresholds by rank:
  three families 26/26/25, two 26/25, one 25). In 160M's serial order a position family that is not evaluable counts as
  passed for gatekeeping only (design §8.2), so stage 3 is reached if direction passes; a tier-A test pins this. A family
  passes only if its count passes Holm and its floor (and H's non-inferiority) holds. Position and direction are tested
  whenever R and I pass, whatever M shows; PS and PT are evaluated whenever R and I pass (k = 1), and are `NOT_REACHED`
  otherwise. PC is `NOT_EVALUABLE` after a voided BREAD/BOFF arm, a failed 70M precondition, or a 70M verdict-arm failure.
- **Stratum:** each cue's weak status from its own `Δc_full`; R and I counts and medians per cue; no force.
- **Definitions** (reviews N-6, 3 N-a, 3 N-b):
  - **DX-FP's length** is the smallest positive root of the quadratic in `t` that sets
    `t²‖γ ⊙ Cu‖² = F²·((‖Cx‖² + 2σt⟨Cx, Cu⟩ + t²‖Cu‖²)/d + eps)`.
    - The edit is `x′ = x + σt·u`, with `σ = −1` for NEC and `+1` for SUF.
    - `F` is the footprint of the READ run with the same frame and direction: NEC-READ for NEC-DX-FP, SUF-READ for
      SUF-DX-FP.
    - LayerNorm's variance is the population variance.
    - With no positive root, the arm is void.
  - **`T`'s value-path share,** per non-weak D frame:
    - the base is the `ref` run, and the edit is `e = +Δx`, the plain cue change at `RESID_PRE.L*`, `p_c`, cue `two`;
    - for each `h ∈ T`, `δ_V^h = A_ref^h[p_t, p_c]·(LN(x_ref + e) − LN(x_ref)) W_V^h W_O^h`, with the `ref` run's
      attention row;
    - the share is `⟨Σ_h δ_V^h, Σ_h ΔT_h⟩/‖Σ_h ΔT_h‖²`, where `ΔT_h` is the `two` run's result at `p_t` minus the `ref`
      run's;
    - the reported value is its median over the non-weak frames, with their count. At k = 1 the sums have one term.
  - **G1 against 101** compares the sha256 of 70M's `w_c` bytes with 101's lock `w_c_sha256`, and the recomputation from
    the weights within 1e-9.
  - **`{model}`** in `ISO_TAG` is `ModelConfig.tag`.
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
refusal; sanctioned entries `rt.run_arm` (plain runs through the REF and PL tags), `rt.run_patch`, `rt.grad_at_sites` and
`rt.run_tokens` (the neutral prompts, the L0 pair and the smoke texts only), wrapped by identity;
sealed models (class-level sealing once, instance-level per model); a counted load per spec; both snapshots' hashes in
preflight; `(model, key)` allowed sets; write allow-lists; O_EXCL sentinels; rehearsal and smoke modes on the smoke
texts. The launchers are written with their phases, under `evidence/`. Tier-A AST tests: the import ban covers
`run.py`; every `HeadWeights.from_model` call passes both layer and head.

## Testing (reviews S7, N6, N9)

- **Tier A:** pins and constants (`SNAPSHOT_SHA256`, `LOCK_011_SHA256`, the smoke and neutral inputs,
  `RETRODICTION_EXPECTED`); the import ban and the AST checks; MD-1 on synthetic tables (every stop, ties, prefixes, D2,
  the robustness map, P1, the position geometry, the naive selections' signs, the key grammar, 12 × 12 shapes); the
  literal arm tables for both models; each model's reads (70M READ from 011, BREAD from MD-1); the geometry and every
  arm's edit at d = 512 and 768; the freeze on a toy tokenizer (37–60 reproduced, the new rules on 61–112 only, `FLAGGED`,
  the explicit-keep refusal, shortfall); calibration's quantities and the weak-frame rule; every statistic, `WORST`,
  gatekeeping order, voiding and label; non-finite handling; a static guard that only the 160M contract file names
  `PYTHIA_160M` among the tests and that its skip reads only `NEURAL_DECOMPILER_RUN_160M_CONTRACT`.
- **Tier B:** the runner on `TinyPlural` worlds (6 × 8 and 12 × 12, d_model 48) under a **non-production
  configuration** (the runner's `Configuration` with test values: small frame counts, thresholds and an expected
  retrodiction outcome the world can meet), which production refuses; one forced-stop world per stop label; worlds with k = 2, with `L*` the last
  layer, with `L* = 0`, and with naive heads that coincide with `T` or with each other; a discover incident followed by
  the 70M-only path; the δ-leaf gradients against single-site passes; refusals, stops, incidents, ledgers,
  accounting, the user-commit checks, the repeat rules, the 70M-only path after a 160M stop, the barrier, voiding by
  arm, GRAD on the differentiable fake; production refuses injected loaders.
- **Tier C (70M, spent prompts only):**
  - a REPLACE at an arbitrary `RESID_PRE` and at `RESID_POST.L` lands, and the latter equals the next `RESID_PRE`;
  - NOOP;
  - head clamps with a residual edit in one pass;
  - GRAD after an inference-mode forward on the same model instance, with its leaf and `c̄` gap;
  - the δ-leaf gradients against single-site passes on spent D prompts (review 3 N-e);
  - the real-tokenizer freeze in memory with a fake human check, writing nothing;
  - `validate`'s real loaders;
  - guards that refuse any C, reserve or 160M D prompt by token sequence on every entry (`rt.grad_at_sites` and
    `rt.run_tokens` included) and in every outcome function.
- **A runtime guard** in `tests/conftest.py` refuses any load of 160M's revision unless
  `NEURAL_DECOMPILER_RUN_160M_CONTRACT` is set (review N-7); the static guard alone works by name.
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
- **Interruption** (review N-8): the long phases run under keep-awake. An interruption after a ledger is an incident,
  as in 101, and the 160M discovery is never re-run; whether an interruption with no outcome observed may resume from
  the last durable frame is a question for the user (§ Questions for the user); the default is no.

## Deviations from the design (review N3)

- The freeze runs before the contract (the design lists the contract first): the freeze needs no model, and a frozen C
  is what the contract's guards protect.
- Ledgers are per model in 101's key format, instead of design G7's `model|frame|word|id|arm`; each names its model, and
  the launchers key on `(model, key)`.
- SITE and WPT edit `RESID_POST.L*`, which equals `RESID_PRE.(L* + 1)` below the last layer.
- The run records the change in the scorable nouns' probability mass; the design's "non-noun probability change" is its
  negative.
- HEAD-NEC/SUF use the READ runs' float32 head outputs rather than 101's float64 delta (computation 8).
- The contract adds an L0 pair to the four neutral prompts, and stops for review on a parallel-block identity above 1e-2
  or a G2 floor above 1e-5.
- Gate GG (the gradient gap) is a calibration trigger beyond design §7's list.
- Position and direction are tested whenever R and I pass, whatever M shows; PT, like PS, is `NOT_REACHED` unless R and
  I pass.
- Naive heads are de-duplicated against `T` and each other.
- Revision 5 of the design added candidates 97–112 (frames only).
- `freeze` and `contract` may re-run (§ Global constraints), beyond design §4.4's and §10's "each phase runs once".
  Neither exposes an outcome, and each contract re-run needs authorization 0 (review 3 N-c).
- Calibration records are per model (review 3 S-2).
  - A calibration stop is a terminal label, `CALIBRATION_STOPPED_<trigger>`, with a 160M verdict row,
    `CALIBRATION_STOPPED_160M_<trigger>`. Design §8.6 has neither.
  - After a 70M stop, 160M's read verdicts carry `METHOD_POSITIVE_CONTROL_NOT_EVALUABLE`, a case §8.5 does not list.
- At k > 1, NEC/SUF-MD and -GRAD run as secondary arms, for §8.9's `B^u`; PER_ITEM uses its first two criteria (review
  3 S-1).
- The discovery path is pinned by function digests in the MD-1 and discovery records (review 3 S-2).
- The contract's G2 floor is defined along unit directions at every `RESID_PRE` (review 3 N-d).
- G2's length and direction are judged relative to `max(‖e‖, s)`, the direction as the perpendicular component (design
  §9 states lengths "relative" without a scale; implementation review 2, S3).
- PS's `λ` is the realized change at `RESID_PRE.L*`, `p_c` along the frame's `û_off`, per unit of `s`; for an
  equal-length edit it equals design §8.3's `⟨u, û_off⟩` up to float32 landing.
- Mahalanobis lengths are reported for edits at `RESID_PRE.L*`, `p_c` only, in the four cues' pooled within-cue
  covariance plus `tr/d` (undefined when that covariance is zero, as at `L* = 0`).
- `verify`, the attempt, incident and result files, and the interrupted-run recovery are additions to design §10's phases.

## Operator defaults (the user may change any before the implementation review)

- **O1. Voiding** is per arm, for every frame (§ Statistics), resolving design §8.3 against §9.
- **O2. Calibration re-runs** (merged with O8; review 3 S-2): after an incident, 101's rule applies (a new commit, no
  scientific path changed since the incident's commit, a fresh authorization 3), or O8's fix path; after a stop, O8.
- **O3. After a 160M discovery stop or a discover incident** the 70M battery continues to its own confirmation.
- **O4. The human linguistic check** is performed by the user or a person the user names, and committed by the user.
- **O5. D12 is "later":** no third model in 102.
- **O6. The smoke and neutral inputs** of § Constants.
- **O7. User commits are unsigned;** the checks prove "committed and unchanged", not authorship.
- **O8. After a calibration stop:** the stop is terminal for that model (`CALIBRATION_STOPPED_<trigger>`). Only a gate
  stop (or a code-caused incident) may be cleared: by an independently reviewed code fix outside the discovery path, with
  a fresh authorization 3, and the fix re-calibrates every model that is not terminal (revision 5; § Phases). The
  alternative the reviews named — binding an older record by function digests of the battery path — was not chosen.
- **O9. Interruptions** are incidents, with no resume (§ Runtime); naive heads are de-duplicated (§ The arm tables).
- **O10. The durability helpers stay in the discovery closure** (revision 10, re-check of `5d3ba13` NOTE-C): the code that
  writes the discovery's ledgers, state and measurement files is frozen with the method from the retrodiction's commit,
  so a later durability change needs a reviewed defect re-run before `discover` and cannot be a calibration fix after
  it. The alternative — making them opaque — was not chosen; the user may change this before authorization 1.

## Questions for the user (before the implementation review; review N-11)

1. Accept or change O1 (per-arm voiding), O2 and O8 (calibration re-runs and terminal stops, with the new labels
   `CALIBRATION_STOPPED_*`), O3 (70M continues after a 160M stop or incident), O5 (no third model), O9 (no resume
   after an interruption) and O10 (the durability helpers frozen with the discovery path).
2. O4: who performs the human linguistic check, which must be committed before the freeze; it covers 60 candidates for
   36 slots (design revision 5).
3. Optionally O7: signed commits for the four user commits.
4. Design §14 remains undecided as a whole.
5. **A retrodiction interrupted by an exception or a kill** (final re-check, NOTE-3): design §4.4 permits only a
   defect re-run (with a committed code change) or the one revision. Should a re-run under 101's rule — a new commit
   with no scientific change, 70M's D being spent — also be permitted? The implementation follows §4.4 as written until
   the user decides.

## File map

- **New:** `src/neural_decompiler/read_discovery.py`, `src/neural_decompiler/read_transfer.py`,
  `experiments/102-blind-read-discovery-transfer/run.py` and `README.md`, `tests/test_read_discovery.py`,
  `tests/test_read_transfer.py`, `tests/test_experiment_102_runner.py`, `tests/test_pythia_160m_contract.py`.
- **Changed:** `tests/conftest.py` (`CURRENT_EXPERIMENT`), `.gitignore` (`outputs/experiment-102/*`).
- **Written by phases:** the files of § Phases, the human check (by the user), and `evidence/`.

## Tasks (small reviewable commits)

- [x] **1a. The plan review.** Revision 1: NOT READY (1 BLOCKER, 8 SHOULDs, 10 NOTEs).
- [x] **1b. The re-check of revision 2:** READY WITH CHANGES (no BLOCKER, 4 SHOULDs, 12 NOTEs); revision 3 applies them.
  Nothing blocks tasks 3–9; § Questions for the user before task 12.
- [x] **1c. The change check of revision 3:** READY WITH CHANGES (no BLOCKER, 2 SHOULDs, 9 NOTEs); revision 4 applies
  them.
- [x] **2. The API map.** Committed beside this plan.
- [x] **3. Skeleton** (`4da1200`). Constants, `ModelConfig`, pins, snapshot and lock digests, smoke and neutral inputs,
  the import ban and AST checks, labels and keys at both sizes. Tier A. The test configuration is the runner's (task 10).
- [x] **4. MD-1** (`4da1200`, `e2176d7`). Computations 1–5, the round specifications and the key grammar. Tier A.
- [x] **5. Reads, geometry, edits and baselines** (`4e69cb5`, `24b7446`). Each model's reads, computations 6–7, the
  literal arm tables, G1, G2. Tier A.
- [x] **6. The freeze and G7** (`601e758`). Tier A, with the real tokenizer in memory.
- [x] **7. Measurement** (`0654a58`). The sanctioned entries, the capture set, G3, the run records, the δ-leaf gradients.
  The rounds' execution is the runner's (task 10); tier C is task 11.
- [x] **8. Calibration and the PT table** (`8ee9f57`). Computations 11–12, the weak-frame rule, the triggers. Tier A.
- [x] **9. Statistics, labels and the verdict** (`bdd17f9`). § Statistics. Tier A.
- [x] **9b. Revision 4's code changes** (`a03b305`, `a4d3412`). The k > 1 `multi` column (MD and GRAD secondary), B's
  collinearity and H's principal cosine, `CALIBRATION_STOPPED_*`, `rt.DISCOVERY_PATH`, `rt.run_tokens`, the G2 floor,
  the reserve in the confirmation payload, the noun-level margin and PS, snapshot verification. Tier A.
- [x] **10. The runner** (`97ae1be`). All phases, repeats, the 70M-only path, the lock, the barrier. Tier B: 18 worlds.
  Production `validate` passes on the real inputs (no model).
- [x] **11. Integration.** `conftest` (`CURRENT_EXPERIMENT = "102"` and the runtime 160M guard), `.gitignore`, the
  README with the human-check template, the 160M contract file (not run), tier C on 70M's spent prompts. Tier C (which
  contains A and B): 696 passed, 1 skipped (the 160M contract).
- [x] **12. The implementation review.** Three independent read-only AI reviews (2026-10-15): READY WITH CHANGES, READY
  WITH CHANGES, NOT READY (one BLOCKER); every BLOCKER and SHOULD fixed (`3e6b49e`, revision 5). Two AI re-reviews
  (2026-10-16): each FAIL on one remaining SHOULD; fixed (`6f5e40c`, revision 6). A final re-check: FAIL on two
  SHOULDs; fixed (`7984872`, revision 7). Its re-check: FAIL on one SHOULD (crash safety); fixed (`a19a00f`, revision
  8). Its re-check: FAIL on one SHOULD (a pre-ledger incident dropped by a kill); fixed (`5d3ba13`, revision 9). Its
  re-check: **PASS** (no BLOCKER or SHOULD; four NOTEs, settled in revision 10, `e2b8d12`). The focused check of that
  settlement: **PASS** (no BLOCKER or SHOULD). Its one NOTE (NOTE-E) carries to the launchers, which are written with
  their phases: each launcher's write allow-list names `mkdir` of `outputs/experiment-102` and `open` of
  `outputs/experiment-102/.run.lock` (mode `a+`), and calls the phase method without wrapping it in `exclusive`.
  Every review is an AI review, not human validation. Tier C at `e2b8d12`: 742 passed, 1 skipped (the 160M contract).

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

### Revision 3 (the re-check of revision 2)

| finding | change |
|---|---|
| R2-S1: the scientific-path rule's scope | the binding table; `src/` frozen from the retrodiction to the report; O8 for calibration |
| R2-S2: a discover incident blocked 70M | `calibrate`'s precondition and O3 include a discover incident; the lock binds 70M only; a tier-B world |
| R2-S3: k > 1 and edge layers | the k = 2 and 3 tables (dropped and kept arms, G2, `ρ_V`, NEC-UP's measure); edge-layer rules; tier-B worlds |
| R2-S4: attribution cut by detached leaves | `a + δ` leaves with zero `δ`: total derivatives in one pass; tested against single-site passes |
| N-1: no freeze margin | design revision 5 (16 candidates, 60 checkable for 36 slots); the check covers every candidate in one pass |
| N-2: the serial-order rule | stated and pinned |
| N-3: unlisted choices | the weak-frame trigger dropped; gate GG named; the non-finite trigger follows the design; deviations listed |
| N-4: the contract | the G2-floor stop; G5's pre-axis measure; smoke on the neutral prompts; `rt.run_tokens`; G7 sources |
| N-5: gates in retrodict and discover | stated |
| N-6: definitions | DX-FP's root, `T`'s value-path share, γ for `RESID_POST` edits, KL's reference, nearest ranks with weak frames, weak frames in MD-1's medians, G1 by `w_c_sha256`, `{model}` |
| N-7: the 160M guard | a conftest runtime guard |
| N-8: interruption | keep-awake; no resume by default (O9; a question for the user) |
| N-9: the integrity review | after `discover` |
| N-10: the drafted code | its divergences are fixed in tasks 3–5 |
| N-11: user decisions | § Questions for the user |
| N-12: per-arm G5 | § The capture set |

### Revision 10 (the passing re-check of revision 9's fixes)

| finding | change |
|---|---|
| NOTE-A: the run lock was taken in `main` only | every phase method but `validate` takes the lock itself (a launcher calling a method holds it; a nested call refuses); any `flock` failure is a refusal |
| NOTE-B: a pass without its MD-1 record lost its summary and provenance when recovered as an incident | the rewrite keeps the verified file's fields under the incident |
| NOTE-C: the durability helpers are pinned by the closure | kept, as operator default O10 (the user may change it before authorization 1) |
| NOTE-D: a `report` before the freeze blocked the freeze | `freeze` ignores an earlier `report` block |

### Revision 9 (the re-check of revision 8's fixes)

| finding | change |
|---|---|
| SHOULD-1: a kill dropped a pre-ledger incident of stage 1 or the barrier | the recovery restores a written incident (with the run's id) before it tests for a ledger |
| NOTE-1: a recovering command took a live run for an interrupted one | one command at a time: an exclusive `flock` on `outputs/experiment-102/.run.lock` for every command but `validate`; a second command refuses |
| NOTE-2: two restorations differed slightly | a phase record that already verifies with the run's id is kept, not rewritten; a contract stop killed before its state stays an interrupted incident (it writes no record by design; the contract re-runs either way) |
| NOTE-3: the snapshot check was outside the closure | `rt.verify_snapshot` (and through it the pinned snapshot digests) is a closure root |
| NOTE-4: macOS durability; a damaged results state | `F_FULLFSYNC` where available, for records, the state and the measurement files; an unreadable or unverifiable state is a refusal naming the file |

### Revision 8 (the re-check of revision 7's fixes)

| finding | change |
|---|---|
| SHOULD-A: the interrupted-run rule was not crash-safe | atomic, durable records; a run id in the mark and in every record and incident file; every phase's records (the incident's too) before the state that clears the mark; recovery restores only verified records carrying the run's id, and restores a written incident from its file; an unreadable record is a refusal |
| NOTE-A: the loaders were unpinned | `load_production_inputs`, `Runner.inputs` and `Runner.load` as closure roots; `inputs_sha256` (D's frames, labels, nouns) in the MD-1 and discovery records, checked by `discover` and `calibrate` |
| NOTE-B: a pending fix's continuation was weaker than both re-run rules | the same review continues only on its own code, after an incident only at a new commit; a further code change needs its own review; every review must be committed after what it clears |
| NOTE-C: a restored retrodiction could differ | the attempt file first, then the MD-1 record or the candidate's removal; a pass restored only beside its MD-1 record; an incident restored as an incident |
| NOTE-D: `verify` checked only the MD-1 section | the record's status and stop checked against its MD-1 section (a G0 incident); the verified file's sha256 recorded; `calibrate` and `lock` refuse an inconsistent discovery record |

### Revision 7 (the final re-check of revision 6's fixes)

| finding | change |
|---|---|
| SHOULD-1 (a regression): the closure pinned the whole runner and the checkout's path | `retrodict`/`discover` shallow; the runner class never queued whole; the closure's bookkeeping opaque; path-valued constants excluded (70 digests); a tier-B test proves a calibration-only edit passes |
| SHOULD-2: an incident inside a fix run stranded a pre-fix record | atomic fix runs (`fix_pending`); a clearable stop bound by the scientific-path rule; `lock` recovers interrupted runs and refuses a pending fix |
| NOTE-1: recovery weaker than the in-process path | the mark carries the record's base (commit, cross-digests); no ledger, no incident; records written before the mark is cleared, and restored from them |
| NOTE-2: `verify` and `no_forward` | `verify` on the candidate record before the user's commit, with code and discovery-path checks; the guard refuses `forward` too |
| NOTE-3: an interrupted retrodiction | § Questions for the user (a design-level decision) |
| NOTE-4: test gaps | the 70M retrodiction's stop label; an S1 manifest mismatch (48 tier-B worlds) |

### Revision 6 (the two re-reviews of the fixes)

| finding | change |
|---|---|
| A SHOULD, B NEW-2: the lock bound terminally stopped records | the scientific-path rule binds the surviving records; a stopped record is bound by its file digest, recorded in the lock and checked by `_check_lock` |
| B NEW-1, A SHOULD (b): a model without a record; `--model` on the fix path | under `--fix-review` every model that is not terminal re-runs, with or without a record; narrowing is refused |
| A NOTE A: tests that did not test their fix | a genuinely short swap; DX-FP and landing voids replayed in calibration; READ's ρ in the stage-1 table; the reported outputs; the canonical order against the ranking |
| A NOTE B: G0's in-run check is self-consistency | `verify`, a fresh-process re-derivation under a no-forward guard |
| A NOTE C, B NOTE e: closure roots | `nouns_for`, `Inputs`, `retrodict` and `discover` are roots |
| A NOTE D: PS of the secondary edits; PT's informativeness; deviations | PS's statistic (both sides, ±∞ for non-evaluable frames); PT informative from τ alone; § Deviations lists the G2 scale, PS's realized λ and the read-site Mahalanobis length |
| B NOTE a: report gaps | the report renders every path and refuses only an unbound completed stage 2 |
| B NOTE b: a hard kill lost the incident | running marks and the interrupted-run recovery |
| B NOTE c: an equal copy of the production configuration | the real-root guard compares the configuration by identity |
| B NOTE d: uncommitted renames and quoted paths | `git status --porcelain -z`, both sides of a rename |
| B NOTE f: freeze and lock without the runtime check; the lock without G1 | both check the runtime and versions; the lock runs G1 on the weights under the no-forward guard |
| B NOTE g: barrier digest failures were refusals | the confirmation and cross-digest checks at `confirm` are incidents |
| B tests | the fix beside a terminal stop; the fix for a model without a record; a killed discovery; `verify`; G1 in calibration; runtime, preregistration, change-since-lock and unclean-file refusals; the report after a stage-1 incident (41 tier-B worlds) |

Not changed, recorded: `run_tokens`' allow-list is the caller's (the runner pre-checks the contract's prompts against C,
the reserve and 160M's D; B NOTE N3); the contract variable disables the 160M guard for its whole session (B N4); the
contract's NOOP, head-NOOP and clamp stops, the calibration's NONFINITE, GATE_G5 and GATE_GG stops, the freeze's 61–112
rejection branches on a toy tokenizer and tier-C guards on `grad_at_sites` and `run_patch` have no dedicated test.

### Revision 5 (the three implementation reviews)

| finding | change |
|---|---|
| 3 B1, 2 S5: stratum arms classed as verdict arms | the stratum arms are secondary (family `stratum`); pinned in tier A and tier B |
| 1 S1, 3 S4: MD-1's measurements not saved | durable per-round saves with digests; the analysis re-derived from the saved file bit for bit (G0); the read check likewise |
| 1 S2, 3 S9: no defect path after a pass; uncommitted code | a defect re-run after a pass before `discover`; every record-writing phase refuses uncommitted scientific paths |
| 1 S3, 3 S5: the discovery path's pin incomplete | `rt.discovery_closure`: the transitive closure from the runner's discovery functions through `rt`, constants included |
| 2 S1: PT dropped the READ arms | READ's planned ρ is exactly 1; interpolation within a 1e-9 slack |
| 2 S2, 3 S1: voids became terminal NONFINITE stops; HEAD arms raised | voids are never triggers; DX-FP's no-root void carries no gate failure; other voids are G2 failures of their arm |
| 2 S3, 2 N1: G2 failed short swaps; a loose parallel check | length and direction relative to `max(‖e‖, s)`; the direction as the perpendicular component (101's sine) |
| 2 S4, 3 S2: the fix path deadlocked at the lock | a reviewed fix re-calibrates every model that is not terminal (O8); a code-caused incident may take the same path |
| 2 S6, 2 N5: the PC qualifier | appended on the specificity verdict; never on `BEHAVIOR_PRECONDITION_NOT_MET_ON_C` |
| 2 S7, 1 N6: reported outputs missing | realized ρ and λ at `L*` for every run (NEC-UP, naive heads), naive heads with in-T/same-as markers, edit lengths, the no-force PS of the secondary edits, D's DX/MD/GRAD discrepancies, 70M's H against BREAD/BOFF, WORST medians, the stratum's own weak status, full `T` attention rows |
| 3 S3: one-shot rules only in the state | durable attempt, incident and result files; no fresh state beside them; product-file refusals |
| 3 S6, 1 N8: test knobs at the real root | every knob but the log refused at the real repository |
| 3 S7: report incidents erased; not bound to the lock | incidents kept and rendered; the report checks the lock; stops and verdicts rendered on every path |
| 3 S8: C replaceable after model phases | `freeze` refuses after any later phase; the confirmation's digest in the state and every record, with cross-digests checked |
| 2 N2, 3 N1: G1 at run time; integrity failures before a ledger | calibration's G1 checks; G1 and digest failures in `stage1`/`confirm` are incidents; the barrier's digest and spent-key failures are incidents |
| 2 N3: the Mahalanobis covariance | the four cues' pooled within-cue covariance plus tr/d (undefined at zero variance, as at `L* = 0`), at `RESID_PRE.L*`, `p_c` only |
| 3 N2: the environment | the runtime and versions checked against 020's explore, as 101 |
| 3 N3: the contract | a head-result NOOP and a head clamp with a residual edit at every layer |
| 1 N4: Gram–Schmidt order | canonical head order; the read set compared as a set |
| 1 N7, 3 tests: coverage | a commit-aware git fake; forced-stop worlds for every stop label; contract stops; voiding end to end; G1 incidents; the refusals listed; 32 tier-B worlds |

Not changed, recorded: tier-B worlds are 3–4 layers × 4 heads at d 16 (not 6 × 8 and 12 × 12); the later families'
pass paths are tested on tier A's synthetic tables only (the fake read does not carry the effect); the guarded
launchers (sealing, counted loads, sentinels) are written with their phases, each reviewed before its phase.

### Revision 4 (the change check of revision 3)

| finding | change |
|---|---|
| S-1: the k = 2/3 tables | the kept arms listed explicitly; MD and GRAD kept as secondary arms (`B^u`); B's collinearity and H's principal cosine at k > 1; PER_ITEM's two criteria |
| S-2: the calibration stop unwired | per-model records; `CALIBRATION_STOPPED_<trigger>` as a PRIMARY value and a 160M verdict row; `METHOD_POSITIVE_CONTROL_NOT_EVALUABLE` after a 70M stop; exit codes; O2 merged into O8; incidents by 101's rule; `rt.DISCOVERY_PATH` digests; deviations |
| N-a: DX-FP's sign | the signed quadratic; `F` from the READ run with the same frame and direction |
| N-b: the value-path share | the base run, the edit, the attention row, the cue, weak frames, the k > 1 form |
| N-c: binding-table wording | "no scientific path changed since the contract's commit"; `src/` frozen from the MD-1 record's protocol commit; freeze and contract re-runs listed as deviations |
| N-d: the contract's stops | the G2 floor defined; `rt.run_tokens` sanctioned, allow-listed and guarded |
| N-e: the δ-leaf check | also in tier C on spent 70M D prompts |
| N-f: the 70M-only path | the discovery record in every case (result, stop, incident), committed by the user; the lock binds it |
| N-g: gates in retrodict and discover | G3 failures are incidents; GG on attribution passes is recorded only |
| N-h: stale text | `DESIGN` revision 5; O3 includes the incident; the defaults' heading |
| N-i: the new texts | AI flags for the human checker on 102, 106, 108 and 111 (and arguably 103, 104); advisory |
