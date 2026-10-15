# Experiment 102 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Plan revision 1** (2026-10-15), **draft, under review.** It implements the design
`docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md`, revision 4 (`c97b866`). Its
companion `2026-10-15-experiment-102-api-map.md` is a read-only survey of the reusable code, with `file:line`
references, made for this plan; § Reuse cites it as "API map §n".
- **Authorization basis.** On 2026-10-15 the user answered "do it!" to the operator's recommendation "Approve 102
  revision 4 and authorize only planning and implementation now". The operator reads this as authorizing phase 2 of the
  design's §10 (plan and implementation) and nothing else. The design's §14 items are taken as proposed for the
  purposes of planning; the user may change any of them before the freeze. **No model-running phase is authorized** —
  not the contract, the retrodiction, the discovery, the calibration, stage 1 or stage 2 — and the operator's
  recommendation of an independent human expert review before anything is frozen stands.
- This is a plan only: there is no code, no runner, no freeze, no calibration, no lock and no prompt.

## Goal

Implement the design for both models: MD-1 (design §4); the battery's geometry and every arm (§5–§6); calibration
(§7); the statistics, labels and verdict (§8); the gates (§9); and the phases (§10) with ledgers, isolation, incidents
and one-shot protection.

## Architecture

- **`src/neural_decompiler/read_discovery.py`** (`md1`): MD-1. Pure functions over measurement tables, plus the patch
  specifications MD-1 needs run. It never loads a model and never calls a forward pass; the runner executes its patch
  specifications through the sanctioned entry point `rt.run_patch` and passes the measurements back.
- **`src/neural_decompiler/read_transfer.py`** (`rt`): model configurations; the frame freeze and G7's token-sequence
  isolation; the k-general geometry; the baselines; the arm schedules, classes and tags; the sanctioned forward and
  gradient entry points; the per-run records; calibration's frozen quantities; the stage-1 table; the statistics; the
  labels, verdict and gates.
- **`experiments/102-blind-read-discovery-transfer/run.py`**: the phases `validate`, `freeze`, `contract`, `retrodict`,
  `discover`, `calibrate`, `lock`, `stage1`, `confirm`, `report`. Its loaders for D, the exclusions and the earlier
  ledgers are injectable, so that the tier-B tests need no chain of earlier fake worlds.
- **Tests:** `tests/test_read_discovery.py`, `tests/test_read_transfer.py` (tier A); `tests/test_experiment_102_runner.py`
  (tier B); 70M smoke tests on spent prompts (tier C); a separately gated 160M contract test (§ Testing).
- **No pinned module is edited.** 102's `FROZEN_BLOBS` pins 101's twenty modules plus `read_intervention.py`,
  `candidate_screening.py`, `behavior.py` and `provenance.py` (API map §7), checked by `rt.assert_frozen_blobs()` before
  anything is loaded.

## Reuse (API map §1–§12)

| need | reused as is | 102's own code |
|---|---|---|
| models | `models.load_model`, `PYTHIA_70M`, `PYTHIA_160M` (loaded by SHA; the 160M cache has no `refs/`) | a counted, per-spec load in the launchers |
| tokenizer | `AutoTokenizer.from_pretrained(model_id, revision=…)` as 101's runner | — |
| frames and prompts | `pm.Frame`, `pm.Prompt`, `pm._build_new_frame`; D from `ul.load_frozen_inputs(...).pool` with 101's filter and labels (`ref`, `cardinal:pl`, `three`, `many`) | C's frames rebuilt from the tokenizer (§ The freeze) |
| forward with edits | `pm.run_patched`, `pm.capture_prompt`, their landing and zero-outside-change checks; site keys `RESID_PRE.L{l}`, `RESID_POST.L{l}`, `L{ll}.H{hh}`, `ATTN_PATTERN.L{l}` | `rt.run_arm`, `rt.run_patch`, `rt.capture_plain` as the sole sanctioned entries |
| contrasts | `rd.NounSet.build(pm.Weights.from_model(model), …)` per model, `NounSet.contrasts` (float64), the 79 scorable nouns | KL and noun-mass change at run time from `PromptRun.logits` |
| head weights | `ht.HeadWeights.from_model(model, layer, head)` **always with explicit layer and head**; `ri`'s `pair_quantities`, `edit_vector`, `residual_replacement`, `layer_norm_records` for k = 1 | k-general `P_V`, `P_W`, `R_⊥`, `R̃_⊥`, `ρ`, `λ`; G2 for non-parallel, non-orthogonal edits |
| ISO | `cr.sha_gaussians`, `cr.project_off`, `cr.unit` | the 102 tag, projected off `𝟙` and all of `V` |
| statistics | `ri.binomial_tail`, `ri.holm_decisions` (general m), `ri.nearest_rank`, `ri.median`, `ri.ratio`, `ri.bootstrap_index(…, seed=20261015)`, `ri.median_with_interval`, `ri.binomial_power`, `ri.encode_nonfinite` | the 102 families, PS, PT, labels |
| state and digests | `rr.write_state_atomic`, `rr.save_durably`, `rd.load_results_state`, `rc.content_digest`, `rc.tensor_digest`, `rc.file_sha256`, `rc.program_blob_sha1`, `pm.canonical_json` (NaN raises: encode first) | per-model ledgers |
| freeze | `ri.exclusions_from_committed`, `ri.candidate_status` (for 37–60 and, with renamed frames, 61–96) | the 101-adjective and 101-text rules for 61–96 only, the flagged skip, the human-check list |

**Never route 160M through 70M-bound code** (API map §13): `ul.ModelPrograms`, `rd.capture_frame_020`,
`ri.capture_reference`, `ri.head_delta`, `ri.capture_sites`, `ri.run_arm`, `rd.head_output_change`,
`rd.ReadoutProgram`. A tier-A test asserts that `rt` and `md1` import none of these names.

## Global constraints

- **Model-agnostic code.** Every shape, layer count, head count and label comes from `rt.ModelConfig`; component labels
  use `candidate_screening.canonical_component_id`. A tier-A test runs the label, key and schedule code at 12 × 12 × 768.
- **Numerics.** Geometry and edits in float64 from float32 captures; replacements are the float32 cast with the captured
  slice's shape (`[1,1,d]` for a residual, `[1,1,1,d]` for a head); contrasts with `NounSet.contrasts` only (G6's
  stage-1 comparison included); digests with `rc`; non-finite numbers encoded before `canonical_json`.
- **Phase discipline.** As 101: refusals (exit 1), stops for review (exit 3), incidents (exit 2); a ledger on disk before
  any prompt of a phase; atomic state writes; no incident coexists with a result. The retrodiction's permitted repeats
  (design §4.4) are the one exception to "each phase once".
- **No outcome before its phase.** No code, test or script runs a C or reserve prompt before `stage1`, or any 160M
  prompt on a D, C or reserve text before `discover`. Guards identify these prompts by token sequence.
- **Environment.** `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`, the repository's `.venv`, 4 torch threads; never `uv
  run` or `uv sync`; versions and runtime equal 101's lock run's.
- **Operator prerequisite.** `ul.load_frozen_inputs` needs `outputs/experiment-020/results.json`, restored from 023's
  committed archive (sha256 `69d726ac…`) as for 101.

## Constants (a tier-A test pins every one)

- **Identity:** `EXPERIMENT = "102"`, `EXPERIMENT_DIR`, `DESIGN = {path, revision 4, commit c97b866}`, `PLAN`.
- **Models:** `ModelConfig(tag, spec, n_layers, n_heads, d_model, d_head)`: `P70 = ("p70", PYTHIA_70M, 6, 8, 512, 64)`,
  `P160 = ("p160", PYTHIA_160M, 12, 12, 768, 64)`; the tokenizer sha256 `c24618a1…` for both.
- **Cues:** `REF = ("one", 581)`, `PLURAL = ("two", 767)`, `STRATUM = (("three", 1264), ("many", 1142))`.
- **Frames:** D's 36 ids in pool order (API map §2); `D_SPLIT_TAG = "102|split|{frame_id}"` (D1 = the first 18 by
  sha256 hex); `C_FROM_101 = 37…60`; `NEW_CANDIDATES` 61–96 (design §15, verbatim); `FLAGGED` (design §15's reserve
  list); `N_NEW = 12`.
- **MD-1:** behavior 30 of 36; `CONCENTRATION = (0.5, 0.7)`; `ATTENTION_MIN = 0.1`; `JOINT_D1 = 0.70`; `JOINT_D2 =
  0.60`; `K_MAX = 3`; `P1_R2 = 0.80`; `NOT_EVALUABLE_RATIO = 0.5`; robustness steps ±0.1, attention set {0, 0.1, 0.2};
  read check 30 of 36, medians ≥ 0.5; `REVISION_CAP = 1`.
- **Statistics:** `N = 36`; `WEAK_SHIFT = −1.0`; `PRECONDITION = 30`; `HOLM_ALPHA = 0.025`; thresholds by rank from
  `ri.holm_decisions` (pinned in a test: m = 2 → 26, 25; 3 → 26, 26, 25; 4 → 26, 26, 26, 25); floors R, I, H 0.05, B
  0.10, position 0.10; M 0.5/0.5; H non-inferiority 0.10 in 26 of 36; PS ±0.05 and 27 of 36; PT 27 of 36; per-item 0.80,
  0.80, 4 nouns, 0.75, 300 cells; `ε` floor 0.05, divisor 4, uninformative above 0.10; `τ` floor 0.02, cap 0.20;
  `ε_noun` floor 0.10, cap 0.20; collinearity 0.9; near-redundancy 0.98; bootstrap 10,000, seed 20261015, ranks 250 and
  9,750.
- **Tolerances:** 70M's G3 1e-4, G5 1e-4 and 1e-3 (101's); G1 1e-9 and 1e-12; G2 1e-4 (and 1e-6 for unit vectors);
  160M's G3 and G5 read from the committed contract record.

## The canonical computations (one implementation each)

1. **Recovery.** `rec_f(π) = ½·[Δc(install π)/Δc_full + 1 − Δc(block π)/Δc_full]`, from `NounSet` noun means; a
   statistic is the median (`ri.median`) over the frames with `Δc_full ≤ −1`.
2. **Profile and layer.** For `L = 0 … n_layers − 1`, the patch replaces `RESID_PRE.L` at `p_c` (and at `p_t`, for
   `R_t`) with the other run's captured value; `R_c(n_layers) := 0`; `Δ_L` as a difference of medians; `L*` the argmax,
   ties to the lower layer. G0: the `L = 0` patch reproduces the other prompt's contrasts bit for bit.
3. **Heads.** Attention of every head of `L*` at `p_t` to `p_c` from `ATTN_PATTERN.L*@p_t` (mean of the two runs, median
   over D1); singleton patches replace `L{L*}.H{h}@p_t`; joint patches replace several heads in one pass (allowed:
   different heads on one hook, API map §3b). The specification lists every singleton on D1 and D2, every distinct
   prefix (≤ 3) under attention thresholds {0, 0.1, 0.2} on D1 and D2, and nothing else.
4. **The read.** `d̂_T^h` = unit mean over D of the captured `L{L*}.H{h}@p_t` change (`two` − `one`, `ref` run as the
   one); `w_c^h = C(γ_{L*} ⊙ W_V^h W_O^h d̂_T^h)` with `ht.HeadWeights.from_model(model, L*, h)` (`ra.read_weight`
   centred); `V` by Gram–Schmidt in canonical order; `d̂_T^{h,(−)}` over the 72 (`three`, `many`) pairs; P1's R² with
   `A_c` from the `ref` run's `ATTN_PATTERN` and `σ_c = HeadWeights.scale(x_ref(p_c))`; the position geometry
   (`cos(ŵ^h, d̂_T^h)`, `g_w`, `A_tt`, `g_s`, `‖R_⊥‖/‖R‖` over D).
5. **Naive selections.** ATTN: the highest median attention `p_t → p_c` over all heads and layers (from
   `ATTN_PATTERN.L@p_t` of every layer in the plain runs); DLA: the highest median over D1 of
   `⟨γ_f ⊙ C(ΔT_h), ū⟩/σ_ref(final)`, with `ū` the mean of the scorable `NounSet.dw` rows and the final LayerNorm from
   `pm.Weights`; TOP: the highest singleton `s_h` in any layer (singletons of every head on D1 are in the specification);
   the attribution-patching ranking from computation 8's gradient at each head's result.
6. **Pair quantities and edits** (design §5). `Δx`, `R = P_V Δx`, `s = ‖R‖`, `off_c`, `û_off`, `P_W` on the centred
   write axes, `R_⊥`, `R̃_⊥ = s·R_⊥/‖R_⊥‖`, `ρ(e)`, `λ_{u,f} = ⟨u, û_off⟩`. For k = 1, `R`, `s`, `off_c` and `û_off` come
   from `ri.pair_quantities` with a `ReadGeometry` built from the model's `w_c`. Every arm's replacement, its site
   (`RESID_PRE.l` or `RESID_POST.L*`), its position and its G2 targets are produced by one function, `rt.arm_edit`.
7. **Baselines** (design §5), frozen at calibration: MD, PC1 (right-singular vector of the 108 stacked, per-vector-centred
   cue changes), LDA (`λ = tr(Σ_W)/d`), GRAD, NAT/DORM, W^h (from `d̂_T^h` of every other head of `L*`, estimated on D in
   calibration), and the naive heads' reads (`d̂_T^{h'}` of each, estimated on D at their own layer); ISO with
   `ISO_TAG = "102|iso|{model}|{frame_id}|{j}"`, projected off `𝟙` and `V`. Each unit, centred, oriented by `δ_D`
   (DORM by `ŵ`).
8. **Gradients** (API map §5). `rt.grad_at_site(model, prompt, site, position, nouns)`: outside `torch.inference_mode`,
   in eval, inside `capture.scoped_hook_settings(model, InstrumentationSettings(use_attn_result=True))`; a hook on the
   site writes a leaf `x = act[0, p].detach().clone().requires_grad_(True)` back into a cloned activation;
   `c̄ = mean over scorable nouns of (logp[sg] − logp[pl])` at `p_t` in float64; `torch.autograd.grad(c̄, x)`. It
   records `c̄` against the plain run's contrast mean and the gap. GRAD calls it at `RESID_PRE.L*@p_c` on D's prompts
   (both cues) in `calibrate`; the attribution ranking calls it at each `L{l}.H{h}@p_t` result in
   `retrodict`/`discover`.
9. **The head arms** (design §6), for any layer: HEAD-NEC and HEAD-SUF replace `T`'s results at `p_t` in the plain
   prompt with the results captured in the same frame's NEC-READ and SUF-READ runs (the model's own computation of the
   head under the edit at `p_c`, which leaves `p_t`'s layer-`L*` input unchanged); the -V variants use
   `δ_h = A_meas[p_c]·(LN(x + e) − LN(x)) W_V^h W_O^h` with the plain run's captured attention row. ABH, ABH-PT and PTX
   clamp `T`'s results at `p_t` to the plain run's captured values in the same pass as the residual edit (different
   hooks).
10. **Per-run records.** The 79 contrasts; KL of the full next-token distribution from the arm's own plain run and the
    noun-mass change (both from `PromptRun.logits`, against the frame's plain runs, computed at run time); the captures
    of § The capture set; the G2 values; the footprint `‖γ ⊙ e‖/σ(x′)` (`ri.layer_norm_records` at `L*`); the logits'
    digest.
11. **Calibration's frozen quantities** (design §7): `e₉₀` of the leave-one-rung-out ladder error and `ε = max(0.05,
    e₉₀/4)`; the pooled curves on {−1, −0.5, 0, 0.25, 0.5, 0.75, 1}; `τ(ρ)` from the read's leave-one-frame-out spread;
    D's median OFF effects; `ε_noun`; every frozen direction's float64 vector and digest.
12. **The PT table** (design §8.4): per C frame and model, the `ρ`s, `λ`s, predictions, tolerances, uninformative flags
    and the precondition, as canonical JSON with `content_sha256`.
13. **The statistics** (design §8): the precondition; R, I; M; position, direction; B, H with non-inferiority; the two
    gatekeeping orders with dropped families (`ri.holm_decisions` over the families present); PS with the off-read term,
    the ±∞ rule and the signed band; PT; PC; the per-item component; §8.9; the stratum; the bootstrap intervals; every
    label and the verdict table, with the scope string.

## The capture set

Per run, at the minimum: the logits; `RESID_PRE.L*` at `p_c` and `p_t`; `RESID_POST.L*` at `p_c` and `p_t` (G3, and the
next-layer pass-through); every head of `L*` at `p_c` and `p_t` and `L{L*}.MLP` at both (G3); `ATTN_PATTERN.L*@p_t`.
The plain `REF` and `PL` runs also capture `RESID_PRE.l` at `p_c` for every layer `l` (the naive reads at their own
layers, NEC-UP's realized `ρ`) and every head's result at `p_t`. MD-1's runs capture what its specification lists.
Storage is about 10 KB per run on 160M, about 50 MB per model and phase.

## The freeze

- **Tokenizer only.** 37–60 are rebuilt from 101's texts with `pm._build_new_frame` and checked with
  `ri.candidate_status` under 101's exclusions (`ri.exclusions_from_committed`); their eligibility must reproduce 101's
  record. 61–96 are checked the same way, with frames renamed `coordinated-adjective-102-{nn}`, plus the 101-adjective
  rule and the 101-text rule (applied to 61–96 only; applied to 37–60 they would exclude every one).
- **The human check** is an input file the user commits before the freeze (`human-linguistic-check.json`: per frame of
  the candidate C, keep or flag, with a reason). The freeze refuses without it, removes every flagged frame, skips the
  design's `FLAGGED` list, and takes the first 36 eligible frames in order (37–60, then 61–96). Fewer than 36 is a
  `FreezeShortfall` (exit 3, nothing written).
- **`confirmation-v1.json`** holds the frames, the eligibility of all 60 candidates, the human check's digest, the cue and
  arm orders, the exclusion sources' digests, per-model manifests (S1 and S2 keys) and `content_sha256`.
- **G7's token-sequence isolation** (`rt.assert_fresh`): the token-id sequence of every C and reserve prompt (four cues)
  is compared with every prompt executed before 102, reconstructed from the frame sources (API map §9: the pool, the
  006–020 confirmations, 022's, 023's and 101's frames) and the local ledgers, whose committed digests are checked where
  they exist (020–025, 101). 005–019's ledgers have no committed digest; that is recorded, and novelty there rests on the
  text rule.

## Phases and control flow

| phase | authorization | requires | runs | writes, and who commits |
|---|---|---|---|---|
| `validate` | none | — | nothing | nothing |
| `freeze` | none | the committed human check | the tokenizer only | `confirmation-v1.json` (operator, after review) |
| `contract` | **0** | the freeze committed | 160M on four neutral prompts (no cue word, no template frame) | `contract-v1.json`: architecture, the parallel identity, NOOP, run times, 160M's G3/G5 tolerances (operator, after review) |
| `retrodict` | **1** | the contract committed | 70M on D: MD-1, then BREAD/BOFF on D | the retrodiction record; on a pass, the candidate `md1-record.json` (**the user commits**) |
| `discover` | **2** | the MD-1 record committed by the user | 160M on D: MD-1 once | the candidate `discovery-160m.json` (**the user commits**); a stop ends the 160M part |
| `calibrate` | **3** | the discovery record committed | both models on D, every arm; GRAD's backward passes | `calibration-v1.json` (operator, after review) |
| `lock` | none | the calibration committed | no forward; weights for G1 | `preregistration-lock.json`, `preregistration.md` (**the user commits**) |
| `stage1` | **4** | the lock committed | REF, PL and stratum PL on C, both models | the stage-1 states and the PT table (**the user commits**) |
| `confirm` | **5** | the stage-1 files committed | the barrier, then every stage-2 run once | the measurements and the result |
| `report` | none | a completed confirm or an incident | no forward; weights for G6 | `report.md` |

- **Who commits what** follows the design's four user commits (MD-1 record, discovery record, lock, stage-1 table). The
  runner cannot tell the user's commits from the operator's (one git identity), so, as in 101, it checks only that the
  file is committed, unchanged and verifies; the user's commit is a manual step the phase README records. The launcher
  refuses `discover` until the MD-1 record is committed and verifies.
- **Retrodiction repeats** (design §4.4): `retrodict` may run again only with a recorded reason, either `revision`
  (once, with the changed rule and its principle) or `defect` (with the fix's commit and its review); every run's record
  is kept.
- **The barrier before stage 2** follows 101's: refusals for files, tree, lock, runtime, pins and isolation; incidents for
  G1 and digests, the stage-1 record, the committed files and a stage-2 key already in a ledger.

## The arms

Per frame and model, for the cue `two` (k = 1; conditional arms marked), with tags `ARM@cue` and canonical head labels:
- **Verdict:** `REF`, `PL`, `NOOP`, `NEC-READ`, `SUF-READ`, `NEC-OFF`, `SUF-OFF`, `NEC-PTX`, `SUF-PTX`, `SUF-NEG`.
- **Qualifier:** `NEC-LM50`, `NEC-L25`, `NEC-L50`, `NEC-L75`, `SUF-LM50`, `SUF-L25`, `SUF-L50`, `SUF-L75`, `NEC-AMP`
  (PS, PT); `NEC-DX`, `SUF-DX` (B, PS, PT); `NEC-MD`, `SUF-MD`, `NEC-GRAD`, `SUF-GRAD` (PS, PT); `NEC-HREAD`,
  `SUF-HREAD`, `NEC-HOFF`, `SUF-HOFF` (H); 70M only `NEC-BREAD`, `SUF-BREAD`, `NEC-BOFF`, `SUF-BOFF` (PC).
- **Secondary:** `NEC-PT`, `SUF-PT`, `NEC-ABH-PT`, `SUF-ABH-PT`, `NEC-WPT`, `SUF-WPT` (at `RESID_POST.L*@p_t`),
  `PC-SWAP-PL`, `PC-SWAP-REF`, `NEC/SUF-PC1`, `NEC/SUF-LDA`, `NEC/SUF-IX-{MD,PC1,LDA,GRAD}`, `NEC/SUF-DX-FP`,
  `NEC/SUF-NAT`, `NEC/SUF-DORM`, `NEC/SUF-ISO-1…8`, `NEC/SUF-W-{label}` and `NEC-WS-{label}` per other head of `L*`,
  `NEC/SUF-{ATTN,DLA,TOP}` (each if outside `T` and distinct), `HEAD-NEC`, `HEAD-SUF`, `HEAD-NEC-V`, `HEAD-SUF-V`,
  `ABH-NEC`, `ABH-SUF`, `NEC/SUF-SITE` (at `RESID_POST.L*@p_c`; not evaluable if `L* = n_layers − 1`), `NEC/SUF-PREV`,
  `NEC-UP` (if `L* ≥ 1`).
- **Stratum** (`three`, `many`): `PL`, `NEC-READ`, `SUF-READ`, `NEC-OFF`, `SUF-OFF`.

About 123 runs per frame for 70M and 131 for 160M. Within a frame the plain runs come first, then the arms in schedule
order, the HEAD arms after the READ arms they use. The arm class is part of the schedule and decides what a gate failure
voids. `rt.run_arm` checks that the tag fits the prompt (`SUF-*`, `PC-SWAP-REF`, `HEAD-SUF*`, `ABH-SUF`, `REF` run the
reference prompt).

## Ledger, isolation and accounting

- **Per-model ledgers** in 101's key format (`frame_id|label|token_id|tag`, `cr.tagged_key`), one per model and phase,
  so `cr.untagged` stays correct; the model is the ledger's namespace, recorded in the state.
- **Exact-once accounting** per model and phase: contract (neutral prompts only), each retrodiction run, the discovery,
  the calibration, stage 1 and stage 2.
- **Isolation:** G7 (§ The freeze), checked at `freeze`, `lock`, `stage1` and `confirm`; calibration's D keys must be in
  101's calibration ledger for 70M (spent) and in no ledger for 160M before `discover`.

## Gates, as implemented

G0–G7 as the design's §9 states them. G3's pass-through uses `RESID_POST.L*` (which exists at the last layer).
Voiding by arm class: verdict-arm failure → the model's label `NOT_INTERPRETABLE`; qualifier-arm failure → that
qualifier `NOT_EVALUABLE`; secondary-arm failure → that arm alone. Gate values are written before any is enforced.

## One-shot protections and guarded launchers

As 101 (API map §12): phase rules (`rt.assert_phase_allowed`, with the retrodiction's repeats); the non-production
refusal; sanctioned entries `rt.run_arm`, `rt.run_patch`, `rt.capture_plain` and `rt.grad_at_site`, wrapped by
identity; sealed models; a counted load per model spec; both snapshots' hashes in preflight; model-scoped allowed keys;
write allow-lists; O_EXCL sentinels; rehearsal and smoke modes, with smoke on the two smoke-only texts (on 160M only
after the MD-1 commit). The launchers are written with their phases, from 101's confirm launcher.

## Testing

- **Tier A:** pins and constants; the import ban on 70M-bound names; MD-1 on synthetic tables (every stop, ties, prefixes,
  D2, the robustness map, the P1 R², the position geometry, 12 × 12 shapes); the geometry and every arm's edit at d = 512
  and 768 (G1, G2, `R̃_⊥` length, `λ`, `ρ`, orientation); the freeze on a toy tokenizer (37–60 reproduced, the new rules
  on 61–96 only, the flagged skip, the human check, shortfall); keys and schedules for both models; calibration's
  quantities; every statistic, gatekeeping order, label and verdict row; non-finite handling.
- **Tier B:** the runner's phases on `TinyPlural` fakes at 6 × 8 and 12 × 12 (d_model 48), with injected loaders:
  refusals, stops, incidents, ledgers, accounting, the user-commit checks, the revision cap, the barrier, voiding by arm
  class, GRAD on the differentiable fake.
- **Tier C (70M, spent prompts only):** a REPLACE at an arbitrary layer and position lands; NOOP; head clamps with a
  residual edit in one pass; GRAD's leaf and its `c̄` gap; the real-tokenizer freeze in memory with a fake human check,
  writing nothing; guards that refuse any C, reserve or 160M D prompt by token sequence and every outcome function.
- **The 160M contract test** is a separate pythia-smoke file behind its own variable
  (`NEURAL_DECOMPILER_RUN_160M_CONTRACT`), not `NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE`, which tier C sets; it runs only in
  the authorized contract phase, on the neutral prompts, with named (not index-based) capture requests.
- `CURRENT_EXPERIMENT = "102"`; tiers A, B and C (70M) pass before the implementation review.

## File map

- **New:** `src/neural_decompiler/read_discovery.py`, `src/neural_decompiler/read_transfer.py`,
  `experiments/102-blind-read-discovery-transfer/run.py` and `README.md`, `tests/test_read_discovery.py`,
  `tests/test_read_transfer.py`, `tests/test_experiment_102_runner.py`, `tests/test_pythia_160m_contract.py`.
- **Changed:** `tests/conftest.py` (`CURRENT_EXPERIMENT`), `.gitignore` (`outputs/experiment-102/*`).
- **Written by phases:** the phase files of § Phases, and the `evidence/` directories.

## Tasks (small reviewable commits)

- [ ] **1. The plan review.** An independent read-only review against the design; revisions until READY TO IMPLEMENT.
- [x] **2. The API map.** Committed beside this plan.
- [ ] **3. Skeleton.** Constants, `ModelConfig`, pins, `assert_frozen_blobs`, the import ban, labels and keys at both
  sizes. Tier A.
- [ ] **4. MD-1.** Computations 1–5 on synthetic tables, and the patch specification. Tier A.
- [ ] **5. Geometry, edits and baselines.** Computations 6–7, G1, G2. Tier A.
- [ ] **6. The freeze and G7.** Tier A on a toy tokenizer; tier C in memory.
- [ ] **7. Measurement.** The sanctioned entries, the capture set, clamps, MD-1's patches, the head arms, GRAD. Tier B on
  fakes; tier C on spent 70M prompts.
- [ ] **8. Calibration and the PT table.** Computations 11–12. Tier A.
- [ ] **9. Statistics, labels and the verdict.** Computation 13. Tier A.
- [ ] **10. The runner.** All phases. Tier B.
- [ ] **11. Integration.** `conftest`, `.gitignore`, the experiment README, the 160M contract test file (not run).
  Tiers A, B and C (70M) pass.
- [ ] **12. The implementation review.** Independent, read-only; fix and re-review until it passes.

After task 12, and only with the user's authorization for each, the phases begin.

## Stopping conditions

A conflict with the design; any need to edit a pinned module; any code path that would run a C or reserve prompt, or a
160M prompt other than the contract's neutral prompts, before its phase; a tier-C failure; an implementation-review
BLOCKER that cannot be fixed within the design.
