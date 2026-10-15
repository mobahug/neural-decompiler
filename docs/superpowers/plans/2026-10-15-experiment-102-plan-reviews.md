# Experiment 102 implementation plan: the reviews

Companion file of `2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md`. Every review here is an independent
AI review (a Claude agent, read-only), not a human validation.

| review | of | verdict | source sha256 |
|---|---|---|---|
| 1 (2026-10-15) | revision 1 (`b5bea0a`) | NOT READY: 1 BLOCKER, 8 SHOULDs, 10 NOTEs | `c76b43d6a2f03340861d96c6a44645f4bd64ac4309890a5db5eaadce2b5e7083` |
| 2 (2026-10-15, re-check) | revision 2 (`12eced1`) | READY WITH CHANGES: no BLOCKER, 4 SHOULDs, 12 NOTEs | `bbef3862a89d9a0bba13e81b665236b2f672d4f4d60a1bbf262c0e094b3a37f2` |
| 3 (2026-10-15, change check) | revision 3 (`a61d3ce`) | READY WITH CHANGES: no BLOCKER, 2 SHOULDs, 9 NOTEs | `0b6356823ef731489c246cea5b208e0e97609cf552fbaa2104d3c0b8065efa19` |

Revision 2 applies every finding of review 1; revision 3 every finding of review 2; revision 4 every finding of review 3
(§ Changes of the plan).

---

## Review 1 (verbatim)

# Experiment 102 implementation plan, revision 1 — independent AI review

- **Reviewer:** Claude, an AI. Independent, skeptical, read-only. **This is an AI review, not human validation.**
- **Date:** 2026-10-15. Branch `c004-exp102-design`, HEAD `b5bea0a`.
- **Under review:** `docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md`, revision 1.
  - sha256 `e0c82842e6fa90b1a4b10bab3be0111d7be8164f958cd0bae7ab4b562c4a1198`.
- **Against:**
  - the design, revision 4 (`c97b866`, sha256 `3dfdfba0…c8cbb58d`);
  - the API map (sha256 `6452d354…4c811f`);
  - 101's plan, revision 3, with its reviewer's decision.
- **Read:** the plan; the design in full; the API map; the design reviews' last check; and the code the plan reuses:
  - `interventions`, `capture`, `components.resolve_component`;
  - `pm` (keys, `run_patched`, `capture_prompt`);
  - `ri` (pins, `ArmSpec`, `Configuration`, geometry, freeze, statistics), `ht.HeadWeights`, `rd.NounSet`, `cr` keys,
    `ul.FrozenInputs`;
  - 101's `run.py` and confirm launcher; `tests/conftest.py`, `plural_fakes.py`, 101's tier-C guards;
  - the bridge's block `hook_out` and HF's GPT-NeoX rotary embedding.
- **Ran** (pure Python only: no model, no forward pass):
  - `ri.assert_frozen_blobs()` passes, and the four extra blobs equal the API map's;
  - the D1/D2 split, recomputed, equals the API map's;
  - Holm's thresholds by rank are 25; 26/25; 26/26/25; 26/26/26/25;
  - 101's freeze has 60 of 60 eligible, with no shared adjective;
  - 101's gate maxima.
- **Repository:** I changed nothing.
- **Observation, not reviewed.** During this review, four untracked files appeared:
  `src/neural_decompiler/read_discovery.py`, `read_transfer.py`, `tests/test_read_discovery.py` and
  `test_read_transfer.py`. Their mtimes run from 20:51; the plan's commit is 20:48. I did not create or read them.
  The plan's task 1 puts this review before implementation.

## Verdict: NOT READY

One BLOCKER, eight SHOULDs and ten NOTEs.
- **What is sound:** the architecture (a pure MD-1 over measurement tables, one `rt` module with sanctioned entry points, injectable loaders). Every feasibility claim I could check against the code holds.
- **What is missing:**
  - 70M's primary variable;
  - a specification of the parts that cannot be repeated: how the one-shot discovery executes, how the user commits are bound to code, what the gates void, how weak frames are scored, and the phase control flow.
- At 300 lines, the plan is about a third of the length of 101's plan, for a larger experiment. Several sections say "as 101" exactly where 102 differs from 101.

## What checks out

- **Several heads in one pass.** `interventions._subcomponent_overlaps` (`:120`) returns False for distinct heads, so joint patches and clamps of several heads at `p_t` can run in one pass. A residual edit and head clamps use different hooks. A capture on an edited hook sees the post-edit value.
- **`RESID_POST.L`.** It resolves to `blocks.L.hook_out`. The bridge's `_apply_output_hook` (`block.py:261`) hooks the block's output before it reaches the next block or `ln_final`, so a REPLACE there should propagate. Caveat: no code or test in the repository has ever *replaced* at `RESID_POST`; it has only been captured.
- **Gradients.**
  - `inference_mode` is entered only inside `run_capture` and `run_interventions`.
  - HF's GPT-NeoX rotary recomputes cos/sin on every call. I found no cached inference-mode tensor on the rotary path.
  - `TinyPlural` is differentiable, and `HeadWeights.from_model` works on it. A d_model of 48 with 12 heads gives d_head 4.
- **The head arms.**
  - HEAD-NEC/SUF taken from the NEC/SUF-READ captures compute the same function as 101's head arm. The edit at `RESID_PRE.L*@p_c` leaves `p_t`'s layer-L* input and query unchanged and changes only the key and value at `p_c` (numerics in N2).
  - The -V formula is 101's P2 form.
- **Reusable as stated:** `ri.median`, `holm_decisions`, `bootstrap_index(seed=…)`, `encode_nonfinite`,
  `pair_quantities`, `edit_vector` and `NounSet.build(weights, exposed, ())`. `candidate_status` reads only the cues
  from its configuration, so `ri.PRODUCTION` works.
- **The 160M contract test's own variable** answers `conftest.py:124`.

## BLOCKER

**B1. 70M's primary variable is absent.**
- **Location.** § Architecture; computation 6 ("a `ReadGeometry` built from the model's `w_c`"); § Constants; § Gates. In the design: §5 (last bullet), §9 G1, §4.4, §5 (`P_W`) and §8.7.
- **The problem.** The plan never says that 70M's verdict, qualifier and secondary arms use C004's variable: 011's `w_c` at `RESID_PRE.L3`, read from `FrozenInputs.lock_011` through `ri.read_geometry` and pinned by `rc.LOCK_DIGESTS["lock_011"]`. Nor does it say that MD-1's 70M read serves only BREAD/BOFF (the positive control). The strings "011", "C004" and `read_geometry` do not occur in the plan. Missing with it:
  - G1's check that 70M's `w_c` equals 101's within 1e-9;
  - `P_W` built from 011's `d̂_T` for 70M's `R_⊥`, and which geometry decides 70M's `NOT_EVALUABLE_AS_SITE_TEST`;
  - the reported `cos(w_c^{MD-1}, w_c^{011})`;
  - 70M's H scored against BREAD;
  - the retrodiction's expected outcome (`L* = 3`, `T = {L03.H04}`) as a constant.
- **Why it matters.** Read literally, "the model's `w_c`" for 70M is MD-1's. The 70M battery would then test the positive-control read, READ and BREAD would be the same arm, and none of C004's tests would run.
- **Fix.** Add a subsection on each model's reads:
  - the roles: for 160M, MD-1's read; for 70M, `PRIMARY` = 011's lock (digest-pinned) and `PC` = the MD-1 record's read;
  - the G1 checks;
  - the source of `P_W` for each model;
  - a constant `RETRODICTION_EXPECTED`;
  - tier-A tests that 70M's READ uses 011's `w_c` and BREAD uses MD-1's.

## SHOULD

**S1. The one-shot discovery's execution is under-specified** (computations 3, 5 and 8; `discover`; § Ledger).
- **Stops against the robustness map and the reports.**
  - *Problem.* The plan does not say whether the head-level specification still runs after a stop at (c) or (d). The map's cells at Δ thresholds of 0.4 and 0.6 need `L*`'s singletons and prefixes after a (c) stop, and the design wants the rankings to "describe the failure". The discovery is never re-run, so anything not run is lost for good.
  - *Fix.* Run fixed rounds to completion unless (a) fails: the profile, then every singleton, then every prefix of the three attention sets on D1 and D2. Compute the stops afterwards.
- **Adaptivity against "a ledger on disk before any prompt" and the launcher's allowed keys.**
  - *Problem.* The keys of rounds 2 and 3 depend on round 1's results.
  - *Fix.*
    - Write a ledger per round, before that round runs.
    - The launcher computes each round's allowed keys in its own process, as `md1.spec(round, saved measurements)`, inside a fixed superset.
    - Pin a tag grammar for the patch keys.
- **DLA's sign.**
  - *Problem.* Computation 5 picks "the highest median" of `⟨γ_f ⊙ C(ΔT_h), ū⟩/σ`, where `ū` comes from `NounSet.dw = W_U[sg] − W_U[pl]` (rd:232). ΔT is the `two` run minus the `one` run, and Δc_full ≤ −1, so the head carrying the shift has the most negative value. "Highest" therefore selects a head that pushes against the shift, and the choice is frozen at discovery.
  - *Fix.* Rank by contribution in the direction of Δc_full, and pin the sign with a tier-A test. The attribution-patching ranking has the same sign question.
- **The gradient helper's cost.** `grad_at_site` takes one site, so attribution at every head costs 144 × 72
  forward–backward passes on 160M. Make every head's result at `p_t` a leaf (one backward pass per prompt), name the
  prompt the gradient is taken on, and ledger these passes.

**S2. The four user commits and the lock are not bound to code** (§ Phases; § One-shot protections).
- **"MD-1's source digest" is undefined.**
  - *Problem.* MD-1's numbers are produced by `run.py` and by `rt` (`run_patch` and the captures), not by `read_discovery.py` alone. A change there between the user's commit and `discover` would pass unnoticed.
  - *Fix.* Define the scientific paths (`src/` and `experiments/102-…/run.py`; non-scientific: the phase files, the README and `evidence/`), and record a protocol commit in every record. Each dependent phase then refuses to run if a scientific path changed since its record, as 101's `validate_lock(changed_paths=…)` does.
- **Retrodiction repeats need enforcing,** not only recording:
  - a version-2 run only after a recorded version-1 failure, with the changed rule and a fresh authorization 1;
  - a defect re-run only when a scientific path changed and the MD-1 constants did not, with a review file;
  - no `retrodict` once `discover` has started;
  - the design's rule (§4.4) that a defect found after the discovery makes the 160M verdict `NOT_INTERPRETABLE`.
- **The lock.**
  - *Problem.* The plan does not say what the lock binds, or how `stage1` and `confirm` validate it.
  - *Fix.* List what it binds:
    - the MD-1, discovery, contract, confirmation and calibration records, with their sha256s;
    - every frozen direction of each model;
    - ε, τ(ρ), the pooled curves, the OFF medians and `ε_noun`;
    - each model's arm schedule, with its classes and its S2 manifest;
    - the tolerances, the labels and the scope string;
    - the protocol commit.

**S3. Gates and voiding** (§ The capture set; § Gates, as implemented).
- **G3 is not computable for several arms.**
  - *Problem.* The design defines G3 at "the edited position", but the capture set holds only `L*`'s heads and MLP at `p_c` and `p_t`. G3 cannot be computed for NEC-UP (layer `L*−1`), PREV (`p_c − 1`), the naive reads (each at its own layer), or SITE and WPT (layer `L*+1`).
  - *Fix.* Derive each arm's capture sites from `rt.arm_edit`, or state G3's scope.
- **G5 lacks its inputs.**
  - *Problem.* The contract sets 160M's G5 tolerance from `atp.ReferenceRow` and `ht.reconstruct_head_result`. Both need `RESID_PRE.L*` at every position from 0 to `p_t`, and the plain runs do not capture it.
  - *Fix.* Define G5 for each head arm and each clamp: landing only for HEAD-NEC/SUF (taken from captures), a recomputation for the -V variants. Capture `RESID_PRE.L*@0…p_t` in the plain runs, as 101 did.
- **The granularity of voiding.**
  - *Problem.* Design §9 (a qualifier-arm failure makes the qualifier NOT_EVALUABLE) and §8.3 (a frame whose arm "is voided by a gate" enters PS at ±∞) conflict, unless voiding is per arm and frame.
  - *Fix.* Decide the granularity. I recommend whole-arm voiding with no per-frame exclusion, in the spirit of 101's rule 2. Map each of G0–G7 to a refusal, an incident or a voiding in each phase, and test that mapping.

**S4. Weak frames and worst values.**
- *Problem.* `WEAK_SHIFT` is pinned, but the plan never states:
  - that a weak frame fails every count and takes the worst value in every one-sided median, and that ties fail;
  - the sign of each worst value: −∞ for N, S, Z′, A_neg, B and H; +∞ for both of H's non-inferiority differences; +∞ for `F_rem` and −∞ for `F_ins` in M; both ±∞ for PS;
  - that a stratum cue's weak status comes from that cue's own Δc_full;
  - how calibration treats weak D frames in e₉₀, τ(ρ) and the pooled curves (101's `fractions_for_weak`).
- *Why.* A wrong sign passes a family, and 160M's D may well contain weak frames.
- *Fix.* Add a `WORST` table and a calibration rule, each pinned by tier-A tests.

**S5. The phase control flow.**
- **Calibration has no revision triggers and no re-run rule.**
  - *Problem.* The triggers (a gate failure, `‖off_c‖ < s` in more than 6 of 36 frames, a non-finite fraction) and the stop they cause are missing. The plan's "the retrodiction's repeats are the one exception" then forbids the re-run that design §7 implies.
  - *Fix.* Allow a re-run after a recorded stop: at a new commit, with MD-1, `T` and the discovery record untouched, and with a fresh authorization 3.
- **After a 160M stop.** After `BEHAVIOR_ABSENT_160M` or a discovery stop, the 70M battery should continue: calibration, lock, stage 1 and stage 2 for 70M only, with PC not appended to the stop. This path is not specified.
- **The S2 manifests cannot be frozen.** `confirmation-v1.json` cannot hold them or the arm order, because the freeze precedes the discovery. The 160M schedule (|T|, the W^h labels, the naive arms) and 70M's naive arms depend on it. Move both to the lock.
- **Failure classes for the new phases.** List the refusals, stops and incidents of `contract`, `retrodict` and `discover`: for example, a G0 failure during the discovery, and an MD-1 stop recorded as a completed result.

**S6. The freeze and the human check.**
- **Replacement frames go unchecked.**
  - *Problem.* The check covers "the candidate C". If it flags a frame, the replacements (75–79, 90, 91 and 94) enter C without having been checked.
  - *Fix.* The freeze refuses unless every selected frame has an explicit "keep".
- **Pin `FLAGGED` as a literal:** {73, 74, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 95, 96}. The "arguable" 74, 84 and 92 belong in it, since the design's replacement list skips them.
- **Reproducing 101's record for 37–60** needs `ri.PRODUCTION` and 101's `taken` sequence. State both.
- **A new obligation for the user.** The design says only that the check is "committed with the freeze"; the plan makes the user commit it. Confirm this with the user, and record who performs the check.

**S7. Tests.**
- **Tier B cannot reach the later phases.** Nothing makes a `TinyPlural` world pass MD-1, and the retrodiction rule names `L03.H04`. Add a non-production configuration (thresholds, frame counts, the expected retrodiction outcome) that production refuses, and one forced-stop world per stop label.
- **Tier C's guards miss the gradient pass.** 101's guards patch `pm.run_patched` and `pm.capture_prompt`, but `rt.grad_at_site` calls `run_with_hooks` directly and bypasses them. Guard it by token sequence too.
- **No literal arm table.** The plan lists the arms' names only, and "schedule order" is undefined. Pin a literal per-model table in tier A: name, prompt, site, position, edit, class, families and order.
- **Two tier-C checks to add:**
  - a REPLACE at `RESID_POST.L` lands and equals `RESID_PRE.(L+1)`;
  - GRAD runs after an inference-mode forward on the same model instance, the order production will use.

**S8. Inputs the plan must fix before any code.** The guards refuse everything except these inputs, so they must exist first.
- the two smoke-only texts, which design §3.3 says are "fixed in the plan". Choose them outside the template, with no number cue, so that no number-agreement prompt reaches 160M before `discover`;
- the four neutral prompts;
- both snapshots' file hashes (160M's `model.safetensors` is blob `bbaae5c0…`; the tokenizer files are the same blobs for both models);
- `RETRODICTION_EXPECTED` and 011's lock digest.

## NOTE

- **N1. Storage and runtime.**
  - At 160M the minimum capture set is 30 vectors of 768 floats: about 92 KB per run in float32, not 10 KB. Each
    plain run adds about 0.48 MB.
  - That is about 0.5 GB per 160M phase and 0.2 GB for 70M (101: 7,168 floats per run, 65 MB in all).
  - Correct the estimate; check RAM if measurements accumulate before `save_durably`.
  - Estimate the runtime of MD-1's ≈ 12k 160M passes and of the gradient passes.
- **N2. The head arms' numerics.** 101 added a float64 δ to the plain capture; 102 takes the READ run's float32 output. This removes the recomputation error, but the arms are not bitwise comparable with 101's. Record it as a deliberate deviation.
- **N3. Record the plan's deviations from the design:**
  - the freeze runs before the contract (design §10 lists the contract first);
  - the ledgers are per model, in 101's key format, instead of G7's `model|frame|word|id|arm`. That is fine if each ledger names its model and the launcher keys on `(model, key)`;
  - SITE and WPT edit `RESID_POST.L*`, which equals `RESID_PRE.(L*+1)` below the last layer;
  - "noun-mass change" against the design's non-noun probability change.
- **N4. Missing outputs and definitions:**
  - reported outputs: T's value-path share, Mahalanobis lengths, the natural ranges of `r`, 160M's calibration by D1
    and D2, and the Spearman of F(NEC-DX) against PT;
  - KL's direction, and whether it is saved for the report;
  - DX-FP's root-finding and G2; NAT/DORM for k > 1; the footprint's γ at other layers (computation 10 says `L*`);
  - the stratum arms' class; which qualifier failure makes PC NOT_EVALUABLE; whether position and direction run
    when M fails; when PT is NOT_REACHED; a tolerance for the gradient gap.
- **N5. Isolation.**
  - G7 should include 102's own retrodiction, discovery and calibration ledgers (design §9).
  - It should fail closed on a ledger key whose frame is in no source.
  - The 70M "spent" check must compare untagged keys, since 102's tags are not in 101's ledger. It should also cover the retrodiction and the 70M smoke.
  - Name the model specs each phase may load.
- **N6. The contract.**
  - Make the runner's phase the sole producer of `contract-v1.json`: the pytest file either calls the same code or is dropped.
  - Measure three things there, so the one-shot discovery is not the first place they run: the L0 patch identity
    on a neutral pair, a timed backward pass, and the G2 float32 floor at 160M. 101's 70M maximum was 3.3e-8 against
    a tolerance of 1e-4.
  - Add a tier-A static test: only the contract file names `PYTHIA_160M`, and its skip reads only
    `NEURAL_DECOMPILER_RUN_160M_CONTRACT`. The file is collected in tier A unmarked, or in tiers B and C marked, so its
    own skip is the only guard.
- **N7. User commits.** With one git identity, the checks prove "committed and unchanged", not "committed by the user", and the plan says so. Say it in design §13 as well, since the authorship mitigation is procedural. Optionally, use signed commits checked with `git verify-commit`, with a key the operator cannot use unprompted.
- **N8. Launchers.**
  - Class-level sealing runs twice when two GPT-NeoX bridges are loaded.
  - Key the allowed and done sets on `(model, key)`.
  - Fix the order of the models within each phase.
  - Extend the import ban to `run.py`.
  - Add an AST check that every `HeadWeights.from_model` call passes both layer and head.
- **N9. Injected loaders.** Production must refuse them. `validate`, or tier C, should run the real loaders and check D's 36 ids and their order, the split, the ledger digests and 011's lock digest.
- **N10. Authorization.** I found no statement that attributes to the user a decision the user did not make. Two clarifications:
  - The plan quotes the recommendation's words "Approve 102 revision 4", but the design still reads "proposed, not decided", and its revision-4 edits have not been re-reviewed. Say that §14 remains undecided, and that the plan assumes D12 is "later": a third model now would change the code.
  - The human expert review that the design recommends has not taken place.

## For the user, before implementation

These decisions change code:
- the granularity of voiding (S3);
- the calibration re-run rule (S5);
- continuing the 70M battery after a 160M stop (S5);
- who performs and commits the human check (S6);
- D12;
- the smoke and neutral texts (S8);
- whether to use signed commits (N7).

---

## Review 2: re-check of revision 2 (verbatim)

# Experiment 102 implementation plan, revision 2 — independent AI re-check

- **Reviewer:** Claude, an AI. Independent, skeptical, read-only. **This is an AI review, not human validation.**
- **Date:** 2026-10-15. Branch `c004-exp102-design`, HEAD `12eced1`.
- **Under review:** plan revision 2.
  - sha256 `e26207d9221382cc007d63c41d185ac1c0a7d00f3cafd33bc0503dbefd54a9df`.
- **Against:**
  - revision 1 (`b5bea0a`, sha256 `e0c82842…`, the digest review 1 recorded);
  - review 1 (verbatim in the plan-reviews file);
  - design revision 4 (`c97b866`, sha256 `3dfdfba0…c8cbb58d`);
  - the API map (sha256 `6452d354…c811f`);
  - 101's code.
- **Checked without a model** (shell and pure Python only; no forward pass, no network):
  - **Snapshots.** All ten snapshot files hash to the plan's prefixes. The draft's `TOKENIZER_SHA256` equals both `tokenizer.json` files.
  - **Tokenizer, on O6's inputs:**
    - both smoke texts have `p_c` 5;
    - `" red"` is 2502 and `" blue"` is 4797;
    - `" dotted"` and `" silent"` are single tokens;
    - the L0 pair is 8 tokens each, differing only at position 3.
  - **D split.** The D1/D2 split equals the API map's.
  - **Holm.** Thresholds by rank, from exact tails, are 25; 26/25; 26/26/25; 26/26/26/25.
  - **Pins.** The four added blobs are equal at `c97b866`, HEAD and the working tree. `rc.LOCK_DIGESTS["lock_011"]` is `769bfeac…`.
  - **Code read:**
    - the bridge's `_compute_per_head_result`, which sums `hook_result` after the hook (`attention.py:793–794`);
    - 101's `assert_phase_allowed` and its calibrate re-run rule (`run.py:479–481`);
    - `ri.candidate_status` and `freeze_payload` (`ri:778–890`).
- **Repository:** I changed nothing. I read the four untracked drafted files.

## Verdict: READY WITH CHANGES

No BLOCKER; four SHOULDs; twelve NOTEs.

**What improved.** Revision 2 is a substantial improvement:
- B1 is fixed cleanly.
- The one-shot discovery's rounds, the reads, `WORST`, voiding, the gate map and the freeze are now specified.
- Every factual input I could check is right.

**What remains.**
- The SHOULDs are paragraph-sized plan fixes, and none needs a design change.
- **R2-S1 and R2-S3 must be settled before tasks 5 and 10.** Under the plan's own scientific-path rule, no `src/` change is possible after the MD-1 record. Every path the discovery can take must therefore be coded and tested before the retrodiction.

## 1. Review-1 findings

| finding | status | revision-2 location |
|---|---|---|
| B1 | RESOLVED | § Each model's reads (l. 74–87); `LOCK_011_SHA256` (l. 125); tier A (l. 401) |
| S1 | RESOLVED as asked; but the all-leaves construction review 1 itself proposed cuts gradient paths (R2-S4) | § MD-1's execution (l. 204–224); computations 5, 9 |
| S2 | RESOLVED as asked; the rule's literal scope creates R2-S1 | l. 97–100, 283–291, 300–303 |
| S3 | PARTLY: per-arm capture set, O1 and the gate map are done; per-arm G5 (landing for HEAD-NEC/SUF and clamps, recomputation for -V) is still implicit | l. 226–236, 356–369 |
| S4 | RESOLVED | l. 348–355 |
| S5 | PARTLY: triggers, O3, manifests in the lock and failure classes are done; O2, a discover incident and a contract stop remain (R2-S1, R2-S2) | l. 278–299 |
| S6 | RESOLVED; O4 still awaits the user's confirmation | l. 128–129, 238–253 |
| S7 | RESOLVED for k = 1; k > 1 and edge-layer worlds are missing (R2-S3) | l. 307–344, 396–418 |
| S8 | RESOLVED (verified above) | l. 83, 114–136 |
| N1 | RESOLVED | l. 235–236, 421–427 |
| N2 | RESOLVED | l. 178–181, 438 |
| N3 | RESOLVED; more deviations to add (N-3) | l. 429–438 |
| N4 | PARTLY: "DX-FP's root" is claimed in § Changes but defined nowhere; `T`'s value-path share is undefined | l. 331, 376, 505 |
| N5 | RESOLVED | l. 254–258, 381–385 |
| N6 | RESOLVED; the G2 floor is only recorded (N-4) | l. 278–282, 416–418 |
| N7 | RESOLVED in the plan; design §13 is unchanged | l. 275–277, 449 |
| N8 | RESOLVED | l. 112–113, 387–394 |
| N9 | RESOLVED | l. 43–44, 264, 410 |
| N10 | RESOLVED | l. 12–23 |

## 2. New SHOULDs

### R2-S1. The scientific-path rule's scope contradicts the repeat rules and leaves dead ends

**Location.** l. 97–100; § Phases; O2 (l. 298–299, 443–444).

**The problem.** The rule reads "every dependent phase refuses to run if a scientific path changed since the record it depends on". Read literally against the "requires" column:
- `retrodict` depends on the contract record. Its defect and version-2 re-runs (l. 286–289) change `src/` by definition, so they are refused.
- `calibrate` depends on the discovery record, so O2's "re-run at a new commit" may change no scientific path.
  - A deterministic trigger then simply recurs: overshoot in more than 6 frames, or a gate failure caused by code.
  - The plan names no outcome for that case.
  - 101 said it outright: "a code fix is a new protocol version" (`run.py:481`).
- Other phases have no repeat rule:
  - a contract stop for review, though the contract exposes no outcome;
  - the freeze;
  - `report` (101: "may re-render").

Binding all of `src/` is 101's precedent (`ri.SCIENTIFIC_PATH_PREFIXES`) and is intended. In 102, however, it freezes the whole `src/` tree from the retrodiction to the report, across five user commits.

**Fix.** A per-phase binding table:
- **Before the MD-1 record nothing is bound.**
  - `freeze` and `contract` may re-run after a stop, an incident or a reviewed fix. The freeze is re-derived and must reproduce the committed file.
  - `retrodict` runs under its defect and revision rules.
- **The MD-1 record binds the code.**
  - `discover` requires no scientific change since the MD-1 record.
  - `discover` also requires that the contract ran at that code; otherwise the contract is re-run first.
- **`calibrate`**, one of two choices:
  - keep 101's rule, and name the terminal label, per model, for a trigger that a re-run cannot clear (the other model continues, as in O3); or
  - allow an explicit, reviewed calibration-code fix after a recorded stop. The fix touches neither `md1` nor the discovery's measurement path, and it re-binds the later phases to the new commit.
- **Later phases.** `lock`, `stage1` and `confirm` follow 101; `report` may re-render.
- **Say plainly** that this branch's `src/` is frozen from the retrodiction's commit until the report: no merge of main in that window.

### R2-S2. A 160M discover incident blocks the 70M battery

**Location.** l. 269, 292–295, O3.

**The problem.** `calibrate` requires "the discovery record committed (or a 160M stop recorded)". An incident produces neither, so `calibrate` cannot start. Yet 70M's battery (C004's tests) does not depend on 160M.

**Fix.**
- Extend O3 and `calibrate`'s precondition to a recorded discover incident (160M `NOT_INTERPRETABLE`).
- The lock then binds 70M only.
- Add a tier-B world for this path.

### R2-S3. The k > 1 and edge-layer schedules are unspecified, but must exist before the MD-1 record

**Location.** l. 307–344; tier B, l. 406–410.

**The problem.**
- The literal arm table is "(k = 1)". With 12 heads per layer, 160M may well return k = 2 or 3 (design §13).
- Under R2-S1, code that is missing at `discover` can never be added, so 160M would then be uninterpretable by construction.
- Design §5 defines ρ, P1, NAT/DORM, PS and PT for k = 1 only. The plan does not say:
  - whether the ladder, MD and GRAD arms run when k > 1;
  - what G2's realized-read targets are for k > 1;
  - what NEC-UP's mediation measure is for k > 1.

**Fix.**
- Add the k = 2 and k = 3 tables:
  - NAT/DORM are dropped;
  - the ladder, MD and GRAD arms either run without force or are dropped (choose one);
  - G2 checks `‖P_V(x′ − x) − P_V e‖` within 1e-4;
  - NEC-UP reports, for example, `⟨P_V(x′ − x_pl), −R⟩/s²` at `L*`;
  - W^h runs over the 12 − k other heads.
- Pin both tables in tier A.
- Add tier-B worlds:
  - k = 2;
  - `L* = n_layers − 1`: SITE is absent, WPT edits the final residual (say so), and no block follows for G3;
  - `L* = 0`: no NEC-UP;
  - a naive head equal to a head of `T`, or to another naive head (the tags).

### R2-S4. The attribution gradient is not attribution patching

**Location.** Computation 9, l. 183–189.

**The problem.**
- Every head's result at `p_t` is written as a *detached* leaf in one pass, and the bridge sums the hooked `hook_result` (`attention.py:793–794`).
- The gradient for an early head therefore omits every path through the later heads at `p_t`, which are now constants.
- What it measures is DLA plus the MLP paths, not the first-order total effect that design §4 names.
- Review 1's S1 suggestion has the same flaw.
- The 160M discovery runs once, so the published ranking could never be corrected.

**Fix.**
- Write `a + δ` at each site, with `δ = 0` and `requires_grad`, and differentiate with respect to the δs. This gives total derivatives in the same single backward pass.
- Test it against single-site passes on `TinyPlural`.

## 3. The arm table against design §6

- **Coverage.** Every §6 arm is present, with the design's class and families:
  - 10 verdict arms;
  - 19 qualifier arms, plus BREAD/BOFF for 70M;
  - every secondary arm, including both ABH-PT directions, WPT, the stratum and NEC-UP.
- **Prompts** match 101's `ArmSpec`: PC-SWAP-PL runs on the cue, PC-SWAP-REF on `ref`.
- **Counts.**
  - The fixed part is 117 runs for 70M (7 W^h heads) and 125 for 160M (11).
  - Up to 6 naive-head arms give 123 and 131. These are maxima at k = 1, reached only with three distinct naive heads outside `T`.
  - For 70M, TOP is probably `L03.H04`, which gives about 119–121.
  - Write "at most".

## 4. The specific questions

- **The freeze.**
  - Reproducing 37–60 is correct. Running `candidate_status` with `ri.PRODUCTION` and the running `taken` over candidates 1–60 in order is exactly 101's loop (`ri:881–887`). 61–96 come later, so they cannot change 37–60.
  - Say explicitly that `taken` continues through 61–96, and that `candidate_ids_025` is computed as in `freeze_payload`.
  - Pin 101's `confirmation-v1.json` digest as the reproduction target.
  - The explicit-keep rule and the `FLAGGED` literal are right.
- **The statistics.**
  - Every `WORST` sign matches §8.2–§8.3.
  - Voiding per arm (O1) is coherent: it leaves §8.3's ±∞ rule to weak frames.
  - The thresholds after dropping a family are right.
  - The serial-order rule is missing (N-2).
- **The scientific-path rule.** Yes, any unrelated `src/` change blocks every later phase. That is intended, following 101. The scope problems are in R2-S1.
- **The contract:** R2-S1 (it has no re-run rule) and N-4.
- **The 70M-only path:** R2-S2.
- **O1–O7** are honestly labelled and sensible. O2 needs R2-S1, and several choices are missing from the list (N-3).
- **User decisions:** N-11.

## 5. NOTEs

**N-1. The freeze has no margin.**
- There are 44 selectable candidates (24 + 20 unflagged) for 36 slots.
- The AI's eight firm flags on 37–60 leave exactly 36. The three "arguable" flags would leave 33, a `FreezeShortfall`.
- Tell the user before the human check. Ask the checker to cover all 44 in one pass, and settle the shortfall remedy in advance.

**N-2. The serial-order rule.** In 160M's serial order, a not-evaluable position counts as passed for gatekeeping only (design §8.2). State this in the gatekeeping bullet (l. 370) and pin it in tier A.

**N-3. Unlisted operator choices and deviations.**
- Two calibration triggers go beyond design §7's "the only ones":
  - more than 6 weak D frames, which is inert after step (a): drop it;
  - a gradient gap above 1e-3: make it a named gate.
- The trigger "a non-finite fraction *in a non-weak frame*" narrows the design's.
- The contract's 1e-2 stop.
- The contract's fifth prompt; the design says "the four neutral prompts only".
- Position and direction are tested whatever M shows.
- PT is `NOT_REACHED` unless R and I pass.
- The rule that de-duplicates naive heads.

**N-4. The contract.**
- Stop for review if the G2 float32 floor exceeds 1e-5 (a tenth of G2's tolerance).
- Define G5's "output along d̂_T" before d̂_T exists, for example as the max ‖Δ‖₂, which bounds any unit-axis projection.
- Its smoke uses the neutral prompts, not the smoke texts: design §3.3 allows 160M smoke only after the MD-1 commit.
- The neutral prompts are not `pm.Prompt`s. Name the raw-token sanctioned entry they need, and register the neutral prompts and the smoke frames as G7 sources, so their keys do not "fail closed".

**N-5. Gates in retrodict and discover.** Only "landing failure" is mapped.
- Say whether G2's target checks apply to BREAD/BOFF; they should, as incidents.
- Say whether MD-1's patches capture G3 sites.
- Run the read check only when MD-1 returns `T`.
- "144 runs" becomes 216 if the plain runs are re-run.

**N-6. Open definitions.**
- DX-FP's length: the smallest positive root of a quadratic in the length; if there is none, the arm is void.
- `T`'s value-path share.
- γ for `RESID_POST` edits: `γ_{L*+1}`, or `ln_final`'s at the last layer.
- KL "(`ref` or `two`)" should read "(ref or that cue's PL)" for the stratum arms.
- The nearest ranks when weak D frames make n < 36.
- Whether the DLA and attention medians exclude weak frames.
- G1 against 101 by `w_c_sha256`, since 101's lock stores only the digest.
- `{model}` in `ISO_TAG` is `ModelConfig.tag`.

**N-7. The 160M test guard.** It works by name, and `rt.P160.spec` bypasses it. Add a conftest runtime guard that refuses to load the 160M revision unless `NEURAL_DECOMPILER_RUN_160M_CONTRACT` is set.

**N-8. Interruption risk.**
- The discovery is about 13k passes (45–110 min), and a crash makes 160M `NOT_INTERPRETABLE` for good.
- Use keep-awake.
- Optionally, ask the user whether an interruption, with no outcome observed, may resume from the last durable frame.

**N-9. The integrity review.** Design §10's integrity-only review after `discover` is not mentioned.

**N-10. The drafted code.** See §6.

**N-11. User decisions.** Nothing blocks starting tasks 3–9.
- O1–O3, O5 and R2-S1's terminal-outcome rule all change code that must be final before the MD-1 record. Get the user's answer before the implementation review.
- O4 (the human check) is needed before the freeze; N-1 is for the user's planning.
- §14 remains formally undecided, as the plan says.

**N-12. Per-arm G5.** S3's per-arm G5 definitions belong in § The capture set.

## 6. The drafted code against revision 2 (real divergences only)

- **The smoke inputs.**
  - `rt.SMOKE_TEXTS` is `("Bob and Dee moved {cue} spare", "Cal and Eve held {cue} small")`, with `p_c` 4.
  - The plan's texts are Ross/Una and Seth/Ivy, with `p_c` 5.
  - `SMOKE_CUES` is missing.
- **The plan pin.** `rt.PLAN` still names revision 1 (`b5bea0a`).
- **Missing constants:**
  - `SNAPSHOT_SHA256`;
  - `LOCK_011_SHA256`;
  - `NEUTRAL_PROMPTS` and the L0 pair;
  - `RETRODICTION_EXPECTED` (`md1.retrodiction_passes` hard-codes 3 and `("L03.H04",)` as defaults);
  - D's 36 ids.
- **The AST test** lacks the check that `HeadWeights.from_model` is called with both layer and head.
- **These match:**
  - `FLAGGED` (16);
  - `TOKENIZER_SHA256`;
  - `holm_thresholds`;
  - the 24 pins;
  - `md1.THRESHOLDS` and the split;
  - the ISO tag and its projection off `𝟙` and `V`;
  - the geometry: the centred write axes, R̃_⊥ at length `s`, ρ and λ.

---

## Review 3: change check of revision 3 (verbatim)

# Experiment 102 plan revision 3 — independent AI change check

**Claude, an AI; read-only. An AI review, not human validation.** 2026-10-15.

**Scope.** Plan revision 3 (`a61d3ce`, sha256 `29df6dd4f92f951f…`) against:
- review 2;
- `git diff 12eced1 a61d3ce`;
- design revision 5 (`6f22c20`, sha256 `d67bd73191cae1c8…`).

**Verified without a model.**
- **The bridge.** Pythia's attention bridge, with `use_attn_result`, returns the summed hooked `hook_result`, with no
  detach (`attention.py:793–797`; `joint_qkv_position_embeddings_attention.py:221`).
- **101's precedents.** The calibrate re-run rule (`run.py:476–481`) and the G2-floor note (`ri:1821`).
- **The freeze.** A tokenizer-only re-run of `ri.candidate_status` over 1–60, then 61–112, with the running `taken` map
  and the 101-adjective and 101-text rules. All 52 new candidates are eligible (`p_c` 4–7).

**Repository.** I changed nothing. HEAD moved to `8ee9f57` during the check (the operator's tasks 5–8); the plan and the
design are unchanged since `a61d3ce`.

## Verdict: READY WITH CHANGES

No BLOCKER, two SHOULDs, nine NOTEs. Nothing blocks tasks 3–11. S-1 and S-2 change code that is frozen at the MD-1
record, so settle them before task 12.

## 1. Review-2 findings

| finding | status | rev-3 lines |
|---|---|---|
| R2-S1 | PARTLY: the terminal label is unwired; O2 and O8 conflict (S-2, N-c) | 100–116, 331–337, 516–528 |
| R2-S2 | RESOLVED; see N-f and N-h | 110, 295, 322–327, 471 |
| R2-S3 | PARTLY: design §5, §8.7 and §8.9 items are missing (S-1) | 385–396, 470–472 |
| R2-S4 | RESOLVED (correct; N-e) | 199–208, 472 |
| N-1, N-2, N-3 | RESOLVED | 271–276; 424–427; 508–513 |
| N-4 | RESOLVED; see N-d | 283–284, 304–311 |
| N-5 | RESOLVED; see N-g | 328–330 |
| N-6 | RESOLVED; see N-a and N-b | 209–214, 406–409, 432–437 |
| N-7, N-8, N-9, N-12 | RESOLVED | 480; 494–496; 323–325; 255–257 |
| N-10, N-11 | RESOLVED; see N-h | 555–559; 531–538 |

## 2. The questions asked

- **Binding table against the repeat rules and O8.** Sound for `discover`, `lock`, `stage1`, `confirm` and `report`.
  The rest is S-2 and N-c.
- **k = 2/3 rules against the design.**
  - `ρ_V` reduces to §5's `ρ` at k = 1, since `⟨P_V e, R⟩/s² = ⟨e, w_c⟩/Δr`.
  - NEC-UP's measure reduces the same way.
  - Off-read and ISO edits lie in `V^⊥`, because `V ⊂ 𝟙^⊥`.
  - The gaps are in S-1.
- **The δ-leaf gradient.** Correct.
  - Each site carries `a + δ`, with `a` computed from upstream. One `autograd.grad` call therefore gives the total
    derivative at `δ = 0`, with every later path live.
  - The committed `rt.grad_at_sites` matches: it clones the activation without detaching and adds `δ` out of place.
- **The contract's stops.** The `‖Δ‖₂` bound for G5 is valid. The rest is N-d.
- **DX-FP's quadratic.** The variance, `eps` and centring are right. The sign is wrong for NEC (N-a); the committed
  `footprint_length` already takes a sign.
- **The value-path share.** N-b.
- **The 70M-only path after a discover incident.** Coherent; see N-f.
- **Design revision 5.** The rules are consistent; on the texts, see N-i.

## 3. Findings

### SHOULD

**S-1. The k = 2/3 tables drop or omit design items** (l. 385–393).
- **Equal-length MD and GRAD arms.** Dropping them loses §8.9's `B^u` for MD and GRAD, which the design preregisters
  for every k.
  **Fix:** keep both arms as secondary arms.
- **PER_ITEM.** Its noun-level PS criterion (§8.7) needs `ε_noun`, and `ε_noun` needs the dropped ladder (§7).
  **Fix:** at k > 1, use the first two criteria and record the third as not tested.
- **Design §5's k > 1 rules are missing:** B's collinearity, the median of `‖P_V Δx̂_c‖`; and H's `_NEAR_REDUNDANT`,
  judged by the smallest principal cosine.
  **Fix:** add both. List the kept arms explicitly; "needs `ρ`" is ambiguous now that `ρ_V` exists.

**S-2. The O8 terminal stop is unwired, and O2 contradicts it** (l. 331–337, 519–528).
- **The label.** `CALIBRATION_STOPPED_<trigger>` is in no §8.6 table.
  **Fix:** make it a PRIMARY value, with the other components `NOT_REACHED`. Add a 160M verdict row and a deviation.
- **A 70M stop.** The plan does not say what the 160M verdict becomes.
  **Fix:** append `METHOD_POSITIVE_CONTROL_NOT_EVALUABLE` (a case §8.5 lacks). The lock then binds only the surviving
  model.
- **"No file for it".** Two things are unstated.
  **Fix:** say whether there is one calibration file or one per model, and give the exit code when one model stops and
  the other completes.
- **O2 against O8.** O2 permits a re-run after any stop or incident; O8 makes stops caused by a property of the model
  terminal; the table cites O8 alone.
  **Fix:** merge the two. Incidents follow 101's rule; code-caused stops need a reviewed fix. Say how the calibration
  ledger is reused.
- **The boundary O8 relies on.** The runner can check only `read_discovery.py`'s path: `rt` and `run.py` hold both the
  measurement path and the calibration code.
  **Fix:** pin the measurement functions by digest in the MD-1 record, or state that the review alone enforces the
  boundary.

### NOTE

- **N-a. DX-FP's sign** (l. 432–434).
  - For NEC, `x′ = x − t·u`, so the linear term is `−2t⟨Cx, u⟩`.
  - **Fix:** write the term with the signed edit direction, and take `F` from the READ run with the same frame and
    direction.
- **N-b. The value-path share** (l. 434–435). Pin:
  - the base run (e.g. `one`, `e = +Δx`, the `one` run's attention row);
  - the cue;
  - the treatment of weak frames;
  - the k > 1 form.
- **N-c. Binding-table wording** (l. 109, 114).
  - "The contract ran at that commit" can never hold literally, because the MD-1 record is committed after the
    contract.
    **Fix:** say "no scientific path changed since the contract's commit". A contract re-run needs authorization 0.
  - "Frozen from the retrodiction's commit" contradicts the defect and revision re-runs.
    **Fix:** "from the MD-1 record's protocol commit".
  - Re-running `freeze` and `contract` goes beyond design §4.4 and §10.
    **Fix:** list these re-runs under Deviations.
- **N-d. The contract's new stops** (l. 305–309).
  - The G2 floor has no defined quantity, site or unit. 101 notes the floor scales with `‖x‖` and bites at small `s`,
    neither of which is known before the discovery.
    **Fix:** measure the absolute error along unit directions at every `RESID_PRE`, record `‖x‖`, and report the floor
    at `L*` in calibration.
  - `rt.run_tokens` is in neither the sanctioned entries (l. 451–456) nor tier C's guards.
    **Fix:** add it to both, allow-listed to the neutral and smoke token sequences.
- **N-e. The δ-leaf check** (l. 472). The single-site comparison runs on `TinyPlural` only.
  **Fix:** add the same comparison in tier C, on 70M's spent D prompts.
- **N-f. The 70M-only path** (l. 295, 325–327).
  - After a discover incident, the plan does not name the record that stands in for the discovery record, who commits
    it, or the lock's binding of it.
  - A 160M stop does yield a committed discovery record, so the MD-1 fallback is needed only after an incident.
- **N-g. Gates in `retrodict` and `discover`** (l. 328–330). State two outcomes there: a G3 tolerance failure (an
  incident) and gate GG on the attribution passes (recorded only).
- **N-h. Stale text.**
  - `DESIGN = {path, 4, c97b866}` (l. 127); the tier-A read-back of §15 needs revision 5.
  - O3 (l. 521) omits the incident.
  - The heading of § Operator defaults (l. 516) still says "before the freeze".
- **N-i. The new texts 97–112** (AI judgment). Measured against the design's own flags:
  - **Noun readings:** 102 `hopeful` ("hopefuls") and 106 `tough` ("hired two toughs").
  - **Both:** 108 `elderly` ("the elderly"; "visited one another").
  - **Reciprocal:** 111 ("chased one another").
  - **Arguable:** 103 and 104, both "spent {cue}" (a money or duration reading).

  **Fix:** list these as AI flags for the human checker. The margin holds: 43 candidates remain for 36 slots.
