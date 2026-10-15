# Experiment 102 implementation plan: the reviews

Companion file of `2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md`. Every review here is an independent
AI review (a Claude agent, read-only), not a human validation.

| review | of | verdict | source sha256 |
|---|---|---|---|
| 1 (2026-10-15) | revision 1 (`b5bea0a`) | NOT READY: 1 BLOCKER, 8 SHOULDs, 10 NOTEs | `c76b43d6a2f03340861d96c6a44645f4bd64ac4309890a5db5eaadce2b5e7083` |

Revision 2 applies every finding (its § Changes).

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
