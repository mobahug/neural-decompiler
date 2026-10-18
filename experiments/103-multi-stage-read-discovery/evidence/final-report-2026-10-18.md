# Experiment 103: final report (2026-10-18)

**Status: closed.** Every phase ran once, under the user's authorization of 2026-10-17
(`evidence/authorization-2026-10-17.md`): the freeze, the contract, the retrodiction, the blind discovery, the lock, the
confirmation and the report.
- **The human linguistic check is the user's**, in four answers (`human-linguistic-check.json`).
- **Every review cited here is an AI review (Claude), not human validation.** No human expert has reviewed the design,
  the code or the result. That review is recommended before anything here is presented as a finding.
- **The rendered report is `report.md`.** Every score and the answer in it are recomputed from the saved contrast vectors
  (G0). This final report was written by the assistant (Claude).

Scope (every record carries it): "MD-2 v1; coordinated one/two noun-number agreement; one template; developed on
Pythia-70M/160M-deduped → Pythia-410M-deduped blind; joint head-output patching at the target position; the
read-discovery recipe, not the model's algorithm; no claim of composition between the heads".

## The question and its answer

**The question.** Does a fixed procedure, developed on Pythia-70M and -160M, find in a model it has never seen a compact
set of heads that carries the number cue's effect on fresh frames?
- **102's test:** MD-1, which looks for one consumption layer, did not transfer to 160M
  (`MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`).
- **What 102 suggested:** its post-closure diagnostic, exploratory, showed 160M reading the cue at several depths.
- **103's test:** MD-2 allows one compact read per consumption stage. It was frozen and committed (the MD-2 record,
  `c49984d`) before any 410M task prompt, and run once, blind, on 410M.

**The answer, in the preregistered labels** (`confirm-result.json`, `1a19d0c`):

| | label | what it answers |
|---|---|---|
| **410M** | **`MULTI_STAGE_READ_TRANSFERS`** | H1 and H2 positively, across depths: MD-2 found a read blind, and on fresh frames it carries the effect both ways, beats the same-layer control and beats the best single-layer set of equal size |
| H3 (160M) | `T160_MULTI_STAGE_READ_TRANSFERS` | 102's post hoc 160M chain, as MD-2 states it, holds prospectively on fresh frames |
| H4 (70M) | `T70_CARRIES` | the positive control holds, so no suffix applies |

The baseline family (no force):
- B-ATTN is beaten in every model;
- on 410M, B-DLA and B-TOP are `NOT_BEATS` (see "What it does not establish");
- on 70M and 160M, B-DLA and B-TOP coincide with T.

## The blind discovery (410M; `discovery-410m.json`, `759d4ef`)

- **Behavior and profile.** The behavior holds in 36 of 36 D frames. The cue-position residual profile `R_c` stays near 1
  through layer 7, then drops twice: at L7 (Δ 0.283) and at L17 (Δ 0.413). Between the two drops it declines
  gradually, from 0.705 to 0.580 over L8–L17, in steps below the 0.05 floor (the largest is 0.049, at L15). Smaller
  drops follow at L21–L23 (0.05–0.06).
- **Stages,** each with its heads (attention to the cue ≥ 0.1, ranked by D1 singleton recovery):
  - L17: {L17.H04}, singleton 0.489;
  - L7: {L07.H02 (0.140), L07.H10 (0.009)}. L07.H10 joined because L07.H02 alone covered 0.493 of Δ₇, just under the
    0.5 rule;
  - L23, L21 and L22: one head each.
- **The greedy path on D1:** {L17.H04} reaches 0.489, below 0.70. Adding L7 reaches **0.792**, then 0.830, 0.878 and
  0.927.
- **T₄₁₀ = {L07.H02, L07.H10, L17.H04}** (j* = 2; D2 0.807 ≥ 0.60). Eight of the ten robustness cells give the same
  set. The joint +0.1 cell adds L23.H13, and the coverage-0.3 cell needs a joint that was never measured.
- **MD-1 would have stopped.** Its rule needs a drop of 0.5 at one layer, and here the largest is 0.413. Its own 2-head
  prefix on L17 reaches only 0.488 on D1.
- **The run.** 17,856 runs in 1 h 12 min. G3 maximum 1.5e-6 (tolerance 1e-4); the L0 check is bitwise; G0 is
  recomputed bit for bit.

## The confirmation on C₃ (36 frames no model had run; `confirm-result.json`)

T's median `rec` (sufficiency `ins` / necessity `blk`), with frame-bootstrap 95 % intervals (seed 20261017, 10,000
resamples):

| model | T | precondition | rec [95 % CI] | ins | blk | frames rec ≥ 0.5 | R wins | B-1L wins |
|---|---|---|---|---|---|---|---|---|
| 410M | {L07.H02, L07.H10, L17.H04} | 36/36 | **0.850** [0.825, 0.863] | 0.945 | 0.755 | 36/36 | 36/36 | 36/36 |
| 160M | {L03.H01, L07.H07, L11.H00} | 36/36 | **0.853** [0.820, 0.872] | 0.948 | 0.770 | 36/36 | 36/36 | 36/36 |
| 70M | {L03.H04} | 36/36 | **0.869** [0.839, 0.895] | 0.893 | 0.835 | 36/36 | 36/36 | — |

Each win count of 36/36 has an exact one-sided sign-test p of 2⁻³⁶ and passes Holm in its family (decisive: R, and
B-1L for 160M and 410M; baseline: B-ATTN). On 410M, B-DLA (8/36) and B-TOP (9/36) do not pass (no force).

Context arms (median `rec`):

| arm | 410M | 160M | 70M |
|---|---|---|---|
| T | 0.850 | 0.853 | 0.869 |
| all heads of T's layers | 0.847 | 0.891 | 0.883 |
| B-1L (best single layer, size of T) | 0.475 | 0.417 | — |
| leave one stage out | without L7 0.473; without L17 0.350 | without L3 0.407; without L7 0.534; without L11 0.729 | — |
| B-DLA / B-TOP | 0.778 / 0.771 | = T | = T |
| B-ATTN | 0.083 | 0.141 | 0.132 |
| R (per-frame median of the 10 sets) | −0.001 | 0.012 | −0.000 |

Predictions (no force) against what was measured:
- **H3** predicted rec 0.81, ins 0.92 and blk 0.70; it measured 0.853, 0.948 and 0.770.
- **H4** predicted rec 0.83, ins 0.86, blk 0.80 and a minimum of 0.75; it measured 0.869, 0.893 and 0.835, but its
  **minimum was 0.611, below the predicted 0.75**.

## What this establishes, kept apart (correlation, prediction, localization, causality)

- **Correlation.** The heads are called "reads" because they attend from the target to the cue. That is correlational
  evidence of reading, with no position test.
- **Prediction.**
  - A procedure frozen before 410M ran any task prompt chose its heads from its own runs on D alone (102's 36 discovery frames, which 410M had never run).
  - On 36 fresh frames, those heads carried a median 0.85 of the one→two shift, and at least 0.698 in every frame.
  - This is a prospective, blind prediction of where the effect lives, made by the recipe.
- **Localization.**
  - On 410M, three heads at two depths carry as much as all 32 heads of their two layers (0.850 against 0.847; median
    per-frame difference −0.0003).
  - Both depths contribute: either stage alone falls to 0.35–0.47.
  - The best same-size set from one layer reaches 0.475.
- **Causality, within the measure.**
  - These are interventions: joint head-output patching at the target position, in both directions.
  - Installing the `two` run's outputs of T into the `one` run gives a median 0.945 of the shift (sufficiency). Replacing
    them with the `one` run's removes a median 0.755 of it (necessity).
  - This is causal evidence that these heads' outputs at the target position carry most of the cue's effect on the noun
    contrast, for this template and measure.
  - It is **not** a claim about the model's algorithm, nor about how the heads compose (none is tested).

## What it does not establish (the AI integrity review's adversarial reading, `evidence/confirm-2026-10-18/integrity-review.md`)

- **410M's same-layer control is weak.**
  - Outside T, only three heads of L7 and L17 attend to the cue (≥ 0.1), so all ten "random" sets are the same set,
    {L07.H09, L07.H13, L17.H00}, whose effect is about 0.
  - `BEATS_RANDOM_SAME_LAYER` therefore says that T, not every cue-attending head of its layers, carries the effect. It
    is not a random-sample control.
  - 70M's R is in effect one set too, and H4 does not use it. Only 160M's R is random at two of its three layers.
- **MD-2's set is not shown to beat simple rankings.**
  - On 410M, the DLA ranking's top three (0.778) and the singleton ranking's top three (0.771) share T's two main heads,
    L07.H02 and L17.H04. T exceeds them by more than 0.10 in only 8 and 9 of 36 frames (no force).
  - T's third head, L07.H10 (D1 singleton 0.009), is marginal.
  - The finding is best stated as "two cue-attending heads at two depths, L17.H04 and L07.H02, plus a marginal third".
  - What MD-2 adds over a ranking is its stopping rule and its stage structure, which made it find a read where MD-1
    stopped. It is not shown to choose a better set than the DLA ranking here: T is higher by a median 0.065 per frame, but by
    more than 0.10 in only 8 of 36 frames.
- **`BEATS_1L` is not composition.** B-1L contains L17.H04, so the label shows that L7's heads add more than 0.10 over the
  best single-layer triple. It does not show that the stages compose.
- **H3 replicates a post hoc finding.** MD-2 was written after 160M's data, so H3 is a prospective replication on fresh
  frames, not a blind discovery.
- **Generality:**
  - one template and one behavior (coordinated one/two noun-number agreement);
  - one model family (Pythia-deduped, 70M to 410M);
  - one blind transfer.
- **C₃ and D differ in their verbs.** The user's strict reciprocal rule left only verbs with mostly inanimate objects in
  C₃; 3 of its 33 verbs are D's (design §9).
- **The reviews are AI reviews.** Every review here is an AI review.

## Integrity

- **Design.** Revision 5 (`5a313d9`, with errata `4177a69`). It had two AI design reviews, two AI implementation reviews
  and a focused AI verification of `9c18253`, all verbatim in the specs folder. Their findings were addressed before any
  phase ran: fixed, or deferred with stated reasons (N-1(b), N-12, N-15; S-6 was operational).
- **A gate before the run.** A pinned-70M rehearsal reproduced the discovery code's rounds 0 and 1 against 102's
  archive, 2,736 contrasts bit for bit.
- **Each phase:**
  - it ran once through the guarded launcher (write and model allow-lists, and O_EXCL sentinels for the model phases and
    the freeze);
  - its ledgers were on disk before its runs, with exact-once accounting;
  - its records were written before the state;
  - an independent AI integrity review recomputed every record before its commit (the evidence folders).
- **The retrodiction** reproduced 102's committed numbers within 1e-9 for every re-measured patch, and in fact exactly.
- **The confirmation.** Its scores were recomputed twice: by the runner and by an independent implementation of §6.
- **No deviation** from the design occurred in any phase.
- **Errata to two AI integrity reviews** (their texts are kept verbatim):
  - the discovery review's "Nine cells give T" should read eight (joint +0.1 adds L23.H13; coverage 0.3 is
    unmeasured), and its L7 coverage 0.4924 should read 0.4926;
  - the confirmation review's "≥ 0.70 in every frame" should read "at least 0.698".
- **One operational step:** to give the discovery disk headroom, the assistant deleted about 4 GB of its own regenerable
  scratch workspaces from earlier reviews. Every review text was kept, and no repository file was touched.

## Records (branch `c004-exp102-design`, local commits; the user pushes)

| record | commit |
|---|---|
| design revisions 1–5 and their AI reviews | `2e1a9bb` … `5a313d9`, `4177a69` |
| human linguistic check | `48c9593` |
| C₃ (`confirmation-103.json`) | `13252e5` |
| 410M contract | `0b279e8` |
| MD-2 record and retrodiction attempt | `c49984d` |
| 410M discovery | `759d4ef` |
| preregistration lock | `ebcae3d` |
| confirmation result | `1a19d0c` |
| `report.md` and this report | the commit after `1a19d0c` |

## What follows (proposals; the user decides)

These are not designed or run; any of them needs its own justified hypothesis, design and authorization.
- **A human expert review** of this result before it is presented.
- **A stronger specificity test** of MD-2's sets against controls that are not forced: attention-matched heads from other
  layers, or random sets of equal size from all layers.
- **A test of selection value.** Does MD-2's stage structure predict better than a DLA or singleton ranking of the same
  size, on a model where they disagree?
- **Generality.** Other templates or behaviors on the same three models, or a fourth, larger Pythia model.
- **Claims.** Whether and how to register a claim from 102–103 (C004's draft is pending the user's decisions) is the
  user's call.
