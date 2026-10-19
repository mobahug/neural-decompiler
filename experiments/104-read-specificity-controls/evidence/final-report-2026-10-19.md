# Experiment 104: final report (2026-10-19)

**Status: closed.** Every phase ran once, under the user's authorization of 2026-10-18
(`evidence/authorization-2026-10-18.md`): the freeze, the reproduction gate, the lock, the confirmation and the report.
- **The human linguistic check is the user's**, in two of the user's four answers (the 2026-10-18 check and the fourth
  answer; `human-linguistic-check.json`).
- **Every review cited here is an AI review (Claude), not human validation.** No human expert has reviewed the design,
  the code or the result. That review is recommended before anything here is presented as a finding.
- **The rendered report is `report.md`.** Every score and the answer in it are recomputed from the saved contrast vectors
  (G0). This final report was written by the assistant (Claude).

Scope (every record carries it): "104 v2; the reads MD-2 v1 locked in 103 (no new discovery); coordinated one/two
noun-number agreement; one template; Pythia-70M/160M/410M-deduped; joint head-output patching at the target position;
specificity of each read as a set against random, cue-attending and best-ranked other heads, each head's necessity
within its read, and selection against DLA and singleton rankings; not the model's algorithm; no claim of composition
between the heads".

## The question and its answer

**The question.** 103 found, blind, a read in Pythia-410M with MD-2: T₄₁₀ = {L07.H02, L07.H10, L17.H04}. On 36 fresh
frames it carried a median 0.85 of the cue's effect. 103's final report left three questions open:
- **Q1:** was T specific, given that 103's control was one forced set?
- **Q2:** is T's marginal third head, L07.H10, needed?
- **Q3:** does MD-2 select better heads than a DLA or singleton ranking?

104 tested 103's frozen reads, unchanged, on 36 further frames that no model had run (C₄). The tests were preregistered
in design revision 4 and the lock.

**The answer, in the preregistered labels** (`confirm-result.json`, `ab10ec0`):

| | specificity | members | selection |
|---|---|---|---|
| **410M** | **`READ_SET_SPECIFIC`** | L07.H02 `NEEDED`, **L07.H10 `NOT_SHOWN_NEEDED`**, L17.H04 `NEEDED` | B-DLA **`NOT_BEATS`**, B-TOP **`NOT_BEATS`** |
| 160M | `T160_READ_SET_SPECIFIC` | L03.H01, L07.H07 and L11.H00 all `NEEDED` | `COINCIDES`, `COINCIDES` |
| 70M | `T70_READ_SET_SPECIFIC` | `NONE` (one head) | `COINCIDES`, `COINCIDES` |

70M's positive control carries, so no suffix applies. There were no incidents.

**103's three questions, answered within scope:**
- **Q1 (the control): answered.**
  - T₄₁₀ beats, by more than 0.10 in each of the 36 frames:
    - 100 random triples drawn from all 381 other heads;
    - 50 triples of cue-attending heads outside T's layers;
    - the best-ranked other triples by D1 singleton and by DLA.
  - No such set reaches 0.25 in any frame; T's lowest frame is 0.750.
  - So 103's forced same-layer control is replaced by unforced ones: the effect is concentrated in T relative to
    disjoint head sets.
  - **Still open:** specificity against nearby sets that share T's heads (Q2 and Q3 cover these), against MLPs or the
    residual stream, and against a disjoint set searched for on fresh data.
- **Q2 (the marginal head): not resolved at the preregistered margin.**
  - L07.H10 is `NOT_SHOWN_NEEDED`: T beats T − {L07.H10} by more than 0.10 in only 18 of 36 frames.
  - Removing it lowers `rec` in all 36 frames (the margin-0 count, reported with no force), by a median 0.099.
  - So its contribution is consistent and about the size of the margin. It is neither shown needed nor shown
    unnecessary.
  - L07.H02 and L17.H04 are each needed: removing them costs a median 0.30 and 0.51.
- **Q3 (selection): not shown, as predicted.** MD-2's set does not beat either ranking at the preregistered margin
  (`NOT_BEATS`); per design §6, a simple ranking does about as well.
  - T exceeds B-DLA and B-TOP by more than 0.10 in only 10 and 11 of 36 frames.
  - Both rankings' triples share T's two main heads. They differ from T only in a late head (L23.H13 or L22.H11)
    instead of L07.H10, and they come within a median of about 0.06 of T per frame (0.057 and 0.063).
  - On 160M and 70M, MD-2's sets are exactly the rankings' sets.

**What this means for the question behind 102–104** (does a fixed read-discovery procedure, developed on small models,
find a compact, specific read in a model it has never seen?):
- **Within this scope, and in one blind transfer (410M), yes.**
  - A procedure frozen before 410M ran any task prompt found three of 384 heads.
  - On two disjoint sets of fresh frames, they carry about 85 % of the cue's effect on the noun contrast.
  - As a set they are specific against disjoint head sets of every kind tested, and two of the three are each `NEEDED`
    within the set.
  - The hardest of those tests, N-BEST, is a weak one here (see "What it does not establish").
- **The procedure is not shown to choose better heads than ranking heads by their D1 effect.**
  - What MD-2 added in 103 is its stage structure and stopping rule. In 410M they made it find a read where MD-1's rule
    would have stopped (103's discovery record).
  - On 160M, where MD-1 stopped (102), MD-2's read was found after 160M's data had shaped MD-2.
  - 104 does not test that part.

## The confirmation on C₄ (36 frames no model had run)

T's median `rec` (sufficiency `ins` / necessity `blk`), with frame-bootstrap 95 % intervals (seed 20261017, 10,000
resamples):

| model | T | precondition | rec [95 % CI] | ins [95 % CI] | blk [95 % CI] | min rec | frames rec ≥ 0.5 |
|---|---|---|---|---|---|---|---|
| 410M | {L07.H02, L07.H10, L17.H04} | 36/36 | **0.858** [0.842, 0.873] | 0.950 [0.917, 0.974] | 0.791 [0.749, 0.826] | 0.750 | 36/36 |
| 160M | {L03.H01, L07.H07, L11.H00} | 36/36 | **0.854** [0.832, 0.871] | 0.953 [0.931, 0.970] | 0.779 [0.704, 0.812] | 0.762 | 36/36 |
| 70M | {L03.H04} | 36/36 | **0.861** [0.845, 0.883] | 0.883 [0.874, 0.915] | 0.829 [0.794, 0.859] | 0.788 | 36/36 |

**The specificity family** (each null's per-frame value; wins at the 0.10 margin; Holm m = 3 needs 26, 26 and 25):

| model | N-ALL: per-frame 95th, median (max) | N-CUE: per-frame 95th, median (max) | N-BEST: per-frame max of two sets, median (max) | wins (each null) | median T − null |
|---|---|---|---|---|---|
| 410M | 0.003 (0.006) | 0.047 (0.072) | 0.134 (0.243) | 36, 36, 36 | 0.855, 0.813, 0.729 |
| 160M | 0.014 (0.031) | 0.063 (0.096) | 0.095 (0.158) | 36, 36, 36 | 0.840, 0.791, 0.751 |
| 70M | 0.029 (0.078) | 0.109 (0.253) | 0.109 (0.253) | 36, 36, 36 | 0.834, 0.757, 0.757 |

- Each 36/36 has an exact one-sided p of 2⁻³⁶ and passes Holm.
- T exceeds every individual null draw in every frame, in every model. The smallest per-frame gap between T and N-BEST
  is 0.507 (410M), 0.610 (160M) and 0.612 (70M).
- For 70M, N-CUE's pool is enumerated (18 single heads) and includes N-BEST's head, L05.H07. N-CUE's per-frame value is
  then its maximum, never below N-BEST's, so beating N-CUE implies beating N-BEST (design §4: row 6 cannot occur).

**The member family** (T − {h}; wins at the 0.10 margin; Holm m = 3):

| model | head h | rec(T − {h}) [95 % CI] | wins | median T − (T − {h}) | outcome | margin-0 count (no force) |
|---|---|---|---|---|---|---|
| 410M | L07.H02 | 0.535 [0.508, 0.565] | 35/36 | 0.301 | `NEEDED` | 36/36 |
| 410M | L07.H10 | 0.756 [0.726, 0.796] | 18/36 | 0.099 | `NOT_SHOWN_NEEDED` | 36/36 |
| 410M | L17.H04 | 0.342 [0.298, 0.405] | 36/36 | 0.506 | `NEEDED` | 36/36 |
| 160M | L03.H01 | 0.447 [0.412, 0.458] | 36/36 | 0.410 | `NEEDED` | 36/36 |
| 160M | L07.H07 | 0.501 [0.469, 0.539] | 36/36 | 0.349 | `NEEDED` | 36/36 |
| 160M | L11.H00 | 0.717 [0.695, 0.745] | 33/36 | 0.133 | `NEEDED` | 36/36 |

**The selection family, 410M** (wins at the 0.10 margin; Holm m = 2):

| set | heads | rec [95 % CI] | wins | median T − set | outcome |
|---|---|---|---|---|---|
| B-DLA | L07.H02, L17.H04, L23.H13 | 0.799 [0.759, 0.836] | 10/36 | 0.057 | `NOT_BEATS` |
| B-TOP | L07.H02, L17.H04, L22.H11 | 0.791 [0.761, 0.826] | 11/36 | 0.063 | `NOT_BEATS` |

**Descriptive arms** (median `rec`, no force):

| arm | 410M | 160M | 70M |
|---|---|---|---|
| T | 0.858 | 0.854 | 0.861 |
| all heads of T's layers | 0.851 (32 heads) | 0.901 (36) | 0.911 (8) |
| GREEDY+1 (the next head on 103's greedy path) | 0.902 | 0.920 | 0.948 |
| U-OUT (every head not in T, at once) | 0.225 (381 heads) | 0.171 (141) | 0.175 (47) |
| U-CUE (every cue-attending head outside T's layers, at once) | 0.216 (97) | 0.107 | 0.112 |
| B-ATTN (103's attention baseline) | 0.082 | 0.140 | 0.109 |

- In every model, all other heads patched at once recover a median of less than a quarter of the shift (above 0.25 in
  14, 2 and 6 of 36 frames; at most 0.38, in 410M). With T's outputs left in place, other heads' outputs at the target
  position carry little of the cue's effect.
- T is not complete. Adding the next head raises `rec` to 0.90–0.95. In 160M and 70M, T's own layers carry about 0.05
  more than T.

**Predictions (design §2 and §7, no force) against what was measured:**
- **T's median `rec`:** predicted 0.85 / 0.85 / 0.87; measured 0.858 / 0.854 / 0.861.
- **N-ALL's per-frame 95th percentile:** predicted near the proxies (0.002 / 0.011 / 0.013), "up to about 2×".
  - Measured 0.003 / 0.014 / 0.029 at the median frame (1.6×, 1.3×, 2.3×), and 0.006 / 0.031 / 0.078 at the maximum
    (3.1×, 2.8×, 6×).
  - **The 2× bound is missed at the median frame in 70M, and in individual frames in every model** (10, 10 and 21 of 36
    frames).
  - Against the lock's unrounded 410M proxy (0.0015), 410M's median frame is 2.1× and 19 frames exceed 2×.
  - N-CUE exceeds 2× in one 70M frame.
  - None of this has force.
- **N-CUE:** predicted 0.051 / 0.073 / 0.119; measured 0.047 / 0.063 / 0.109.
- **N-BEST:** predicted from the proxies 0.150 and 0.148 (410M), 0.098 (160M) and 0.119 (70M). Measured 0.099 and 0.134,
  0.095, and 0.109. All four N-BEST sets measured below their proxies.
- **Members:** these numbers come from 103's C₃ values, not from the lock's additive proxies.
  - 410M predicted T − L17.H04 ≈ 0.35 and measured 0.342; T − L07.H02 ≈ 0.48–0.50, measured 0.535 (above the predicted
    range; `NEEDED` as predicted).
  - T − L07.H10 was predicted uncertain at about 0.73–0.77. It measured 0.756 and came out `NOT_SHOWN_NEEDED`.
  - 160M predicted L03.H01 and L07.H07 `NEEDED`, and both were. L11.H00 was predicted uncertain (a difference of about
    0.12). It measured 0.133 and came out `NEEDED`, with 33/36 wins.
- **Selection:** predicted 410M `NOT_BEATS` for both rankings, and 160M and 70M `COINCIDES`. All held. SEL-410, one of
  design §1's three genuinely uncertain answers (with M-410 and M-160), resolved as expected.
- **§7's power statement held.** No null draw reached 0.40 in any frame, and N-BEST stayed under 0.3.

## What this establishes, kept apart (correlation, prediction, localization, causality)

- **Correlation.** The heads are called "reads" because they attend from the target to the cue: previous-token attention,
  since p_t = p_c + 1. That is correlational evidence of reading, with no position test.
- **Prediction.**
  - 103's reads were fixed by 103's records (bound by sha256) before any C₄ prompt ran.
  - The design's predictions were committed (`70e7642`) before the confirmation; the lock binds the sets, the null
    draws, the thresholds and the proxies.
  - On 36 fresh frames, the reads' medians matched the predictions to within 0.01, and every prediction with a stated
    direction held.
  - The two tests stated as uncertain resolved one each way: L07.H10 was not shown needed, and L11.H00 was needed.
  - N-ALL's level exceeded its stated range at the median frame in 70M and in individual frames in every model, which
    has no force.
  - This is a second prospective test of 103's finding on fresh frames (after 103's C₃), by the same pipeline and
    template, with frozen reads. It is not an independent replication.
- **Localization.**
  - In 410M, three of 384 heads carry as much as all 32 heads of their two layers (0.858 against 0.851).
  - No disjoint triple tested comes within 0.5 of T in any frame.
  - All 381 other heads together carry a median 0.225.
  - Two of the three heads are each `NEEDED` within the set. The third adds a consistent, margin-sized amount.
- **Causality, within the measure.**
  - These are interventions: joint head-output patching at the target position, in both directions.
  - Installing the `two` run's outputs of T into the `one` run gives a median 0.950 of the shift (sufficiency).
    Replacing them with the `one` run's removes a median 0.791 of it (necessity).
  - This is causal evidence, as total effects, that these heads' outputs at the target position carry most of the
    cue's effect on the noun contrast, for this template and measure.
  - It is **not** a claim about the model's algorithm, about paths, or about how the heads compose (none is tested).

## What it does not establish (the AI integrity review's adversarial reading, `evidence/confirm-2026-10-19/integrity-review.md`)

- **"Set-specific" means concentrated in T relative to disjoint head sets.**
  - As design §7 said beforehand, the random and cue-attending nulls were nearly implied by `CARRIES`. Their passes
    carry little information.
  - The claim rests on N-BEST, which is a weak test here. T contains the top two heads of both rankings, so N-BEST is
    drawn from ranks about 3–6, whose effects are small. N-BEST was also chosen on D1, not on fresh data.
  - U-OUT's 0.225 suggests that no disjoint set would come close. Joint patching is not monotone, so this is not a
    strict bound.
- **104 does not tell T apart from nearby alternatives.** The tests that do are members and selection, and they gave a
  mixed answer:
  - L07.H10 is not shown needed;
  - the rankings' triples, which share T's two main heads, come within a median 0.06.
- **L07.H10's status.** `NOT_SHOWN_NEEDED` means "not shown to exceed 0.10". It does not mean "unnecessary".
  - The review's post hoc counts (21 wins at a 0.08 margin, 30 at 0.05), and the bootstrap interval of the median
    difference under the design's rule ([0.071, 0.129], seed 20261017), are descriptive, with no force. They must not be cited as showing that the head is needed; that
    would need a new preregistration on fresh frames.
  - Its contribution inside T (about 0.10) is about ten times its D1 singleton (0.009). This hints at non-additivity, but
    joint patching does not test composition.
- **MD-2 is not shown to select better than the rankings.**
  - T is above B-DLA and B-TOP in 30 and 31 of 36 frames at margin 0 (post hoc, no force).
  - Descriptively, the rankings' triples measured slightly below T. `NOT_BEATS` does not mean they are equal, and these
    counts do not show that MD-2 selects better.
  - Across the three models, no advantage of MD-2 over the cheap rankings is shown (410M `NOT_BEATS`; 160M and 70M
    `COINCIDES`). Descriptively, the 410M difference is small (a median of about 0.06).
  - MD-2's stage logic and stopping rule are untested by 104.
- **T is neither complete nor unique.** Adding heads raises `rec` (GREEDY+1 0.90–0.95). In the smaller models, T's
  layers carry more than T. About 21 % of the shift survives blocking T in 410M.
- **Not tested:**
  - specificity against MLPs or the residual stream;
  - other positions;
  - whether the heads read the cue position (no position test);
  - composition between the heads;
  - whether heads outside T have a causal role elsewhere. No label says they have none.
- **Generality:**
  - one template and one behavior (coordinated one/two noun-number agreement);
  - one model family (Pythia-deduped, 70M to 410M);
  - one blind transfer (410M). T₁₆₀ is a post hoc read (103's H3), now tested prospectively a second time.
  - C₄'s verbs, like C₃'s, are concrete verbs with inanimate plural objects, chosen under the user's strict reciprocal
    rule. D's verbs differ.
- **The measure.** `rec` exceeds 1 in a few frames (T reaches 1.04 in 160M); the medians are robust to this. The closest
  frame to the weak threshold is −1.35 nats (70M); no frame was weak.
- **The reviews are AI reviews.** Every review here is an AI review.

## Integrity

- **The design.** Revision 4 (`70e7642`).
  - It had an AI design review of revision 1 and an AI re-check of revision 2.
  - The implementation had an AI review of `a8a0944` and an AI re-check of `41f39e7`.
  - All are verbatim in the specs folder, with what was done about each finding.
  - The user decided:
    - the follow-up ("Strong controls on 410M");
    - the separate selection verdict;
    - the linguistic check, in two of the user's four answers (the 2026-10-18 check and the fourth answer): seven flags,
      and spare 188 withdrawn.
- **The reproduction gate,** on spent D only (444 runs), passed bit for bit before anything ran on C₄:
  - the plain contrasts and T's head results equal 102's and 103's archives exactly;
  - T's recovery equals 103's committed per-frame values exactly (largest difference 0.0 in all three models).
- **Each phase:**
  - it ran once through the guarded launcher (write and model allow-lists, and O_EXCL sentinels for the freeze and the
    model phases);
  - its ledgers were on disk before its runs, with exact-once accounting (confirm: 4,392 + 12,384 + 11,880 runs, each
    exactly once);
  - its records were written before the state;
  - an independent AI integrity review recomputed every record before its commit (the evidence folders).
- **The confirmation's scores** were recomputed twice: by the runner (G0) and by an independent implementation of
  §5–§6. Every label, count, exact p and Holm decision matched; floats agreed to within 5.5e-16.
- **No phase deviated from design revision 4.**
- **One process lapse.** The re-check's recommended runner fixes (`2a09a3d`) and the check file's wording fixes were
  committed and used by the freeze before an independent review had seen them. The freeze's integrity review then
  covered both and found no blocking defect. Of its 8 non-blocking notes, note 1 is a gap in one of those unreviewed
  fixes (R1, the re-run route after an environment mismatch). Since then, no runner change has run before review, and none was made after the
  freeze.
- **Not applied, with reasons recorded in each review's footer:**
  - the freeze review's note 1, a hardening of the re-run route after an environment mismatch (never taken: the gate
    passed on its first attempt);
  - its notes 2–5, 7 and 8, and the reproduction review's notes 2–4 (left for the next runner);
  - the lock review's N1–N3 (N3: design §10's "about 8 %" holds per drawn head; per 3-head set it is 21 %);
  - the confirm review's run-id note.
- **Erratum to an AI integrity review** (its text is kept verbatim): the confirm review's "rec ≥ 0.75 in every frame"
  should read "at least 0.74997 (0.750)".
- **The git-ignored outputs** (the saved contrasts and the state) were copied outside the repository, to
  `myprojects/neural-decompiler-backups/experiment-104/`.
  - The full digests are in `confirm-result.json` and `reproduction.json`.
  - The confirm commit message gives the state's digest in full and the `.pt` files' digests by prefix.

## Records (branch `c004-exp102-design`, local commits; the user pushes)

| record | commit |
|---|---|
| the user's authorization | `517cc54` |
| design revisions 1–4 and their AI reviews | `eb7d30c`, `d359671`, `5d2bbd6`, `3d79616`, `70e7642` |
| the runner, the launcher and the tests; the implementation fixes | `2dd1140`, `a8a0944`, `41f39e7`, `2a09a3d` |
| the human linguistic check | `591f194` |
| C₄ (`confirmation-104.json`) | `daebe73` |
| the reproduction gate | `093a841` |
| the preregistration lock | `d73568f` |
| the confirmation result | `ab10ec0` |
| `report.md` and this report | the commit after `ab10ec0` |

## What follows (proposals; the user decides)

None of these has been designed or run. Each needs its own justified hypothesis, design and authorization.
- **A human expert review** of 102–104 before anything is presented.
- **Q2, properly.** A preregistered test of L07.H10 on fresh frames, with a margin chosen in advance for a head whose
  expected contribution is about 0.10, or an equivalence test.
- **Selection value.** Does MD-2's stage structure find better reads than a ranking where the two disagree, for example
  where the top-ranked heads sit in one layer? 104's models are not such a case.
- **Specificity beyond heads:**
  - MLPs and the residual stream at the target position;
  - a position test of the "read" (attention from the target to the cue);
  - a disjoint set searched for on fresh data.
- **Generality.** Other templates or behaviors on the same three models, or a larger Pythia model. A larger model needs
  a download, which needs the user's approval.
- **Claims.** Whether and how to register a claim from 102–104 is the user's call. C004's draft is pending the user's
  decisions, and C002 and C003 are unchanged.
