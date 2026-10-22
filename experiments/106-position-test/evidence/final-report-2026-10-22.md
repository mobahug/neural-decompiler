# Experiment 106: final report (2026-10-22)

**Status: closed.** Every phase ran once under the user's authorization of 2026-10-21
(`evidence/authorization-2026-10-21.md`): the freeze, the reproduction gate, the exploration, the lock, the confirmation
and the report.
- **The linguistic check had two layers.**
  - Before the freeze, independent AI agents checked the candidate rows. This was a recorded deviation from the
    authorization's "the user does the human linguistic check" (`evidence/linguistic-check-deviation-2026-10-21.md`).
  - Before the lock, the user answered "Keep all 36" for the 36 frozen C₆ rows (`user-check.json`, `398c021`).
    - They answered a restatement in the chat, in which rules 3, 4 and 5 were worded more narrowly and each row was
      listed only in its distance-2 form with "two".
    - The committed sheet, with both forms, had been sent earlier as a file; whether the user opened it is not recorded.
    - The record's `deviation` field states every difference.
  - So every C₆ label below carries the qualifier "C₆ checked by the user, from the rows the AI check kept (AI flags
    excluded rows; AI notes advisory)". The records' qualifier string does not name the deviation; this report adds it
    (the lock review's N3, the confirmation review's N4).
- **Every review cited here is an AI review (Claude), not human validation.** No human expert has reviewed the design,
  the code or the result. That review is recommended before anything here is presented as a finding.
- **The rendered report is `report.md`.** The runner recomputes every score and every label in it from the saved
  measurements; this check is called G0. This final report was written by the assistant (Claude). It adds the context
  and caveats that the AI integrity reviews of the confirmation and of `report.md` asked for
  (`evidence/confirm-2026-10-22/integrity-review.md`, N3–N6; `evidence/report-2026-10-22/integrity-review.md`, N1–N6).

Scope (every runner record and `report.md` carry it): "106 v1; coordinated one/two noun-number agreement on
Pythia-70M/160M/410M-deduped; 103's frozen reads (T70, T160, T410); the cue directly before the adjective (distance 1)
against one inserted word, " very" (distance 2); joint head-output patching at the target, whole and split by source
position (the cue, the inserted word, the target, the prefix; joint and value only); where the read heads take the
cue's information from at distance 2, not the model's algorithm; no claim beyond the inserted word, the template and
the three models". Exploration on E₆, confirmation on C₆.

## The question and its answer

102–105 found small sets of attention heads ("reads") that carry most of the one→two effect on the noun after
"A and B <verb> {cue} <adjective>". In every frame of those experiments the cue sat directly before the adjective, so
the reads' attention from the adjective to the cue was attention to the previous token. 105's final report stated the
limit: "A number-reading head cannot be told from a previous-token head."

106 put one word, " very", between the cue and the adjective ("Pernilla and Rolf rented two very comfortable ___"). It
asked, for each model's frozen read T:
- Does T still carry the effect at distance 2?
- If so, through which position? The cue two tokens back, or " very", the new previous token?

T's output at the adjective was split by the key position it reads from, and each part was swapped between the "one"
and "two" runs on its own.

**How the effect is measured.** `rec` = ½(ins + blk) is the fraction of the one→two shift that a patch moves.
- Δc_full is the shift in the noun contrast between the "one" and "two" runs.
- ins = Δc(install)/Δc_full: the part's "two" version, installed in the "one" run.
- blk = 1 − Δc(block)/Δc_full: the part's "one" version, installed in the "two" run.

**The answer, in the preregistered labels** (`confirm-result.json`, `4d1a374`; per model, 36 frames that no model had
run):

| model | T (frozen from 103) | label | qualifier | whole read at d2 | d1 control | predicted from E₆ | met |
|---|---|---|---|---|---|---|---|
| 70M | {L03.H04} | `CUE_READ` | content | `CARRIES_AT_DISTANCE` | `CARRIES` | `CUE_READ` (content) | yes |
| 160M | {L03.H01, L07.H07, L11.H00} | `CUE_READ` | content | `CARRIES_AT_DISTANCE` | `CARRIES` | `CUE_READ` (content) | yes |
| 410M | {L07.H02, L07.H10, L17.H04} | `CUE_READ` | content | `CARRIES_AT_DISTANCE` | `CARRIES` | `CUE_READ` (content) | yes |

There were no incidents and no void runs.

What "met" covers:
- The table's "met" is `prediction_met`, which compares the label only (design §6).
- The predicted qualifier also equals the observed one; the record has no separate field for that.
- The record's `distance_prediction_met` is true.

**The preregistered reading** (design §8, written before any distance-2 run): for `CUE_READ`, content, "T's signal at
distance 2 comes from the cue's position, and T's attention follows the cue token beyond what its offset earns ... and
exceeds its attention to " very": with `d1`'s causal results, the heads find the cue token's information beyond their
positional preference, for this behavior, frames and measure; the "previous-token" limit of 102–105 is lifted for that
model, within the limit of §9 (avoiding the verb at offset 2 is not told apart from attraction to the cue)."

That reading now applies to all three models.

## The confirmation on C₆ (`confirm-result.json`; `report.md`)

Medians over the 36 frames, with 95 % bootstrap intervals. The source parts are T's output at the adjective, split by
key position, each swapped alone.

| | 70M | 160M | 410M |
|---|---|---|---|
| `rec(T)`, distance 1 | 0.864 [0.844, 0.885] | 0.871 [0.851, 0.890] | 0.847 [0.842, 0.860] |
| `rec(T)`, distance 2 | 0.848 [0.830, 0.860] | 0.785 [0.770, 0.806] | 0.786 [0.763, 0.799] |
| from the cue (`rec_cue`), distance 2 | 0.809 [0.796, 0.829] | 0.730 [0.698, 0.749] | 0.572 [0.557, 0.595] |
| the cue's value only (`rec_cueV`) | 0.838 | 0.733 | 0.563 |
| from " very" (`rec_mid`) | 0.016 | 0.006 | 0.005 |
| from the adjective itself (`rec_self`) | 0.005 | 0.006 | 0.100 |
| from the prefix (`rec_prefix`) | 0.000 | −0.000 | −0.000 |
| frames with `rec_cue` − `rec_mid` > 0.10 | 36 of 36 | 36 of 36 | 36 of 36 |
| T's attention at distance 2: to the cue / to " very" | 0.658 / 0.140 | 0.826 / 0.045 | 0.532 / 0.164 |
| T's attention at distance 1: to the cue / to offset 2 | 0.675 / 0.114 | 0.879 / 0.046 | 0.654 / 0.067 |
| the cue's share at d2 − the offset-2 share at d1 (paired median; content needs ≥ 0.10) | 0.388 | 0.455 | 0.419 |

- **The source test.** In each model the cue's part beats the inserted word's part by more than 0.10 in all 36 frames.
  The exact sign-test p is 2⁻³⁶, which passes Holm at α = 1/40 in all three models. The reverse direction wins in no
  frame.
- **The value carries it.** Swapping only the cue's value, with the recipient's attention kept, recovers about as much
  as the joint swap (0.838 / 0.733 / 0.563 against 0.809 / 0.730 / 0.572). So the effect travels in what the heads read
  from the cue's position, not in a change of where they look.
- **The content qualifier.**
  - The shares are of the attention left after the offset-1 key. The qualifier compares the cue's share at distance 2
    with the offset-2 share at distance 1.
  - That share rises by 0.39 to 0.46, well above the 0.10 margin, and T attends more to the cue than to " very" in
    every model.
  - A head that only looked a fixed distance back would show no rise. A head that avoids the verb (the offset-2 token at
    distance 1) would also show one (§9).
- **The behavior and the control (H0, H1).**
  - The one→two shift held in 36 of 36 frames at both distances in every model (precondition threshold 30).
  - At distance 1, T carries the effect on C₆ as it did on 103's confirmation set C₃. H1's prediction was 0.85–0.87.

**The read is carried at distance 2, not unchanged** (the confirmation review's N5):

| paired difference, distance 2 − distance 1 (median [95 % CI]) | 70M | 160M | 410M |
|---|---|---|---|
| `rec(T)` | −0.010 [−0.025, 0.002] | −0.075 [−0.093, −0.064] | −0.073 [−0.084, −0.063] |
| `rec_cue` | −0.025 [−0.041, −0.003] | −0.111 [−0.145, −0.091] | −0.169 [−0.184, −0.150] |

- **70M:** the whole read shows no clear drop: −0.010, with an interval that includes 0. Its cue part is slightly weaker
  (−0.025).
- **160M and 410M:** the whole read is weaker by about 0.07, and the cue's own part by 0.11 and 0.17.
- **410M's self part.** A part of 0.100 comes from the adjective's own position (`rec_self`, T's three heads together;
  per-head self parts were not measured).
  - Design §8–§9 allow this to be T's own read in two steps, but 106 does not test it.
  - At distance 1, where only the cue part was split, 410M's whole read already exceeded its cue part by 0.12 (0.847
    against 0.731).
- **The parts need not add up to the whole, and do not.** The sum of the part medians (cue + mid + self + prefix) is
  0.83 / 0.74 / 0.68, against wholes of 0.85 / 0.78 / 0.79.

**Per head (H4, descriptive, no force; distance 2).** Per-head parts were measured for the whole, the cue and the
inserted word only. For a multi-layer T, each patch uses fixed values from the plain runs, so a later head does not
respond to an earlier one's patch, and a later head's parts can carry what an earlier head wrote at the adjective (§9).

| model | head | `rec` whole / cue / mid | attention to the cue / to " very" | the head's own qualifier |
|---|---|---|---|---|
| 160M | L03.H01 | 0.315 / 0.316 / −0.000 | 0.828 / 0.073 | content |
| 160M | L07.H07 | 0.211 / 0.150 / 0.005 | 0.696 / 0.062 | content |
| 160M | L11.H00 | 0.121 / 0.118 / 0.000 | 0.976 / 0.000 | undefined |
| 410M | L07.H02 | 0.344 / 0.339 / 0.000 | 0.760 / 0.071 | content |
| 410M | L07.H10 | 0.018 / 0.014 / 0.001 | 0.431 / 0.366 | content |
| 410M | L17.H04 | 0.417 / 0.202 / 0.004 | 0.397 / 0.029 | content |

- **160M's L11.H00** gives almost all its attention to the cue at both distances (0.997 at distance 1). Too little
  attention is left beside the cue to compute its shares, so its own qualifier is "undefined". T's qualifier uses T's
  mean attention, which is defined.
- **410M's L07.H10** carries almost nothing at distance 2 (0.018) and splits its attention between the cue and " very".
  104 had found it `NOT_SHOWN_NEEDED` at distance 1. At distance 2 the read rests on L07.H02 and L17.H04.
- **410M's L17.H04.** Its whole part (0.417) is about twice its cue part (0.202), and its mid part is 0.004.
  - The remainder, about 0.21, is not measured by source.
  - It is consistent with L17.H04 carrying most of T's self part. The parts are not additive, though, so this is an
    inference.
- **The relay qualifier** reads "value" in every model. Design §6 applies it to `RELAY_READ` only, and here it is a ratio
  of near-zero medians (0.017 / 0.008 / 0.005 against 0.016 / 0.006 / 0.005). It has no meaning for a `CUE_READ` model
  (the confirmation review's N3).

## The exploration on E₆ (19 frames; descriptive, and the basis of the predictions)

E₆ is 19 frames of 103's confirmation set C₃: the ones whose adjective an AI check judged gradable, put at distance 2.
Their distance-1 forms had run in 103.
- The exploration ran once, with no void run and no stop.
- Every distance-1 plain run equaled 103's archive bit for bit (`exploration-106.json`, `05c2a50`).
- Its labels became the lock's predictions: `CUE_READ`, content, `CARRIES_AT_DISTANCE` in all three models.

The E₆ medians against C₆'s, as `rec(T)` / `rec_cue` / `rec_mid`, predicted → observed:

| model | E₆ (predicted) | C₆ (observed) |
|---|---|---|
| 70M | 0.854 / 0.839 / 0.021 | 0.848 / 0.809 / 0.016 |
| 160M | 0.804 / 0.743 / 0.010 | 0.785 / 0.730 / 0.006 |
| 410M | 0.776 / 0.618 / 0.005 | 0.786 / 0.572 / 0.005 |

**Where the effect travels** (descriptive). The profile swaps the residual entering layer `l` at one position between
the runs.
- **At the cue, `R_c(l)`.** It stays near 1 up to T's layers and drops after them.
  - 70M: from 0.97 to 0.11 after layer 3.
  - 160M: from 0.98 (entering layer 3) to 0.39 after layer 3, and to 0.16 after layer 7. A part of 0.11 is still at the
    cue entering layer 11, where L11.H00 reads it; no profile exists after the last layer.
  - 410M: from 0.98 to 0.46 after layer 7, and to 0.08 after layer 17.
- **At " very", `R_m(l)`.** It is small at every layer, and T reads almost none of it (`rec_mid` at most 0.021 on E₆
  and 0.016 on C₆). The highest values are:
  - 70M: 0.018;
  - 160M: 0.110 entering layer 4, and at most 0.035 from layer 5 on;
  - 410M: 0.037.
- **Second round.** It tested the heads outside T with the highest median attention to the cue at distance 2 (at least
  0.1, at most 32 per model): all 16 in 70M, 32 of 37 in 160M and 32 of 82 in 410M. Each was patched alone, on E₆ only.
  - Their single-head `rec_cue` is at most 0.123 in 70M (L05.H07, which attends to the cue more than T does: 0.81
    against 0.70), 0.012 in 160M and 0.044 in 410M.
  - No tested head reads the cue at T's scale. Untested heads and joint effects are not covered.

## Predictions (design §3) against what was measured

- **H0, the behavior at both distances (70M at risk at distance 2):** held in all three models, in 36 of 36 frames at
  each distance. 70M's distance-2 shifts range from −5.68 to −2.19 nat.
- **H1, T carries at distance 1 on C₆, near 0.85–0.87:** held, at 0.864 / 0.871 / 0.847.
- **H2, the source at distance 2:**
  - Before any distance-2 run, the assistant predicted no direction: the readings were "about equally likely".
  - The lock's predictions came from E₆ only, and C₆ met them: `CUE_READ`, content, in all three models.
- **H3, the whole read at distance 2:** `CARRIES_AT_DISTANCE` in all three models, as E₆ predicted, with the paired
  drops above.
- **H4, per head:** descriptive (above).

## What this establishes, kept apart (correlation, prediction, localization, causality)

- **Correlation.** At distance 2, T's heads attend from the adjective to the cue, two tokens back, more than to
  " very", the previous token. Their share on the cue rises beyond what the offset-2 position gets at distance 1.
- **Prediction.** The labels, qualifier and distance label set in the lock from E₆ recurred on 36 fresh frames in all
  three models.
- **Localization.** Within T's output at the adjective, the part read from the cue's position carries most of T's
  effect: 0.809 / 0.730 / 0.572 of the shift. The parts read from " very" and from the prefix carry almost none.
  - T itself is 103's localization at distance 1.
  - 106 does not re-test T against other heads at distance 2; it has no nulls.
  - The second round ran on E₆ only and was capped at 32 heads per model. It found no tested outside head reading the
    cue at T's scale.
- **Causality, within the measure.** These are interventions in both directions on T's output and on its source parts
  at the adjective.
  - They show that the component T computes from the cue's position, mostly through the cue's value, causally carries
    most of the one→two shift through T on these prompts.
  - They say nothing about the paths upstream of the cue, about heads outside T, or about the model's algorithm.

**For paper II's limit.** With one inserted word (" very", before a gradable adjective), T does not behave as a set of
previous-token heads.
- At distance 2 its heads attend past " very" to the cue: 0.66 / 0.83 / 0.53, against 0.14 / 0.05 / 0.16 to " very".
- The part of T's output read from the cue's position carries most of the one→two shift (0.81 / 0.73 / 0.57), in all
  three models.
- This is the preregistered reading of `CUE_READ`, content (design §8), for this behavior, frames and measure, within
  the limits below.
- Attraction to the cue is not told apart from avoidance of the verb at distance 1, and only one word was inserted.
- 410M's L07.H10 carries almost nothing at distance 2 and gives 0.37 of its attention to " very" (more than to the cue
  on E₆).

## What it does not establish

- **One inserted word, one distance.** The word is " very", directly before a gradable adjective, at distance 2 only. A
  different word (a second adjective, a noun modifier), a longer gap or another position may behave differently (design
  §9).
- **"Content" is an attention rule, not a causal test, and it has a known confound.**
  - The offset-2 token at distance 1 is the verb, so a head that avoids verbs reads as content. With one inserted word,
    attraction to the cue cannot be told apart from avoidance of the verb (§9).
  - The query also changes between the forms: at distance 2 the adjective follows " very".
- **Not "the heads read number" in general.** The test shows that the heads find the cue's position past " very" and
  carry what they read there. It does not show what makes them attend there: the cue's identity as a number word, its
  role as a determiner, or something else.
  - In 008 (signal fractions relative to the plural cue, on 18 frames), 70M's L03.H04 attended to a, this and another as
    much as in the reference prompt (0.87–1.24).
  - Yet its output carried only 0.03–0.19 of the plural cue's signal (0.07–0.29 of its own input's, T/R1).
  - So its attention may follow the determiner's slot rather than the number.
- **The read is weaker at distance 2 in 160M and 410M** (paired drops of about 0.07). In 410M, a tenth of the shift
  comes through T's reading of the adjective's own position (`rec_self` 0.100). Which head carries it, and what wrote it
  there, are not measured.
- **One behavior, one template, three Pythia-deduped models.**
  - C₆ also differs from 103's frames: rare names split into sub-words, longer Latinate adjectives and many multi-token
    verbs (§9).
  - The paired comparison within C₆ is unaffected.
- **No claim about heads outside T, or that T is the model's algorithm** (`report.md`'s closing paragraph).
- **The user's check was answered on a narrower restatement of rules 3–5,** from a chat listing of the distance-2 "two"
  forms.
  - The record's AI review found no row plausibly affected under rules 3 and 4, and only weak secondary readings under
    rule 5 (row 707 most).
  - E₆'s distance-2 sentences had an AI gradability check only.

## Integrity

- **The design.** Revision 4 (`8ccad6d`). It came after three AI design reviews, of revisions 1, 2 and 3, each with
  dispositions (`docs/superpowers/specs/2026-10-21-experiment-106-design-reviews.md`). The revision 2 re-check's B1 made
  the lock wait for the user's check.
- **The code.** It was reviewed three times by AI (`…-implementation-reviews.md`): GO WITH FIXES twice, then a final GO
  covering the freeze, the reproduction and the exploration.
  - No bound file was edited: `GapFrame` subclasses `pm.Frame`.
  - No scientific path changed after the code commit `63a087b`.
- **Each phase ran once, through the guarded launcher.** The launcher has write and model allow-lists, a memory and disk
  preflight, and sentinels. Each record had its own AI integrity review before its commit:
  - freeze `4704bfb`;
  - reproduce `aaf5087`;
  - explore `05c2a50`;
  - the user check `398c021`;
  - lock `affa06e`;
  - confirm `4d1a374`.
- **The reproduction gate passed.**
  - 103's archive reproduced bit for bit.
  - The source split matched each head's output within 2.7e-6.
  - The all-sources split matched the whole patch within 3.2e-4 nat. The reproduction review attributed this to the
    float32 floor, which was not tested directly for 410M.
- **G0 for the confirmation.**
  - The runner's report recomputes every score, the answer and the Holm family from the saved measurements.
  - The confirmation's AI review recomputed everything again with its own code, from the design's definitions. It found
    no discrepancy: per-frame values agree within 2.2e-16, and every count and label is identical.
  - The identity maxima were 1.8e-6, 2.1e-6 and 3.4e-6, against tolerances of 1e-3, 0.030 and 0.047.
- **The reviews' scope.** The split replacements cannot be re-derived without the model weights. They rest on the
  reproduction gate and on confirm's identity check.
- **Blindness.**
  - The exploration's results existed, before the user's check, in the session's tool outputs and in the assistant's
    memory file for 106. That file was not shown to the user.
  - The user answered that they had not seen any result.
  - `user-check.json` records `exploration_results_shown: false` on that basis.
- **One refused launch.** The first confirm launch was refused by the memory preflight (2.06 GiB < 2.25 GiB) before its
  sentinel, so it spent nothing.
  - A wrapper with a 2.5 GiB threshold was stopped before it launched anything.
  - A second wrapper waited for 2.3 GiB and launched once. The launcher measured 2.33 GiB.
- **Durable copies.** The local measurements and the state are copied, sha256-checked, to
  `~/myprojects/neural-decompiler-backups/experiment-106/`.

## Records (branch `c004-exp102-design`, local commits; the user pushes)

| record | commit |
|---|---|
| design rev 1 → rev 4, reviews | `d820782`, `a9b56d2`, `4e1a9f0`, `8ccad6d` |
| code (the launcher came in `8f2a34f`) | `8f2a34f`, `c425dc7`, `63a087b` |
| the AI linguistic check, its deviation addendum, the final AI check (GO) | `1d250f4` |
| `frames-106.json` (freeze), user-check material | `4704bfb` |
| `reproduction.json` | `aaf5087` |
| `exploration-106.json` | `05c2a50` |
| `user-check.json` | `398c021` |
| `preregistration-lock.json`, `preregistration.md` | `affa06e` |
| `confirm-result.json` | `4d1a374` |
| `report.md`, this report and their reviews | this commit |

Nothing is pushed or registered. C002 and C003 are unchanged, C004 is still a draft, and paper II is unchanged.

## What follows (proposals; the user decides)

- **A human expert review** of the design, the code and this result, before it is presented as a finding.
- **Paper II.** Draft v3 states the limit: "the heads cannot be told from previous-token heads". This bounded result
  could replace that sentence, stated with its remaining limits, as an addendum or a new section. The paper is local,
  and nothing is changed without the user's go-ahead.
- **Claims.** No claim is upgraded or registered. Whether 106 bears on C004's draft is the user's decision.
- **Open questions.** None is designed. Each would need a justified hypothesis and the user's authorization.
  - Does the read survive a heterogeneous or longer gap (a second adjective, a two-word adverb)?
  - Do the heads equally attend past " very" to a non-number determiner? This would separate "reads number" from "finds
    the determiner".
  - Which 410M head carries the self part, and what writes the cue's effect to the adjective's position before it is
    read there?
