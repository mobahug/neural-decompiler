# Experiment 105: final report (2026-10-21)

**Status: closed.** Every phase ran once, under the user's authorization of 2026-10-19 and its later answers
(`evidence/authorization-2026-10-19.md`): the freeze, the reproduction gate, the blind discovery, the lock, the
confirmation and the report.
- **The human linguistic check is the user's**, in two rounds (`human-linguistic-check.json`). In both the user chose the
  recommended option: flag exactly the 19 rows carrying advisory AI flags, then keep 15 alternates and decline 446, the
  one the AI advisory still rated a likely flag (`evidence/human-check-ai-reviews-2026-10-19.md`).
- **Every review cited here is an AI review (Claude), not human validation.** No human expert has reviewed the design,
  the code or the result. That review is recommended before anything here is presented as a finding.
- **The rendered report is `report.md`.** Every score and the answer in it are recomputed from the saved contrast vectors
  (G0). This final report was written by the assistant (Claude). It adds the magnitude context and the caveats that the
  confirmation's and the report's AI integrity reviews asked for (`evidence/confirm-2026-10-20/integrity-review.md` §3;
  `evidence/report-2026-10-20/integrity-review.md` M1–M8).

Scope (every record carries it): "105 v1; MD-2 v1 (frozen) blind on Pythia-410M-deduped over a second sentence frame (a
prepositional object); 103's reads (T410, T160, T70) across frames; the cue directly before the adjective (held fixed by
the frozen code); coordinated one/two noun-number agreement; joint head-output patching at the target position;
invariance of the localization to the sentence frame, not a general number read; not the model's algorithm; no claim of
composition between the heads".

## The question and its answer

102–104 used one sentence frame, "A and B <verb> {cue} <adjective>" (template 1). 105 asked two questions on a second
frame, "The <occupation> <verb> <preposition> {cue} <adjective>" (template 2):
- **Q4, the recipe:** does MD-2 v1, frozen, find a read blind in the second frame?
- **Q5, the read:** does 103's 410M read T₄₁₀ = {L07.H02, L07.H10, L17.H04} carry the cue's effect when the frame changes?

Template 2 changes the subject, the verb and the role of the cue's noun phrase (a prepositional object, with six
prepositions). It holds fixed the cue directly before the adjective, the cue words and the adjective tokens, which are
paired with C₃'s (for D₂) and C₄'s (for C₂).

**The answer, in the preregistered labels** (`confirm-result.json`, `24b0b46`):

| | label | what it answers |
|---|---|---|
| **410M, T₄₁₀ on C₂ (Q5)** | **`X_READ_TRANSFERS`**; L07.H02 `NEEDED`, L17.H04 `NEEDED`, L07.H10 `NOT_SHOWN_NEEDED` | the template-1 read carries the effect on fresh template-2 frames, beyond the best other heads |
| 410M, the discovery (Q4; H2 is Q5's secondary observation) | `MD2_FOUND`; H2 `CORE_SAME` (not `EXACT`) | MD-2, blind on template 2, found a read containing both heads 104 found needed |
| 410M, T₂ on C₂ (Q4) | `T2_READ_SET_SPECIFIC`; selection `NOT_BEATS` (both); T2_VS_T410 `NOT_BEATS` | the template-2 read is specific on fresh template-2 frames; it is not shown to beat the rankings or T₄₁₀ |
| 160M | `T160_READ_SET_SPECIFIC`; all three heads `NEEDED` | 103's 160M read holds on template 2 |
| 70M | `T70_READ_SET_SPECIFIC` | 103's 70M read holds on template 2 |

There were no incidents. The preregistered reading (design §8, rendered mechanically in `report.md`) is the row
(`X_READ_TRANSFERS`, `CORE_SAME`): "The read found on template 1 carries the effect on template 2, beyond the best other
heads; and MD-2, blind, picks its two needed heads again. The localization is invariant to the frame (the subject, the
verb, and the noun phrase's role, which is a prepositional object in every row), with adjacency, cue and adjective held
fixed." It carries the qualification that applies because |T₂| = 4: "the two heads are in T₂, among other stages or
heads". T2_VS_T410's reading: "The transferred read is not shown to do worse than MD-2's template-2 read." The invariance
holds for the labels, not for the size of the effect (below).

**The magnitude, beside the labels** (descriptive, no force; the confirmation review's N3; the report review's M2):
- T₄₁₀ on C₂: median `rec` 0.822 [0.801, 0.841], against 0.858 on C₄ (104).
- Over the 35 paired frames, the median difference (C₂ − C₄) is −0.051, and C₂ is lower in 26 of 35 pairs.
- Most of the drop is in necessity: `blk` 0.731 against 0.791; `ins` 0.932 against 0.950.
- Late heads add a little on template 2: B-DLA (T₄₁₀ ∪ {L22.H11}) is higher than T₄₁₀ in 36 of 36 frames, by a median
  of 0.038.
- Per frame, C₂ does not track C₄ (Spearman −0.14). DLA-TOP6 is higher than T₄₁₀ by more than 0.10 in 21 of 36 frames.
  L07.H13 adds nothing measurable (0 of 36 wins); removing L07.H10 lowers `rec` in 36 of 36 frames, but it is not shown
  needed (22 wins, 25 required).
- So the member outcomes equal C₄'s and T₄₁₀ again beats its best-ranked competitors, but `X_READ_TRANSFERS` is a weaker
  label than C₄'s `READ_SET_SPECIFIC` (it rests on N-BEST alone), and the effect is smaller: C₄'s 0.858 lies above C₂'s
  95 % interval.

## The blind discovery on D₂ (`discovery-105.json`, `1a9a11a`)

MD-2 v1, unchanged since 103, ran once on 410M over D₂: 17,712 runs, 49 minutes, G3 maximum 1.81e-6.
- **Behavior:** 36 of 36 frames (one→two shifts of −9.08 to −3.79 nats).
- **Stages:** MD-2 found four with Δ ≥ 0.05: L17 (0.390), L7 (0.365), L23 (0.060) and L15 (0.055). The read met both
  joint thresholds after the first two, so T₂'s stage layers are exactly {7, 17} (H1 holds).
- **The read:** T₂ = {L07.H02, L07.H10, L07.H13, L17.H04}. Its joint recovery is 0.818 on D1 and 0.835 on D2.
- **H2:** `CORE_SAME`, as predicted (about 3 : 2). T₂ contains all three heads of T₄₁₀. `EXACT` is false.

**How to read `CORE_SAME` here** (the discovery's AI integrity review):
- **L07.H13 has about zero effect.**
  - Its D1 singleton is +0.0002 (rank 51 of 384).
  - On template 1 it was one of the three heads of 103's forced control set, with an effect of about zero.
  - It entered through MD-2's coverage rule. L7's drop was larger on D₂ (0.365 against 0.283), so L07.H02 alone covered
    0.374 of it and L07.H02 with L07.H10 only 0.4115, under the rule's 0.5. The next cue-attending candidate with a
    positive singleton was then added.
- **`EXACT` = false is a threshold effect, not a measured role for L07.H13.** On C₂ it adds nothing measurable (below).
  Whether a stricter threshold would have returned T₄₁₀ exactly is unmeasured: that is what the two `UNMEASURED` cells
  would have shown.
- **Two robustness cells are `UNMEASURED`, which means undecidable, not failed.** These are attention 0.2 and coverage
  0.3, whose joints were not run. The other eight cells give T₂ itself.
- **The core heads' rankings barely moved.** L17.H04 and L07.H02 rank 1 and 2 by single-head effect and by DLA on both
  templates. Over all 384 heads, D₂'s rankings correlate with D's at Spearman 0.594 (single-head) and 0.849 (DLA). These
  correlations are between head rankings, not frames.
- **The stable finding** is that the two dominant heads are the same across frames, not that MD-2 returns an identical
  set.

## The confirmation on C₂ (36 frames no model had run; `confirm-result.json`)

C₂ holds 36 frames, of which 35 are paired with C₄ frames. One flagged row was filled by a spare (374), and nine are the
user-kept alternates. No frame was weak in any model. Medians with frame-bootstrap 95 % intervals (seed 20261017, 10,000
resamples):

| model | read | rec [95 % CI] | ins | blk | min rec | label |
|---|---|---|---|---|---|---|
| 410M | T₄₁₀ = {L07.H02, L07.H10, L17.H04} | **0.822** [0.801, 0.841] | 0.932 | 0.731 | 0.655 | `X_READ_TRANSFERS` |
| 410M | T₂ = T₄₁₀ ∪ {L07.H13} | 0.821 [0.802, 0.842] | 0.932 | 0.732 | — | `T2_READ_SET_SPECIFIC` |
| 160M | {L03.H01, L07.H07, L11.H00} | 0.895 [0.876, 0.913] | 0.954 | 0.835 | — | `T160_READ_SET_SPECIFIC` |
| 70M | {L03.H04} | 0.888 [0.875, 0.917] | 0.895 | 0.880 | — | `T70_READ_SET_SPECIFIC` |

**T₄₁₀ across frames (Q5's family, Holm m = 1 and m = 3):**
- CARRIES: median 0.822, `rec` ≥ 0.5 in 36 of 36 frames.
- N-BEST: {L22.H11, L23.H11, L23.H13} by both of D₂'s rankings, median 0.134. T₄₁₀ wins 36 of 36 (exact p = 2⁻³⁶).
- Members:
  - L07.H02: 36 wins, `NEEDED`.
  - L17.H04: 36 wins, `NEEDED`.
  - L07.H10: 22 wins, `NOT_SHOWN_NEEDED`.

**T₂ (104's families on D₂'s tables):**
- CARRIES.
- N-ALL (100 random 4-head sets), N-CUE (50 sets from 89 cue-attending heads outside layers 7 and 17) and N-BEST
  ({L13.H12, L22.H11, L23.H11, L23.H13}) are each beaten in 36 of 36 frames. Their per-frame values have medians of 0.005,
  0.048 and 0.146.
- Members: L07.H02 and L17.H04 `NEEDED` (36 wins each); L07.H10 `NOT_SHOWN_NEEDED` (21); L07.H13 `NOT_SHOWN_NEEDED`
  (0 wins; median effect −0.0005).
- Selection:
  - B-DLA (= T₄₁₀ ∪ {L22.H11}): 0 wins, `NOT_BEATS`. Its median, 0.861, is above T₂'s 0.821.
  - B-TOP: 9 wins, `NOT_BEATS`.
- T2_VS_T410: `NOT_BEATS`, with 0 wins forward and 0 in reverse; |T₂ − T₄₁₀| ≤ 0.0032 in every frame. **This is the same
  comparison as T₂'s member test of L07.H13**, because T₂ − {L07.H13} = T₄₁₀ (one measured set in the lock). It is one
  observation, not two, and `NOT_BEATS` is not an equivalence test.

**160M and 70M** used 104's plans verbatim, so their nulls and selection sets come from template-1 tables. Their
specificity on C₂ is measured against template-1 competitors, and no positive-control suffix applies.
- **160M:** all three nulls are beaten 36 of 36. The members are each `NEEDED` (36, 36 and 27 wins). Selection
  `COINCIDES` for both.
- **70M:** the nulls are beaten 36 of 36. The members are `NONE`, and selection `COINCIDES` for both.

**Descriptive arms (410M, no force):**
- All 381 heads outside T₄₁₀ patched at once recover a median of 0.277.
- GREEDY+1 (T₂ ∪ {L23.H13}, the next head on D₂'s greedy path) reaches 0.870.
- DLA-TOP6 is higher than T₄₁₀ by more than 0.10 in 21 of 36 frames.
- T₄₁₀ is not complete: blocking it leaves about 27 % of the shift.

## The paired comparison with C₄ (descriptive, no force; `report.md`)

These comparisons use the 35 pairs of a C₂ frame and its C₄ frame, which share the adjective token and the cue ids. C₄
frame 198 has no partner. The C₄ medians over these 35 pairs (0.862, 0.856 and 0.860) are taken over a subset of 104's
36 frames, whose medians are 0.858, 0.854 and 0.861.

| read | median rec C₂ (35) | median rec C₄ (35) | median C₂ − C₄ | C₂ lower | per-frame Spearman |
|---|---|---|---|---|---|
| T₄₁₀ (410M) | 0.822 | 0.862 | −0.051 | 26 of 35 | −0.143 |
| T₁₆₀ (160M) | 0.896 | 0.856 | +0.035 | 7 of 35 | +0.148 |
| T₇₀ (70M) | 0.889 | 0.860 | +0.035 | 8 of 35 | +0.483 |

- **410M is lower on template 2 for every preposition** (median differences from −0.014 to −0.064). 160M and 70M are
  higher for every preposition.
- **The per-frame recoveries do not carry across templates** for 410M and 160M (Spearman −0.14 and 0.15). The design's
  expectation that C₂ is "partly predictable from C₄" fails frame by frame for these two models. For 70M the per-frame
  Spearman is 0.48 (descriptive).
- **The frozen cue shifts p_c(C₂) − p_c(C₄)** over the 35 pairs are −3: 2, −2: 4, −1: 16, 0: 11, +1: 1 and +2: 1. They
  replace design §1's and §12's figures, which described the rows as written before the human check. For 410M, the
  three larger groups (−2, −1 and 0; 31 pairs) all show −0.05 to −0.07; the groups of one or two pairs are too small to
  read.

## Predictions (design §3, no force) against what was measured

- **H1:** a read found, the behavior holding, and stage layers exactly {7, 17}. All held.
- **H2:** `CORE_SAME` at about 3 : 2. It held. `EXACT` carried no prediction.
- **H3:**
  - T₂ `READ_SET_SPECIFIC` with a median `rec` of about 0.85: the label held; the median was 0.821.
  - Members `NEEDED` for L07.H02 and L17.H04: held (no prediction for L07.H10 or L07.H13).
  - B-DLA and B-TOP `NOT_BEATS`, since both share the core heads: held.
  - T2_VS_T410: no prediction for this case (T₄₁₀ plus a layer-7 head).
- **H4:**
  - T₄₁₀ carries with a median of about 0.80: measured 0.822.
  - It beats N-BEST: it did.
  - L07.H02 and L17.H04 `NEEDED`, and L07.H10 uncertain: held, and L07.H10 came out `NOT_SHOWN_NEEDED`.
- **H5:** both smaller reads `READ_SET_SPECIFIC` with medians of about 0.85, and 160M's heads `NEEDED`. The labels and
  160M's members held; the medians were 0.888 (70M) and 0.895 (160M), above the predicted 0.85.

## What this establishes, kept apart (correlation, prediction, localization, causality)

- **Correlation.** The heads are called reads because they attend from the target to the cue. With `p_t = p_c + 1`,
  this is previous-token attention, and there is no position test.
- **Prediction.**
  - T₄₁₀, fixed by 103's records before any template-2 prompt ran, carried most of the effect on 36 fresh template-2
    frames, as preregistered.
  - MD-2, frozen since 103, found a read containing the same two needed heads on template-2 data alone. That is close to
    implied by the singleton ranking, where the two heads rank 1 and 2 on both templates.
- **Localization.** In 410M, three heads carry a median 0.822 of the shift on template 2. All 381 other heads together
  carry 0.277. Two of the three heads are each needed again. Joint patching is not monotone, so U-OUT's 0.277 is not a
  strict bound (104). No label says that a head outside a read has no causal role.
- **Causality, within the measure.** These are interventions in both directions on the heads' outputs at `p_t`: total
  effects on the noun contrast, for these templates and this measure. They say nothing about paths, composition or the
  model's algorithm.

## What it does not establish

- **`X_READ_TRANSFERS` rests on CARRIES and one weak null.** That null is N-BEST, three late heads with median 0.134.
  T₄₁₀ was not tested against N-ALL or N-CUE on C₂. The label is by design never `READ_SET_SPECIFIC`. The value
  p = 2⁻³⁶ reflects how weak the null is, not how strong the localization is. `READ_SET_SPECIFIC` belongs to T₂. Its
  extra nulls, N-ALL and N-CUE, are nearly implied by `CARRIES` (design §9); its informative null is again N-BEST
  (median 0.146).
- **Invariance holds for the labels, not for the size of the effect.** T₄₁₀ is lower on template 2 (paired median
  −0.051; the 36-frame medians differ by 0.036), mostly in necessity, and late heads add a little there.
- **The scope is narrower than "the frame".**
  - Each pair shares its adjective token and cue ids with its C₄ frame.
  - The result is invariance to the material before the cue, in one alternative frame with six prepositions.
  - A number-reading head cannot be told from a previous-token head (§12).
- **`CORE_SAME` includes a head with no measurable effect here** (L07.H13: 0 of 36 wins, median −0.0005). MD-2's
  selection is not shown to beat the rankings: B-DLA's median is higher than T₂'s.
- **L07.H10's `NOT_SHOWN_NEEDED` does not mean "not needed".**
  - Removing it lowers `rec` in 36 of 36 frames, by a median of 0.122.
  - It exceeds the 0.10 margin in 22 frames, while Holm's last step needs 25 (24 wins give p = 0.033, 25 give 0.014).
  - This is its second near-margin result, after 104's 18 wins.
- **Generality.** One behavior, one model family (Pythia-deduped, 70M to 410M), one blind transfer (410M) and one
  alternative frame.

## Integrity

- **The design.** Revision 6 (`12c1d62`, text corrected in `522a487`).
  - Revision 1 had an AI design review and revision 2 an AI re-check (both READY WITH CHANGES).
  - Revision 3 with its implementation (`151a7a2`) had an AI review (READY WITH CHANGES), then revision 4 with its fixes
    (`43643eb`) an AI re-check (READY, 7 NOTEs, applied as revision 5).
  - Two AI reviews of later diffs said READY (`b710470`) and GO (the memory floor).
  - All are verbatim in `docs/superpowers/specs/`.
- **The user decided:**
  - the follow-up ("New template, blind");
  - the frame ("Prepositional frame");
  - the human check: 19 flags, and 15 of 16 alternates kept;
  - the memory floor of revision 6 ("okey go ahead");
  - the overnight delegation to take the reviewed, recommended option at each decision.
- **The reproduction gate passed on its first attempt**, on spent data:
  - the adapter's analysis equalled 103's 410M record;
  - 36 410M runs and 70M's discovery path end to end (2,736 + 288 contrasts) equalled the archives bit for bit.
- **Each phase:**
  - it ran once through the guarded launcher (write and model allow-lists; O_EXCL sentinels for the model phases and the
    freeze; the memory preflight before reproduce, discover and confirm);
  - its ledgers were on disk before its runs, with exact-once accounting (confirm: 4,392 + 12,600 + 11,880 runs);
  - its records were written before the state;
  - an independent AI integrity review recomputed every record before its commit. The confirmation's review used its
    own scorer: every label, count and p matched.
- **No phase deviated from the rules of its design revision** (the freeze ran under revision 5, `fcd3524`; revision 6
  changed only the memory floor). The freeze's departures from the rows as written follow from §4's rules and are
  recorded in `d073751` (the freeze review's N1–N2): D₂'s halves lost their 3/3 balance of prepositions (D1: across 1,
  against 4, on 4, through 3, toward 2, with 4; D2: across 5, against 2, on 2, through 3, toward 4, with 2), C₂ has with 7
  and toward 5 instead of 6 each, and the cue shifts are those quoted above.
- **Notes from the reviews:**
  - The state does not keep confirm's run id (104's behaviour). The binding was verified by the measurement and
    accounting digests.
  - The confirmation review's 160M Spearman (+0.149) should read 0.148.
  - The confirmation review's "all 36 cue–adjective bigrams" (§3) should read 35: spare 374's adjective is new.
- **The memory floor.**
  - The launcher's 3 GiB floor of revision 5 was never met on this 8 GB machine while the desktop app was open
    (1.26–1.8 GiB for about 13 hours; 2.52 GiB after closing applications).
  - With the user's approval, revision 6 set it to 2.25 GiB.
  - Before that, at the user's request, the assistant quit Chrome and Kap, stopped two leftover `tail` processes and
    stopped every godot-ai MCP server (the user: "you can stop mcp servers, i can restart them just name which project you
    stop").
  - Each model phase passed the preflight (2.33, 2.40 and 2.71 GiB) and completed without incident.
- **The git-ignored outputs** (the saved measurements and the state) were copied outside the repository, to
  `myprojects/neural-decompiler-backups/experiment-105/`. The five measurement copies match the sha256s in the records.
  No committed record holds the state's digest; its copy (`results-final.json`, identical to
  `outputs/experiment-105/results.json` on 2026-10-21) has sha256
  `cde31dbf0c5ca08a2b0748e95790774a4d299766f6974766f1d5c4ca4444d1e0`. Both checks were made by this report's AI review.

## Records (branch `c004-exp102-design`, local commits; the user pushes)

| record | commit |
|---|---|
| the user's authorization | `d165c2b` (answers added in `518bdae` and `12c1d62`) |
| design revisions 1–6 and their AI reviews | `0e69701`, `518bdae`, `bbf2ac5`, `ab4165b`, `fcd3524`, `187995d`, `12c1d62`, `522a487` |
| the runner, the launcher and the tests | `151a7a2`, `43643eb`, `b710470`, `8ff6b71` |
| the human linguistic check | `09f9413` |
| D₂ and C₂ (`frames-105.json`) | `d073751` |
| the reproduction gate | `2ef0768` |
| the blind discovery | `1a9a11a` |
| the preregistration lock | `d67befe` |
| the confirmation result | `24b0b46` |
| `report.md` | `dfaa8bd` |
| this report | the commit after `dfaa8bd` |

## What follows (proposals; the user decides)

None of these has been designed or run. Each needs its own justified hypothesis, design and authorization.
- **A human expert review** of 101–105 before anything is presented.
- **A position test** of the read. Separating the cue from the adjective needs a code change and a new protocol.
- **L07.H10, properly.** A preregistered equivalence or margin test for a head whose contribution is about 0.10–0.12.
- **Why 410M loses about 0.05 on template 2** while 160M and 70M gain. This could test late heads (L22.H11, L23.H13)
  as a third stage on fresh frames.
- **Generality.** A third frame, another behavior, or a larger model. A larger model needs a download, which needs the
  user's approval.
- **Claims.** Whether and how to register a claim from 102–105 is the user's call. C004's draft is pending the user's
  decisions, and C002 and C003 are unchanged.
