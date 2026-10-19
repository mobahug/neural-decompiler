# Experiment 104 design: are 103's reads specific, are their heads needed, and does MD-2 select better than rankings?

**Design revision 4 (2026-10-19), proposed.**
- **Revision 1** (`eb7d30c`) had an independent AI design review: **NOT READY**, 2 BLOCKERs, 9 SHOULDs and 9 NOTEs. It is
  verbatim in `2026-10-18-experiment-104-design-reviews.md`; revision 2 applies all of it (§12).
- **Revision 2** (`d359671`, `5d2bbd6`) had a focused AI re-check: **READY WITH CHANGES**, 0 BLOCKERs, 4 SHOULDs and 9
  NOTEs (verbatim in the same file). Revision 3 applies all of it (§13).
- **Revision 3's implementation** (`a8a0944`) had an independent AI implementation review: **READY WITH CHANGES**, 0
  BLOCKERs, 3 SHOULDs and 13 NOTEs (verbatim in `2026-10-19-experiment-104-implementation-reviews.md`), and the user
  answered its linguistic advisory. Revision 4 applies both (§14).
- **Authorization:** `experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md`.
  - **"Strong controls on 410M":** the same frozen reads, tested once on new fresh frames against proper controls. No
    download; the phases run as 103's did; the human linguistic check of the new frames is the user's.
  - **"Separate verdict"** (the user's second answer): specificity and selection are two preregistered answers. "A
    ranking tie doesn't erase specificity, and vice versa."
  - The authorization named "about 30 min of 410M runs". Revision 2 needs about 50 min on 410M and about 75 min in all;
    the user was told before choosing the separate verdict.
- Every review of this design is an AI review (Claude), not human validation.

**Scope** (the string every record carries): "104 v2; the reads MD-2 v1 locked in 103 (no new discovery); coordinated
one/two noun-number agreement; one template; Pythia-70M/160M/410M-deduped; joint head-output patching at the target
position; specificity of each read as a set against random, cue-attending and best-ranked other heads, each head's
necessity within its read, and selection against DLA and singleton rankings; not the model's algorithm; no claim of
composition between the heads".

## 1. Why 104

- **103's answer** (`56ae875`). MD-2 v1, frozen before any 410M task prompt, found a read in 410M blind:
  T₄₁₀ = {L07.H02, L07.H10, L17.H04}.
  - On 36 fresh frames (C₃): median `rec` 0.850, with `ins` 0.945 and `blk` 0.755.
  - It won over 103's same-layer control and over the best single-layer set of equal size on 36/36 frames.
  - 103's label was `MULTI_STAGE_READ_TRANSFERS`; H3 (160M) and H4 (70M) held.
- **What 103 left open** (its final report):
  - **Q1, the control.** The same-layer control was weak: in 410M, all ten "random" sets were one forced set. No control
    drew from the whole model.
  - **Q2, the marginal head.** T's third head, L07.H10 (D1 singleton 0.009), may not be needed.
  - **Q3, selection.** The DLA and singleton rankings' top three share T's two main heads, and T beat them by more than
    0.10 in only 8 and 9 of 36 frames (no force).
- **The hypotheses** (each preregistered, each with its own answer; §2):
  - **Specificity (Q1).** The read, as a set, carries the effect beyond three nulls:
    - random sets of the same size from anywhere in the model;
    - sets of other cue-attending heads;
    - the best-ranked other heads: the hardest non-T competitors, with a pass expected by a wide margin (on C₃, 70M's
      best other head stayed at least 0.329 below T in every frame).
  - **Necessity of members (Q2).** Each head of T adds more than the margin: T beats T minus that head.
  - **Selection (Q3).** T beats the DLA and the singleton rankings' top-|T| sets. This is a separate verdict.
- **What is expected, stated before any outcome (§7).**
  - The random and cue-attending nulls are expected to pass almost surely once `CARRIES` holds. They make the control
    honest but carry little new information.
  - The best-other-heads null is the hardest specificity null; a pass is expected by a wide margin.
  - The genuinely uncertain answers are M-410 (L07.H10), M-160 (L11.H00) and SEL-410.

## 2. Hypotheses and predictions

Names avoid 103's H1–H4. Per model: **S-410**, **S-160** and **S-70** (specificity); **M-410** and **M-160** (members;
70M's read has one head); **SEL-410**, **SEL-160** and **SEL-70** (selection).

- **Specificity**, on C₄ (36 fresh frames), per model, gated on `CARRIES` (103 §6.2, unchanged):
  - `BEATS_RANDOM_HEADS`: T beats N-ALL (§4);
  - `BEATS_CUE_ATTENDING_HEADS`: T beats N-CUE (§4);
  - `BEATS_BEST_OTHER_HEADS`: T beats N-BEST (§4).
- **Members** (410M and 160M), gated on `CARRIES`. For each head `h` of T, T beats T − {h}: the head is `NEEDED`, or
  `NOT_SHOWN_NEEDED`.
- **Precedence and families.** `COINCIDES` takes precedence over `NOT_TESTED` (as in 103 revision 5). 70M's member
  outcome is `NONE` (|T| = 1). No correction is applied across the three families: each is a separate preregistered
  answer at one-sided 0.025.
- **Selection,** gated on `CARRIES`. For each of B-DLA and B-TOP (103's definitions: the top-|T| heads over all heads by
  D1 DLA and by D1 singleton, ties canonical), the outcome is one of:
  - `COINCIDES` (equal to T as a set: untested);
  - `BEATS` or `NOT_BEATS`;
  - `NOT_TESTED` (precondition or `CARRIES` failed).
- **Predictions** (no force). The lock records each set's additive proxy, Σ D1 `s_h`, as its prediction; singletons
  understate joints, so these are heuristics.
  - **T's median `rec`** (from C₃): 0.85 (410M), 0.85 (160M), 0.87 (70M).
  - **N-ALL and N-CUE:** per-frame 95th percentiles near the proxies' 95th percentiles: N-ALL 0.002 (410M), 0.011
    (160M), 0.013 (70M); N-CUE 0.051, 0.073, 0.119 (70M enumerates its pool, so its maximum, L05.H07, is its 95th
    percentile). Measured joints may exceed the proxies by a factor of up to about 2.
  - **N-BEST** (proxies):
    - 410M: {L21.H02, L22.H11, L23.H13} 0.150 and {L22.H11, L23.H11, L23.H13} 0.148;
    - 160M: {L09.H03, L10.H09, L11.H07} 0.098 (both rankings);
    - 70M: {L05.H07} 0.119 (both; its C₃ value as 103's B-ATTN was 0.132).
  - **Members** (from C₃ where measured):
    - **410M:**
      - T − L17.H04 = {L07.H02, L07.H10} ≈ 0.35 (C₃'s LOO-L17), so `NEEDED`;
      - T − L07.H02 = {L07.H10, L17.H04} ≈ 0.48–0.50, so `NEEDED`;
      - **T − L07.H10 = {L07.H02, L17.H04} is uncertain:** about 0.73–0.77, a difference near the 0.10 margin.
    - **160M** (C₃'s LOO values 0.407, 0.534, 0.729):
      - L03.H01 and L07.H07 `NEEDED`;
      - **L11.H00 is uncertain:** a difference of about 0.12.
  - **Selection:** 410M `NOT_BEATS` for both rankings; 160M and 70M `COINCIDES` for both.
- **Descriptive** (no force):
  - the greedy path beyond T: 410M {T + L23.H13}, {+ L21.H02}, {+ L22.H11}; 160M T + L10.H09; 70M T + L05.H07;
  - the DLA and singleton rankings' top-k sets, for k = 1, …, 6;
  - 103's B-ATTN and ALL-LAYERS;
  - **U-CUE:** the whole N-CUE pool at once;
  - **U-OUT:** every head not in T at once. These two are upper bounds on redundancy. Late heads in them may carry
    information T has already written, which favours them.
  - Each null's per-frame median, 95th percentile and maximum, and the per-frame rank of T.
  - Results by C₄ frame, with each frame's verb and adjective.

## 3. Data

- **Models.** Pythia-70M, -160M and -410M-deduped, pinned as in 103 (snapshot sha256 in 103's runner). Nothing is
  downloaded.
- **The reads and their tables,** from 103's committed records, bound by file sha256:
  - `md2-record.json` gives T₇₀ and T₁₆₀;
  - `discovery-410m.json` gives T₄₁₀;
  - the same records give each model's D1 attention, singleton and DLA tables, and its greedy path.
  - 103's lock binds them: C₃ `84f9908d…`, the MD-2 record `7cfc95a3…`, the discovery `f46cecb4…`.
  - Nothing is re-estimated. No per-frame quantity from D or C₃ informs C₄'s words.
- **C₄ (confirmation),** 36 frames, chosen in order and without any model:
  - first, 103's checked spares 186, 187 and 188 (the kept rows of 103's check that C₃ did not use), unless the user's
    104 check withdraws one, fresh under G7;
  - then the new candidates (190 onward), kept in the user's 104 check, eligible and fresh, in number order, until C₄
    holds 36;
  - otherwise the freeze stops before anything is written (a shortfall), and the design is revised with a further batch.
- **The new candidates.**
  - **46 are written (190–235).** C₄ needs 33 or 34 of them (with 3 or 2 spares).
  - They follow 103 revision 4 §3's rules for 166–189:
    - the template is "A and B <verb> {cue} <adjective>";
    - the names are new (used by no earlier frame or candidate);
    - the verb is concrete, with a plural object, chosen to take inanimate objects (the user's strict reciprocal rule);
    - the adjective is a single attributive token used by no earlier candidate (101–103) nor by any D frame;
    - they pass 101's tokenizer eligibility rules, continuing the taken map through 103's candidates.
  - **AI flags are advisory, as in 103.** They cover verbs that can take "one another" as an animate object (including
    figurative uses, as in the user's fourth 103 answer), and adjectives with a noun or adverb reading.
- **The human linguistic check** covers the 46 new rows; it records the question the user was asked as its instructions.
  Each row is `keep` or `flag`, a flag needs a reason, and the check is committed before the freeze.
  - The spares carry their 103 decisions, unless the check's `spares` section withdraws one (a flag with a reason). The
    freeze binds 103's check by sha256.
  - **What happened (2026-10-18/19).**
    - The user upheld the 4 AI flags (197, 209, 228, 233).
    - The AI implementation review then rated four kept rows comparable to them: spare 188 ("sharpened", the verb of 209),
      201 ("shredded one another" in argument), 203 ("sparkling", an adverb as in "sparkling clean", like "freezing"), and
      219 ("filled one another in"). The user flagged all four.
    - C₄ is therefore 186, 187, 190–196, 198–200, 202, 204–208, 210–218, 220–227 and 229. The freeze recomputes this and
      decides.
- **Freshness (G7).** No C₄ token sequence may appear among the executed ledgers:
  - **005–025 and 101:** through `load_production_inputs`; 005–019 are not authenticated, as in 102 and 103;
  - **102:** D, C and the contract ledgers, authenticated against 102's committed accounting (12 of 13);
  - **103:** retrodict, discover and confirm (11 of 12 ledgers), authenticated against 103's committed accounting
    digests; the contract ledger (6 neutral raw prompts), against `contract-410m.json`'s `raw_prompts`.

## 4. The specificity nulls (all frozen in the lock before any C₄ prompt)

- **Pools,** in canonical head order (`md1.label_parts`):
  - **N-ALL:** every head not in T.
  - **N-CUE:** every head whose D1 attention from the target to the cue is at least 0.1, in a layer that is not one of
    T's layers. Since `p_t = p_c + 1`, this is previous-token attention to the cue; the pool is thresholded, not matched.
    In 410M it has 97 heads, 80 of them outside every stage layer.
  - The lock refuses a pool with fewer than |T| heads.
- **The sets:**
  - **Enumerated** when the pool has at most `n` distinct |T|-sets (n = 100 for N-ALL, 50 for N-CUE): every distinct set
    once. This applies to 70M (47 and 18 single heads).
  - **Sampled** otherwise:
    - per model and per null, a fresh `torch.Generator().manual_seed(s)`, with s = 20261018 for N-ALL and 20261019 for
      N-CUE;
    - for each of the `n` sets in order, |T| sequential draws, each `int(torch.randint(0, len(remaining), (1,),
      generator=g))` over the remaining pool (canonical order, the drawn head removed);
    - each set stored sorted. Sets may repeat; a repeated set is measured once, and its value is used for each copy.
  - The lock records every set, and confirm's preflight re-derives them. The sets are pinned by the sha256 of
    `pm.canonical_json` of each null's list of sorted sets, in draw or enumeration order. These were computed from 103's
    committed tables with this rule, and reproduced independently by the AI re-check; the lock refuses other sets:
    - 70M N-ALL (enumerated, 47): `246f65650739a32658f170c08c345aec4a92ad5a3fdf4b18809fb44d327cc335`;
    - 70M N-CUE (enumerated, 18): `e66443ea99845ba6368b3583643abfe2b30b28f836b41f43e47fe722e8029d38`;
    - 160M N-ALL (sampled, 100): `70f907028b59627c20094e39010b1ee20a84f57833c9bd33003738b836f61279`;
    - 160M N-CUE (sampled, 50): `223d0c6ec4802fe4517e4be55511a1d72a68bdc5f5392ad86ef57f700e29df5c`;
    - 410M N-ALL (sampled, 100): `472a32be9da2a6bf6fa2cf25debd4c53bdff4a3a4c33e29129a276bce534aaf0`;
    - 410M N-CUE (sampled, 50): `a6a34b0459e67ced8f2efee61afefb88972afdc1af419c53573b48db23c9b0f1`.
- **70M's N-CUE subsumes its N-BEST.** For 70M, N-CUE's value is the per-frame maximum of its 18 heads, which include
  L05.H07. So `BEATS_CUE_ATTENDING_HEADS` implies `BEATS_BEST_OTHER_HEADS`, and row 6 cannot occur for 70M.
- **N-BEST:** two deterministic sets of |T| heads not in T:
  - the top |T| by D1 singleton (`md2.top_k`, ties canonical);
  - the top |T| by D1 DLA.

  N-BEST's per-frame value is the larger of the two sets' `rec_f`. These are the strongest non-T competitors by the
  rankings 103 used. For 410M they are also the heads MD-2's own stages would add after T (L21–L23).
- **The per-frame null value** for N-ALL and N-CUE is the nearest-rank 95th percentile of the sets' `rec_f`: the
  ⌈0.95·n⌉-th smallest, computed in exact arithmetic (`Fraction`). That is the 95th of 100, the 48th of 50, the 45th of
  47 and the 18th of 18. A weak frame counts as a loss.

## 5. The measure and the statistics

- **The measure.** 103 §6.1, unchanged:
  - joint head-output install and block at `p_t`, with sources from the frame's plain `one`/`two` runs;
  - `ins` is sufficiency, `blk` necessity, `rec = ½(ins + blk)`;
  - a weak frame (`Δc_full > −1` nat) takes −∞ in every median and counts as a loss in every count and comparison.
- **Unchanged from 103 §6:**
  - `CARRIES`, with its sub-labels (`CARRIES_SUFFICIENCY_ONLY`, `CARRIES_NECESSITY_ONLY`, `NOT_CARRIES`);
  - the precondition: at least 30 non-weak frames;
  - the margin sign test: a win is `rec_f(T) − x_f > 0.10`; ties, zero differences and weak frames lose; exact
    one-sided binomial at n = 36.
- **Families and error control.** Per model, after the precondition and `CARRIES` (gatekeeping), Holm at one-sided
  α = 0.025 within each family:
  - **specificity:** `BEATS_RANDOM_HEADS`, `BEATS_CUE_ATTENDING_HEADS` and `BEATS_BEST_OTHER_HEADS` (m = 3, so 26, 26 and
    25 wins);
  - **members:** one test per head of T (m = |T|);
  - **selection:** the non-coinciding rankings (m ≤ 2).
  - The three models are separate.
  - Holm is conservative here: row 7's claim is an intersection, which each test at α alone would support. A model can
    therefore read `NOT_SPECIFIC` while every null was beaten at 25 wins. The report shows the raw counts.
- **Reported, with no force:**
  - frame-bootstrap 95 % intervals for every median: `rec`, `ins` and `blk` (10,000 resamples, seed 20261017, nearest
    rank ⌈pN⌉);
  - each null's per-frame median, 95th percentile and maximum, and T's per-frame rank among its sets (how many sets T
    exceeds);
  - each set's measured median `rec` against its preregistered proxy (for the null sets: the five largest measured, and
    their proxies);
  - for each head of T, the number of frames with `rec_f(T) − rec_f(T − {h}) > 0` (a margin-0 count).

## 6. Outcomes

**The specificity answer, per model** (the first matching row applies; 160M's and 70M's labels take `T160_` and
`T70_`):

| # | condition | label |
|---|---|---|
| 1 | an incident in that model's runs (an interrupted run included) | `NOT_EVALUABLE_INCIDENT` |
| 2 | the precondition fails | `CONFIRMATION_NOT_EVALUABLE` |
| 3 | not `CARRIES` | `READ_NOT_REPLICATED` (with the `CARRIES` sub-label) |
| 4 | `CARRIES`; not `BEATS_RANDOM_HEADS` | `READ_NOT_SPECIFIC_VS_RANDOM_HEADS` |
| 5 | `CARRIES` and random beaten; not `BEATS_CUE_ATTENDING_HEADS` | `READ_NOT_SPECIFIC_VS_CUE_ATTENDING_HEADS` |
| 6 | `CARRIES`, random and cue-attending beaten; not `BEATS_BEST_OTHER_HEADS` | `READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS` |
| 7 | `CARRIES` and all three nulls beaten | `READ_SET_SPECIFIC` |

- **The positive-control suffix,** as in 103 S-B, applies to 410M's and 160M's rows 3–7, and to their tested member
  outcomes and selection verdicts (`NEEDED`, `NOT_SHOWN_NEEDED`, `BEATS`, `NOT_BEATS`; never to `COINCIDES` or
  `NOT_TESTED`):
  - `_POSITIVE_CONTROL_FAILED` when 70M's T is evaluable and not `CARRIES`;
  - `_POSITIVE_CONTROL_NOT_EVALUABLE` when it is not evaluable.
- **Appended to every answer from row 3 on:**
  - each null's outcome (`BEATS`, `NOT_BEATS` or `NOT_TESTED`);
  - the member family's per-head outcome (`NEEDED`, `NOT_SHOWN_NEEDED` or `NOT_TESTED`);
  - the `CARRIES` sub-label.
- **The selection verdict,** per model and beside the specificity answer: B-DLA's and B-TOP's outcomes (`COINCIDES`,
  `BEATS`, `NOT_BEATS` or `NOT_TESTED`). It changes no specificity label, and no specificity label changes it. In rows 1
  and 2 a coinciding set still reads `COINCIDES`, and the others `NOT_TESTED`.
- **104's answer** is 410M's specificity label, its member outcomes, and its selection verdict.
- **The final report** states, for each of 103's open questions Q1–Q3, 104's outcome and what remains open.
- **Readings:**
  - **`READ_SET_SPECIFIC`:** the read, as a set, carries the effect beyond random, cue-attending and best-ranked other
    heads.
  - **`NEEDED`:** removing the head costs more than the margin in enough frames.
  - **Selection `NOT_BEATS`:** a simple ranking does about as well; MD-2 is not shown to select better.
  - No label says that a head outside T has no causal role, or that T is the model's algorithm. "Read" stays
    correlational: previous-token attention to the cue, with no position test.

## 7. Power and expectation (stated before any outcome)

- **The random and cue-attending nulls are nearly implied by `CARRIES`.**
  - With the margin, a win needs `null_f < rec_f(T) − 0.10`.
  - On 103's tables the nulls' sets have proxies of at most 0.052 (410M), and on C₃ neither non-T set measured (R,
    B-ATTN) came within 0.59 of T₄₁₀ in any frame.
  - So, given `CARRIES`, a failure needs at least 6 of N-ALL's 100 sets, or 3 of N-CUE's 50, to carry 40 % of the shift
    in the same frames.
  - These two tests make the control honest; they add little information.
- **N-BEST is the hardest specificity null, and a pass is expected by a wide margin.** Its proxies are 0.15 (410M),
  0.098 (160M) and 0.119 (70M), with measured joints perhaps up to about 0.3, against T's 0.85.
- **The member tests are uncertain where predicted:** 410M's L07.H10 and 160M's L11.H00, each near the 0.10 margin.
- **Selection:** `NOT_BEATS` is expected for 410M (on C₃ the wins were 8 and 9).
- **Holm's counts** at n = 36: m = 1 needs 25 wins; m = 2 needs 26 and 25; m = 3 needs 26, 26 and 25. The one-sided
  p is 0.0144 at 25 wins, 0.0057 at 26 and 0.0020 at 27.

## 8. Phases and run policy

| phase | runs | writes |
|---|---|---|
| `validate` | nothing: the inputs, pins, 103's records and digests, G7's sources, the candidates' eligibility, the measurement modules' digests | — |
| `freeze` | the tokenizer only, after the committed human check | `confirmation-104.json` (C₄) |
| `reproduce` | per model, T's install and block on the 36 spent D frames (144 runs per model), through confirm's own measure code | `reproduction.json` |
| `lock` | no forward pass | the reads, every null set and arm, the predictions, the manifests, §5–6's rules: `preregistration-lock.json`, `preregistration.md` |
| `confirm` | every C₄ patch, once: 70M, then 410M, then 160M | `confirm-result.json` |
| `report` | no forward pass; every score recomputed from the saved contrasts | `report.md` |

- **`reproduce`** spends no fresh data: per model, 144 runs on D's sequences, plus a 4-run smoke test.
  - **Before any run,** `one_two_prompts(frame)` must give the token sequences of `inputs.d_prompts(frame)["ref"/"two"]`
    for all 36 D frames.
  - **Per model and frame, it compares:**
    - (a) the fresh `one` and `two` contrast vectors with the archive's, exactly (`torch.equal`). The archives are 102's
      `retrodict-p70-a1.pt` and `discover-p160.pt` and 103's `discover-p410.pt`, each checked by its committed sha256;
    - (b) the fresh results of T's heads at `p_t` with the archive's slices (`torch.equal`);
    - (c) T's `rec` with 103's committed `per_frame`, within 1e-9.
  - **The outcomes:**
    - all three hold: a pass;
    - (a) or (b) fails: `REPRODUCE_ENVIRONMENT_MISMATCH`, not a code defect. The record keeps the largest differences.
      104 stops for a review and goes on only by a design revision that states how (for example, re-deriving the
      archives under today's environment), reviewed before any re-run;
    - (a) and (b) hold and (c) fails: a code defect, fixed by a reviewed re-run. A second ends 104;
    - an interrupted run, or one that ends in an incident, re-runs with a committed review.
  - **The smoke test.** U-OUT patches up to 381 heads at once, while 103's largest patch was 32. So `reproduce` also
    installs and blocks U-OUT on two D frames per model; the patches must land exactly and complete.
  - `reproduce` saves its measurements (a `.pt`, bound by sha256 in its record), so its numbers recompute without a
    re-run.
  - The lock binds `reproduction.json`, and confirm's preflight checks it.
  - **A re-run after the lock.** Until the lock is committed and while confirm has not started, a reviewed re-run of
    `reproduce` (or of `lock` after a runner fix) removes the uncommitted lock and its rendering first; the state's lock
    block goes with them.
- **The code.** Every file whose sha256 103's discovery record binds must be unchanged: its `code_sha256` lists the 37
  files of `src/neural_decompiler`, 102's runner and 103's runner.
  - `validate`, `reproduce`, `lock` and confirm's preflight check this.
  - 104's new code lives only in 104's runner (and new files). It is bound by the reproduction gate and by its own digest
    in the lock.
- **No contract and no discovery.** The reads are 103's, and 103's 410M contract holds for the same measurement modules
  (checked above).
- **The order.** 70M, then 410M, then 160M. The positive control (about 3–5 min) completes first, so an interruption
  late in the run cannot leave 410M's answer suffixed `_POSITIVE_CONTROL_NOT_EVALUABLE`.
- **Run policy, as 103's:**
  - each run is marked with an id before its first ledger, and records are written before the state;
  - an interrupted run is withdrawn (no ledger), restored (a verified record with its id) or recorded as an incident;
  - confirm runs once, detached and polled, after a preflight that writes nothing on refusal (it re-derives the null
    sets, the manifests and the bindings);
  - each model's results are persisted as it completes;
  - an interruption before the first confirm ledger withdraws the run;
  - every committed record gets an independent AI integrity review first.
- **Runtime.** Distinct sets are measured once: 60 for 70M, 171 for 410M and 164 for 160M. That is 4,392 + 12,384 +
  11,880 = 28,656 confirm runs, about 70 min in all (about 50 on 410M), plus `reproduce`'s 444 runs. Memory and disk are fine: about
  10 MB of `.pt` per model. A keep-awake (`caffeinate -i`) holds during every model phase.

## 9. Gates and integrity (as in 103)

- **G0:** every number recomputes from the saved measurements: the confirm `.pt` files, by `report`.
- **G7:** C₄'s freshness against every executed ledger (005–025, 101, 102, 103, and 104's own `reproduce`).
  - The guards: C₄ in every phase before `confirm`; 102's C and reserve, and 103's C₃, always.
  - A barrier in confirm's preflight.
  - C₄ must share no sequence with 102's C or reserve or with 103's C₃ (checked with C₄'s structure).
  - Confirm's preflight requires 102's ledgers authenticated except its contract ledger, and all of 103's.
- **Inputs:** the digest of D's frames, labels and nouns (102's `inputs_digest`) equals 103's MD-2 record's, and the lock
  binds it.
- **Environment:** the pinned snapshots, 020's runtime and versions, 4 threads.
- **Code:** the measurement modules' digests and the reproduction gate (§8).
- **Execution safety:** the run lock; atomic, durable records; the guarded launcher with its write and model
  allow-lists.

## 10. Known limits

- **The random and cue-attending nulls are nearly implied by `CARRIES`** (§7). The specificity claim rests on N-BEST.
- **Specificity among attention-head outputs only.** An MLP or the residual stream could carry the same information.
- **N-CUE's criterion is previous-token attention to the cue,** thresholded at MD-2's 0.1 on D1's medians; it is not
  matched in strength.
- **Singletons understate joints,** so the proxies are heuristics.
- **The redundancy arms favour non-T heads.** U-CUE and U-OUT include late heads that may carry T-mediated information,
  so they are generous to non-T heads.
- **No composition, no position test.** Joint patching does not test dependence between heads.
- **Narrow scope:** one template, one behavior, one model family. C₄'s verbs, like C₃'s, are not D's distribution. The
  forced same-layer R of 103 is replaced by N-ALL and N-CUE, not re-tested (an N-ALL draw reaches the other heads of T's
  layers about 8 % of the time).

## 11. Decisions taken under the user's delegation

- The null sizes (100 and 50) and seeds; the 95th percentile; N-BEST's two rankings; the member margin (103's 0.10).
- The order of confirm (70M, 410M, 160M).
- The reproduction gate, and its 1e-9 tolerance.

## 12. Changes in revision 2

| review finding | change |
|---|---|
| B1: the decisive tests nearly implied; the label overclaims | N-BEST added as a decisive null (row 6); §1 and §2 reworded to what is tested; row 7 `READ_SET_SPECIFIC`; the scope string says "as a set"; §7's power statement; §10 |
| B2: the rankings untested | a preregistered selection verdict beside the specificity answer, by the user's choice ("Separate verdict"); the predictions; the authorization quoted |
| S1: small pools | enumeration when the pool has at most n distinct sets (70M); the lock refuses a pool smaller than \|T\| |
| S2: the draw | the primitive, the generators, the canonical order, sorted storage, repeats measured once, the exact nearest rank |
| S3: the nulls' predictions | each set's proxy recorded in the lock; numeric predictions in §2; measured against predicted in the report |
| S4: the member test | the member family, preregistered, with predictions |
| S5: the code paths | the measurement modules' digests; the `reproduce` gate on spent D |
| S6: the candidates | 46 written; the shortfall remedy; no per-frame quantity informs the words; results reported by verb and adjective |
| S7: N-ATT mislabelled | renamed N-CUE; previous-token attention stated (§4, §10) |
| S8: redundancy | U-CUE and U-OUT, descriptive |
| S9: the answer's structure | every outcome appended; the 70M suffix kept; the final report addresses Q1–Q3 |
| N1, N2 | Holm's counts corrected; the intersection's conservatism stated |
| N3 | the arms listed for each model (§2), and the runtime from them |
| N4 | the forced R's replacement stated (§10) |
| N5 | G7's sources, and 103's file digests bound |
| N6 | the runtime told to the user (the authorization's second answer); keep-awake |
| N7 | 410M runs first |
| N8 | hypothesis names S-, M- and SEL- |
| N9 | §10's limits |

## 13. Changes in revision 3

| re-check finding | change |
|---|---|
| R-S1: the reproduction gate | §8: the sequence check; (a) the contrasts and (b) the head results against the archives, exactly; (c) the joints within 1e-9; an environment mismatch kept apart from a code defect |
| R-S2: the code binding | §8: every file 103's discovery record binds (37 package files and both runners); 104's code bound by its own digest |
| R-S3: the order and the suffix | §8: 70M, then 410M, then 160M; §6: the suffix qualifies the member and selection outcomes too |
| R-S4: C₄'s guard and the barrier | §9: C₄ guarded in every phase before `confirm`; 104's own ledgers in the barrier |
| R-N1 | §3: 103's contract ledger authenticated against `contract-410m.json`'s `raw_prompts` |
| R-N2 | §1 and §7: N-BEST's expectation stated; the genuinely uncertain answers named; "neither non-T set measured on C₃" |
| R-N3 | §4: for 70M, N-CUE subsumes N-BEST, and row 6 cannot occur |
| R-N4 | §5: the margin-0 count per member |
| R-N5 | §2: `COINCIDES` before `NOT_TESTED`; 70M's members `NONE`; no correction across families |
| R-N6 | the user's check covered all 46 rows (authorization, third answer) |
| R-N7 | §6: the final report answers Q1–Q3 |
| R-N8 | §4: the six null-set digests pinned (reproduced independently) |
| R-N9 | §8: U-OUT's smoke test in `reproduce` |

## 14. Changes in revision 4

| source | change |
|---|---|
| the user's answer to the implementation review's advisory | §3: 188, 201, 203 and 219 flagged; a spares section in the check; C₄'s composition |
| S1: re-runs after an uncommitted lock | §8: the uncommitted lock removed before a reviewed re-run |
| S2: the report | §5: the nulls' per-frame summaries and T's ranks, the `ins`/`blk` intervals, the proxies against the measured |
| N1 | the preregistration names the lock's design revision |
| N2, N3 | §6: rows 1–2 carry the selection verdict; the suffix never on `COINCIDES` or `NOT_TESTED` |
| N4, N5, N6 | §9: the inputs digest bound; C₄ disjoint from the guarded sets; authentication enforced in the preflight |
| N7 | §8: an environment mismatch's magnitudes, and its route (a reviewed design revision) |
| N8, N9, N10 | the runner: absolute review paths; `validate` checks the 104 check; tests |
| N11 | §8: `reproduce` saves its measurements |
| N12 | §8: the runtime by model |
| N13 | §3: the check records the question the user was asked |

