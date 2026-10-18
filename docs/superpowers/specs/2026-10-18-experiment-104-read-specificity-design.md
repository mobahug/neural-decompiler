# Experiment 104 design: are 103's reads specific against proper controls?

**Design revision 1 (2026-10-18), proposed.**
- It follows 103 (closed at `56ae875`).
- Authorization: `experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md`. The user chose "Strong
  controls on 410M": the same frozen reads, tested once on new fresh frames against proper controls. No download; the
  phases run as 103's did; the human linguistic check of the new frames is the user's.
- Every review of this design will be an AI review (Claude), not human validation.

**Scope** (the string every record carries): "104 v1; the reads MD-2 v1 locked in 103 (no new discovery); coordinated
one/two noun-number agreement; one template; Pythia-70M/160M/410M-deduped; joint head-output patching at the target
position; controls: random equal-size head sets from all layers and attention-matched sets from other layers; the
reads' specificity, not the model's algorithm; no claim of composition between the heads".

## 1. Why 104

- **103's answer** (`56ae875`). MD-2 v1, frozen before any 410M task prompt, found a read in 410M blind:
  T₄₁₀ = {L07.H02, L07.H10, L17.H04}. On 36 fresh frames (C₃), the read gives:
  - median recovery 0.850, with sufficiency 0.945 and necessity 0.755;
  - wins over 103's same-layer control and over the best single-layer set of equal size on 36/36 frames.
  - The label was `MULTI_STAGE_READ_TRANSFERS`; H3 (160M) and H4 (70M) held.
- **What 103 left open** (its final report, from the AI confirmation review):
  - **The same-layer control was weak.** In 410M, outside T, only three heads of L7 and L17 attend to the cue, so all ten
    "random" sets were one forced set, {L07.H09, L07.H13, L17.H00}. 70M's R was in effect one set too.
  - **No control drew from the whole model.** Every comparison set came from T's own layers or from rankings.
  - **Rankings converge with MD-2.** The DLA and singleton rankings' top three share T's two main heads, and T's third head
    (L07.H10, D1 singleton 0.009) is marginal.
- **The hypothesis.** The effect is specific to the found heads. Two nulls test it:
  - no random set of the same size, drawn from anywhere in the model, comes close;
  - no set of other cue-attending heads comes close either (the heads MD-2's own criterion would call reads, outside T's
    layers).

  On spent data, every head outside T has a D1 singleton recovery of at most 0.059 (410M), 0.071 (160M) or 0.119
  (70M). So the nulls are expected near 0, and a failure would be informative.

## 2. Hypotheses and predictions

- **H1 (410M, primary).** On C₄, 36 fresh frames, T₄₁₀:
  - meets 103's `CARRIES` (§6.2 of 103's design, unchanged);
  - beats the all-layer random null N-ALL (§4);
  - beats the attention-matched null N-ATT (§4).
- **H2 (160M)** and **H3 (70M).** The same three tests for T₁₆₀ = {L03.H01, L07.H07, L11.H00} and T₇₀ = {L03.H04}, as
  separate families.
- **Predictions** (no force; from 103's C₃):
  - T's median `rec` is about 0.85 (410M), 0.85 (160M) and 0.87 (70M).
  - Each null's per-frame 95th percentile stays below 0.15 in most frames, on the spent singletons.
- **Descriptive** (no force):
  - **T minus its marginal head:** for 410M, {L07.H02, L17.H04}.
  - **The greedy path beyond T** (103's discovery): 410M's {T + L23.H13}, {+ L21.H02} and {+ L22.H11}.
  - **Rankings:** the DLA and the singleton rankings' top-k sets for k = 1, …, 6.
  - **103's comparison arms:** B-ATTN and ALL-LAYERS.
  - The per-frame rank of T among each null's sets, and the frames where T exceeds every set of a null.

## 3. Data

- **Models.** Pythia-70M, -160M and -410M-deduped, pinned as in 103. 410M is already downloaded; nothing is downloaded.
- **The reads and the tables,** from 103's committed records, bound by sha256:
  - `md2-record.json` gives T₇₀ and T₁₆₀;
  - `discovery-410m.json` gives T₄₁₀;
  - the same records give each model's D1 attention, singleton and DLA tables, which the controls and rankings use.

  No read, table or threshold is re-estimated.
- **C₄ (confirmation),** 36 frames, chosen in order and without any model:
  - first, 103's checked spares 186, 187 and 188, kept in the user's 103 check and fresh under G7;
  - then new candidates (190 onward), kept in the user's 104 check, eligible and fresh, in number order, until C₄
    holds 36;
  - otherwise the shortfall rule applies: the freeze stops before anything is written.
- **The new candidates.** They follow 103 revision 4 §3's rules for 166–189:
  - the template is "A and B <verb> {cue} <adjective>";
  - the names are new (used by no earlier frame or candidate);
  - the verb is concrete, with a plural object, chosen to take inanimate objects (the user's strict reciprocal rule);
  - the adjective is a single attributive token used by no earlier candidate (101–103) nor by any D frame;
  - they pass 101's tokenizer eligibility rules, continuing the taken map through 103's candidates.
  - AI flags are advisory, as in 103: verbs that can take "one another" as an animate object, and adjectives with a noun
    or adverb reading.
- **The human linguistic check** covers the new candidates. Each row is marked `keep` or `flag`, with a reason for a flag,
  and the check is committed before the freeze. The three spares carry their 103 decisions, bound by sha256.
- **Freshness (G7).** No C₄ token sequence may appear among the executed ledgers: 005–025, 101, 102 and 103 (103's
  confirm on C₃ included).

## 4. The controls (all frozen in the lock before any C₄ prompt)

- **N-ALL, the all-layer random null.**
  - It has 100 sets of |T| heads each.
  - Each set is drawn uniformly, without replacement within the set, from the model's heads not in T, over all layers.
    Sets may repeat.
  - The generator is `torch.Generator().manual_seed(20261018)`; the sets are drawn in order, and within a set the heads
    are drawn one after another from the canonically ordered pool.
- **N-ATT, the attention-matched null.**
  - It has 50 sets of |T| heads each.
  - They are drawn the same way, with the generator seeded 20261019, from the heads whose D1 attention from the target to
    the cue is at least 0.1 (MD-2's read criterion) and whose layer is not one of T's layers.
  - For 70M (|T| = 1) each set is one head, so the 50 draws repeat heads of an 18-head pool.
- **The per-frame null value.** In each frame, the null's value is the 95th percentile of its sets' `rec_f`, by nearest
  rank: the ⌈0.95·n⌉-th smallest (the 95th of 100; the 48th of 50). A weak frame counts as a loss, as in 103.
- **The decisive comparisons,** per model, after `CARRIES` passes (gatekeeping):
  - **`BEATS_ALL_LAYER_NULL`:** T beats N-ALL's per-frame 95th percentile.
  - **`BEATS_ATTENTION_MATCHED_NULL`:** T beats N-ATT's per-frame 95th percentile.

  Each uses 103's margin sign test (`rec_f(T) − null_f > 0.10` counts a win; ties, zero differences and weak frames
  lose; exact one-sided binomial). Holm at one-sided α = 0.025 applies within the model's family of these two tests.
- **Descriptive arms** (§2). They take no part in any label.

## 5. The measure and the statistics

- **The measure.** 103's measure, unchanged (103 §6.1): joint head-output install and block at `p_t`, with sources from
  the frame's plain `one`/`two` runs. `ins` is sufficiency, `blk` necessity, `rec = ½(ins + blk)`. A weak frame
  (`Δc_full > −1` nat) takes −∞.
- **Unchanged from 103 §6:**
  - `CARRIES`: median `rec` ≥ 0.60, `rec` ≥ 0.50 in at least 27 frames, and both shares' medians ≥ 0.50;
  - the precondition: at least 30 non-weak frames;
  - the margin and the exact binomial.
- **Reported, with no force:**
  - frame-bootstrap 95 % intervals for every median (10,000 resamples, seed 20261017, nearest rank);
  - for each null, the per-frame rank of T among its sets;
  - the frames where T exceeds the null's maximum;
  - the null's per-frame median and 95th percentile.

## 6. Outcomes (per model; the first matching row applies)

| # | condition | label (410M; 160M and 70M take `T160_` and `T70_`) |
|---|---|---|
| 1 | an incident in that model's runs (an interrupted run included) | `NOT_EVALUABLE_INCIDENT` |
| 2 | the precondition fails | `CONFIRMATION_NOT_EVALUABLE` |
| 3 | not `CARRIES` | `READ_NOT_REPLICATED` |
| 4 | `CARRIES`; not `BEATS_ALL_LAYER_NULL` | `READ_NOT_SPECIFIC_VS_RANDOM_HEADS` |
| 5 | `CARRIES` and `BEATS_ALL_LAYER_NULL`; not `BEATS_ATTENTION_MATCHED_NULL` | `READ_NOT_SPECIFIC_VS_CUE_READERS` |
| 6 | `CARRIES`, `BEATS_ALL_LAYER_NULL` and `BEATS_ATTENTION_MATCHED_NULL` | `READ_SPECIFIC_AGAINST_PROPER_NULLS` |

- **104's answer** is 410M's label.
- No label says that a head outside T has no causal role, or that T is the model's algorithm.
- "Read" stays correlational, as in 103: attention from the target to the cue, with no position test.

## 7. Power (stated before any outcome)

- **T.** On C₃, T's `rec` was ≥ 0.698 in every frame (410M), ≥ 0.701 (160M) and ≥ 0.611 (70M).
- **The nulls.** On spent D, the strongest single head outside T recovers 0.059 (410M), 0.071 (160M) and 0.119 (70M), and
  the mean is ≤ 0.004. So a 3-head set can reach about 0.15 only if it draws the two or three strongest outside heads,
  which is rare under N-ALL. N-ATT's pool contains them, so its 95th percentile is the harder null.
- **Expectation.** Both decisive tests pass in all three models (25 of 36 wins suffice at m = 2; Holm needs 26 and 25).
  A failure of N-ATT would mean that other cue-reading heads carry the effect about as well. That would refute
  "specific" in the sense 103 used.

## 8. Phases and run policy

| phase | runs | writes |
|---|---|---|
| `validate` | nothing: the inputs, pins, 103's records and archives, G7's sources, the candidates' eligibility | — |
| `freeze` | the tokenizer only, after the committed human check | `confirmation-104.json` (C₄) |
| `lock` | weights only (no forward pass) | the reads, the null sets, every arm, the manifests, §5–6's rules: `preregistration-lock.json`, `preregistration.md` |
| `confirm` | every C₄ patch, once, for 70M, 160M and 410M | `confirm-result.json` |
| `report` | no forward pass; every score recomputed from the saved contrasts | `report.md` |

- **No contract and no discovery.** The reads are 103's, and 103's 410M contract holds for the same code paths. The lock
  binds 103's committed records by sha256.
- **Run policy, as 103's:**
  - each run is marked with an id before its first ledger, and records are written before the state;
  - an interrupted run is withdrawn (no ledger), restored (a verified record with its id) or recorded as an incident;
  - confirm runs once, detached, after a preflight that writes nothing on refusal;
  - each model's results are persisted as it completes;
  - an interruption before the first ledger withdraws the run.
- **Commits.** Each committed record gets an independent AI integrity review before its commit, under the user's
  authorization.
- **Runtime.** About 11,800 runs per model, with 163 arms on 36 frames: about 48 min on 410M, 14 min on 160M and 6 min
  on 70M.

## 9. Gates and integrity (as in 103)

- **G0:** every number recomputes from the saved measurements (the confirm `.pt` files, by `report`).
- **G7:** C₄'s token-sequence freshness, the guards (102's C and reserve, and 103's C₃, which are never run) and a
  barrier in confirm's preflight.
- **Environment:** the pinned snapshots, 020's runtime and versions, 4 threads.
- **Execution safety:** the run lock; atomic, durable records; the guarded launcher with its write and model
  allow-lists.

## 10. Known limits

- **Specificity is among attention-head outputs only.** An MLP or the residual stream could carry the same information;
  that is not tested.
- **N-ATT's pool depends on the 0.1 attention criterion,** which is MD-2's own, and on D1's medians.
- **No composition and no position test.** Joint patching does not test dependence between heads.
- **Narrow scope:** one template, one behavior, one model family. C₄'s verbs, like C₃'s, are not D's distribution.
- **Not a test of selection value.** If both nulls pass, the claim is that the found heads are specific, not that MD-2
  selects better than a DLA ranking; the rankings stay descriptive.
