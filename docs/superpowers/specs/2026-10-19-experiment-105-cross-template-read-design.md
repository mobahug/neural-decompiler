# Experiment 105: does the blindly found read survive a different sentence frame? (design, revision 2)

- **Date:** 2026-10-19.
- **Authorization:** `experiments/105-cross-template-read/evidence/authorization-2026-10-19.md`. The user made two
  choices:
  - "New template, blind";
  - after the AI review of revision 1, "Prepositional frame".
- **Predecessors:**
  - 103 found T₄₁₀ = {L07.H02, L07.H10, L17.H04} blind with MD-2 v1 (closed `56ae875`).
  - 104 tested it on fresh frames (closed `999c84f`). As a set it was specific against disjoint head sets. L07.H02 and
    L17.H04 were each `NEEDED`, and L07.H10 `NOT_SHOWN_NEEDED`. MD-2 was not shown to select better than D1 rankings.
- **Reviews.** Every review of this design is an AI review unless a human is named. Revision 1's review is verbatim in
  `2026-10-19-experiment-105-design-reviews.md`; §15 lists what changed.

## 1. Why 105

102–104 tested one sentence frame: "A and B <verb> {cue} <adjective>" (template 1). The cue (`one`/`two`) fixes the number
of the noun the model predicts after the adjective. 104's final report names the main limits: one template, one
behavior, one model family, and one blind transfer.

**Q4, the recipe.** Does MD-2 v1, frozen, find a read blind in a second sentence frame?

**Q5, the read.** Is 410M's read tied to template 1's frame, or does the same small set of heads carry the cue's effect
when the frame changes?

**The two templates differ in:**
- the subject: two coordinated names, against a singular definite common noun;
- the verb: transitive, against prepositional;
- the role of the noun phrase that holds the cue: direct object, against object of a preposition.

**Held fixed:**
- the cue directly before the adjective (adjacency);
- the cue words;
- the adjective token.

**What 105 cannot test (stated to the user before the check; §12).** In every template the frozen code allows, the cue
is the token directly before the adjective. So 105 cannot tell a head that reads number from a head that copies the
previous token. Its claim, whichever way it falls, is about invariance of the localization to the sentence frame, not a
"general number read".

## 2. Template 2 and the paired design

**Template 2:** "The <occupation> <verb> <preposition> {cue} <adjective>", for example "The florist worked with {cue}
lovely".
- The model predicts the noun after the adjective.
- The measure is 102–104's: the contrast between the plural and singular forms of the 80 exposed nouns at the adjective
  position `p_t`.
- Some verb phrases have two particle tokens: "gave up on", "ran out of" (a spare).
- The code-level template id is `coordinated-adjective`, which means "one adjective token after the cue" (`pm.Frame`
  enforces it).
- The frames are named `np-prep-105-<number>`.

**The constraint.** `pm.Frame.__post_init__` admits a coordinated frame only with exactly one token after the cue, and
`plural_mechanism.py` is a bound file. So `p_t = p_c + 1` in every template. `ri.candidate_status` requires `p_c` from 4
to 7.

**The pairing:**
- **D₂** (discovery) uses all 36 adjectives of 103's C₃.
- **C₂** (confirmation) uses all 36 adjectives of 104's C₄.
- Each adjective goes into a new template-2 sentence. Every adjective of each set is used, so no per-frame result chose a
  word. Each pair shares the token at `p_t`, the cue and the adjacency; it differs in everything before the cue.
- **What the pairing isolates and what it costs:**
  - It isolates the effect of the frame.
  - It narrows the generalization: 105 varies the frame, not the adjective.
  - C₂'s cue–adjective bigrams were run in all three models as C₄. So T₄₁₀'s and the smaller reads' outcomes on C₂ are
    partly predictable from C₄, by design.

## 3. Hypotheses and predictions (all before any template-2 prompt has run on any model)

### H1, the recipe (410M, blind)

MD-2 v1, frozen (version, thresholds and code as 103 bound them), runs once on 410M over D₂ and returns a read T₂.

**Predictions:**
- a read is found;
- the behavior holds (`Δc_full ≤ −1` nat in at least 30 of 36 frames);
- T₂'s stage layers are exactly {7, 17}. This is checked mechanically and reported, with no force.

The possible stops are `BEHAVIOR_ABSENT`, `PROFILE_UNDEFINED`, `NO_STAGE`, `NO_COMPACT_READ` and `NOT_REPLICATED`.

### H2, sameness (a secondary observation, qualified by §5's calibration)

H2 is computed only when MD-2 returns a read (`chain.stop is None`):

| outcome | condition |
|---|---|
| `CORE_SAME` | T₂ contains both L07.H02 and L17.H04 |
| `CORE_PARTIAL` | exactly one of them |
| `CORE_NEITHER` | neither (T₂ ∩ T₄₁₀ is reported, since L07.H10 may still be shared) |
| `NO_READ` | a stop or an incident; a `NOT_REPLICATED` candidate's overlap with T₄₁₀ is reported, with no force |

- Recorded with each outcome: `EXACT` if T₂ = T₄₁₀; |T₂|; T₂'s stage layers.
- **Prediction:** `CORE_SAME`, with moderate confidence (about 3 : 2). The computation at the adjective is local. But the
  prepositional frame changes the noun phrase's role, and with it, possibly, which heads write the cue's number.
- `EXACT` carries no prediction: L07.H10 is marginal (103: L07.H02 covered 0.4926 of Δ₇, just under the 0.5 rule that
  admitted L07.H10).

### H3, T₂ on fresh frames (410M; only if T₂ is found)

On C₂ (36 fresh template-2 frames), the tests are 104's:
- `CARRIES`;
- N-ALL, N-CUE and N-BEST;
- members;
- selection (B-DLA, B-TOP).

They are computed with D₂'s tables. **X-T410** (T₂ against T₄₁₀ itself) is a separate family (§7).

**Conditional predictions:**
- **T₂'s label:**
  - `READ_SET_SPECIFIC`, with a median `rec` of about 0.85.
- **Members:**
  - `NEEDED` for every head of T₂ that 104 found needed (L07.H02, L17.H04);
  - no prediction for other heads.
- **B-DLA and B-TOP:**
  - `NOT_BEATS` if they share both core heads with T₂;
  - `COINCIDES` if equal.
- **X-T410:**
  - T₂ = {L07.H02, L17.H04}: `NOT_BEATS`, since T₄₁₀ ⊃ T₂ (on C₄, T₄₁₀ − L07.H10 measured 0.756 against T₄₁₀'s 0.858);
  - T₂ = T₄₁₀ plus late heads: `NOT_BEATS` (GREEDY+1 measured 0.902 against 0.858 on C₄, below the margin);
  - T₂ = T₄₁₀: `COINCIDES`;
  - otherwise no prediction.

### H4, the cross-frame transfer of T₄₁₀ (410M): Q5's primary, tested answer

T₄₁₀, frozen from 103, is tested on C₂:
- It must `CARRY`.
- It must beat N-BEST: the top-3 heads outside T₄₁₀, ranked by D₂'s D1 singleton and DLA tables (the template-2
  competitors). If D₂'s tables are missing, they fall back to 103's D tables (§7).
- Its members are tested.

**Predictions:**
- it carries, with a median `rec` of about 0.80 (C₄: 0.858);
- it beats N-BEST;
- L07.H02 and L17.H04 are `NEEDED` within T₄₁₀; L07.H10 is uncertain.

### H5, the smaller models across frames

On C₂, 103's reads are tested with 104's plans for those models: T₇₀ = {L03.H04} and T₁₆₀ = {L03.H01, L07.H07, L11.H00}.
104's sets, names and null draws are reused verbatim, verified against 104's committed lock.

**Predictions:**
- both reads come out `READ_SET_SPECIFIC`, with medians of about 0.85;
- 160M's three heads are `NEEDED`.

In 105 these are hypotheses about transfer across frames. No positive-control suffix is applied (§8).

### Paired comparisons (descriptive, no force)

For each adjective of C₂, each read's `rec` on template 2 is shown against its `rec` on C₄ (template 1):
- T₄₁₀, T₁₆₀ and T₇₀;
- also T₂ against T₄₁₀ on C₂, if they differ (both directions: frames where T₂ − T₄₁₀ > 0.10, and where
  T₄₁₀ − T₂ > 0.10).

The report gives the Spearman correlation and the median paired difference.

## 4. Data

### The candidates

The appendix lists 84 candidates:
- **301–336:** C₃'s adjectives, in C₃'s order (the D₂ set).
- **337–372:** C₄'s adjectives, in C₄'s order (the C₂ set).
- **373–384:** spares with new adjectives (used by no earlier frame or candidate).

Across the 84:
- no occupation repeats, and no verb phrase repeats;
- no row reuses its paired frame's verb.

### Eligibility (tokenizer only)

101's frozen rules apply (`ri.candidate_status`):
- exactly one adjective token after the cue, the same for the cues `one`, `two`, `three` and `many`;
- `p_c` from 4 to 7;
- the adjective is not an earlier cue, not a word of 025's lists, not a target-noun form and not a number word.

105's rules:
- The adjectives are distinct within 105.
- **The paired rows invert a frozen rule.** For them, the frozen rule "the adjective is not an earlier candidate's" (the
  taken map continued through 101–104) is replaced by "the adjective token equals the paired frame's". The spares keep
  the frozen rule.
- The occupation is not an earlier cue word, a word of 025's lists, or one of the 80 scored nouns. This is judged at the
  word level, and by id for a single-token word.
- The text is new.

All 84 pass: `p_c` is 4 (19 rows), 5 (37), 6 (22) or 7 (6). The assistant checked this before this revision.

### The prompts

Each frame has the prompts `ref` (the cue `one`, id 581), `two` (767), `three` and `many`, with exactly these labels.
`validate` and `freeze` check that each prompt's tokens equal `frame.prompt_ids(cue_id)`, for all four cues.

### The human linguistic check

The user checks all 84 rows, each as `keep` or `flag`; a flag needs a reason. The question asked is recorded as the
check's instructions. Flag a row if:
- the verb phrase does not naturally take a plural inanimate object described by the adjective;
- the occupation does not fit;
- the adjective reads as a noun or an adverb here (the user's strict rule from 103);
- `one`/`two` can be read as a pronoun followed by a predicate adjective (no noun following).

The checker is asked not to consult the paired template-1 per-frame results.

### Replacing a flagged row

1. **A paired alternate.** For each flagged paired row, the assistant writes an alternate after the check: the same
   adjective, with another occupation and verb phrase. The user checks the alternates in a short second round.
2. **A spare.** Only an alternate that is flagged too, or that the user declines, is replaced by the first unused kept
   spare, in number order (D₂'s rows first). A spare-filled frame is unpaired and leaves the paired analysis.
3. **A shortfall.** If D₂ or C₂ cannot reach 36, the freeze writes nothing, and the design is revised.

### The freeze (tokenizer only, from the committed check)

The freeze writes `frames-105.json`, holding:
- D₂ and C₂;
- each frame's pairing;
- the rejected rows with their reasons.

### D₂'s split

D1 and D2 come from `md1.split_d`: 18 frames each, in the sha256 order of the frame ids. The split is fixed by the ids
alone.

### Freshness (G7)

No D₂ or C₂ token sequence may appear among the executed ledgers:
- 005–025 and 101, through the production inputs;
- 102's and 103's ledgers, pinned by name (104's rule);
- 104's six ledgers, authenticated against 104's committed accounting digests.

Template-2 sequences are new by construction, and the freeze checks this anyway.

### The guards

- Always guarded: 102's C and reserve, 103's C₃ and 104's C₄.
- C₂ is guarded in every phase before `confirm`.
- D₂ is guarded in every phase except `discover`.
- `discover` runs only 410M, and only on D₂.

## 5. The blind discovery (410M, once)

### MD-2 v1, unchanged, through a strict adapter (route ii of the review's S3)

105's runner is standalone, as 104's is. It calls 103's MD-2 code through an adapter object. The adapter exposes exactly:
- **103's functions, as 103's class defines them:**
  - `md2_rounds`, `analyse`, `joint_plan`, `run_joint`;
  - `tables`, `dla`, `arms`, `joint_detail`, `joint_per_frame`.
- **A setup:**
  - `d_split = 18`;
  - `thresholds = md2.THRESHOLDS` (as 103's MD-2 record binds them);
  - `behavior_min = 30`.
- **An `executor`** that writes 105's ledgers into 105's state.

Any other attribute raises (`__getattr__`), and a test asserts that 103's functions reach nothing else. So no 103 path,
provenance, state or recovery method can run.

### What `discover` does

- **Before it runs,** it refuses unless:
  - `frames-105.json` is committed;
  - `reproduction.json` is committed, and the last `reproduce` attempt passed;
  - the code binding holds.
- **The tolerances.** G3's tolerance comes from 103's committed `contract-410m.json` (1e-4), for the same model, snapshot
  and environment. No contract is re-run.
- **The rounds:**
  - round 0: 36 frames × 4 prompts;
  - round 1: the profiles at every layer, at `p_c` and `p_t`, on all 36 frames, and every head's singleton on D1;
  - the joint rounds: the first pass; the second pass if needed; MD-1's prefixes.
  - In all, about 17,900 runs, about 75 minutes.
- **G0.** The record recomputes from its saved measurements bit for bit (103's check).

### The discovery record (`discovery-105.json`)

- **What it gives:**
  - the behavior, the profiles, the stages, the greedy curve and the decision;
  - D₂'s attention, singleton and DLA tables;
  - H1's stage check;
  - H2's outcome;
  - the digests of `frames-105.json` and `reproduction.json`.
- **The calibration (descriptive, no force; no extra runs),** for reading H2:
  1. the ranks of L07.H02, L07.H10 and L17.H04 in D₂'s D1 singleton, DLA and attention tables, beside their ranks in
     103's D (`discovery-410m.json`);
  2. the Spearman correlation over the 384 heads between D₂'s and D's singleton tables, and between their DLA tables,
     with the top-10 overlaps;
  3. D₂'s R_c beside D's, with the drops at layers 7 and 17;
  4. H2's outcome in each cell of MD-2's robustness map (unmeasured cells reported as such);
  5. L07.H02's coverage of Δ₇ on D₂.

### Blindness

- Before `discover`, no model has run any template-2 prompt.
- The discovery record is committed, after an AI integrity review, before the lock.
- C₂ is not run until `confirm`.

## 6. The reproduction gate (`reproduce`; spent data only, before `discover`)

**(a) The analysis (no forward pass).**
- **The input:** 103's archived 410M measurements (`outputs/experiment-103/measurements/discover-p410.pt`, bound by its
  sha256 `3b135725…`) and 103's D frames, through the adapter's `analyse`.
- **The DLA inputs** come from a shim built from the archive's own `dla_inputs`:
  - `dw` is u_bar as a single row;
  - `scorable` is `(0,)`;
  - `ln_final_w` is gamma;
  - `eps` is the archive's.
- **The comparison:**
  - The recomputed record is re-encoded as `write_file` does (`jsonable`, then `ri.encode_nonfinite`).
  - It must equal 103's committed 410M MD-2 record (`discovery-410m.json["md2"]`) in canonical JSON.
  - The fields `discover` adds after `analyse` are excluded: `measurements`, `ledgers`, `accounting` and `g3_max`.
- **A difference** is a wiring defect, fixed by a reviewed re-run. A second ends 105.

**(b) The 410M measurement (36 runs).**
- **The frames:** D's first two D1 frames in pool order, `coordinated-adjective-2` and `coordinated-adjective-fresh-1`.
- **The runs, through 105's executor and 103's spec code:**
  - round 0 (4 prompts);
  - the profile patches at layer 0 (`p_c`), and at layers 7 and 17 (at `p_c` and `p_t`), in both directions;
  - the singletons of L07.H02 and L17.H04, in both directions.
  - That is 2 × (4 + 10 + 4) = 36 runs.
- **Each must:**
  - equal 103's archive bit for bit (`torch.equal`);
  - for the profile patches, have a G3 value ≤ 1e-4;
  - for the L0 patch, reproduce the plain logits exactly.
- **A difference** is an environment mismatch, handled as in 104 §8: a stop, then a reviewed design revision before any
  re-run.

**(e) The discovery path, end to end, on 70M (spent D; about 3,000 runs, about 4 minutes).**
- **What runs:** `discover`'s own code path (the adapter's `md2_rounds` with round 0 and round 1, then the joints). The
  path is the same function as for 410M, parameterized by model, frames, prompts and ledger prefix.
- **The input:** 70M on D, with D's prompts and labels.
- **It must reproduce:**
  - 102's archive (`retrodict-p70-a1.pt`), bit for bit, for every round-0 and round-1 contrast;
  - 103's committed 70M MD-2 record (`md2-record.json["models"]["p70"]`, the read {L03.H04}), through `analyse` on the new
    measurements, with the same exclusions as (a);
  - 103's archived joint contrasts (`outputs/experiment-103/measurements/retrodict-p70-a1.pt`), wherever they exist.
- This exercises everything (a) and (b) do not, short of 410M on D₂:
  - the adapter, the executor, the ledgers and the state;
  - the saved dictionary;
  - the profile and singleton rounds, and the joint rounds.
- **A difference** in the archived contrasts is an environment mismatch; anything else is a code defect.

**(c) A test-world rehearsal** (tier B test, not a phase). On a TinyPlural world, it runs 105's `discover`, `lock` and
`confirm` end to end. It asserts:
- the ledger key sets equal `md1.round0_specs` and the filtered `round1_specs` over the frames, with the labels and cue
  ids above;
- every key parses through `rt.executed_sequences` against the frames file;
- the D split equals `md1.split_d`;
- nothing is written outside 105's paths;
- the record carries H2 and recomputes (G0).

**(d)** The prompts' tokenizer check (§4), in `validate` and `freeze`.

## 7. The confirmation on C₂ (once; 70M, then 410M, then 160M)

**The measure and the statistics are 104 §5's, unchanged:**
- joint head-output install and block at `p_t`; `ins`, `blk` and `rec = ½(ins + blk)`;
- weak frames (`Δc_full > −1` nat) take −∞ in medians and lose every comparison;
- `CARRIES`, with its sub-labels;
- the precondition: 30 non-weak frames;
- the margin sign test (a win is `rec_f(T) − x_f > 0.10`), exact and one-sided at n = 36;
- Holm at one-sided α = 0.025 within each family, gated on the precondition and `CARRIES`;
- frame-bootstrap intervals (seed 20261017, 10,000 resamples; no force).

### The sets (fixed in the lock from committed records alone)

**410M, T₂'s plan (if T₂ is found)** is 104's `control_plan`, with D₂'s 410M tables and greedy path:
- N-ALL: 100 sets, seed 20261020.
- N-CUE: 50 sets, seed 20261021, from heads with D₂ attention ≥ 0.1 outside T₂'s layers.
- N-BEST: the top-|T₂| outside T₂, by D₂'s D1 singleton and by D₂'s DLA.
- Members: T₂ − {h}.
- Selection: B-DLA and B-TOP on D₂'s tables.
- The descriptive arms: GREEDY+k, DLA-TOPk and SINGLETON-TOPk for k ≤ 6, B-ATTN, ALL-LAYERS, U-CUE and U-OUT.

**410M, T₄₁₀'s arms (always run):**
- T₄₁₀.
- N-BEST for T₄₁₀: the top-3 outside T₄₁₀, by D₂'s D1 singleton and by D₂'s DLA.
  - **The fallback:** if the committed discovery record lacks D₂'s attention, singleton or DLA tables (a behavior stop
    or an incident), N-BEST comes from 103's D tables. The record says so.
- T₄₁₀'s members.
- If T₂ ≠ T₄₁₀ (or no T₂): U-OUT and ALL-LAYERS for T₄₁₀ (descriptive).
- A set already in T₂'s plan is measured once.

**160M and 70M:** 104's lock plans, verbatim (the sets, names and null draws). The manifests are rebuilt for C₂.

**The order.** `confirm` runs its 410M T₄₁₀ part and its 160M and 70M parts whatever the discovery's outcome, an incident
included.

### The families (Holm within each)

| family | tests | Holm counts (wins needed) |
|---|---|---|
| T₂ specificity | N-ALL, N-CUE, N-BEST | 26, 26, 25 |
| T₂ members | one per head | m = \|T₂\| |
| T₂ selection | B-DLA, B-TOP (without any that coincides with T₂) | m ≤ 2 |
| X-T410 | T₂ against T₄₁₀ | m = 1: 25; `COINCIDES` if T₂ = T₄₁₀ |
| T₄₁₀ cross-frame | N-BEST only | m = 1: 25 |
| T₄₁₀ members | one per head | m = 3 |
| 160M and 70M | as in 104 | |

- If X-T410 coincides with B-DLA or B-TOP, it is still reported in its own family, and the duplicate set is measured
  once.
- If T₂ = T₄₁₀ (`EXACT`), both T₂'s N-BEST test (m = 3) and the X family's (m = 1) are reported.

### The runtime

- 410M: T₂'s plan, about 170 sets, plus at most 8 for T₄₁₀. That is 36 × (2 + 2 × 178), about 12,900 runs, about 48
  minutes.
- 160M: 11,880 runs, about 18 minutes.
- 70M: 4,392 runs, about 3 minutes.

## 8. Outcomes and readings

### 410M, the discovery

- **The discovery label:** `MD2_FOUND`, `MD2_STOPPED_<stop>` or `NOT_EVALUABLE_INCIDENT`.
- **H2's outcome,** with `EXACT`, |T₂| and the stage layers.

### 410M, T₂ on C₂

104's rows 1–7, prefixed `T2_`, with the member outcomes and the selection verdict appended. With no T₂, the label is
`T2_NO_READ`.

The rows are:
1. `NOT_EVALUABLE_INCIDENT`
2. `CONFIRMATION_NOT_EVALUABLE`
3. `READ_NOT_REPLICATED`
4. `READ_NOT_SPECIFIC_VS_RANDOM_HEADS`
5. `READ_NOT_SPECIFIC_VS_CUE_ATTENDING_HEADS`
6. `READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS`
7. `READ_SET_SPECIFIC`

X-T410's outcome is one of `COINCIDES`, `BEATS`, `NOT_BEATS` or `NOT_TESTED`.

### 410M, T₄₁₀ on C₂ (the first matching row)

| # | condition | label |
|---|---|---|
| 1 | an incident in 410M's runs | `X_NOT_EVALUABLE_INCIDENT` |
| 2 | the precondition fails | `X_CONFIRMATION_NOT_EVALUABLE` |
| 3 | not `CARRIES` | `X_READ_NOT_TRANSFERRED` (with the `CARRIES` sub-label) |
| 4 | `CARRIES`; N-BEST not beaten | `X_READ_TRANSFERS_NOT_SPECIFIC` |
| 5 | `CARRIES` and N-BEST beaten | `X_READ_TRANSFERS` |

- T₄₁₀'s member outcomes are appended.
- `X_READ_TRANSFERS` is never reported as `READ_SET_SPECIFIC`: it rests on N-BEST alone.

### 160M and 70M

104's labels, with the prefixes `T160_` and `T70_`. **No positive-control suffix is applied in 105:**
- On template 2, 70M's read is itself a hypothesis (H5).
- The measure's validity rests on the reproduction gate and on each model's own precondition.

### 105's answer

- **Q4** is answered by the discovery label and T₂'s label.
- **Q5's primary answer** is T₄₁₀'s cross-frame label. H2 is a secondary observation, read with §5's calibration.

The readings, preregistered:

| T₄₁₀ on C₂ | H2 | the reading this licenses (all within §12's limits) |
|---|---|---|
| `X_READ_TRANSFERS` | `CORE_SAME` | The read found on template 1 carries the effect on template 2, beyond the best other heads; and MD-2, blind, picks its two needed heads again. The localization is invariant to the frame (subject, verb, the noun phrase's role) with adjacency, cue and adjective held fixed. |
| `X_READ_TRANSFERS` | `CORE_PARTIAL` | The read transfers. MD-2's choice differs in one core head; read with the calibration (ranks, coverage, robustness cells). The difference may come from MD-2's thresholds, not the model. |
| `X_READ_TRANSFERS` | `CORE_NEITHER` | The read transfers, but MD-2 picks different heads on template 2. Its output depends on the frame, while the old read still carries the effect. |
| `X_READ_TRANSFERS` | `NO_READ` | The read transfers, while the recipe stops on template 2: the recipe is fragile across frames. |
| `X_READ_TRANSFERS_NOT_SPECIFIC` | any | T₄₁₀ carries the effect on template 2, but not beyond the best other heads there. The frame shifts which heads carry it. |
| `X_READ_NOT_TRANSFERRED` | `CORE_SAME` | MD-2's two core heads are picked again, but T₄₁₀ as a set does not carry the effect on template 2. The read is not frame-invariant as a set. Read with T₂'s label. |
| `X_READ_NOT_TRANSFERRED` | other | The read is tied to template 1's frame. |
| rows 1–2 | any | Not evaluable. |

- **If |T₂| > 3, or T₂'s stage layers are not {7, 17},** a `CORE_SAME` is reported with that qualification: "the two
  heads are in T₂, among other stages or heads".
- **T₂'s own label** answers Q4: whether MD-2's blind read on template 2 is a set-specific read on fresh template-2
  frames.

The final report states Q4 and Q5, and what remains open.

## 9. Power and expectation (before any outcome)

- **The behavior.** Template 1's `Δc_full` ranged over [−9.2, −5.0] nats on C₄ (410M). Template 2's is expected to be
  similar.
- **70M.** Its C₄ range was [−5.83, −1.35]. A modest weakening on template 2 could cost 70M its precondition, which is
  why 70M carries no suffix (§8).
- **The informative comparisons.**
  - The random and cue-attending nulls are nearly implied by `CARRIES` (104 §7).
  - N-BEST is the informative null, and it is a weak one (104's final report). For T₄₁₀ it is drawn from D₂'s rankings
    outside T₄₁₀.
  - The member and selection tests are the uncertain ones: L07.H10, and X-T410 when T₂ ≠ T₄₁₀.
- **Holm's counts at n = 36:** m = 1 needs 25 wins; m = 2 needs 26 and 25; m = 3 needs 26, 26 and 25. The one-sided p is
  0.0144 at 25 wins, 0.0057 at 26 and 0.0020 at 27.
- **H2 is a single deterministic output of the procedure** with no test statistic. A "chance level" is not a meaningful
  null for a procedure driven by measured effects. §5's calibration places it.

## 10. Phases and run policy

| phase | runs | writes |
|---|---|---|
| `validate` | nothing: the pins, 103's and 104's records, the code digests, G7's sources, the candidates' eligibility, the prompts | — |
| `freeze` | the tokenizer only, after the committed human check | `frames-105.json` |
| `reproduce` | (a) no forward pass; (b) 410M, 36 runs on spent D; (e) 70M, about 3,000 runs on spent D | `reproduction.json`, with its measurements |
| `discover` | 410M on D₂, once (about 17,900 runs) | `discovery-105.json`, with its measurements |
| `lock` | no forward pass | `preregistration-lock.json`, `preregistration.md` |
| `confirm` | every C₂ patch once: 70M, then 410M, then 160M | `confirm-result.json` |
| `report` | no forward pass; every score recomputed from the saved contrasts | `report.md` |

**The run policy is 103's and 104's:**
- each run is marked with an id before its first ledger;
- records are written before the state;
- an interrupted run is withdrawn (when no ledger exists), restored, or recorded as an incident;
- `discover` and `confirm` run once each, detached and polled, under `caffeinate -i`, through the guarded launcher (write
  and model allow-lists, O_EXCL sentinels);
- every committed record gets an independent AI integrity review first;
- no runner change runs before it is reviewed (104's process lesson).

**Memory.** Before `discover` and `confirm`, the launcher refuses unless both hold:
- macOS reports at least 2 GB available (free, inactive and speculative pages, plus free swap);
- at least 5 GB of disk is free.

It logs both numbers. The user is asked to close heavy applications if it refuses.

## 11. Gates and integrity

- **G0:** every number recomputes from the saved measurements (the reproduction's, the discovery's and confirm's).
- **G3:** as in 103's discovery, with the contract's tolerance.
- **G7:** freshness against every executed ledger, and a barrier in confirm's preflight.
- **Ledger authentication:** 102's and 103's ledgers, pinned by name; 104's six against 104's committed accounting.
- **The inputs:**
  - D's frames, labels and nouns: their digest equals 103's MD-2 record's;
  - D₂ and C₂: bound by `frames-105.json`, which `discover` and the lock bind.
- **The code:** the 39 files bound by 103's discovery record must be unchanged, and the reproduction gate must pass. The
  discovery record and the lock bind 105's runner digest.
- **The environment:** the pinned snapshots, 020's runtime and versions, and 4 threads.

## 12. Known limits

- **Adjacency is fixed.**
  - The cue is the token directly before the target in every template the frozen code admits (`pm.Frame`).
  - 105 cannot tell a number-reading head from a previous-token head that copies the cue.
  - About 100 heads in 410M attend at least 0.1 to the cue, so `CORE_SAME` is not forced by previous-token attention. It
    depends on the specific heads' outputs.
  - A template with a gap needs a code change, which would be a new protocol.
- **The adjective is paired.** Template 2 changes the frame before the cue, not the adjective. A sameness result
  generalizes across frames, not across target tokens.
- **C₂ is partly predicted by C₄.** The cue–adjective bigrams of C₂ were run as C₄. The paired analysis uses this; no
  test does.
- **One behavior, one model family.** The occupations and verb phrases are the assistant's choices; the user checks
  them.
- **H2 is one observation.** A partial outcome may reflect MD-2's thresholds rather than the model (§5's calibration).
- **N-BEST's weakness** (104) applies again.
- **The 160M and 70M plans use template-1 tables** (104's), because 105 runs no discovery on them. Rounds 0–1 on D₂
  for them would add about 9,500 runs and are not part of 105.

## 13. Decisions taken under the user's delegation

- the prepositional template's wording (the user chose the frame);
- the pairing: D₂ takes C₃'s adjectives, C₂ takes C₄'s;
- the alternates, the spares and their order;
- the null seeds, 20261020 and 20261021;
- T₄₁₀'s cross-frame family: N-BEST only, from D₂'s tables;
- X-T410 as its own family;
- the reuse of 104's 160M and 70M plans;
- the reproduction gate's subsets;
- the memory preflight's thresholds.

## 14. What the user was told before the check (the review's S5)

The authorization's first option said that finding the same two heads "would point to a general number read". The
assistant then told the user that 105 cannot test that, for the reason in §1 and §12. The user chose the prepositional
frame (the authorization's second answer). 105's claim is about invariance to the frame.

## 15. Changes in revision 2

| review finding | change |
|---|---|
| S5: informativeness | the user's choice of the prepositional frame (authorization, second answer); §1, §2, §8 and §12 restated: invariance to the frame, not a "general number read" |
| S1: gate (b)'s frames | D's first two D1 frames; the L0 patch, G3 and the logits check added; 36 runs |
| S2: the gate's coverage | (e) the discovery path end to end on 70M; (c) a test-world rehearsal; (d) the prompts' check |
| S3: subclassing | route (ii): a standalone runner and a strict adapter |
| S4: gate (a)'s mechanism | the DLA shim; the excluded fields; the re-encoding |
| S6: the suffix | none in 105; 70M is H5 |
| S7: the readings | the table in §8; T₄₁₀'s label is Q5's primary answer; H2 secondary |
| S8: H2's calibration | five descriptive items in the discovery record; H1's stage check |
| S9: predictions | conditional predictions for T₂'s members, B-DLA, B-TOP and X-T410 |
| S10: the fallbacks | N-BEST's fallback whenever D₂'s tables are missing; H2 only with no stop; `confirm` always runs T₄₁₀'s and the smaller models' parts |
| S11: the human check | the pronoun rule; "do not consult the template-1 results"; paired alternates before spares |
| S12: memory | the launcher's preflight |
| N1 | `pm.Frame` cited |
| N2 | the inverted eligibility rule stated |
| N3 | the labels fixed |
| N4 | the occupation rule at the word level |
| N5 | X-T410 its own family; both directions reported |
| N6 | U-OUT and ALL-LAYERS for T₄₁₀ |
| N7 | `CORE_NEITHER` |
| N8 | `discover` binds the freeze and the reproduction |
| N9 | the smaller models' template-1 tables stated |
| N10 | the verb wording |
| N11 | the `EXACT` case reported in both families |
| N12 | the paired analysis for T₁₆₀ and T₇₀ |
| the frame change | 84 new rows in the prepositional frame (the appendix), written to avoid the review's linguistic flags; all eligible |

## Appendix: the 84 candidates

| # | set | template-2 text | paired template-1 frame |
|---|---|---|---|
| 301 | D₂ | The florist worked with {cue} lovely | 101: Victor and Wanda planted {cue} lovely |
| 302 | D₂ | The toymaker experimented with {cue} silly | 105: Colin and Daisy bought {cue} silly |
| 303 | D₂ | The tailor sewed on {cue} ragged | 110: Isaac and Julia mended {cue} ragged |
| 304 | D₂ | The chef talked about {cue} moist | 114: Blake and Carla baked {cue} moist |
| 305 | D₂ | The weaver stitched with {cue} coarse | 115: Calvin and Dora knitted {cue} coarse |
| 306 | D₂ | The gardener cared for {cue} mature | 120: Hector and Inez pruned {cue} mature |
| 307 | D₂ | The surveyor drove through {cue} rural | 122: Karl and Lucy mapped {cue} rural |
| 308 | D₂ | The critic wrote about {cue} terrible | 130: Tyler and Uma cooked {cue} terrible |
| 309 | D₂ | The botanist searched for {cue} tropical | 133: Zack and Zelda planted {cue} tropical |
| 310 | D₂ | The realtor complained about {cue} humid | 140: Kevin and Lorna toured {cue} humid |
| 311 | D₂ | The farmer paid for {cue} fertile | 141: Martin and Molly farmed {cue} fertile |
| 312 | D₂ | The landlord looked after {cue} vacant | 143: Oliver and Peggy rented {cue} vacant |
| 313 | D₂ | The grocer reached for {cue} canned | 152: Harvey and Iona opened {cue} canned |
| 314 | D₂ | The cook asked for {cue} grated | 154: Lionel and Mabel melted {cue} grated |
| 315 | D₂ | The caterer snacked on {cue} boiled | 155: Morris and Nancy peeled {cue} boiled |
| 316 | D₂ | The bartender garnished with {cue} peeled | 159: Spencer and Thea chopped {cue} peeled |
| 317 | D₂ | The concierge arranged for {cue} pleasant | 160: Terrence and Yara rented {cue} pleasant |
| 318 | D₂ | The locksmith struggled with {cue} tricky | 166: Patrick and Edwin solved {cue} tricky |
| 319 | D₂ | The jeweler shopped for {cue} metallic | 167: Steven and Florence polished {cue} metallic |
| 320 | D₂ | The vendor cooked with {cue} fiery | 168: Whitney and Conrad bottled {cue} fiery |
| 321 | D₂ | The electrician dealt with {cue} faulty | 169: Andrew and Dorothy rewired {cue} faulty |
| 322 | D₂ | The geologist hiked along {cue} coastal | 170: Daniel and Shirley paved {cue} coastal |
| 323 | D₂ | The janitor warned about {cue} slippery | 171: Peter and Stanley mopped {cue} slippery |
| 324 | D₂ | The pharmacist cautioned against {cue} potent | 172: Thomas and Edith brewed {cue} potent |
| 325 | D₂ | The blacksmith hammered on {cue} curved | 173: William and Harold welded {cue} curved |
| 326 | D₂ | The designer settled on {cue} vibrant | 174: David and Leonard printed {cue} vibrant |
| 327 | D₂ | The mechanic tinkered with {cue} useless | 175: Elizabeth and Sidney recycled {cue} useless |
| 328 | D₂ | The carpenter stumbled over {cue} uneven | 176: Joseph and Timothy sanded {cue} uneven |
| 329 | D₂ | The plumber looked for {cue} usable | 177: Michael and Wallace salvaged {cue} usable |
| 330 | D₂ | The nutritionist argued for {cue} organic | 178: Philip and Bernard harvested {cue} organic |
| 331 | D₂ | The chemist tested for {cue} harmful | 180: Gideon and Jeremy stored {cue} harmful |
| 332 | D₂ | The winemaker apologized for {cue} acidic | 181: Ronald and Frances sipped {cue} acidic |
| 333 | D₂ | The waiter returned with {cue} burnt | 182: Basil and Dennis scraped {cue} burnt |
| 334 | D₂ | The cleaner tripped on {cue} soaked | 183: Lambert and Russell wrung {cue} soaked |
| 335 | D₂ | The photographer stopped at {cue} scenic | 184: Adrian and Joan mapped {cue} scenic |
| 336 | D₂ | The courier relied on {cue} speedy | 185: Albert and Howard docked {cue} speedy |
| 337 | C₂ | The engineer worked on {cue} robust | 186: Lloyd and Roland assembled {cue} robust |
| 338 | C₂ | The appraiser looked at {cue} genuine | 187: Duncan and Byron shipped {cue} genuine |
| 339 | C₂ | The curator bid on {cue} expensive | 190: Barnaby and Cornelia unpacked {cue} expensive |
| 340 | C₂ | The cashier accounted for {cue} unused | 191: Desmond and Eloise sealed {cue} unused |
| 341 | C₂ | The postman sorted through {cue} damaged | 192: Ferdinand and Henrietta stacked {cue} damaged |
| 342 | C₂ | The merchant traded in {cue} imported | 193: Horace and Jeremiah polished {cue} imported |
| 343 | C₂ | The shopkeeper decorated with {cue} woven | 194: Katrina and Marianne folded {cue} woven |
| 344 | C₂ | The innkeeper bragged about {cue} homemade | 195: Leopold and Nathaniel brewed {cue} homemade |
| 345 | C₂ | The technician puzzled over {cue} electric | 196: Winston and Sebastian rewired {cue} electric |
| 346 | C₂ | The upholsterer started on {cue} ripped | 198: Cassius and Valentina mended {cue} ripped |
| 347 | C₂ | The collector rummaged through {cue} discarded | 199: Felicity and Gilbert recycled {cue} discarded |
| 348 | C₂ | The sculptor gave up on {cue} unfinished | 200: Juliet and Kenneth sanded {cue} unfinished |
| 349 | C₂ | The fisherman fiddled with {cue} tangled | 202: Nicola and Oswald untangled {cue} tangled |
| 350 | C₂ | The porter tripped over {cue} filled | 204: Solomon and Veronica emptied {cue} filled |
| 351 | C₂ | The confectioner specialized in {cue} layered | 205: Yvette and Augustus baked {cue} layered |
| 352 | C₂ | The builder leaned on {cue} reinforced | 206: Clarence and Edmund welded {cue} reinforced |
| 353 | C₂ | The inspector frowned at {cue} flawed | 207: Gregory and Isaiah glued {cue} flawed |
| 354 | C₂ | The decorator hunted for {cue} painted | 208: Josephine and Lawrence varnished {cue} painted |
| 355 | C₂ | The dentist scraped at {cue} coated | 210: Penelope and Raymond swallowed {cue} coated |
| 356 | C₂ | The illustrator drew on {cue} colorful | 211: Cyrus and Wendell ironed {cue} colorful |
| 357 | C₂ | The dressmaker cut into {cue} dotted | 212: Franklin and Abraham stapled {cue} dotted |
| 358 | C₂ | The cobbler invested in {cue} durable | 213: Harrison and Bridget laced {cue} durable |
| 359 | C₂ | The farmhand chewed on {cue} fibrous | 214: Imogen and Dominic boiled {cue} fibrous |
| 360 | C₂ | The installer swapped in {cue} flexible | 215: Jonathan and Geraldine coiled {cue} flexible |
| 361 | C₂ | The welder cut through {cue} hardened | 216: Leonora and Kathleen chiseled {cue} hardened |
| 362 | C₂ | The trucker backed into {cue} loaded | 217: Montgomery and Nicholas parked {cue} loaded |
| 363 | C₂ | The hotelier boasted of {cue} luxurious | 218: Patricia and Benedict laundered {cue} luxurious |
| 364 | C₂ | The silversmith gazed at {cue} polished | 220: Victoria and Kimberly delivered {cue} polished |
| 365 | C₂ | The potter fussed over {cue} porous | 221: Agatha and Natalie tumbled {cue} porous |
| 366 | C₂ | The dealer haggled over {cue} pristine | 222: Charlotte and Philippa cataloged {cue} pristine |
| 367 | C₂ | The trader bargained for {cue} refined | 223: Douglas and Stephanie bottled {cue} refined |
| 368 | C₂ | The plasterer marveled at {cue} seamless | 224: Eleanor and Beverly installed {cue} seamless |
| 369 | C₂ | The archivist sifted through {cue} shredded | 225: Georgina and Mildred melted {cue} shredded |
| 370 | C₂ | The vet tended to {cue} swollen | 226: Isabella and Pamela dammed {cue} swollen |
| 371 | C₂ | The manufacturer switched to {cue} synthetic | 227: Jeffrey and Sylvia knotted {cue} synthetic |
| 372 | C₂ | The landscaper walked past {cue} trimmed | 229: Ralph and Norma repotted {cue} trimmed |
| 373 | spare | The woodcarver dusted off {cue} carved | — (a new adjective) |
| 374 | spare | The physicist lectured on {cue} magnetic | — (a new adjective) |
| 375 | spare | The historian read about {cue} medieval | — (a new adjective) |
| 376 | spare | The architect dreamed of {cue} spacious | — (a new adjective) |
| 377 | spare | The modeler painted over {cue} molded | — (a new adjective) |
| 378 | spare | The goldsmith melted down {cue} plated | — (a new adjective) |
| 379 | spare | The postmaster ran out of {cue} stamped | — (a new adjective) |
| 380 | spare | The linesman climbed up {cue} wired | — (a new adjective) |
| 381 | spare | The recycler stepped on {cue} crushed | — (a new adjective) |
| 382 | spare | The optician peered through {cue} concave | — (a new adjective) |
| 383 | spare | The chandler cleaned up {cue} melted | — (a new adjective) |
| 384 | spare | The tentmaker sewed up {cue} conical | — (a new adjective) |
