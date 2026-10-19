# Experiment 105: does the blindly found read generalize to a second sentence template? (design, revision 1)

- **Date:** 2026-10-19.
- **Authorization:** the user's answer "New template, blind (Recommended)", recorded in
  `experiments/105-cross-template-read/evidence/authorization-2026-10-19.md`.
- **Predecessors:**
  - 103 found T₄₁₀ = {L07.H02, L07.H10, L17.H04} blind with MD-2 v1 (closed `56ae875`).
  - 104 tested it on fresh frames (closed `999c84f`):
    - set-specific against disjoint head sets;
    - L07.H02 and L17.H04 each `NEEDED`, L07.H10 `NOT_SHOWN_NEEDED`;
    - MD-2 not shown to select better than D1 rankings.
- **Every review of this design will be an AI review unless a human is named.**

## 1. Why 105

102–104 tested one sentence template: "A and B <verb> {cue} <adjective>" (template 1), where the cue (`one`/`two`)
fixes the number of the noun the model predicts after the adjective. 104's final report names the main limit:

- one template, one behavior, one model family;
- one blind transfer.

Two questions follow:

- **Q4, the recipe.** Does MD-2 v1, frozen, find a read blind on a second template?
- **Q5, the read.** Is 410M's read a property of template 1, or does the same small set of heads carry the cue's effect
  in another sentence frame? If MD-2 run blind on template 2 picks L07.H02 and L17.H04 again, and T₄₁₀ carries the
  effect on fresh template-2 frames, the read is not tied to template 1's frame.

## 2. Template 2 and the paired design

**Template 2:** "Yesterday the <occupation> <verb> {cue} <adjective>", for example "Yesterday the florist arranged
{cue} lovely". The model predicts the noun after the adjective, and the measure is unchanged: the contrast between the
plural and singular forms of 102's 80 exposed nouns at the adjective position `p_t`.

**What changes from template 1:**
- a sentence-initial time adverb;
- a singular definite common-noun subject instead of two coordinated proper names. The subject is singular rather than
  plural, and a reciprocal reading of `one` ("… one another") is impossible;
- a new verb for each adjective: every template-2 verb differs from its paired template-1 frame's verb;
- the cue position: `p_c` takes the values 4–7, as before.

**What is held fixed by design (the frozen code's constraint, and a control):**
- **The cue is directly before the adjective** (`p_t = p_c + 1`). The frozen measurement code
  (`read_intervention`, `read_transfer`) is built for one adjective token after the cue. A template with a longer gap
  would need a code change, which would end MD-2's freeze.
  - So 105 does **not** test whether the read heads are general number readers or previous-token heads.
  - §12 states this limit.
- **The adjective tokens are paired, the sentence frame is not.**
  - D₂ (discovery) uses all 36 adjectives of 103's C₃, and C₂ (confirmation) all 36 adjectives of 104's C₄, each in a
    new template-2 sentence.
  - Every adjective of each set is used. None is selected, so no per-frame result chose a word.
  - The token at `p_t`, where the read is patched, is therefore the same in each pair. The two templates differ only
    before the cue.
  - This isolates the effect of the sentence frame. It also narrows the generalization: 105 varies the frame, not the
    adjective.

Each template-2 frame:
- uses a code-level template id of `coordinated-adjective`, the structural class "one adjective token after the cue";
- is named `np-subject-105-<number>`.

## 3. Hypotheses and predictions

All are stated before any template-2 prompt has run on any model.

- **H1, the recipe (410M, blind).** MD-2 v1, frozen (its version, thresholds and code as 103 bound them), run once on
  410M over D₂, returns a read T₂ rather than a stop.
  - **Prediction:** a read is found, with stages at L7 and L17 again (the template-1 profile's two drops). Possible
    stops: `BEHAVIOR_ABSENT`, `PROFILE_UNDEFINED`, `NO_STAGE`, `NO_COMPACT_READ`, `NOT_REPLICATED`.
- **H2, sameness (the headline prediction).**
  - **Prediction:** T₂ contains both L07.H02 and L17.H04. This outcome is `CORE_SAME`. The alternatives are
    `CORE_PARTIAL` (exactly one of the two) and `CORE_DISJOINT` (neither); with no read, the outcome is `NO_READ`.
  - Whether T₂ equals T₄₁₀ exactly (L07.H10 included) is recorded with no prediction. L07.H10 is marginal.
  - Expected with moderate confidence (about two to one): the computation at the adjective is local, and the frame
    change leaves the cue–adjective–noun window intact.
- **H3, T₂ on fresh frames (410M).** If T₂ is found, then on C₂ (36 fresh template-2 frames):
  - it `CARRIES` (103 §6.2);
  - it beats random (N-ALL), cue-attending (N-CUE) and best-ranked (N-BEST) disjoint sets;
  - its member tests and its selection verdict follow, all as in 104.
  - Selection adds **X-T410**: T₂ against T₄₁₀ itself (`COINCIDES` if equal).
  - **Prediction:** `READ_SET_SPECIFIC`, with T₂'s median `rec` about 0.85.
- **H4, cross-template transfer of T₄₁₀ (410M).** T₄₁₀, frozen from 103, `CARRIES` on C₂ and beats N-BEST. Here N-BEST
  is the top-3 heads outside T₄₁₀, ranked by D₂'s own D1 singleton and DLA tables (the template-2 competitors).
  - **Prediction:** it carries and beats N-BEST, with a median `rec` about 0.80, a little below C₄'s 0.858.
  - **Prediction:** L07.H02 and L17.H04 `NEEDED` within T₄₁₀ on C₂; L07.H10 uncertain.
- **H5, the smaller models (cross-template).** On C₂, 103's T₇₀ = {L03.H04} and T₁₆₀ = {L03.H01, L07.H07, L11.H00} carry
  the effect, under 104's plans for those models (104's sets, unchanged).
  - **Prediction:** both `READ_SET_SPECIFIC`, with medians about 0.85.
  - 70M is the measure's positive control on template 2: the suffix rule of 104 §6 applies.
- **Paired, descriptive (no force).** For each adjective of C₂, T₄₁₀'s `rec` on template 2 against its `rec` on C₄
  (template 1). The report shows the rank correlation and the median paired difference. If T₂ ≠ T₄₁₀, it also shows
  T₂'s `rec` on C₂ against T₄₁₀'s.

## 4. Data

- **Candidates.** 84 are written (the appendix):
  - **301–336:** C₃'s adjectives, in C₃'s order (the D₂ set).
  - **337–372:** C₄'s adjectives, in C₄'s order (the C₂ set).
  - **373–384:** spares. Each is a new adjective, not used by any earlier frame and eligible.
  - Every occupation is distinct. Every verb in 301–372 differs from its paired frame's verb; the main sets repeat no
    verb, and the spares repeat none of them.
- **Eligibility.** The tokenizer only, as 101's frozen rules check it (`ri.candidate_status`):
  - one adjective token after the cue, the same for the cues `one`, `two`, `three` and `many`;
  - `p_c` from 4 to 7;
  - the adjective is not an earlier cue, not a word of 025's lists, not a target-noun form and not a number word.
  - **Rules added for 105:**
    - adjectives are distinct within 105;
    - the adjective's token equals its paired frame's;
    - the occupation is not an earlier cue word, a word of 025's lists or one of the 80 scored nouns;
    - the text is new.
  - All 84 pass, which the assistant checked before this design.
- **The human linguistic check.** The user checks all 84 rows; each row is `keep` or `flag`, and a flag needs a reason.
  The question asked will be recorded as the check's instructions. The proposed rule is to flag a row if:
  - the verb does not naturally take a plural inanimate object described by the adjective;
  - the occupation does not fit the verb;
  - the adjective reads as a noun or an adverb here (the user's strict rule from 103).
- **The freeze** (tokenizer only, from the committed check):
  - **D₂:** rows 301–336 as kept. Each flagged row is replaced by the first unused kept spare, in number order.
  - **C₂:** rows 337–372 as kept, with flagged rows replaced the same way. Spares are consumed first by D₂'s flags, then
    by C₂'s.
  - A replaced row is unpaired, and the paired analysis leaves it out.
  - If D₂ or C₂ cannot reach 36, the freeze writes nothing (a shortfall) and the design is revised.
- **D₂'s split.** D1 and D2 come from `md1.split_d`: the sha256 order of the frame ids, 18 frames each. The ids are new,
  so the split is new and fixed by the ids alone.
- **Freshness (G7).** No D₂ or C₂ token sequence may appear among the executed ledgers:
  - 005–025 and 101, through the production inputs;
  - 102's and 103's ledgers, pinned by name as in 104;
  - 104's reproduce and confirm ledgers.
  - Every template-2 sequence is new by construction, and the freeze checks it anyway.
- **The guards.**
  - Always: 102's C and reserve, 103's C₃ and 104's C₄.
  - C₂, in every phase before `confirm`.
  - D₂, in every phase except `discover`. `discover` runs only 410M, and only on D₂.
- **The prompts.** Each frame's prompts are `one` (label `ref`), `two`, `three` and `many`, with 102's cue ids, as D's.

## 5. The blind discovery (410M, once)

**MD-2 v1, unchanged.** 105's runner is a subclass of 103's runner:
- `discover` calls 103's `md2_rounds` and `analyse` with D₂'s frames and prompts;
- the thresholds are `md2.THRESHOLDS` (as bound in 103's MD-2 record);
- the D split size is 18 and `behavior_min` is 30;
- the G3 tolerances come from 103's committed `contract-410m.json` (the same model, snapshot and environment).

No contract is re-run.

**The code binding.** Every file whose sha256 103's discovery record binds must be unchanged: 37 package files, 102's
runner and 103's runner. 105's own runner is bound by its digest.

**The rounds:**
- round 0: 36 frames × 4 prompts;
- round 1: the cue- and target-position profiles at every layer on all 36 frames, and every head's singleton on D1;
- the joint rounds of the first pass, the second pass if needed, and MD-1's prefixes.

That is about 17,900 runs, about 75 minutes on 410M.

**G0.** The discovery record recomputes from its saved measurements bit for bit (103's check). The record gives:
- the behavior, the profiles, the stages, the greedy curve and the decision (T₂ or a stop);
- D₂'s attention, singleton and DLA tables;
- H2's outcome, computed mechanically from T₂.

**Blindness.**
- Before `discover`, no model has run any template-2 prompt.
- The discovery record is committed, after an AI integrity review, before the lock.
- C₂ is not run until `confirm`.

## 6. The reproduction gate (before `discover`)

Two checks: (a) uses no model; (b) uses spent data only.

- **(a) The analysis.** 105's `analyse` (103's, through the subclass, with 105's setup) is applied to 103's archived
  410M measurements (`outputs/experiment-103/measurements/discover-p410.pt`, bound by its sha256) and 103's D frames.
  It must reproduce 103's committed 410M MD-2 record exactly in canonical JSON: the behavior, the profiles, the tables,
  the stages, the greedy curve, the chain, the robustness map, the comparison sets and the arms.
  - A difference is a wiring defect, fixed by a reviewed re-run; a second ends 105.
- **(b) The measurement.** On 410M and on D's first two frames (spent), 105's executor path re-runs:
  - round 0 (4 prompts);
  - the profile patches at layers 7 and 17, at `p_c` and `p_t`, in both directions;
  - the singletons of L07.H02 and L17.H04, in both directions.

  That is 2 × (4 + 8 + 4) = 32 runs. Every contrast must equal 103's archive bit for bit (`torch.equal`).
  - A difference is an environment mismatch, handled as in 104 §8: a stop, and a reviewed design revision before any
    re-run.

## 7. The confirmation on C₂ (once; 70M, then 410M, then 160M)

**The measure and the statistics are 104 §5, unchanged:**
- joint head-output install and block at `p_t`; `ins`, `blk` and `rec = ½(ins + blk)`;
- weak frames (`Δc_full > −1` nat) take −∞ in medians and lose every comparison;
- `CARRIES`, with its sub-labels; the precondition of 30 non-weak frames;
- the margin sign test (a win is `rec_f(T) − x_f > 0.10`), exact one-sided at n = 36;
- Holm at one-sided α = 0.025 within each family, gated on the precondition and `CARRIES`;
- frame-bootstrap intervals with seed 20261017 and 10,000 resamples (no force).

**The sets, per model, fixed in the lock from committed records alone:**

- **410M, T₂'s plan** (if T₂ is found): 104's `control_plan` with D₂'s 410M tables and greedy path.
  - N-ALL: 100 sets, seed 20261020.
  - N-CUE: 50 sets, seed 20261021, from heads with D₂ attention ≥ 0.1 outside T₂'s layers.
  - N-BEST: the top-|T₂| outside T₂, by D₂-D1 singleton and by D₂ DLA.
  - Members, T₂ − {h}.
  - Selection: B-DLA and B-TOP on D₂'s tables, plus X-T410 = T₄₁₀.
  - The descriptive arms: GREEDY+k; DLA-TOPk and SINGLETON-TOPk for k ≤ 6; B-ATTN; ALL-LAYERS; U-CUE; U-OUT.
- **410M, T₄₁₀'s cross-template arms** (always):
  - T₄₁₀;
  - N-BEST for T₄₁₀: the top-3 outside T₄₁₀, by D₂-D1 singleton and by D₂ DLA. If D₂'s tables do not exist (the
    behavior stop), they come from 103's D tables, and the record says so;
  - T₄₁₀'s members.
  - Sets already in T₂'s plan are measured once.
- **160M and 70M:** 104's lock plans, verbatim: the same sets, names and null draws, verified against 104's committed
  lock.

**The families:**
- T₂: specificity (m = 3: 26, 26 and 25 wins); members (m = |T₂|); selection (m ≤ 3).
- T₄₁₀ cross: specificity m = 1 (N-BEST only: 25 wins); members m = 3.
- 160M and 70M: as in 104.

**The runtime:**
- 410M: T₂'s plan is about 170 sets, and T₄₁₀'s arms add at most 6. That is about 36 × (2 + 2 × 176) ≈ 12,700 runs,
  about 47 minutes.
- 160M: 11,880 runs, about 18 minutes.
- 70M: 4,392 runs, about 3 minutes.

## 8. Outcomes

**410M, the discovery:**
- `MD2_FOUND` (T₂), `MD2_STOPPED_<stop>` or `NOT_EVALUABLE_INCIDENT`;
- H2: `CORE_SAME`, `CORE_PARTIAL`, `CORE_DISJOINT` or `NO_READ`, with `EXACT` noted if T₂ = T₄₁₀.

**410M, T₂ on C₂:** 104's rows 1–7, prefixed `T2_`. The rows are:
- `NOT_EVALUABLE_INCIDENT`;
- `CONFIRMATION_NOT_EVALUABLE`;
- `READ_NOT_REPLICATED`;
- `READ_NOT_SPECIFIC_VS_RANDOM_HEADS`;
- `…_VS_CUE_ATTENDING_HEADS`;
- `…_VS_BEST_OTHER_HEADS`;
- `READ_SET_SPECIFIC`.

The member outcomes and the selection verdict are appended, with X-T410 among the selection verdicts. With no T₂, the
label is `T2_NO_READ`.

**410M, T₄₁₀ on C₂** (the first matching row):

| # | condition | label |
|---|---|---|
| 1 | an incident in 410M's runs | `X_NOT_EVALUABLE_INCIDENT` |
| 2 | the precondition fails | `X_CONFIRMATION_NOT_EVALUABLE` |
| 3 | not `CARRIES` | `X_READ_NOT_TRANSFERRED` (with the `CARRIES` sub-label) |
| 4 | `CARRIES`; N-BEST not beaten | `X_READ_TRANSFERS_NOT_SPECIFIC` |
| 5 | `CARRIES` and N-BEST beaten | `X_READ_TRANSFERS` |

T₄₁₀'s member outcomes are appended.

**160M and 70M:** 104's labels, with the prefixes `T160_` and `T70_`.

**The positive-control suffix** (104 §6) applies to 410M's T₂ and X labels and to 160M's.

**105's answer:**
- Q4 is answered by the discovery label and T₂'s label.
- Q5 is answered by H2's outcome and T₄₁₀'s cross-template label.
- The final report states both, with what remains open.

**Readings:**
- `CORE_SAME` with `X_READ_TRANSFERS`: the two heads 104 found needed are picked again blind on a second sentence frame,
  and the read found on template 1 carries on template 2. That is evidence against a template-1-specific read, within
  §12's limits.
- `CORE_DISJOINT` with `X_READ_TRANSFERS`: the old read transfers, but MD-2's choice on template 2 differs. The recipe's
  output would then depend on the frame.

## 9. Power and expectation (before any outcome)

- **The behavior on template 2.** Template 1's `Δc_full` ranged from −9.2 to −5.0 nats on C₄ (410M). Template 2 is
  expected to be similar, so few weak frames are expected.
- **The decisive comparisons are wide where they were in 104.** The random and cue-attending nulls are nearly implied by
  `CARRIES`. N-BEST is the informative null, and the member and selection tests are the uncertain ones (L07.H10, and X-T410
  if T₂ ≠ T₄₁₀).
- **Holm's counts at n = 36:** m = 1 needs 25 wins; m = 2 needs 26 and 25; m = 3 needs 26, 26 and 25.
- **H2's outcome is a single discrete observation** with no test statistic. It is a preregistered prediction about the
  frozen procedure's output, read as stated in §8.

## 10. Phases and run policy

| phase | runs | writes |
|---|---|---|
| `validate` | nothing: the pins, the records of 103 and 104, the code digests, G7's sources, the candidates' eligibility | — |
| `freeze` | the tokenizer only, after the committed human check | `frames-105.json` (D₂, C₂, the pairing) |
| `reproduce` | (a) no model; (b) 410M, 32 runs on spent D | `reproduction.json` |
| `discover` | 410M on D₂, once (about 17,900 runs) | `discovery-105.json`, with its measurements |
| `lock` | no forward pass | `preregistration-lock.json`, `preregistration.md` |
| `confirm` | every C₂ patch once: 70M, then 410M, then 160M | `confirm-result.json` |
| `report` | no forward pass; every score recomputed from the saved contrasts | `report.md` |

Run policy, as in 103 and 104:
- each run is marked with an id before its first ledger;
- records are written before the state;
- an interrupted run is withdrawn (no ledger), restored or recorded as an incident;
- `discover` and `confirm` each run once, detached and polled, under `caffeinate -i`, through a guarded launcher (write
  and model allow-lists, O_EXCL sentinels);
- every committed record gets an independent AI integrity review first;
- no runner change runs before it is reviewed (104's process lesson).

## 11. Gates and integrity

- **G0:** every number recomputes from the saved measurements (the discovery's and confirm's).
- **G3:** as 103's discovery (the profile patches' locality), with the contract's tolerances.
- **G7:** freshness against every executed ledger, plus a barrier in confirm's preflight.
- **Ledger authentication:** 102's and 103's ledgers, pinned by name (104's rule). 104's own ledgers are authenticated
  against 104's committed accounting digests.
- **Inputs:** the digest of D's frames, labels and nouns equals 103's MD-2 record's. 105 binds D₂'s and C₂'s frames in
  the freeze record, and the lock binds the freeze record.
- **Code:** the 39 files bound by 103's discovery record must be unchanged, and the reproduction gate passes. The lock
  binds 105's runner digest.
- **The environment:** the pinned snapshots, 020's runtime and versions, and 4 threads.

## 12. Known limits

- **Adjacency is fixed.** The cue is the token directly before the target in both templates (a constraint of the
  frozen code). 105 cannot tell a number-reading head from a previous-token head that copies the cue. A template with a
  gap needs a code change, which would be a new protocol.
- **The adjective is paired.** Template 2 changes the frame before the cue; it does not change the adjective. Sameness
  would generalize across frames, not across target tokens.
- **One behavior, one model family.** The occupations and verbs are the assistant's choices, checked by the user.
- **H2 is one observation.** A partial outcome may reflect MD-2's thresholds (for example, L07.H10's marginal
  coverage) rather than the model.
- **N-BEST's weakness (104)** applies again: it is drawn from below T's own heads in the rankings.
- **The 160M and 70M plans use template-1 tables** (104's), because 105 runs no discovery on them.

## 13. Decisions taken under the user's delegation

- **The template:** "Yesterday the <occupation> <verb> {cue} <adjective>".
- **The pairing:** D₂ takes C₃'s adjectives and C₂ takes C₄'s.
- **The spares and their order.**
- **The null seeds:** 20261020 and 20261021.
- **T₄₁₀'s cross-template family:** N-BEST only, from D₂'s tables.
- **The reuse:** 104's 160M and 70M plans.
- **The reproduction gate's subsets.**

## Appendix: the 84 candidates

| # | set | template-2 text | paired template-1 frame |
|---|---|---|---|
| 301 | D₂ | Yesterday the florist arranged {cue} lovely | 101: Victor and Wanda planted {cue} lovely |
| 302 | D₂ | Yesterday the toymaker designed {cue} silly | 105: Colin and Daisy bought {cue} silly |
| 303 | D₂ | Yesterday the tailor patched {cue} ragged | 110: Isaac and Julia mended {cue} ragged |
| 304 | D₂ | Yesterday the chef served {cue} moist | 114: Blake and Carla baked {cue} moist |
| 305 | D₂ | Yesterday the weaver spun {cue} coarse | 115: Calvin and Dora knitted {cue} coarse |
| 306 | D₂ | Yesterday the gardener watered {cue} mature | 120: Hector and Inez pruned {cue} mature |
| 307 | D₂ | Yesterday the surveyor visited {cue} rural | 122: Karl and Lucy mapped {cue} rural |
| 308 | D₂ | Yesterday the critic reviewed {cue} terrible | 130: Tyler and Uma cooked {cue} terrible |
| 309 | D₂ | Yesterday the botanist grew {cue} tropical | 133: Zack and Zelda planted {cue} tropical |
| 310 | D₂ | Yesterday the realtor inspected {cue} humid | 140: Kevin and Lorna toured {cue} humid |
| 311 | D₂ | Yesterday the farmer plowed {cue} fertile | 141: Martin and Molly farmed {cue} fertile |
| 312 | D₂ | Yesterday the landlord showed {cue} vacant | 143: Oliver and Peggy rented {cue} vacant |
| 313 | D₂ | Yesterday the grocer stocked {cue} canned | 152: Harvey and Iona opened {cue} canned |
| 314 | D₂ | Yesterday the cook added {cue} grated | 154: Lionel and Mabel melted {cue} grated |
| 315 | D₂ | Yesterday the caterer sliced {cue} boiled | 155: Morris and Nancy peeled {cue} boiled |
| 316 | D₂ | Yesterday the bartender squeezed {cue} peeled | 159: Spencer and Thea chopped {cue} peeled |
| 317 | D₂ | Yesterday the agent booked {cue} pleasant | 160: Terrence and Yara rented {cue} pleasant |
| 318 | D₂ | Yesterday the locksmith opened {cue} tricky | 166: Patrick and Edwin solved {cue} tricky |
| 319 | D₂ | Yesterday the jeweler sorted {cue} metallic | 167: Steven and Florence polished {cue} metallic |
| 320 | D₂ | Yesterday the brewer tasted {cue} fiery | 168: Whitney and Conrad bottled {cue} fiery |
| 321 | D₂ | Yesterday the electrician replaced {cue} faulty | 169: Andrew and Dorothy rewired {cue} faulty |
| 322 | D₂ | Yesterday the geologist surveyed {cue} coastal | 170: Daniel and Shirley paved {cue} coastal |
| 323 | D₂ | Yesterday the janitor marked {cue} slippery | 171: Peter and Stanley mopped {cue} slippery |
| 324 | D₂ | Yesterday the pharmacist mixed {cue} potent | 172: Thomas and Edith brewed {cue} potent |
| 325 | D₂ | Yesterday the blacksmith hammered {cue} curved | 173: William and Harold welded {cue} curved |
| 326 | D₂ | Yesterday the designer chose {cue} vibrant | 174: David and Leonard printed {cue} vibrant |
| 327 | D₂ | Yesterday the mechanic removed {cue} useless | 175: Elizabeth and Sidney recycled {cue} useless |
| 328 | D₂ | Yesterday the carpenter leveled {cue} uneven | 176: Joseph and Timothy sanded {cue} uneven |
| 329 | D₂ | Yesterday the plumber kept {cue} usable | 177: Michael and Wallace salvaged {cue} usable |
| 330 | D₂ | Yesterday the nutritionist ordered {cue} organic | 178: Philip and Bernard harvested {cue} organic |
| 331 | D₂ | Yesterday the chemist tested {cue} harmful | 180: Gideon and Jeremy stored {cue} harmful |
| 332 | D₂ | Yesterday the winemaker blended {cue} acidic | 181: Ronald and Frances sipped {cue} acidic |
| 333 | D₂ | Yesterday the waiter returned {cue} burnt | 182: Basil and Dennis scraped {cue} burnt |
| 334 | D₂ | Yesterday the cleaner dried {cue} soaked | 183: Lambert and Russell wrung {cue} soaked |
| 335 | D₂ | Yesterday the photographer captured {cue} scenic | 184: Adrian and Joan mapped {cue} scenic |
| 336 | D₂ | Yesterday the driver raced {cue} speedy | 185: Albert and Howard docked {cue} speedy |
| 337 | C₂ | Yesterday the engineer built {cue} robust | 186: Lloyd and Roland assembled {cue} robust |
| 338 | C₂ | Yesterday the appraiser examined {cue} genuine | 187: Duncan and Byron shipped {cue} genuine |
| 339 | C₂ | Yesterday the curator insured {cue} expensive | 190: Barnaby and Cornelia unpacked {cue} expensive |
| 340 | C₂ | Yesterday the cashier refunded {cue} unused | 191: Desmond and Eloise sealed {cue} unused |
| 341 | C₂ | Yesterday the courier reported {cue} damaged | 192: Ferdinand and Henrietta stacked {cue} damaged |
| 342 | C₂ | Yesterday the merchant sold {cue} imported | 193: Horace and Jeremiah polished {cue} imported |
| 343 | C₂ | Yesterday the vendor displayed {cue} woven | 194: Katrina and Marianne folded {cue} woven |
| 344 | C₂ | Yesterday the innkeeper offered {cue} homemade | 195: Leopold and Nathaniel brewed {cue} homemade |
| 345 | C₂ | Yesterday the technician repaired {cue} electric | 196: Winston and Sebastian rewired {cue} electric |
| 346 | C₂ | Yesterday the upholsterer fixed {cue} ripped | 198: Cassius and Valentina mended {cue} ripped |
| 347 | C₂ | Yesterday the collector gathered {cue} discarded | 199: Felicity and Gilbert recycled {cue} discarded |
| 348 | C₂ | Yesterday the sculptor abandoned {cue} unfinished | 200: Juliet and Kenneth sanded {cue} unfinished |
| 349 | C₂ | Yesterday the fisherman cleared {cue} tangled | 202: Nicola and Oswald untangled {cue} tangled |
| 350 | C₂ | Yesterday the porter carried {cue} filled | 204: Solomon and Veronica emptied {cue} filled |
| 351 | C₂ | Yesterday the confectioner decorated {cue} layered | 205: Yvette and Augustus baked {cue} layered |
| 352 | C₂ | Yesterday the builder raised {cue} reinforced | 206: Clarence and Edmund welded {cue} reinforced |
| 353 | C₂ | Yesterday the inspector rejected {cue} flawed | 207: Gregory and Isaiah glued {cue} flawed |
| 354 | C₂ | Yesterday the decorator hung {cue} painted | 208: Josephine and Lawrence varnished {cue} painted |
| 355 | C₂ | Yesterday the dentist prescribed {cue} coated | 210: Penelope and Raymond swallowed {cue} coated |
| 356 | C₂ | Yesterday the illustrator drew {cue} colorful | 211: Cyrus and Wendell ironed {cue} colorful |
| 357 | C₂ | Yesterday the dressmaker sewed {cue} dotted | 212: Franklin and Abraham stapled {cue} dotted |
| 358 | C₂ | Yesterday the cobbler made {cue} durable | 213: Harrison and Bridget laced {cue} durable |
| 359 | C₂ | Yesterday the farmhand pulled {cue} fibrous | 214: Imogen and Dominic boiled {cue} fibrous |
| 360 | C₂ | Yesterday the installer fitted {cue} flexible | 215: Jonathan and Geraldine coiled {cue} flexible |
| 361 | C₂ | Yesterday the welder cut {cue} hardened | 216: Leonora and Kathleen chiseled {cue} hardened |
| 362 | C₂ | Yesterday the trucker drove {cue} loaded | 217: Montgomery and Nicholas parked {cue} loaded |
| 363 | C₂ | Yesterday the hotelier furnished {cue} luxurious | 218: Patricia and Benedict laundered {cue} luxurious |
| 364 | C₂ | Yesterday the silversmith engraved {cue} polished | 220: Victoria and Kimberly delivered {cue} polished |
| 365 | C₂ | Yesterday the potter fired {cue} porous | 221: Agatha and Natalie tumbled {cue} porous |
| 366 | C₂ | Yesterday the dealer auctioned {cue} pristine | 222: Charlotte and Philippa cataloged {cue} pristine |
| 367 | C₂ | Yesterday the trader shipped {cue} refined | 223: Douglas and Stephanie bottled {cue} refined |
| 368 | C₂ | Yesterday the tiler laid {cue} seamless | 224: Eleanor and Beverly installed {cue} seamless |
| 369 | C₂ | Yesterday the archivist found {cue} shredded | 225: Georgina and Mildred melted {cue} shredded |
| 370 | C₂ | Yesterday the vet bandaged {cue} swollen | 226: Isabella and Pamela dammed {cue} swollen |
| 371 | C₂ | Yesterday the manufacturer produced {cue} synthetic | 227: Jeffrey and Sylvia knotted {cue} synthetic |
| 372 | C₂ | Yesterday the landscaper planted {cue} trimmed | 229: Ralph and Norma repotted {cue} trimmed |
| 373 | spare | Yesterday the restorer cleaned {cue} antique | — (new adjective) |
| 374 | spare | Yesterday the guide rented {cue} portable | — (new adjective) |
| 375 | spare | Yesterday the woodcarver painted {cue} carved | — (new adjective) |
| 376 | spare | Yesterday the drummer tuned {cue} hollow | — (new adjective) |
| 377 | spare | Yesterday the framer mounted {cue} oval | — (new adjective) |
| 378 | spare | Yesterday the physicist aligned {cue} magnetic | — (new adjective) |
| 379 | spare | Yesterday the historian studied {cue} medieval | — (new adjective) |
| 380 | spare | Yesterday the archaeologist recovered {cue} intact | — (new adjective) |
| 381 | spare | Yesterday the forager picked {cue} edible | — (new adjective) |
| 382 | spare | Yesterday the nurseryman potted {cue} exotic | — (new adjective) |
| 383 | spare | Yesterday the architect planned {cue} spacious | — (new adjective) |
| 384 | spare | Yesterday the machinist drilled {cue} cubic | — (new adjective) |
