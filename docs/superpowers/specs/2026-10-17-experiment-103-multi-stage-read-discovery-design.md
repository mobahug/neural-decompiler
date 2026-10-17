# Experiment 103 design: does a multi-depth read-discovery procedure transfer blind to Pythia-410M?

**Design revision 2 (2026-10-17), proposed.**
- Revision 1 (`2e1a9bb`) had an independent AI design review: **NOT READY**, 2 BLOCKERs, 9 SHOULDs and 8 NOTEs. That
  review is verbatim in `2026-10-17-experiment-103-design-reviews.md`; revision 2 applies all of it (§11).
- Every review of this design is an AI review (Claude), not human validation.
- Authorization: `experiments/103-multi-stage-read-discovery/evidence/authorization-2026-10-17.md`. It covers the download
  of Pythia-410M-deduped and autonomous phases once the design is reviewed and implemented. The human linguistic check
  is the user's.

**Scope** (the string every record carries): "MD-2 v1; coordinated one/two noun-number agreement; one template; developed
on Pythia-70M/160M-deduped → Pythia-410M-deduped blind; joint head-output patching at the target position; the
read-discovery recipe, not the model's algorithm; no claim of composition between the heads".

## 1. Why 103

- **102's answer.** MD-1 v1, transferred blind to Pythia-160M, stopped with `CONSUMPTION_NOT_CONCENTRATED`. The 160M
  verdict is `MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`, "H1 is answered negatively for MD-1 as frozen" (`fcb11c5`). On
  70M, MD-1 rediscovered its known read (L03.H04), and that read passed 102's battery on fresh frames.
- **What the failure taught** (exploratory, post hoc, on spent data):
  - 160M's cue-position consumption falls at several depths: L3 0.42, L7 0.29, L11 0.15 and L10 0.07.
  - At each depth one head that attends to the cue carries most of the drop: L03.H01, L07.H07, L11.H00 and L10.H09.
  - Those four heads jointly recover 0.89 (D1) and 0.88 (D2); without the layer-3 head they recover 0.44
    (`experiments/102-…/post-closure-2026-10-17/`, `fc7acf9`).
  - MD-1's one-layer rule (`Δ_{L*} ≥ 0.5`) excludes such a set by construction.
  - 70M has a second, small stage too (L5, Δ 0.133, led by L05.H07 with s₁ 0.119), but its layer-3 head suffices alone.
- **The hypothesis it justifies.** In these Pythia models, the cue's number reaches the target through compact **reads of
  the cue at one or more depths**. A fixed procedure that allows one compact read per consumption step (**MD-2**) finds
  them in a model it has never seen. No claim is made that the heads compose serially: since `p_t = p_c + 1`, every head
  reads the cue directly into the target, and joint patching does not test dependence between heads.

## 2. Hypotheses

- **H1 (MD-2 transfers blind).** MD-2 is frozen and committed before any 410M task prompt runs. Run once on 410M's D, it
  returns a read set `T₄₁₀`: it does not stop.
- **H2 (the found read carries the effect on fresh frames).** On C₃, 36 frames no model has executed, `T₄₁₀` meets §6.2
  `CARRIES` (both ways) and beats §6.3's random same-layer control. If it has more than one stage, it also beats the
  size-matched single-layer baseline.
- **H3 (160M on fresh frames).** A prospective replication of 102's post-closure finding: MD-2's own 160M output `T₁₆₀`,
  predicted to be {L03.H01, L07.H07, L11.H00}, meets the same criteria on C₃.
- **H4 (the positive control).** 70M's `T₇₀`, which must be {L03.H04}, meets `CARRIES` on C₃.
- **Predictions (no force).**
  - H3: `rec` ≈ 0.81, with an install share of ≈ 0.92 and a block share of ≈ 0.70 (160M's D).
  - H4: `rec` ≈ 0.83, with an install share of ≈ 0.86 and a block share of ≈ 0.80 (70M's D; minimum `rec` 0.75).
  - H2: none, since 410M is blind.

## 3. Data

- **Models.**
  - Pythia-70M-deduped and Pythia-160M-deduped, pinned as in 102.
  - Pythia-410M-deduped: revision `c4fc8d58…`, five pinned files, 24 layers × 16 heads, `d_model` 1024.
  - The three tokenizers are byte-identical (`tokenizer.json` `c24618a1…`), so token sequences, and every freshness
    guard, are shared.
- **D (discovery).** 102's 36 D frames (coordinated-adjective; the 18/18 split by `md1.split_d`).
  - D is spent for 70M and 160M.
  - D has never been executed by 410M. MD-2's design used 160M's results on D and never 410M's.
- **C₃ (confirmation).** 36 frames, chosen in order and without any model:
  - 102's 7 kept, unflagged reserve frames (100, 101, 105, 107, 109, 110, 112), never executed (design 102 §15 reserves
    them "for a later replication");
  - then the first 29 kept, eligible new candidates, numbered 113 onward.
- **The new candidates.**
  - 53 are written, to 102 §15's rules:
    - the template is "A and B <verb> {cue} <adjective>";
    - the names are new;
    - the verb is concrete, with a plural object;
    - the adjective is a single attributive token used by no earlier candidate nor by any D frame;
    - they pass 101's tokenizer eligibility rules (`ri.candidate_status`, continuing 102's taken map).
  - Excluded verbs: reciprocal-capable ones (met, hugged, chased, told, visited, greeted, kissed, groomed, hosted), and
    money, duration or outcome verbs (spent, saved, wasted, won, lost).
  - 102's shortfall rule applies: a freeze shortfall stops before anything is written.
- **The human linguistic check.** In one pass, covering the 7 reserve frames and the 53 candidates (60 rows), the user
  marks each row `keep` or `flag`, with AI flags as advisory notes (O4's form). The check is committed before the freeze.
  The freeze binds 102's check by sha256 as well (`human-linguistic-check.json`).
- **Freshness (G7).** No C₃ token sequence may appear among:
  - the ledgers of 005–025, 101 and 102 (102's stage 1 and confirm included);
  - 102's post-closure diagnostic (432 D runs, D sequences only);
  - 103's own ledgers.

  The ledgers of 005–019 are local and not authenticated by digest (as in 102).

## 4. MD-2 (frozen in this design; code committed, with its digest in the MD-2 record, before `discover`)

MD-2 keeps MD-1's measurements and decisions. It differs in four places:
- the selection rule (steps 3–5);
- the dropped arms: GRAD, the stratum prompts and the D2 singletons;
- the greedy joint rounds;
- the reporting.

1. **Behavior** (MD-1 (a)). `Δc_full ≤ −1` nat in at least 30 of D's 36 frames; otherwise stop `BEHAVIOR_ABSENT`.
2. **Profile** (MD-1 (b)). `R_c(l)` for every layer: the cue-position patch at `RESID_PRE.l`, the median over D's
   non-weak frames.
   - The drops: `Δ_l = R_c(l) − R_c(l+1)`, with `R_c(L) := 0`, so `Δ_{L−1} = R_c(L−1)`, as in
     `md1.layer_profile`.
   - An undefined profile stops `PROFILE_UNDEFINED`.
   - `R_t` (the target-position patches) is measured for the report only.
3. **Stages.** The layers with `Δ_l ≥ 0.05`, the largest drop first; ties go to the lower layer. With none, stop
   `NO_STAGE`. The 0.05 floor lies above every non-stage drop on spent data (≤ 0.026 in 160M, ≤ 0.018 in 70M).
4. **A stage's heads.**
   - Candidates are the stage layer's heads whose median attention from the target to the cue over D1 (MD-1's
     `attention`) is ≥ 0.1, ranked by singleton recovery `s_h` on D1, with ties in canonical head order.
   - Heads are added in that order while their summed `s_h` is below `0.5·Δ_l`, up to 3 heads.
   - A stage whose top candidate has `s_h ≤ 0`, or that has no candidate, is skipped and recorded; it counts toward
     nothing.
   - On spent data, every stage's top head already covers at least 0.70 of its drop, so every stage there has one head
     and the retrodictions are unchanged.
5. **Greedy selection on D1, replication on D2** (MD-1's logic).
   - `T_j` is the union of the first `j` non-skipped stages' heads. At most 6 stages and 8 heads: a stage that would
     exceed 8 heads ends the path.
   - Each `T_j` gets one joint round on all of D: install and block at `p_t`, every head of `T_j` at once, with 1-head
     sets patched the same way.
   - `j*` is the first `j` with joint recovery ≥ 0.70 on D1. If there is none, stop `NO_COMPACT_READ`.
   - `T = T_{j*}` then needs joint recovery ≥ 0.60 on D2; otherwise stop `NOT_REPLICATED`, as MD-1 does.
   - **The greedy curve** is measured to min(6, stages) whatever the stop, for the report.
6. **Execution.**
   - Round 0: the plain runs (ref/two, and three/many for the report).
   - Round 1: the profile patches at `p_c` and `p_t` for every layer and both directions on all of D, and every head's
     singleton at `p_t` in both directions on D1.
   - Rounds 2–7: the greedy joint rounds.
   - Every round's ledger is written first; each run is exact-once; the measurements are saved and re-derived bit for
     bit (G0).
   - The discovery record holds:
     - the full `R_c` and `R_t`;
     - each stage's candidates, attention, `s_h` and coverage `Σs_h/Δ_l`;
     - the greedy curve;
     - the tables for all 384 heads;
     - the robustness map: stage floor 0.03/0.10, attention 0/0.2, joint ±0.1 and caps 4/8. Its cells that need
       unmeasured joints report their stage sets only.
7. **Retrodiction, a precondition, on spent D.**
   - Rounds 0 and 1 come from 102's committed measurement files (bound by the sha256 the committed records hold:
     `retrodict-p70-a1.pt`, `discover-p160.pt`). They are a superset of MD-2's rounds 0 and 1, since D2's singletons
     are simply not used.
   - Only the greedy joint rounds run new.
   - **70M** must return `T₇₀ = {L03.H04}`; otherwise stop `MD2_RETRODICTION_FAILED`, and 103 ends.
   - **160M** must return `{L03.H01, L07.H07, L11.H00}`. This was computed by hand from the committed numbers: j = 2
     reaches 0.696 on D1, then j = 3 reaches 0.814 on D1 and 0.811 on D2. MD-2 is deterministic on committed data, so a
     different output is a code defect: an incident, not a result.
   - The 160M check is consistency, not a test, since MD-2 was written after 160M.

## 5. Phases, run policy and authorizations

| phase | runs | writes |
|---|---|---|
| `validate` | nothing; the inputs, pins, archives and G7 sources | — |
| `freeze` | tokenizer only, after the committed human check | `confirmation-103.json` (C₃) |
| `contract` | 410M on neutral prompts only (102's contract, with 410M's tolerances) | `contract-410m.json` |
| `retrodict` | MD-2's joint rounds on 70M and 160M (spent D) | `md2-record.json` (MD-2's code digest, `T₇₀`, `T₁₆₀`, their baselines) |
| `discover` | MD-2 once on 410M's D (blind) | `discovery-410m.json` |
| `lock` | weights only | every read set, baseline and control set, the manifests and §6's rules |
| `confirm` | every C₃ patch, once | `confirm-result.json` |
| `report` | no forward pass | `report.md` |

**Run policy** (102's rules unless stated).
- An interrupted run, or an incident after a ledger, is an incident; `discover` is never re-run.
- A 410M stop or incident ends only the 410M part. H3 and H4 still run (102's O3), and the 410M outcome is §6.7's.
- A code defect found before `discover` is fixed with a reviewed defect re-run of `retrodict` (102 §4.4). A change to
  MD-2's rules is a new protocol version, never a re-run.
- MD-2's code digest and every rule of §6 are committed (the MD-2 record) before `discover`.
- Each committed record gets an independent AI integrity review before its commit, under the user's authorization.

**Not blind in authorship** (102 §13's mitigations).
- MD-2's rules, thresholds, code and the C₃ freeze are committed before any 410M task prompt.
- 410M has run no task prompt; its contract uses neutral prompts only.
- No 410M quantity enters any rule.

## 6. Confirmation on C₃ (per model: `T₄₁₀` if found, `T₁₆₀`, `T₇₀`)

1. **The measure.** In each frame `f`, the joint install and block of every head of a set `X` at `p_t`, with sources
   from the frame's plain `one`/`two` runs (MD-1's measure):
   - `ins_f(X) = Δc(install)/Δc_full` is the sufficiency share;
   - `blk_f(X) = 1 − Δc(block)/Δc_full` is the necessity share;
   - `rec_f(X) = ½(ins_f + blk_f)`.

   A weak frame (`Δc_full > −1` nat) takes the worst value (−∞) in every median, and counts as a loss in every count
   and every paired comparison.
2. **`CARRIES`** (both ways). All four must hold:
   - median `rec_f(T)` ≥ 0.60;
   - `rec_f(T) ≥ 0.50` in at least 27 of 36 frames;
   - median `ins_f(T)` ≥ 0.50;
   - median `blk_f(T)` ≥ 0.50.

   When the `rec` criteria pass but one share's median is below 0.50, the label is `CARRIES_SUFFICIENCY_ONLY` or
   `CARRIES_NECESSITY_ONLY`, which counts as not carrying. Every label reports both shares.
3. **Comparisons** (paired over frames). `T` beats a set `X` when the number of frames with `rec_f(T) − rec_f(X) > 0.10`
   gives a one-sided binomial (sign) p ≤ α after Holm. Ties, zero differences and weak frames are losses. The sets:
   - **R (`BEATS_RANDOM_SAME_LAYER`):** 10 layer-matched random sets.
     - For each head of `T`, in canonical order, draw one other head of the same layer, uniformly, from that layer's
       heads with attention ≥ 0.1 that are not in `T` (from all its other heads if there are none). Draws are without
       replacement within a set; the sets may repeat.
     - The generator is `torch.Generator().manual_seed(20261017)`, drawn set by set in that order.
     - `rec_f(X)` is the median over the 10 sets in each frame; each set is reported.
   - **B-1L (`BEATS_1L`, only when T has ≥ 2 stages):** the top |T| heads, by D1 singleton among heads with attention ≥
     0.1, of `T`'s first stage layer (the largest drop), filled from that layer's other heads by D1 singleton if there
     are too few.
     - It shares `T`'s first head, so the test pits the later stages' heads against same-layer heads of equal number.
     - With one stage, `B-1L = T`: `COINCIDES`, and the read is single-stage (§6.7).
     - MD-1's own 3-head prefix there is reported descriptively.
   - **B-DLA, B-ATTN, B-TOP:** the |T| heads with the largest D1 median of, respectively:
     - direct logit attribution, signed toward the shift (MD-1's `dla`);
     - attention from the target to the cue (MD-1's `attention`);
     - singleton recovery (D1).

     Ties go in canonical head order. A baseline equal to `T` as a set is `COINCIDES`: untested, and meaning the stage
     logic agrees with the ranking. A partial overlap is tested as is. Each outcome is reported beside the answer.
4. **Error control.** Per model, Holm at one-sided α = 0.025 (102's level) over that model's evaluable comparisons (R,
   B-1L, B-DLA, B-ATTN, B-TOP, without COINCIDES), tested only after `CARRIES` passes (gatekeeping). The three models are
   separate families; a claim across models is an intersection.
5. **Precondition.** Per model, at least 30 of C₃'s 36 frames are non-weak; otherwise `PRECONDITION_FAILED`, and that
   model's labels are not evaluable.
6. **Reported, with no force.**
   - Frame-bootstrap 95 % intervals for every median (10,000 resamples; seed 20261017, passed explicitly).
   - For each multi-stage `T`, leave-one-stage-out (`T` minus each stage).
   - `rec_f(T)` against all heads of `T`'s layers.
   - The 3-head B-1L.
   - Each random set.
7. **Outcomes** (the 410M answer, with H3 and H4 beside it).

| condition | the 410M answer |
|---|---|
| MD-2 stops `BEHAVIOR_ABSENT` or `PROFILE_UNDEFINED`; 410M's C₃ `PRECONDITION_FAILED`; or a G0/G2/G3/G7 incident in a 410M phase | `NOT_EVALUABLE_<BEHAVIOR|PRECONDITION|GATE>`: says nothing about MD-2 |
| MD-2 stops `NO_STAGE`, `NO_COMPACT_READ` or `NOT_REPLICATED` | `MD2_STOPPED_<reason>`: H1 answered negatively for MD-2 as frozen |
| `T₄₁₀` found, not `CARRIES` (or carries one way only) | `MD2_READ_NOT_CONFIRMED` |
| `T₄₁₀` found and `CARRIES`, but not `BEATS_RANDOM_SAME_LAYER` | `MD2_READ_NOT_SPECIFIC` |
| one stage, `CARRIES` and `BEATS_RANDOM_SAME_LAYER` | `SINGLE_STAGE_READ_TRANSFERS` |
| ≥ 2 stages, `CARRIES`, `BEATS_RANDOM_SAME_LAYER`, not `BEATS_1L` | `MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER` |
| ≥ 2 stages, `CARRIES`, `BEATS_RANDOM_SAME_LAYER` and `BEATS_1L` | `MULTI_STAGE_READ_TRANSFERS` |

   - Every answer carries the suffix `_POSITIVE_CONTROL_FAILED` unless H4 (`T₇₀`) is `CARRIES`.
   - The baselines' outcomes (B-DLA, B-ATTN, B-TOP) are appended.
   - No label says that a head has no causal role.

## 7. Power (stated before any outcome)

- **160M on D.** `rec_f(T₁₆₀)` has a median of 0.81, a minimum of 0.69, and is ≥ 0.50 in 36 of 36 frames; its per-frame
  SD is about 0.05–0.08. If the effect generalizes to C₃ as it did for 70M in 102, H3's `CARRIES` is very likely. Its
  comparison with B-1L had `T₁₆₀ − T₂` ≥ 0 in 36/36 frames on D, with a median of 0.142.
- **410M is blind.** MD-2 stops at the first `T` with D1 ≥ 0.70, so a `T₄₁₀` that barely passes on D has roughly even odds
  of `CARRIES` on C₃ (an estimate). `CARRIES` (0.60) is laxer than MD-2's own stop.

## 8. Gates and integrity (as in 102)

- **G0:** every number recomputes from the saved measurements.
- **G2 and G3:** landing and pass-through, with 410M's tolerances from its contract.
- **G7:** token-sequence freshness of C₃, and the guards.
- **Environment:** pinned snapshots; the runtime and versions of 102.
- **Execution safety:** the run lock; atomic, durable records; interrupted-run recovery; the guarded launcher with its
  write and model allow-lists.
- **Archives:** 102's round-0/1 `.pt` files that 103 reuses are git-ignored and bound only by sha256. `validate`
  checks them, and the MD-2 record records them.

## 9. Deviations from 102 and known limits

- **One causal measure,** head-output patching at the target, reported as sufficiency and necessity. This replaces 102's
  read-direction battery: 103 tests sets of components, not a read direction.
- **No dependence between heads is tested** (scope).
- **`T₁₆₀` comes from a procedure written after 160M's data,** so H3 replicates a post hoc finding on fresh frames; it is
  not a blind discovery. H3 tests the 3-head set, not the four-head set of the diagnostic.
- **No negative-control checkpoint,** which 102 §11 proposed.
- **One template, one behavior, one model family.**

## 10. Decisions taken under the user's delegation

These are design choices made under "do your thing"; the user may change any before `discover`:
- **MD-2's rules:** stage floor 0.05; attention floor 0.1; up to 3 heads per stage by half-coverage; greedy order by
  drop; caps of 6 stages and 8 heads; MD-1's 0.70/0.60 and D1/D2 logic.
- **The confirmation criteria:** 0.60 median, 27 of 36 frames, both shares ≥ 0.50, the 0.10 margin, α 0.025.
- **C₃:** the 7 reserve frames plus 29 new candidates, after the user's check.
- **The baselines and the control.**

## 11. Changes in revision 2

| review finding | change |
|---|---|
| B1: the answer label | §6.7's outcome table: a single-stage outcome; not-evaluable outcomes; the positive-control suffix |
| B2: B-1L | size-matched (top |T| of the first stage layer, sharing T's first head); COINCIDES only for a single stage |
| S1: determinism | ties, skipped stages, `s_h ≤ 0`, caps, undefined profile; joint rounds on all of D; MD-1's D1/D2 logic (`NOT_REPLICATED`) |
| S2: one head per stage | up to 3 heads per stage by half-coverage; retrodictions unchanged |
| S3: necessity | both shares reported; `CARRIES` needs both ≥ 0.50 |
| S4: "chain" | "reads at several depths"; the scope string; no claim of composition |
| S5: B-DLA, B-TOP | B-TOP added; D1 medians, signs, ties, COINCIDES and partial overlaps specified |
| S6: S | renamed `BEATS_RANDOM_SAME_LAYER`; drawn from attention ≥ 0.1; the sampler pinned; the all-heads ratio reported |
| S7: statistics, power | weak frames, ties, the margin as a count test, Holm on the sign tests, α 0.025, the explicit bootstrap seed; §7 |
| S8: run policy | §5's policy: H3/H4 after a 410M stop, no re-run of `discover`, defect vs revision, a 160M mismatch as an incident, MD-2 committed before `discover` |
| S9: reporting | the discovery record's tables, the greedy curve, the robustness map; leave-one-stage-out on C₃; predictions |
| N1–N8 | the reserve frames in the check; widened verb exclusions and D's adjectives; G7 sources; the archives bound by sha256; "keeps MD-1's measurements" restated; 70M's second stage; the authorship mitigations; intersections and no negative control as limits |
