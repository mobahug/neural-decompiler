# Experiment 103 design: does a multi-stage read-discovery procedure transfer blind to Pythia-410M?

**Design revision 1 (2026-10-17), proposed.** Every review of this design is an AI review (Claude), not human
validation. Authorization: `experiments/103-multi-stage-read-discovery/evidence/authorization-2026-10-17.md` (download of
Pythia-410M-deduped; autonomous phases once designed, reviewed and implemented; the human linguistic check by the user).

## 1. Why 103

- **102's answer.** MD-1 v1 transferred blind to Pythia-160M stopped with `CONSUMPTION_NOT_CONCENTRATED`. The 160M
  verdict is `MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`: "H1 is answered negatively for MD-1 as frozen" (`fcb11c5`). On
  70M, MD-1 rediscovered its known read (L03.H04), and that read passed 102's battery on fresh frames.
- **What the failure taught.** This is exploratory and post hoc, on spent data:
  - 160M's cue-position consumption falls in steps (L3 0.42, L7 0.29, L10 0.07, L11 0.15), and each step is carried by
    one cue-reading head (L03.H01, L07.H07, L10.H09, L11.H00).
  - The four heads jointly recover 0.89 (D1) and 0.88 (D2), as much as 70M's single head (0.83). Without the layer-3
    head they recover 0.44 (`experiments/102-…/post-closure-2026-10-17/`, `fc7acf9`).
  - MD-1's one-layer rule (`Δ_{L*} ≥ 0.5`) excludes such a chain by construction.
- **The hypothesis it justifies.** In these Pythia models, the cue's number reaches the target through a **chain of
  compact head reads at one or more depths**. A fixed procedure that allows one read per consumption step (**MD-2**) finds
  that chain in a model it has never seen.

## 2. Hypotheses and the answer they give

- **H1, MD-2 transfers blind.** MD-2 is frozen before any 410M task prompt runs. Run once on 410M's D, it finds a chain
  `T₄₁₀`: it does not stop.
- **H2, the found chain carries the effect on fresh frames.** On C₃, 36 frames that no model has executed, `T₄₁₀`'s joint
  head-patch recovery meets §6's primary criterion. It is also specific: it beats layer-matched random head sets.
- **H3, 160M's chain on fresh frames.** It is a prospective replication of 102's post-closure finding: MD-2's own 160M
  output `T₁₆₀` (from its retrodiction, §4.4) meets the same criteria on C₃.
- **H4, the positive control.** 70M's `T₇₀`, which must be {L03.H04}, meets them on C₃.
- **Baselines** (§6.3): each found chain is compared with three simple circuit-finding answers of the same size: top
  direct logit attribution, top attention to the cue, and the best single-layer set (what MD-1 would have to return).
- **The answer.** H1 and H2 together, with a pass on the single-layer baseline, would say that the multi-stage read
  discovery generalizes from 70M and 160M to a blind 410M. This is within one behavior, one template and one model
  family. Anything less is reported as labelled, and no label says that a head has no causal role.

## 3. Data

- **Models.** Pythia-70M-deduped, Pythia-160M-deduped and Pythia-410M-deduped (revision `c4fc8d58…`, five pinned files;
  24 layers × 16 heads, `d_model` 1024). The three share a byte-identical tokenizer, so token sequences, and every
  freshness guard on them, are common to all three.
- **D**, the discovery data: 102's 36 D frames (coordinated-adjective; 18/18 split by 102's rule).
  - D is spent for 70M and 160M.
  - For 410M it is unexecuted. MD-2's design used 160M's results on D, never 410M's.
- **C₃**, the confirmation data: 36 frames. No model has executed any of their token sequences (G7 against every
  ledger: 005–025, 101, 102 and 103's own).
  - In order, C₃ takes the 7 kept, unflagged frames of 102's reserve (100, 101, 105, 107, 109, 110, 112; design 102
    §15 earmarks the reserve "for a later replication"), then the first 29 kept, eligible new candidates (113 on).
  - The new candidates are written to design 102 §15's rules: the template "A and B <verb> {cue} <adjective>"; a
    concrete plural-object verb; neither a reciprocal-capable verb (met, hugged, chased, told, visited) nor a money or
    duration verb (spent); an attributive adjective that does not read as a noun or an adverb; a single-token adjective
    used by no earlier candidate; 101's tokenizer eligibility rules (`ri.candidate_status`).
  - Every candidate that could enter C₃ is shown to the user with AI flags for a human linguistic check, recorded and
    committed before the freeze (O4's form).
  - The reserve's 33 other frames are not used.
- **Cues.** One/two only: `one` (581) against `two` (767), as MD-1's `ref`/`two` pair. The stratum cues are not used.

## 4. MD-2 (frozen in this design; implemented as code before any 410M task prompt runs)

MD-2 keeps MD-1's measurements and changes only the selection rule.

1. **Behavior** (MD-1 (a)). `Δc_full ≤ −1` nat in at least 30 of the 36 D frames; otherwise stop `BEHAVIOR_ABSENT`.
2. **Profile** (MD-1 (b)). `R_c(l)` for every layer: the cue-position residual patch at `RESID_PRE.l`, the median over D's
   non-weak frames. The drops are `Δ_l = R_c(l) − R_c(l+1)`, with `Δ_{last} = R_c(last)`.
3. **Stages.** The layers with `Δ_l ≥ 0.05`, ordered by `Δ_l`, the largest first, ties by layer. With none, stop
   `NO_STAGE`. The 0.05 floor sits above every non-stage drop observed on spent data (≤ 0.026 in 160M, ≤ 0.018 in 70M).
4. **Each stage's head.** Among the stage layer's heads whose median attention from the target to the cue over D1 is
   ≥ 0.1 (MD-1's floor), take the one with the largest singleton recovery `s_h` on D1 (MD-1's `rec`, head result at
   `p_t`), ties by head index. A stage with no such head is skipped and recorded.
5. **Greedy chain.**
   - `T₁` is the first stage's head; `T_j = T_{j−1} ∪ {the j-th stage's head}`.
   - After each `j`, measure `T_j`'s joint recovery on D1 and on D2 (one joint patch round: install and block at
     `p_t`).
   - Stop at the first `j` with joint recovery ≥ 0.70 on D1 and ≥ 0.60 on D2 (MD-1's joint thresholds): `T = T_j`.
   - At most 6 stages. If none reaches the thresholds, stop `NO_COMPACT_CHAIN`.
6. **Execution.**
   - Round 0: plain runs.
   - Round 1: profile patches at `p_c` for every layer, in both directions, on all of D; every head's singleton at
     `p_t`, in both directions, on D1 only, which is enough for the ranking.
   - Rounds 2…: one joint round per greedy step.
   - Ledgers are written before each round; every run is exact once; the measurements are saved and re-derived bit for
     bit (102's G0).
7. **Retrodiction, a precondition.** MD-2 is run on 70M's and 160M's D. Their round 0 and round 1 measurements are
   already committed (`md1-record.json`'s and `discovery-160m.json`'s measurement files, by sha256): MD-2 recomputes
   steps 1–4 from those files, and runs only its new joint rounds.
   - On 70M, MD-2 must return `T₇₀ = {L03.H04}`; otherwise stop `MD2_RETRODICTION_FAILED`, and 103 ends.
   - On 160M, the diagnostic's numbers predict `T₁₆₀ = {L03.H01, L07.H07, L11.H00}`: the drops are taken in the order
     L3, L7, L11; the step to L7 reaches 0.696 on D1, under 0.70; adding L11 reaches 0.81. This is a consistency check,
     not a test, since MD-2 was written after seeing 160M. Whatever MD-2 returns is the `T₁₆₀` that H3 tests.

## 5. Phases and authorizations (as in 102)

| phase | runs | writes |
|---|---|---|
| `validate` | nothing; the inputs and pins | — |
| `freeze` | tokenizer only, after the committed human check | C₃'s frames |
| `contract` | 410M on neutral prompts only: identities, NOOP, the L0 pair, timing, G3 and G5 tolerances | the 410M contract |
| `retrodict` | MD-2 on 70M and 160M (spent D; new joint rounds only) | the MD-2 record (with `T₇₀`, `T₁₆₀`) |
| `discover` | MD-2 once on 410M's D (blind) | the 410M discovery record |
| `lock` | weights only | every read set, every control and baseline set, the manifests, §6's rules |
| `confirm` | the patches on C₃, each once | the result |
| `report` | no forward pass | the report |

Each committed record gets an independent AI integrity review before it is committed (the user's authorization).
Stops, incidents and refusals follow 102's rules (O2, O8, O9).

## 6. Confirmation on C₃ (per read set: `T₄₁₀` if found, `T₁₆₀`, `T₇₀`)

1. **Measure.** The per-frame joint recovery `rec_f(T)` (MD-1's measure; install and block of every head of `T` at
   `p_t`), with `Δc_full` from the frame's plain one/two runs. A frame with `Δc_full > −1` nat is weak and counts as a
   failure (the precondition below bounds them).
2. **Primary criterion (CARRIES).** The median over C₃ of `rec_f(T)` ≥ 0.60, and `rec_f(T) ≥ 0.50` in at least 27 of the
   36 frames.
3. **Specificity and baselines.** These are paired over frames. Each comparison passes when the median of
   `rec_f(T) − rec_f(X)` is ≥ 0.10 and a one-sided sign test gives p ≤ α after Holm. The comparison sets `X` are:
   - **S, specificity:** 10 layer-matched random sets. Each takes, for each head of `T`, one other head of the same
     layer, drawn with seed 20261017 from the heads not in `T`. `rec_f(X)` is the median over the 10 sets per frame.
   - **B-DLA:** the `|T|` heads with the largest median direct logit attribution on D (computed on D, frozen at the lock).
   - **B-ATTN:** the `|T|` heads with the largest median attention from the target to the cue on D.
   - **B-1L:** MD-1's own candidate set without its concentration gate: the top three heads, by D1 singleton recovery
     with attention ≥ 0.1, of the layer with the largest drop `Δ_l`. It is computed in the discovery or retrodiction
     record (for 160M, {L03.H01, L03.H06, L03.H02}, MD-1's committed prefix). It is not evaluable for 70M, whose `T` is
     single-layer.

   A baseline set equal to `T` is reported as `COINCIDES` and not tested.
4. **Error control.** Per model, Holm at α = 0.05 over the evaluable comparisons (S, B-DLA, B-ATTN, B-1L), after
   CARRIES passes (gatekeeping). The three models are separate families.
5. **Precondition.** Per model, at least 30 of C₃'s 36 frames are non-weak. Otherwise `PRECONDITION_FAILED`, and that
   model's labels are not evaluable.
6. **Labels.** Per model: `CARRIES` or `NOT_CARRIES`; `SPECIFIC` or `NOT_SPECIFIC`; `BEATS_<B>`, `NOT_BEATS_<B>` or
   `COINCIDES` for each baseline. For 410M, H1's label is `MD2_FOUND` or `MD2_STOPPED_<reason>`.
7. **The answer label.** `MULTI_STAGE_READ_TRANSFERS` if `MD2_FOUND`, and 410M is `CARRIES` and `SPECIFIC`, and either
   410M `BEATS_1L` or `T₄₁₀` is single-layer. Otherwise `MULTI_STAGE_READ_DOES_NOT_TRANSFER` with its failing component.
   H3 and H4 are reported beside it.

## 7. Gates and integrity (as in 102)

- G0: every number recomputes from the saved measurements.
- G2 and G3: patch landing and pass-through, with 410M's tolerances from its contract.
- G7: token-sequence freshness for C₃ and the guards.
- The pinned snapshots, the runtime and the versions are those of 102.
- The run lock; atomic, durable records; interrupted-run recovery; the guarded launcher with write and model
  allow-lists.

## 8. Deviations from 102 and known limits

- One causal measure, head-output patches, instead of 102's read-direction battery. 103 tests the chain as a set of
  components, not as a read direction.
- The random-set control is the median of 10 sets per frame; each set's value is reported, but the 10 sets are not
  tested individually.
- `T₁₆₀` comes from a procedure written after 160M's data, so H3 is a replication of a post hoc finding on fresh frames,
  not a blind discovery.
- The scope: one template and one behavior (one/two agreement), in one model family.

## 9. Decisions for the reviewer

1. MD-2's rules: stage floor 0.05, attention floor 0.1, one head per stage, greedy by drop, at most 6 stages, joint
   thresholds 0.70/0.60.
2. The confirmation's single measure, and the criteria 0.60 median, 27 of 36 frames at ≥ 0.50, and margin 0.10.
3. C₃ as the 7 reserve frames plus 29 new candidates.
4. The baselines B-DLA, B-ATTN and B-1L, and the random control.
5. Reusing 70M's and 160M's committed round-0 and round-1 measurements in the retrodiction.
