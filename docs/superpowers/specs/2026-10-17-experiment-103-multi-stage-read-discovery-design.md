# Experiment 103 design: does a multi-depth read-discovery procedure transfer blind to Pythia-410M?

**Design revision 5 (2026-10-18), proposed.**
- Revision 1 (`2e1a9bb`) had an independent AI design review: **NOT READY**, 2 BLOCKERs, 9 SHOULDs and 8 NOTEs. That
  review is verbatim in `2026-10-17-experiment-103-design-reviews.md`; revision 2 applies all of it (§11).
- Revision 2 (`d69fbab`) had a focused AI re-check: **READY WITH CHANGES**, 0 BLOCKERs, 6 SHOULDs and 7 NOTEs (verbatim in
  the same file). Revision 3 applies all of it (§12).
- Revision 3's implementation (`50a5294`) had an independent AI implementation review: **NOT READY**, 2 BLOCKERs, 8
  SHOULDs and 8 NOTEs (verbatim in `2026-10-18-experiment-103-implementation-reviews.md`). Revision 4 writes its design
  consequences, and the user's human linguistic check, into this text (§13).
- Revision 4 (`5eefadf`) and its implementation (`723e4ea`) had an independent AI re-check: **READY WITH CHANGES**, 0
  BLOCKERs, 6 SHOULDs and 15 NOTEs (verbatim in the same file). Revision 5 applies its design consequences and the
  user's fourth answer to the human check (§14). No model has run any 103 prompt.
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
  - H4: `rec` ≈ 0.83, with an install share of ≈ 0.86 and a block share of ≈ 0.80, and a minimum `rec` of 0.75. These
    come from 70M's D, computed from the archived `retrodict-p70-a1.pt` (sha256 `c9ff9105…`, bound by `md1-record.json`).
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
- **C₃ (confirmation).** 36 frames, chosen in order and without any model (revision 3, S-E):
  - first, those of 102's 7 kept, unflagged reserve frames (100, 101, 105, 107, 109, 110, 112) that are kept in 103's
    check too and fresh under G7, in number order (they were never executed; design 102 §15 reserves them "for a
    later replication");
  - then the new candidates kept in 103's check, eligible and fresh, in number order (113 onward), until C₃ holds 36;
  - otherwise the shortfall rule applies: the freeze stops before anything is written.
  - With the user's check (below), the rule gives reserve frames 101, 105 and 110, the 14 kept candidates of 113–160
    (114, 115, 120, 122, 130, 133, 140, 141, 143, 152, 154, 155, 159, 160), and the first 19 kept candidates of 166–189
    (166–178 and 180–185). The freeze recomputes this and decides.
- **The new candidates.**
  - 77 are written, to 102 §15's rules: 53 in revision 3 (113–165) and 24 in revision 4 (166–189), which replace the
    rows the check flagged (below):
    - the template is "A and B <verb> {cue} <adjective>";
    - the names of 166–189 are new: used by no earlier frame or candidate. Revision 3 said this of 113–165 too, but 20
      of them reuse a name from an earlier frame (the implementation review's N3). That text was wrong; freshness never
      rested on names, but on G7's token sequences;
    - the verb is concrete, with a plural object. For 166–189 the verbs were chosen to take inanimate objects, so that
      the reciprocal rule below would not apply (an AI judgment);
    - the adjective is a single attributive token used by no earlier candidate nor by any D frame;
    - they pass 101's tokenizer eligibility rules (`ri.candidate_status`, continuing 102's taken map).
  - Excluded verbs (a closed list): met, hugged, chased, told, visited, greeted, kissed, groomed, hosted, and the money,
    duration or outcome verbs spent, saved, wasted, won and lost. Any other verb that can take "one another" as an
    animate object (comforted, scolded, questioned, followed, …) carries an advisory AI flag for the human check.
    "One another" as an indirect object ("baked one another a cake") is not counted.
  - 102's shortfall rule applies: a freeze shortfall stops before anything is written.
- **The human linguistic check.** It covers the 7 reserve frames and the 77 candidates (84 rows); the user marks each
  row `keep` or `flag`, with AI flags as advisory notes (O4's form). A decision is recorded per row. The check is
  committed before the freeze. The freeze binds 102's check by sha256 as well (`human-linguistic-check.json`).
  - **What happened (2026-10-17/18).** Revision 3's AI flags marked 12 of the 60 rows; the user upheld them. The
    implementation review then found the flags under-inclusive under the reciprocal rule: 121, 124, 145 and 148 (and
    138, flagged for another reason). The user flagged those 4 too.
  - Applying the rule to every row (an AI judgment) raised 22 more: the reserve frames 100, 107, 109 and 112, and the
    candidates 116, 117, 128, 129, 131, 132, 134, 135, 136, 139, 146, 149, 150, 151, 153, 156, 157 and 161. Flagging
    them would leave 22 frames, a shortfall.
  - The user chose the strict rule: flag all 22, and add 166–189 (two of them, 179 and 189, carry AI flags for their
    adjectives, which the user upheld).
  - The AI re-check of revision 4 then rated five kept rows comparable to the flagged ones: 113 stirred ("likely"), and
    118 and 142 packed, 125 climbed and 158 sliced ("borderline"). It rated six more as weak: 105 bought, 152 opened,
    159 chopped, 174 printed, and 101 and 133 planted. The user flagged the five and kept the six (revision 5).
  - The check holds 45 flags and 39 kept rows. No C₃ verb is one that an AI review rated likely or borderline under the
    rule. Several kept verbs still take animate objects in other uses ("bought", "planted"), so the rule's application
    is an AI-assisted human judgment, not a property of the verbs (§9).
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
   - Heads are added in that order while their summed `s_h` is below `0.5·Δ_l`, up to 3 heads. A later candidate is
     added only if its `s_h > 0`; the first one that is not ends the stage (revision 3, S-F).
   - A stage whose top candidate has `s_h ≤ 0`, or that has no candidate, is skipped and recorded; it counts toward
     nothing. If every stage is skipped, stop `NO_STAGE`.
   - On spent data, every stage's top head already covers at least 0.70 of its drop, so every stage there has one head
     and the retrodictions are unchanged.
5. **Greedy selection on D1, replication on D2** (MD-1's logic).
   - `T_j` is the union of the first `j` non-skipped stages' heads. At most 6 stages and 8 heads: a stage that would
     exceed 8 heads ends the path.
   - Each `T_j` gets one joint round on all of D: install and block at `p_t`, every head of `T_j` at once, with 1-head
     sets patched the same way.
   - `j*` is the first `j` with joint recovery ≥ 0.70 on D1.
   - **A second pass** (revision 3, S-D, so that MD-2 contains MD-1 within a stage) runs only if the first finds no
     `j*`. Each stage is filled to its top 3 candidates with `s_h > 0`, whatever their coverage, and the greedy path
     and its joint rounds are repeated. If the second pass also finds no `j*`, stop `NO_COMPACT_READ`.
   - `T = T_{j*}` (of the pass that found it) then needs joint recovery ≥ 0.60 on D2; otherwise stop
     `NOT_REPLICATED`, as MD-1 does.
   - **The greedy curve** is measured to min(6, non-skipped stages) whatever the stop, for the report. MD-1's own 2- and
     3-head prefixes on the largest stage are measured too (no force: they give a `NO_COMPACT_READ` its context).
     MD-1's `k`-head prefix (revision 4, N8) is the first `k` of the stage layer's candidates (attention ≥ 0.1) ranked
     by D1 singleton, with no fill from heads below the attention floor. It is measured only when the layer has at least
     `k` candidates, on all of D, in both directions, as its own round (`JM`, at most 144 runs).
6. **Execution.**
   - Round 0: the plain runs (ref/two, and three/many for the report).
   - Round 1: the profile patches at `p_c` and `p_t` for every layer and both directions on all of D, and every head's
     singleton at `p_t` in both directions on D1.
   - Then the greedy joint rounds (`J1`, the first pass; `J2`, the second pass if it runs) and `JM`, MD-1's prefixes.
   - Every round's ledger is written first; each run is exact-once.
   - **G0** (revision 4, B1). After every round, the measurements are saved durably:
     - every run's contrast vector, and every run's logits digest;
     - the `one`/`two` plain runs' captured slices (every layer's input at `p_c` and `p_t`, every head's result and
       attention at `p_t`, the last layer's output at `p_t`) and their logits at `p_t`, the L0 check's sources;
     - the DLA's inputs (`ū`, `γ`, `ε`).

     The `three`/`many` plain runs keep one site; a capture is passive and changes no logit (revision 5, memory).
     Once the last round has run, the whole record is computed again from the
     saved file (reloaded from disk) and must equal the in-memory record bit for bit (canonical JSON); otherwise an
     incident. The cue-position patch at layer 0 must reproduce its source prompt's logits bit for bit (102's check).
     The retrodiction saves its new joint rounds in the same way, beside 102's archives.
   - The discovery record holds:
     - the full `R_c` and `R_t`;
     - each stage's candidates, attention, `s_h` and coverage `Σs_h/Δ_l`;
     - the greedy curve;
     - the tables for all 384 heads;
     - the robustness map: stage floor 0.03/0.10, attention 0/0.2, coverage 0.3/0.7, joint ±0.1 (D1 0.60/0.80 with D2
       0.50/0.70), and a stage cap of 4/8 with the head cap at 8 (N-c). One rule changes per cell. Its cells that need
       unmeasured joints report their stage sets and paths only;
     - MD-1's prefixes and their joints on D1 and D2;
     - the ledgers' digests, the accounting and the largest G3 value.
7. **Retrodiction, a precondition, on spent D.**
   - Rounds 0 and 1 come from 102's committed measurement files (bound by the sha256 the committed records hold:
     `retrodict-p70-a1.pt`, `discover-p160.pt`). They are a superset of MD-2's rounds 0 and 1, since D2's singletons
     are simply not used.
   - Only the greedy joint rounds run new.
   - **70M** must return `T₇₀ = {L03.H04}`; otherwise the attempt is `MD2_RETRODICTION_FAILED`. 103 ends unless one
     reviewed defect fix (§5) explains it; a second failure or mismatch ends 103 (revision 5, S-4: one rule, §5's).
   - **160M** must return `{L03.H01, L07.H07, L11.H00}`. This was computed by hand from the committed numbers: j = 2
     reaches 0.696 on D1, then j = 3 reaches 0.814 on D1 and 0.811 on D2.
   - **The re-measured joints must match** (revision 3, N-d). The new joint rounds repeat patches already measured:
     160M's `T_1`–`T_4` in 102's post-closure diagnostic (D1 0.3386, 0.6963, 0.8136, 0.8900), and 70M's `T_1` in its
     committed singleton. Each must match within 1e-9. A mismatch, or a different output, is a code defect: an
     incident, not a result. A second unexplained mismatch ends 103 with no 410M answer.
     - All four of 160M's sets and 70M's `T_1` must be among the measured sets; a missing one is a mismatch (revision 4,
       S3).
     - MD-1's prefixes (step 5) repeat 102's round-2 joints where 102 measured the same set; those must match within
       1e-9 too, and the record lists which had a counterpart.
     - The DLA table is recomputed from the archive and the weights, and must match the committed one within 1e-9.
   - The 160M check is consistency, not a test, since MD-2 was written after 160M.

## 5. Phases, run policy and authorizations

| phase | runs | writes |
|---|---|---|
| `validate` | nothing; the inputs, pins, archives and G7 sources | — |
| `freeze` | tokenizer only, after the committed human check | `confirmation-103.json` (C₃) |
| `contract` | 410M on neutral prompts only (102's contract, with 410M's tolerances) | `contract-410m.json`; after a third failed attempt, an incident `discovery-410m.json` |
| `retrodict` | MD-2's joint rounds on 70M and 160M (spent D) | `retrodiction-a<n>.json` (every attempt); on a pass, `md2-record.json` (MD-2's code digests, `T₇₀`, `T₁₆₀`, their baselines) |
| `discover` | MD-2 once on 410M's D (blind) | `discovery-410m.json` |
| `lock` | weights only | every read set, baseline and control set, the manifests and §6's rules |
| `confirm` | every C₃ patch, once | `confirm-result.json` |
| `report` | no forward pass | `report.md` |

**Run policy** (102's rules unless stated).
- An interrupted run, or an incident after a ledger, is an incident; `discover` is never re-run.
- A 410M stop or incident ends only the 410M part. H3 and H4 still run (102's O3), and the 410M outcome is §6.7's.
- An incident in `lock` or `confirm` voids the labels of every model whose runs it touches (102 §9): a model's labels
  stand only if all of its own runs completed without an incident. `MD2_RETRODICTION_FAILED` ends 103 with no 410M answer.
- A code defect found before `discover` is fixed with a reviewed defect re-run of `retrodict` (102 §4.4). A change to
  MD-2's rules is a new protocol version, never a re-run.
- MD-2's code digest and every rule of §6 are committed (the MD-2 record) before `discover`.
- Each committed record gets an independent AI integrity review before its commit, under the user's authorization.

**Re-runs and recovery** (revision 4, S1–S4). Every model phase marks its run, with a fresh run id, before its first
ledger. A process that dies leaves the mark, and the next invocation of any later phase settles it (`report` and `lock`
included, before they require any record; `validate` loads no state, and `freeze` refuses once any other phase exists):
- with no ledger of that run, the run is withdrawn (nothing ran);
- otherwise, a record that verifies and carries the run's id is restored;
- otherwise the run is an interrupted incident, recorded under that run's own commit.

Records are written before the state that clears the mark.
- **`contract`** (neutral prompts only, so a re-run spends nothing).
  - After a stop or an incident, it re-runs only with a committed review of a committed fix (`--fix-review`). After an
    interruption, the review alone suffices.
  - A committed contract re-runs, with no review, only when a scientific path changed since its commit, before
    `discover` (102's rule), so that the contract binds the code `discover` runs.
  - At most 3 attempts end without a contract. The third ends the 410M part: the contract writes an incident discovery
    record, so the 410M answer is row 1 (`NOT_EVALUABLE_INCIDENT`), and `lock` and `confirm` go on for H3 and H4.
- **`retrodict`** (spent data).
  - Any re-run, before `discover`, names a committed review written after the last attempt (`--defect-review`).
  - After a mismatch, another incident, `MD2_RETRODICTION_FAILED` or a pass, it needs a committed scientific fix
    since that attempt as well. After an interruption, the review alone suffices.
  - MD-2's version and thresholds may not change (a revision).
  - A second attempt that ends in a mismatch or `MD2_RETRODICTION_FAILED` ends 103.
  - A table mismatch found before the first ledger (70M's recomputed attention, singletons or DLA) is a counted
    mismatch, not a withdrawal (revision 5, S-1).
  - A killed retrodiction is restored only from its attempt file, which is written last (after its MD-2 record on a
    pass). Otherwise it is recorded as interrupted, and an MD-2 record it may have left is removed (revision 5, N-7).
- **`discover`** never re-runs. An interrupted discovery is restored from its record, or it is an incident.
- **`confirm`**:
  - **Preflight** (before its mark, a refusal that writes nothing):
    - every locked model's snapshot, runtime and versions;
    - the committed discovery record;
    - C₃'s structure: 36 distinct frames, `p_t = p_c + 1`, cue ids 581 and 767;
    - the lock re-derived from its records;
    - a G7 barrier: C₃ against every ledger, 103's own included.
  - **Before the first ledger.** A failure or an interruption before any confirm ledger withdraws the run; nothing
    ran, so `confirm` is not spent (revision 5, S-2).
  - **The bindings** (revision 5, S-3), checked in `lock` and in this preflight:
    - the MD-2 record is the last retrodiction attempt's pass, under the frozen C₃ and the current inputs;
    - a discovery record written by `discover` names the committed MD-2 record, contract, C₃ and inputs, and the
      state's run.
  - **Per model.** Each model's measurements and score are persisted as it completes, and the model is freed before the
    next loads.
  - **An interruption or kill.** The result is written from the completed models, and every other locked model is
    `NOT_EVALUABLE_INCIDENT`. So H4 and H3 survive an interruption of 410M's runs.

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
   `CARRIES_NECESSITY_ONLY`, which counts as not carrying. When both are below 0.50, or the `rec` criteria fail, it is
   `NOT_CARRIES`. Every label reports both shares.
3. **Comparisons** (paired over frames). `T` beats a set `X` when the number of frames with `rec_f(T) − rec_f(X) > 0.10`
   gives a one-sided binomial (sign) p ≤ α after Holm. Ties, zero differences and weak frames are losses. The sets:
   - **R (`BEATS_RANDOM_SAME_LAYER`):** 10 layer-matched random sets.
     - For each head of `T`, in canonical order, draw one other head of the same layer, uniformly, from that layer's
       heads with attention ≥ 0.1 that are not in `T` and not yet drawn for this set. When that pool is empty for a
       draw, use all the layer's other heads not in `T` and not yet drawn (revision 3, S-F). Draws are without
       replacement within a set; the sets may repeat.
     - The generator is `torch.Generator().manual_seed(20261017)`, drawn set by set in that order.
     - `rec_f(X)` is the median over the 10 sets in each frame; each set is reported.
   - **B-1L (`BEATS_1L`, only when T has ≥ 2 stages):** among `T`'s stage layers, the layer whose top |T| heads have the
     largest summed D1 singleton (revision 3, S-C), ties to the larger drop. Its set is the top |T| heads by D1 singleton
     among heads with attention ≥ 0.1, filled from the layer's other heads by D1 singleton, ties in canonical order.
     - So a weak first stage cannot win `BEATS_1L` for `T`. On 160M the layer is still L3 (Σs 0.343, against L7 0.214
       and L11 0.159).
     - With one stage, `B-1L = T`: `COINCIDES`, and the read is single-stage (§6.7).
     - MD-1's own 3-head prefix (§4.5, no fill) on B-1L's layer, or on a single-stage `T`'s layer, is the arm `MD1-3`,
       reported descriptively. It is measured only when that layer has at least 3 candidates.
   - **B-DLA, B-ATTN, B-TOP:** the |T| heads with the largest D1 median of, respectively:
     - direct logit attribution, signed toward the shift (MD-1's `dla`);
     - attention from the target to the cue (MD-1's `attention`);
     - singleton recovery (D1).

     Ties go in canonical head order. A baseline equal to `T` as a set is `COINCIDES`: untested, and meaning the stage
     logic agrees with the ranking. `COINCIDES` is a fact about the sets, so it is reported whether or not gatekeeping
     passes (revision 5). A partial overlap is tested as is. Each outcome is reported beside the answer.
4. **Error control.** Per model, after `CARRIES` passes (gatekeeping), Holm at one-sided α = 0.025 (102's level)
   within two families:
   - **the decisive family:** R, and B-1L when it is evaluable;
   - **the baseline family:** B-DLA, B-ATTN and B-TOP, without COINCIDES. It is reported beside the answer, with no
     force (revision 3, N-a).

   The counts at n = 36: 25 frames for m = 1; 26 and 25 for m = 2; 26, 26 and 25 for m = 3. The three models are
   separate families; a claim across models is an intersection.
5. **Precondition.** Per model, at least 30 of C₃'s 36 frames are non-weak; otherwise `PRECONDITION_FAILED`, and that
   model's labels are not evaluable.
6. **Reported, with no force** (revision 4, S6: `report` computes them from the saved confirmation measurements, with no
   forward pass, after recomputing every score from them and requiring it to equal the recorded one).
   - Frame-bootstrap 95 % intervals for every median: 10,000 resamples of the 36 frames, with a fresh
     `torch.Generator().manual_seed(20261017)` per interval. Weak frames stay −∞, and the median is §6.1's. The
     2.5th and 97.5th percentiles are taken by nearest rank: the ⌈pN⌉-th smallest of the N = 10,000 medians.
   - For a single-stage `T`: whether MD-1's own rule (Δ ≥ 0.5 and R_c ≥ 0.7) would have accepted that layer (N-e).
   - For each multi-stage `T`, leave-one-stage-out (`T` minus each stage).
   - `rec_f(T)` against all heads of `T`'s layers: both medians, and the median per-frame difference.
   - `MD1-3`.
   - Each random set.
   - The predictions of §2 beside the measured values, and the discovery record's stages, greedy curve, MD-1 prefixes
     and robustness map.
7. **Outcomes.** For the 410M answer, **the first matching row applies**, in this order (revision 3, S-A):

| # | condition | the 410M answer | what it answers |
|---|---|---|---|
| 1 | an incident that ends the 410M part (the contract's third failed attempt), any incident in `discover` or in 410M's runs in `lock`/`confirm`, including the gates G0/G2/G3/G7 and an interrupted run | `NOT_EVALUABLE_INCIDENT` | nothing about MD-2 |
| 2 | MD-2 stops `BEHAVIOR_ABSENT` or `PROFILE_UNDEFINED` | `NOT_EVALUABLE_BEHAVIOR` | nothing about MD-2 |
| 3 | MD-2 stops `NO_STAGE`, `NO_COMPACT_READ` or `NOT_REPLICATED` | `MD2_STOPPED_<reason>` | H1 negatively, for MD-2 as frozen |
| 4 | `T₄₁₀` found; 410M's C₃ `PRECONDITION_FAILED` | `MD2_FOUND_CONFIRMATION_NOT_EVALUABLE` | H1 positively; nothing about H2 |
| 5 | `T₄₁₀` found; not `CARRIES` (or one way only) | `MD2_READ_NOT_CONFIRMED` | H1 positively; H2 negatively |
| 6 | `T₄₁₀` found and `CARRIES`; not `BEATS_RANDOM_SAME_LAYER` | `MD2_READ_NOT_SPECIFIC` | H1 positively; H2 negatively (specificity) |
| 7 | one stage; `CARRIES` and `BEATS_RANDOM_SAME_LAYER` | `SINGLE_STAGE_READ_TRANSFERS` | H1 and H2 positively, for a single depth (N-e: it rests on `CARRIES` and R) |
| 8 | ≥ 2 stages; `CARRIES` and `BEATS_RANDOM_SAME_LAYER`; not `BEATS_1L` | `MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER` | H1 positively; the later stages add nothing testable |
| 9 | ≥ 2 stages; `CARRIES`, `BEATS_RANDOM_SAME_LAYER` and `BEATS_1L` | `MULTI_STAGE_READ_TRANSFERS` | H1 and H2 positively, across depths |

   - **103 ends with no 410M answer** if a second retrodiction attempt ends in a mismatch or `MD2_RETRODICTION_FAILED`
     (§4.7, §5), or if no reviewed defect fix follows a first one.
   - **If `report` cannot recompute a score or the answer** from the saved measurements (G0), it refuses to render. The
     affected labels are then reported as not evaluable, with the refusal as the incident (revision 5, N-11).
   - **The positive-control suffix** (revision 3, S-B) applies only to rows 5–9 and to H3:
     - `_POSITIVE_CONTROL_FAILED` when H4 is evaluable and not `CARRIES`;
     - `_POSITIVE_CONTROL_NOT_EVALUABLE` when H4 is not evaluable (70M's C₃ precondition, or an incident in 70M's runs).
     - Either suffix reads, as in 102 §8.5: the answer cannot be read as a statement about MD-2's chain test.
   - **H3 and H4 take rows 4–9 per model** (the labels, exactly; revision 4, S8).
     - **H4** needs `CARRIES` only. Its label is one of:
       - `T70_CARRIES` or `T70_NOT_CARRIES`;
       - `T70_NOT_EVALUABLE_INCIDENT` (an incident in 70M's runs);
       - `T70_NOT_EVALUABLE_PRECONDITION` (70M's C₃ precondition fails).
     - **H3**'s label is `T160_` followed by the matching row's label without `MD2_`:
       - from row 4: `T160_FOUND_CONFIRMATION_NOT_EVALUABLE`;
       - from rows 5 and 6: `T160_READ_NOT_CONFIRMED` and `T160_READ_NOT_SPECIFIC`;
       - from rows 7–9: `T160_SINGLE_STAGE_READ_TRANSFERS`, `T160_MULTI_STAGE_NOT_BETTER_THAN_SINGLE_LAYER` and
         `T160_MULTI_STAGE_READ_TRANSFERS`;
       - for an incident in 160M's runs: `T160_NOT_EVALUABLE_INCIDENT`.
       The suffix applies from row 5 on.
   - The baseline family's outcomes (B-DLA, B-ATTN and B-TOP) are appended to every answer from row 4 on:
     - `BEATS`, `NOT_BEATS` or `COINCIDES`;
     - or `NOT_TESTED`, when the precondition or `CARRIES` failed (gatekeeping).
   - No label says that a head has no causal role. "Read" means a head that attends from the target to the cue; that is
     correlational evidence of reading, and there is no position test (N-f).

## 7. Power (stated before any outcome)

- **160M on D.** `rec_f(T₁₆₀)` has a median of 0.81, a minimum of 0.69, and is ≥ 0.50 in 36 of 36 frames; its per-frame
  SD is about 0.05–0.08. If the effect generalizes to C₃ as it did for 70M in 102, H3's `CARRIES` is very likely.
  - B-1L on 160M is {L03.H01, L03.H02, L03.H06}, with a joint of about 0.35 on D. That is a gap of about 0.46 in medians
    from `T₁₆₀`, so `BEATS_1L` is likely.
  - The leave-last-stage-out set `T₂` is reported only: `T₁₆₀ − T₂ > 0.10` in 32 of 36 frames on D.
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
- **The half-coverage rule can leave part of a drop behind.** A stage covered 0.5–0.7 by its heads leaves a third to a
  half of its drop, and consumption spread below the 0.05 floor is not staged. The second pass and the robustness map
  expose this but do not remove it (S-D).
- **"Read" is correlational.** It rests on attention from the target to the cue, with no position test (N-f).
- **One template, one behavior, one model family.**
- **C₃'s verbs differ from D's** (revisions 4 and 5).
  - D's 33 verbs keep several that the strict rule would flag (carried, painted, scrubbed, served, washed, …).
  - C₃ excludes every verb an AI review rated likely or borderline; 3 of its 33 verbs are D's (baked, bought, stored). (fed, groomed and hugged occur in 102's C and reserve, not in D, as revision 4 wrongly said.)
  - C₃ is the same template, but not the same distribution of verbs. A failure on C₃ could reflect that difference.

## 10. Decisions taken under the user's delegation

These are design choices made under "do your thing"; the user may change any before `discover`:
- **MD-2's rules:** stage floor 0.05; attention floor 0.1; up to 3 heads per stage by half-coverage; greedy order by
  drop; caps of 6 stages and 8 heads; MD-1's 0.70/0.60 and D1/D2 logic.
- **The confirmation criteria:** 0.60 median, 27 of 36 frames, both shares ≥ 0.50, the 0.10 margin, α 0.025.
- **C₃:** the reserve frames kept in both checks (3 of 7), then the kept candidates in number order (33), after the
  user's check (revisions 4 and 5; the user decided the reciprocal rule).
- **The baselines and the control.**

## 11. Changes in revision 2

| review finding | change |
|---|---|
| B1: the answer label | §6.7's outcome table: a single-stage outcome; not-evaluable outcomes; the positive-control suffix |
| B2: B-1L | size-matched (top \|T\| of a stage layer); COINCIDES only for a single stage |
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

## 12. Changes in revision 3

| re-check finding | change |
|---|---|
| S-A: the outcome table | ordered rows (the first match applies); incidents (`NOT_EVALUABLE_INCIDENT`); a found read with a failed precondition; H3 and H4 labels; "what it answers"; voiding by model; the retrodiction-failure end |
| S-B: the suffix | rows 5–9 and H3 only; `_POSITIVE_CONTROL_NOT_EVALUABLE` |
| S-C: B-1L's layer | T's stage layer with the largest summed top-\|T\| singletons, ties to the larger drop |
| S-D: superset of MD-1 within a stage | a second pass filling stages to 3 positive heads when the first finds no `j*`; MD-1's prefixes measured for context; the limit stated |
| S-E: C₃'s fill rule | reserve frames kept in both checks and fresh, then new candidates in number order; per-row decisions; the closed verb list and advisory reciprocal flags |
| S-F: the code's choices | `s_h > 0` for added heads; all stages skipped → `NO_STAGE`; non-skipped stages counted; the R fallback; canonical ties in the fill; both shares short → `NOT_CARRIES` |
| N-a | B-1L cited correctly in §7; Holm counts; a separate no-force baseline family |
| N-b | H4's predicted shares sourced to the archived 70M file |
| N-c | robustness map: coverage 0.3/0.7 and an unambiguous cap |
| N-d | re-measured joints must match the committed ones within 1e-9 |
| N-e | single-stage outcomes noted as resting on CARRIES and R; MD-1's rule on that layer reported |
| N-f | "read" stated as correlational |
| N-g | table pipes escaped |

## 13. Changes in revision 4

| source | change |
|---|---|
| the human check (2026-10-17/18) | §3: 84 rows; the reciprocal rule applied to every row by the user's decision; 24 new candidates (166–189, new names, verbs with inanimate objects); C₃'s expected composition; the names statement corrected (N3) |
| B1: G0 | §4.6: saved after every round, the record recomputed from the reloaded file bit for bit, the L0 logits check; the retrodiction's joint rounds saved too |
| B2: MD-1's prefixes | §4.5: defined without fill (N8), measured as round `JM`; §6.3: the arm `MD1-3` for a single-stage `T` too |
| S1: confirm | §5: the preflight, per-model persistence, a result after an interruption or kill |
| S2: contract | §5: re-runs with a reviewed fix, at most 3 attempts, then an incident discovery record (row 1) and H3/H4 go on |
| S3: retrodict | §4.7: all four 160M sets and 70M's `T_1` required, MD-1's prefixes and DLA matched; §5: the re-run rules and the end of 103 |
| S4: recovery | §5: run ids, records before the state, restoration, the interrupted run's own commit |
| S5: robustness map | §4.6: the cells exactly (one rule per cell; joint ±0.1 on both halves) |
| S6: reporting | §6.6: computed by `report` from the saved measurements after recomputing every score; the bootstrap exactly |
| S8: labels | §6.7: H3, H4 and the baseline outcomes exactly, with `NOT_TESTED` |
| N3 | §9: C₃'s verbs differ from D's |

## 14. Changes in revision 5

| source | change |
|---|---|
| the human check, fourth answer (2026-10-18) | §3: 113, 118, 125, 142 and 158 flagged; 181–185 enter C₃; 45 flags and 39 kept rows; the statement about C₃'s verbs corrected (S-5) |
| S-1 | §5: a table mismatch before the first ledger is a counted mismatch |
| S-2 | §5: a confirm failure or interruption before its first ledger is withdrawn |
| S-3 | §5: the records' bindings checked in `lock` and confirm's preflight |
| S-4 | §4.7 and §6.7: one rule for `MD2_RETRODICTION_FAILED` (§5's: one reviewed defect fix, then the end) |
| S-5 | §3 and §9: D's verbs stated correctly |
| S-6 | operational: `discover` and `confirm` are launched detached and polled (no tool timeout can kill them) |
| N-2, N-7 | §5: `report` settles a killed run; a killed retrodiction is restored only from its attempt file |
| N-6, N-11 | §6.6: the nearest-rank convention; §6.3: `COINCIDES` regardless of gatekeeping; §6.7: row 1's wording and a G0 refusal in `report`; §4.6: what is saved |
| memory | §4.6: round 0 keeps only the slices MD-2 reads (re-verified bit for bit against 102's 70M archive) |

**Errata to revision 5** (the AI verification of `9c18253`, 2026-10-18): §9's count of D's verbs in C₃ (3, not 5);
§5's wording on which phases settle a killed run (`lock` now settles before it requires the records). In the code:
the bootstrap's nearest rank uses exact arithmetic (index 249, not 250); the DLA's inputs are computed before
`discover`'s mark; `preregistration.md` names the lock's design revision.

