# Experiment 103 design reviews

Every review here is an AI review (Claude), not human validation.

## Review of revision 1 (`2e1a9bb`, 2026-10-17): NOT READY, 2 BLOCKERs, 9 SHOULDs, 8 NOTEs; source sha256 `ab6bbd099def37da16266e3ef68802af49a6bc1b16a58afa916b4681dcf58fac` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103 design, revision 1: adversarial review (2026-10-17)

- **Reviewed:** `docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md` at `2e1a9bb` (sha256 `700fcc5f…85f5`, 162 lines), on branch `c004-exp102-design`, with a clean tree.
- **Read:** 102's design §3–§15, its report and final report, the exploratory note and the post-closure diagnostic; `md1-record.json`, `discovery-160m.json`, `confirmation-v1.json` and `human-linguistic-check.json`; `read_discovery.py`; `run.py` (the MD-1 rounds, attention, DLA, guards and ledgers); 103's authorization; 410M's `config.json`.
- **Ran:** read-only Python on the committed JSON only (`scripts/`). No model was loaded, no experiment script ran, and nothing was written in the repository.

## Verdict: NOT READY (2 blockers, 9 SHOULDs, 8 notes)

- **Sound.** MD-2 is mechanical, and 410M has never run a task prompt. C₃ is frozen before any 410M run. §6's criteria are fixed before any outcome on C₃ or 410M. MD-2 retrodicts both committed answers exactly.
- **Blindness.** The test is blind with respect to 410M. D and the tokenizer are shared, but carry no 410M information. The 0.05 floor and the reused 0.70/0.60 are development choices. This holds once S8's bindings are written.
- **What must change.** The headline label can announce a multi-stage transfer for a single head, and "does not transfer" for a failure that lies in the data. The decisive baseline, B-1L, is not size-matched, so set size alone can win the label.
- **Outlook.** Both are local text fixes. With them and the SHOULDs, I expect READY WITH CHANGES.

## My check of MD-2 on the committed 70M and 160M numbers

- **`Δ_last = R_c(last)` is right.** `read_discovery.layer_profile` pads `R_c(n_layers) := 0`, and the cue's residual after the last block cannot reach the target logits. The records agree: Δ₅ = R_c(5) = 0.1326 (70M) and Δ₁₁ = R_c(11) = 0.1478 (160M).
- **70M stages and heads.** The stages are L3 (0.844) and L5 (0.133); every other drop is ≤ 0.018. L3's heads with attention ≥ 0.1 are L03.H04 (attention 0.738, s₁ 0.829), L03.H07 (0.114, 0.001) and L03.H02 (0.117, 0.000).
- **70M result.** j = 1 gives 0.8289 on D1 and 0.8250 on D2, so the greedy stops: **`T₇₀ = {L03.H04}`**, as required.
- **160M stages and heads.** The stages are L3 (0.420), L7 (0.291), L11 (0.148) and L10 (0.071); L9 (0.026) is below the floor. The stage heads are L03.H01 (s₁ 0.339), L07.H07 (0.205), L11.H00 (0.146) and L10.H09 (0.071).
- **160M result.** The greedy path gives j1 0.339/0.345, j2 **0.6963**/0.657 (missing D1 by 0.004) and j3 0.8136/0.8109, which stops: **`T₁₆₀ = {L03.H01, L07.H07, L11.H00}`**, as predicted. Any floor in (0.026, 0.148] gives the same T; a floor ≥ 0.148 stops with `NO_COMPACT_CHAIN`.
- **B-DLA equals T in both models.** On the committed D1 medians it is {L03.H04} for 70M, and {L11.H00 0.147, L03.H01 0.107, L07.H07 0.067} for 160M, where L10.H09 is fourth at 0.050. The top-|T| singleton set also equals T in both models.
- **Other baselines.** B-ATTN is {L05.H07} for 70M and {L11.H10, L11.H05, L11.H00} for 160M, sharing one head with T. B-1L for 160M is {L03.H01, L03.H06, L03.H02}, with joints 0.346/0.350.
- **160M per frame on D (the diagnostic).** T₁₆₀'s minimum is 0.693, and it is ≥ 0.50 in all 36 frames. The install/block shares are 0.923/0.697 for T₁₆₀ and 0.553/0.132 for L03.H01 alone. The singletons sum to 0.689, less than the joint's 0.814 (D1).
- **Consequences.** T₁₆₀ − T₂ has a median of 0.142 and is positive in 36/36 frames. T₁₆₀ recovers about 0.87–0.89 of what all 48 heads of its four layers recover. T₂, which MD-2 rejects, would itself pass CARRIES (median 0.684; ≥ 0.50 in 35/36 frames).
- **Joint patching across layers is well defined.** All outputs at `p_t` are set at once to their captured source values, so the order is irrelevant. A later head's changed input is overwritten, and the components outside T respond. It measures what the outputs carry, not how the heads compose.
- **Data.** Reserve frames 100, 101, 105, 107, 109, 110 and 112 are eligible, `keep` in 102's committed check, and unflagged. 102 never executed them: its guards and the diagnostic refused them by token sequence. G7 against the earlier ledgers is for the freeze to re-check. 410M's `tokenizer.json` is byte-identical (`c24618a1…`).

## Blockers

**B1 — §6.6–6.7, the answer label.**
- **(a) A single head is labelled multi-stage.** With one head per stage, "T₄₁₀ is single-layer" means |T₄₁₀| = 1. A single head, which is MD-1's kind of answer, would get `MULTI_STAGE_READ_TRANSFERS` with B-1L waived.
- **(b) Every non-test maps to `…DOES_NOT_TRANSFER`.** That includes `MD2_STOPPED_BEHAVIOR_ABSENT`, C₃'s `PRECONDITION_FAILED`, a G2/G3/G7 failure (there is no `NOT_INTERPRETABLE`) and an empty B-1L. 102 §8.6 mapped behavior, precondition and gate failures to "nothing about MD-1".
- **(c) The positive control H4 has no force on the answer.** 102 §8.5 appended `METHOD_POSITIVE_CONTROL_FAILED`.
- **Fix: write an outcome table, as 102 §8.6 did.** `MULTI_STAGE_READ_TRANSFERS` only if |T₄₁₀| ≥ 2, with CARRIES, the random control and BEATS_1L. `SINGLE_STAGE_READ_TRANSFERS` if |T₄₁₀| = 1. `NOT_EVALUABLE_<BEHAVIOR|PRECONDITION|GATE>` for the non-tests. A `_POSITIVE_CONTROL_FAILED` suffix unless H4 meets CARRIES. The only discovery negatives are `MD2_STOPPED_<NO_STAGE|NO_COMPACT_CHAIN>`.

**B2 — §2 and §6.3, B-1L, the comparison the label hinges on.**
- **Size.** B-1L is fixed at 3 heads, while |T₄₁₀| can be 2–6. At 5–6 heads, size alone can win BEATS_1L, which meets the label trivially. At 2 heads, the comparison is unfair to T. §2's "of the same size" is false.
- **Description.** "What MD-1 would have to return" is also false. Without its gate, MD-1 returns the shortest prefix of at most 3 heads that reaches 0.70, which on 160M is nothing (0.339, 0.350, 0.346). B-1L is MD-1's last prefix.
- **Gaps.** B-1L is undefined when the largest-drop layer has fewer than 3 heads with attention ≥ 0.1, or none (when stage 1 is skipped). The 70M exception is ad hoc.
- **Fix.** Define B-1L as the top |T| heads of the largest-drop layer (ties to the lower layer), ranked by D1 singleton among heads with attention ≥ 0.1, and filled without the floor if there are too few. It then shares T's first head, so the test is later-stage heads against same-layer heads of equal number. COINCIDES then implies |T| = 1 (B1), which replaces the 70M exception. Report the 3-head B-1L descriptively.

## SHOULD

**S1 — §4.3–4.5, MD-2 is not yet deterministic.**
- **Missing rules.** Whether skipped stages count toward the 6, and whether j counts stages or heads. Which layer wins a stage tie. What happens to stage heads with s_h ≤ 0, which are now added and kept. What an undefined profile does. How j = 1 gets its D2 joint: 410M has no D2 singletons, and MD-1's `round2_specs` skips one-head prefixes.
- **D2's role changed silently.** MD-1 stops `DISCOVERY_NOT_REPLICATED` when the D1-selected prefix fails D2 (`decide`, read_discovery.py:235–241). MD-2 continues to j+1, so D2 becomes a selection input. Keep MD-1's logic, or declare the change in §8.

**S2 — §4.4, one head per stage.**
- **Problem.** MD-2 cannot express MD-1's own single-layer reads of 2–3 heads, so it is not "a generalization of MD-1". With 16 heads per layer, a stage that needs two heads can make 410M stop with `NO_COMPACT_CHAIN`, or lose to B-1L, for a reason unrelated to multi-stage reading.
- **Fix (the user's decision).** Within a stage, add heads by D1 singleton while their summed s_h < 0.5·Δ_l, up to 3. Every committed stage's top head covers at least 0.70 of its drop (70M 0.98, 0.90; 160M 0.81, 0.70, 0.99, 0.99), so the retrodictions are unchanged. At minimum, record each stage's Σs_h/Δ_l.

**S3 — §6.1–6.2, the averaged measure hides necessity.**
- **Problem.** `rec_f` averages installation (sufficiency) and blocking (necessity), and on 160M the two diverge: L03.H01 0.553 against 0.132; T₁₆₀ 0.923 against 0.697. A redundant 410M could pass CARRIES at 0.95 against 0.30. 102's own PRIMARY kept R and I separate.
- **Fix.** Report both shares with every label. Preregister `CARRIES_BOTH_WAYS` when both medians are ≥ 0.50, otherwise `_SUFFICIENCY_ONLY` or `_NECESSITY_ONLY`; or put both medians into CARRIES.

**S4 — §1, §2 and §8, the scope of "chain".**
- **Problem.** Since `p_t = p_c + 1` (102 §3.2), every stage head reads the cue directly into the target, with no relay position. A joint patch never tests whether one head depends on another. The data show reads at several depths with superadditive joints, not a serial chain. Attention ≥ 0.1 is the only evidence that the heads read the cue, since there is no position test.
- **Fix.** Define "chain" as "cue reads at several depths". Add a scope string as 102 did: "MD-2 v1; one/two agreement; one template; 70M/160M development → 410M blind; joint head-output patching at `p_t`; not the model's algorithm; no claim of composition".

**S5 — §6.3, B-DLA and B-TOP.**
- **Problem.** Both equal T on both development models, so there the stage logic cannot be told apart from a ranking. On 410M, B-DLA will likely coincide with T and go untested, or differ by one head and then probably fail the 0.10 margin.
- **Fix.** Preregister what COINCIDES means: the stage logic adds the size rule, not the heads. Add B-TOP, and append every baseline's outcome to the answer. Specify D or D1 (the committed values are D1 medians, and attention averages the two runs), the sign (toward the shift), ties (canonical order) and partial overlaps.

**S6 — §6.3, S is near-implied by CARRIES.**
- **Problem.** Stage heads are picked by singleton, not by attention: L11.H10 and L11.H05 attend more than L11.H00. But same-layer heads outside T have |s₁| ≤ 0.007 (70M) and ≤ 0.011 (160M). So S passes whenever CARRIES does: it is a floor, and `SPECIFIC` overstates it.
- **Fix.** Rename it `BEATS_RANDOM_SAME_LAYER`. Draw from same-layer heads with attention ≥ 0.1 where there are any. Add rec(T)/rec(all heads of T's layers) descriptively (≈ 0.87 on 160M's D). Pin the sampler: the RNG, the draw order and repeats.

**S7 — §6, statistics and power.**
- **What is right.** The criteria are fixed before any C₃ or 410M outcome. Counting weak frames as failures is conservative. The paired one-sided sign test is appropriate and matches 102. Holm after the CARRIES gate is valid, and dropping a COINCIDES comparison from the family is valid (102 dropped non-evaluable families the same way). Note that CARRIES is laxer than MD-2's own stop (T₂ would pass it).
- **Specify, as 102 §8 did.**
  - A weak frame is the worst value in every median and a loss in every paired count; ties and zero differences are losses.
  - Holm steps on the sign-test p-values alone; at n = 36 the thresholds are 26, 25, 25 and 24 of 36. The 0.10 margin is a separate point floor, or test it as the count of differences above 0.10.
  - Explain why α = 0.05 when 102 used 0.025.
  - Report frame-bootstrap intervals, passing the seed explicitly (102's deviation).
- **Power.** 103 has no counterpart to 102 §8.8. The greedy stops at the first j with D2 ≥ 0.60, CARRIES's own floor, so a T₄₁₀ that barely passes on D has roughly even odds on C₃ (est.). State the power from 160M's per-frame SD (0.05–0.08).

**S8 — §5, the run policy is unstated.**
- **State:** whether H3 and H4 still run after a 410M stop (102's O3 continued); that an interrupted `discover` is an incident with no re-run; 102 §4.4's distinction between a defect and a rule change; that a 160M retrodiction differing from the predicted T₁₆₀ is an incident; and that MD-2's digest and every §6 rule are committed before `discover`.

**S9 — §4 and §6, reporting.**
- **Discovery record.** The full R_c profile (and R_t); each stage's candidates, attention, s_h and coverage; the greedy curve to min(6, stages) whatever the stop; a robustness map as MD-1 had (floor 0.03/0.10, attention 0/0.2, joint ±0.1, cap 4/8); and the tables for all 384 heads.
- **On C₃, descriptive.** Leave-one-stage-out for each T (on 160M's D, T₁₆₀ − T₂ = 0.142, positive in 36/36), and numeric predictions for H3 (≈ 0.81) and H4.

## Notes

- **N1 — §3, the C₃ frames.**
  - **Reserve frames.** Re-show the 7 in 103's single human-check pass, or bind 102's check by sha256 (`faccfa80…`). 102's check was one answer upholding all 17 AI flags.
  - **Candidates from 113.** The `ri.candidate_status` pipeline, with 102's taken map continued, is reusable. State how many are written, use 102's shortfall rule, exclude D's adjectives too, and widen the verb exclusions (groomed, greeted, hosted, kissed; saved, wasted, won, lost).
- **N2 — §7, G7.** G7 is achievable. List 102's stage1 and confirm ledgers and the diagnostic's 432 D runs, which are absent from 102's ledger state. The 005–019 ledgers are local and not digest-authenticated.
- **N3 — §4.7.** The round-0/1 `.pt` files are gitignored and bound only by sha256 (both match locally). Archive them.
- **N4 — §4.** "Changes only the selection rule" is inaccurate: MD-2 drops PROFt, the D2 singletons, GRAD and the stratum prompts, and changes D2's role.
- **N5 — §1.** 70M has a second stage too (L5, Δ 0.133, L05.H07 s₁ 0.119). MD-2 stops at j = 1 only because L03.H04 passes on its own.
- **N6 — §8.** Restate 102 §13's mitigations for "not blind in authorship", including that the user commits the MD-2 record before `discover`.
- **N7 — H3.** H3 is honestly framed. T₁₆₀'s size hangs on 0.6963 against 0.70, and H3 tests the 3-head set, not the 0.88 four-head chain.
- **N8 — across models.** Claims across models must be intersections, so they carry no inflation. State the lack of a negative-control checkpoint as a limit (102 §11 proposed one).

## Failure modes, and the decisions in §9

- **410M's behavior is weak** (`BEHAVIOR_ABSENT`, or the C₃ precondition fails): the outcome must say nothing about MD-2 (B1).
- **7 or more stages, or 2 heads in a stage:** MD-2 stops with `NO_COMPACT_CHAIN`, or loses to B-1L. S2 and S9 expose the cause.
- **One concentrated layer:** MD-2 does not reduce to MD-1. If one head suffices, the label is `SINGLE_STAGE` (B1). If 2–3 heads are needed, B-1L of equal size wins, which is the correct negative.
- **§9's decisions:** (1) see S1 and S2; (2) fine, with S3 and S7; (3) fine, with N1; (4) see B2, S5 and S6; (5) fine (N3).

## Re-check of revision 2 (`d69fbab`, 2026-10-17): READY WITH CHANGES, 0 BLOCKERs, 6 SHOULDs, 7 NOTEs; source sha256 `2dc4a8372d4700853fec4a3e650896a045a48c25755c6474784f7398d75a1317` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103 design, revision 2: focused re-check (2026-10-17)

- **Reviewed:** the design at `d69fbab` (284 lines, unchanged at `HEAD`), against the review of revision 1 (verbatim in `…-103-design-reviews.md`).
- **Read:** 102's design §4.4, §8.5–8.6, §9 and §15; `md1-record.json`, `discovery-160m.json`, `chain_diagnostic.json`, `confirmation-v1.json`, `human-linguistic-check.json`; `read_discovery.py`; `run.py` (`_md1_tables`, `_dla`). Also the MD-2 code that landed during this review (`be54ad6`, `read_chain.py` and its tests), only to see how the open points were resolved.
- **Ran:** read-only Python on the committed JSON (`scripts/md2_rev2.py`, `scripts/b1l_layers.py`). No model was loaded, no experiment script or test ran, and nothing was written in the repository.

## Verdict: READY WITH CHANGES (0 blockers, 6 SHOULDs, 7 notes)

- **Fixed.** Both blockers are resolved: the outcome table has a single-stage row, not-evaluable rows and a positive-control suffix, and B-1L is size-matched. Of the 17 other findings, 13 are resolved and 4 partly.
- **Retrodictions.** They hold under the revised steps 3–5 (below). The half-coverage rule gives one head per stage in both models.
- **What remains is text:** the outcome table's order and the incidents it misses; the suffix's scope; B-1L's layer; C₃'s fill rule; and rules the code had to invent.
- **The user's call:** S-D (MD-2 is still not a superset of MD-1 within a stage).

## The revised MD-2 on the committed numbers

- **70M.** Stages: L3 (Δ 0.844) and L5 (0.133); every other drop is ≤ 0.018.
  - Coverage: L03.H04 has 0.829 against the 0.422 needed (0.98 of its drop); L05.H07 has 0.119 against 0.066 (0.90). j = 1 gives 0.829 on D1 and 0.825 on D2: **T₇₀ = {L03.H04}**.
- **160M.** Stages: L3 0.420, L7 0.291, L11 0.148 and L10 0.071 (every other drop ≤ 0.026). Each has one head, covering 0.806, 0.702, 0.988 and 0.989.
  - j1 0.339; j2 **0.6963**, missing D1 by 0.0037; j3 0.8136 on D1 and 0.8109 on D2: **T₁₆₀ = {L03.H01, L07.H07, L11.H00}**. The stage heads are unchanged at attention 0 and 0.2; a floor of 0.10 drops only L10.
- **Families.** 160M: B-DLA and B-TOP coincide, so Holm covers R, B-1L = {L03.H01, L03.H02, L03.H06} (0.346 on D1, 0.350 on D2) and B-ATTN = {L11.H00, L11.H05, L11.H10}. 70M: R, and B-ATTN = {L05.H07}.
  - R's pools are near-null (same-layer s₁ ≤ 0.011). At L7 the pool is L07.H03 alone, so every 160M random set contains it.
- **Holm counts** at one-sided 0.025, n = 36: 25 (m = 1); 26/25; 26/26/25; 26/26/26/25; 27/26/26/26/25.
- **160M on D (the diagnostic).** T₁₆₀: median 0.811, minimum 0.693, 36/36 ≥ 0.50, SD 0.053; install and block shares 0.923 and 0.697; 0.870 of all 48 heads. §2's H3 numbers check.

## Status of the earlier findings

| # | status | evidence in revision 2 |
|---|---|---|
| B1 | RESOLVED | §6.7 (l. 215–229): single-stage row, `NOT_EVALUABLE` row, suffix. Residue: S-A, S-B |
| B2 | RESOLVED | §6.3 (l. 191–196): top \|T\| of the first stage layer, sharing T's first head; COINCIDES only for one stage; 3-head B-1L reported (l. 213). Residue: S-C |
| S1 | PARTLY | ties (l. 96, 100); skips (l. 102–103); caps (l. 107–108); `PROFILE_UNDEFINED` (l. 94); 1-head joints on all of D (l. 109–110); MD-1's D2 logic (l. 111–112). Still open: S-F |
| S2 | PARTLY | up to 3 heads by half-coverage (l. 101); a dominant but insufficient top head still gives one head: S-D |
| S3 | RESOLVED | CARRIES needs both share medians ≥ 0.50; one-way labels (l. 175–182) |
| S4 | RESOLVED | scope string (l. 11–13); "reads at several depths", no composition claim (l. 27–30, 254). See N-f |
| S5 | RESOLVED | B-TOP; D1 medians, sign, ties, COINCIDES, partial overlaps (l. 197–203); outcomes appended (l. 228) |
| S6 | RESOLVED | renamed; attention-floor pool; generator, draw order, repeats (l. 185–190); all-heads ratio (l. 212) |
| S7 | RESOLVED | weak frames and ties (l. 173–174, 184); margin as a count (l. 183); Holm at 0.025 with gatekeeping (l. 204–206); seed (l. 210); §7. See N-a |
| S8 | RESOLVED | §5's run policy (l. 152–158) |
| S9 | RESOLVED | the record (l. 121–127); §6.6 (l. 209–214); predictions (l. 42–45). See N-b, N-c |
| N1 | PARTLY | 60-row check (l. 71–73); exclusions and D's adjectives (l. 62–69); shortfall (l. 70). Fill rule open: S-E |
| N2 | RESOLVED | G7 sources (l. 74–79) |
| N3 | PARTLY | bound by sha256 and checked by `validate` (l. 129–130, 247–248), but not archived |
| N4 | RESOLVED | the four differences (l. 83–87) |
| N5 | RESOLVED | l. 26 |
| N6 | RESOLVED | l. 157, 160–163 |
| N7 | RESOLVED | l. 134–137, 255–256 |
| N8 | RESOLVED | l. 206, 257 |

## New findings

**S-A (SHOULD), §6.7 and §5: the outcome table is neither ordered nor complete.**
- **No precedence.** A gate incident can coincide with a stop or with any C₃ outcome; the code chose gate → behavior → stop → precondition → CARRIES → R → stages.
- **Unmapped incidents.** A non-gate incident in a 410M phase (an interrupted `discover`, which §5 never re-runs; a ledger incident; a failed 410M contract): the code labels a missing discovery `NOT_EVALUABLE_BEHAVIOR`. Also incidents in the shared `lock`/`confirm`, whose effect on H3/H4 is unstated.
- **Missing rows and labels.** `MD2_RETRODICTION_FAILED`, and a 160M mismatch that no defect explains, have no row; H3 and H4 have no labels; rows 3–7 lack 102's "what it answers". `NOT_EVALUABLE_PRECONDITION` after a found T is not "nothing about MD-2": H1 held.
- **Fix.** The first matching row applies, in the code's order; row 1 covers any incident in a 410M phase (`NOT_EVALUABLE_INCIDENT`). Add "103 ends; no 410M answer" for a failed retrodiction or a second mismatch.
  - H3 and H4 take rows 3–7 per model (H4 needs CARRIES only). Say which failures void which model's labels (102 §9), and add the "what it answers" column.

**S-B (SHOULD), §6.7: the positive-control suffix.**
- **Stops.** It is appended to every answer, discovery stops included. A stop is decided on D, so a C₃ control cannot impugn it; 102 §8.5 did not append it to a stop.
- **Not evaluable.** It reads "FAILED" when H4 is not evaluable (70M's C₃ precondition or a 70M gate).
- **Fix.** Append it to rows 3–7 and H3 only; use `_POSITIVE_CONTROL_NOT_EVALUABLE` for the second case; state 102's reading ("cannot be read as a statement about MD-2").

**S-C (SHOULD), §6.3: B-1L's layer lets a passenger first stage win `BEATS_1L`.**
- **The case.** The largest-drop stage's heads carry little: its drop is spread over more than 3 heads, or over heads below the attention floor (plausible with 16 heads per layer). A later stage carries most of the effect.
- **The outcome.** T_1 fails and T_2 passes. B-1L, drawn from the weak layer, loses: `MULTI_STAGE_READ_TRANSFERS`, though one later layer may carry as much. Leave-one-stage-out would show this, but it has no force.
- **An ambiguity.** "T's first stage layer (the largest drop)" names two layers when the largest-drop stage is skipped; the code uses T's first stage.
- **Fix.** Draw B-1L from the stage layer of T whose top |T| heads have the largest Σs_h on D1, ties to the larger drop. On 160M that is still L3 (0.343, against L7 0.214 and L11 0.159), so H3 is unchanged. Or require T to beat every stage layer's size-matched set.

**S-D (SHOULD, the user's decision), §4.4: MD-2 is still not a superset of MD-1 within a stage (S2's residue).**
- **A second head needs a top head covering less than half the drop.** Take a one-layer read that MD-1 returns as a pair: Δ 0.9, s₁ 0.5, s₂ 0.25, joint 0.78. MD-2 keeps one head, and T_1 = 0.5 fails. With no other stage, it stops `NO_COMPACT_READ`, which reads as "H1 negative".
- **Stages at 0.5–0.7 coverage** leave a third to a half of their drop behind. With 24 layers, consumption may also spread below the 0.05 floor.
- **The threshold is pinned.** L07.H07 covers 0.702, so any threshold above 0.70 changes T₁₆₀.
- **Fix.**
  - At least, state the limit in §9.
  - Give a `NO_COMPACT_READ` its context: record MD-1's own prefixes on 410M's largest stage (2- and 3-head joints on D, ≤ 144 runs, no force), and add coverage cells to the robustness map.
  - With force: a second pass that fills each stage to 3 positive heads when the first pass stops.

**S-E (SHOULD), §3: C₃'s fill rule.**
- **The gap.** C₃ is the 7 reserve frames, then the first 29 new candidates, but 103's check re-shows the 7. A reserve frame flagged now, or failing G7 at the freeze, leaves 35 frames as the rule is written.
- **Fix.** Take the reserve frames kept in both checks and fresh under G7, in number order; then new candidates in number order to 36; otherwise the shortfall rule applies.
- **Also.** Record a decision per row (102's check was one answer upholding all 17 AI flags). Say whether the verb list is closed: read as a property, "reciprocal-capable" covers most verbs with animate objects (followed, comforted, scolded).

**S-F (SHOULD), §4.4–4.5 and §6.2–6.3: write the code's choices into the preregistration (S1's residue).**
- **Gaps in the text that `read_chain.py` (`be54ad6`) filled:**
  - a later candidate is added only if s_h > 0, where the text adds it whatever its sign;
  - when every stage is skipped, the stop is `NO_STAGE`;
  - "min(6, stages)" counts only non-skipped stages;
  - R falls back to all other heads per draw when the attention pool runs out within a set;
  - ties in B-1L's fill go in canonical order;
  - when `rec` passes but both shares are below 0.50, the label is `NOT_CARRIES`.
- **Fix.** State each before the MD-2 record binds the code digest; otherwise the integrity review will find the text and the code apart.

**Notes**
- **N-a (§7).** "Its comparison with B-1L had T₁₆₀ − T₂…" cites the wrong set: T₂ = {L03.H01, L07.H07} is leave-last-stage-out, while B-1L is {L03.H01, L03.H02, L03.H06} (≈ 0.35), a gap of ≈ 0.46 between medians. The forced statistic is the count above 0.10 (T₁₆₀ − T₂ > 0.10 in 32/36).
  - State the Holm counts above. The three no-force baselines in the family can raise the bar for R and B-1L from 25 frames to 27: valid but conservative; or give them their own family.
- **N-b (§2).** H4's predicted shares (0.86/0.80, minimum 0.75) have no committed source I could find; the JSON holds only 0.829/0.825. Record the source (the archived `.pt`, by sha256) in the MD-2 record.
- **N-c (§4.6).** "caps 4/8" is ambiguous: is it the stage cap, with heads fixed at 8? The new parameters (coverage 0.5, 3 heads per stage) are not probed. Add coverage 0.3/0.7; at 0.7, L07.H07 stays alone by 0.002.
- **N-d (§4.7).** "Deterministic on committed data" covers rounds 0/1 only; the joints are re-measured. Require the new 160M T_1–T_4 (0.3386, 0.6963, 0.8136, 0.890 on D1), and 70M's T_1 against its singleton, to match within a stated tolerance, or it is an incident (j = 2's margin is 0.0037).
- **N-e (§6.7).** `SINGLE_STAGE_READ_TRANSFERS` is honest, but in practice it rests on CARRIES alone: B-1L coincides, R is a floor, and B-DLA/B-TOP will likely coincide. Say so, and record whether MD-1's own rule (Δ ≥ 0.5, R_c ≥ 0.7) would have accepted that layer.
- **N-f (§9).** "Read" in the labels implies cue reading, whose only evidence is attention ≥ 0.1 (correlational; no position test). State this as a limit.
- **N-g (format).** §6.7's row 1 (`<BEHAVIOR|PRECONDITION|GATE>`) and §11's B2 row (`|T|`) hold unescaped `|`, which splits GitHub table cells. Escape them (`\|`).
