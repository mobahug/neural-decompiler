# Experiment 104 design reviews

Every review here is an AI review (Claude), not human validation.

## Review of revision 1 (`eb7d30c`, 2026-10-18): NOT READY, 2 BLOCKERs, 9 SHOULDs, 9 NOTEs; source sha256 `e3a4b5f01577a4fc4b81367fca8f0feee563df5df22c21267c73f0e2b917fb20` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104 design, revision 1: adversarial design review (2026-10-18)

## What I read and ran

- **Reviewed.** `docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md` at `eb7d30c`.
  - sha256 `deff0b42…9db5`, 184 lines.
  - Branch `c004-exp102-design`, with a clean tree.
- **Read.**
  - 104's authorization (`2be726b1…`).
  - 103's design revision 5 (§1–§14 and the errata).
  - 103's final report and its confirm integrity review.
  - 103's committed records: `md2-record.json`, `discovery-410m.json`, `preregistration-lock.json`, `confirm-result.json`, `confirmation-103.json`, `human-linguistic-check.json` and `report.md`.
  - 103's `run.py`: `lock_models`, `arm_specs`, `confirm`, `measure_c3`, `score` and `g7_sequences`.
  - `read_chain.py`: `top_k`, `random_same_layer`, `beats`, `holm` and `bootstrap_interval`.
  - 103's design reviews, for their format.
- **Ran.** Only read-only Python on the committed JSON (`.venv/bin/python`); the scripts are in my scratchpad. No model was loaded, no phase ran, and nothing in the repository was written. I ran:
  - each null's pool, with its D1 singleton, DLA and attention values, per model;
  - **a simulation of the draws as the design states them.**
    - Seeds 20261018 and 20261019; the canonical pool; sequential uniform draws without replacement within a set.
    - I used 103's primitive, `int(torch.randint(0, len(remaining), (1,), generator=g))`, with a fresh generator per model. The design names neither (S2), so the specific sets are one reading. The probabilities I quote do not depend on that reading.
  - each drawn set's additive proxy, Σ D1 `s_h`;
  - the exact sign-test tails at n = 36;
  - C₃'s per-frame arms, from `confirm-result.json`;
  - every file that `discovery-410m.json` binds in its `code_sha256`, against HEAD: all 39 are equal.

## Verdict: NOT READY (2 BLOCKERs, 9 SHOULDs, 9 NOTEs)

- **What is sound.**
  - The reads and tables come from committed records bound by sha256, and nothing is re-estimated.
  - C₄ is chosen by a rule that uses no model, before any run. The spares 186–188 are exactly the kept rows of 103's check that C₃ did not use; I verified this.
  - 103's measure, thresholds, gates and run policy are kept unchanged.
  - C₃ is used only for motivation and predictions, and nothing is tuned on C₄.
  - The limits are honest about MLPs, composition, position and selection value. §1 and §7 even say that the nulls are expected near 0.
- **What must change.**
  - As written, the two decisive tests are nearly implied by `CARRIES`.
    - On 103's tables, no null drawn as specified can come within 0.10 of a T that carries.
    - On C₃, the strongest non-T set that was measured stayed at least 0.59 below T₄₁₀ in every frame.
  - The one control T failed on C₃ is the DLA and singleton rankings, which the user's authorization names among the "proper controls". The design excludes it from every test.
  - The label `READ_SPECIFIC_AGAINST_PROPER_NULLS`, and the authorization's "turns 103's qualified 'specific' into a real one, or refutes it", would then announce the resolution of two qualifications that 104 does not test: the marginal third head, and the rankings.
- **The outlook.**
  - Every fix is a text change before the freeze. Each costs at most a few hundred runs, and none needs a download.
  - With B1, B2 and the SHOULDs, I expect READY WITH CHANGES.
  - S4, a member test of L07.H10, is the one addition whose outcome is genuinely uncertain, so it is the most informative thing 104 could add.

## What the committed numbers say about the nulls

| | 70M (\|T\| = 1) | 160M | 410M |
|---|---|---|---|
| N-ALL pool (heads ∉ T) | 47 | 141 | 381 |
| N-ATT pool (attention ≥ 0.1, outside T's layers) | 18 | 33 | 97 |
| outside heads with D1 `s_h` > 0.01 | L05.H07 0.119; three more at 0.011–0.013 | L10.H09 0.071, L09.H03 0.017, L11.H07 0.011 | L22.H11 0.059, L23.H13 0.052, L21.H02 0.040, L23.H11 0.038 (the next is 0.004) |
| chance that a drawn set holds a strong head, N-ALL / N-ATT | — | 0.021 / 0.091 (L10.H09) | 0.031 / 0.120 (two or more: 0.00025 / 0.0038) |
| simulated N-ALL: additive proxy, 95th percentile (max) | 0.013 (0.119) | 0.011 (0.069) | 0.002 (0.037) |
| simulated N-ATT: additive proxy, 95th percentile (max) | 0.013 (0.013) | 0.073 (0.088) | 0.051 (0.052) |
| best non-T set by D1 singleton (proxy) | {L05.H07} 0.119 | {L09.H03, L10.H09, L11.H07} 0.098 | {L21.H02, L22.H11, L23.H13} 0.150 |
| best non-T set by D1 DLA (proxy) | the same | the same | {L22.H11, L23.H11, L23.H13} 0.148 |
| on C₃, the strongest non-T set measured: median / max rec; minimum of T − it | B-ATTN = {L05.H07}: 0.132 / 0.282; 0.329 | R sets: max 0.109 (B-ATTN contains L11.H00) | B-ATTN = {L23.H10, L23.H11, L23.H13}: 0.083 / 0.123; 0.593 |

- **The proxy calibrates on C₃.** 410M's B-ATTN has a proxy of 0.090 and measured 0.083. B-ATTN is itself a set N-ATT could draw.
- **Singletons understate joints inside T, though.**
  - On 410M's D1, T's joint is 0.792, against a singleton sum of 0.638.
  - L7's pair {L07.H02, L07.H10} recovers 0.350 on C₃, against D1 singletons that sum to 0.149.
  - So the proxy is a heuristic, not a bound (S3).
- **The implication.**
  - `CARRIES` needs rec ≥ 0.5 in at least 27 frames, and in each of those frames a margin win needs only null_f < 0.40.
  - 27 wins give p = 0.00197, which is ≤ 0.0125, so both Holm steps pass.
  - After `CARRIES`, then, a decisive test fails only if a null's per-frame 95th percentile reaches 0.40 in at least 2 such frames (11 frames if all 36 are ≥ 0.5, as on C₃).
  - That would need at least 6 of N-ALL's 100 sets, or at least 3 of N-ATT's 50, each to carry 40 % of the shift in the same frame. Every set drawn has a proxy of at most 0.052 (410M).

## BLOCKERs

**B1. The decisive tests are nearly implied by `CARRIES`, the hypothesis is worded more strongly than it is tested, and the label claims more than either.**
- **Design lines.**
  - §1: "no random set of the same size, drawn from anywhere in the model, comes close; no set of other cue-attending heads comes close either".
  - §4: "the null's value is the 95th percentile of its sets' `rec_f`".
  - §6, row 6: `READ_SPECIFIC_AGAINST_PROPER_NULLS`.
  - §7: "Both decisive tests pass in all three models".
- **The problems.**
  - **(a) What a pass shows.** Given `CARRIES`, the tests pass unless the nulls rise by an order of magnitude (the implication above).
    - On C₃, by the same arithmetic, both tests would have passed 36/36 in every model. This is inferred, not measured: T's minima were 0.698, 0.701 and 0.611, against measured non-T sets that never exceeded 0.123 (410M), 0.109 (160M) or 0.282 (70M, where T − L05.H07 ≥ 0.329 in every frame).
    - So 104's decisive content reduces to "`CARRIES` again, on C₄".
  - **(b) Universal wording, sampled test.** §1 says that no set comes close. The test lets 5 % of the sampled sets come close.
    - It also almost never samples the strongest competitors: N-ATT draws two of 410M's four strong outside heads with probability 0.0038 per set, out of 147,440 possible sets.
  - **(c) The label overclaims.** "…AGAINST_PROPER_NULLS", read with the authorization's "turns 103's qualified 'specific' into a real one, or refutes it", announces that 103's qualifications are resolved.
    - Two of the three are not tested: rankings converge with MD-2, and L07.H10 is marginal (S4, B2).
    - The third, the forced same-layer R, is replaced, not re-tested (N4).
- **A failure scenario.**
  - C₄ runs and `CARRIES` holds. N-ALL and N-ATT pass 36/36, as computed above.
  - The report says "specific against proper nulls", and the final report says 103's qualified "specific" is now real.
  - Readers take this to cover L07.H10 and the rankings, and the next design builds on "T₄₁₀ is a specific 3-head read".
  - Short of a `CARRIES` failure, no outcome could have refuted it. C₄ (36 fresh frames and a human check) is consumed anyway.
- **The fix.**
  1. **Add a deterministic decisive null, N-BEST.**
     - **The sets.** Per frame, take the larger `rec_f` of two sets: `top_k` of D1 `s_h` over heads not in T, and `top_k` of D1 DLA over heads not in T, each of size |T|. Both use 103's `top_k`, with ties in canonical order.
       - 410M: {L21.H02, L22.H11, L23.H13} and {L22.H11, L23.H11, L23.H13}.
       - 160M: {L09.H03, L10.H09, L11.H07}, for both.
       - 70M: {L05.H07}, for both.
     - **The test.** 103's margin sign test. The family becomes N-ALL, N-ATT and N-BEST; Holm at m = 3 needs 26, 26 and 25 wins.
     - **A new row** between rows 5 and 6: `READ_NOT_SPECIFIC_VS_BEST_OTHER_HEADS`.
     - **Why this set.** It is the feasible form of §1's universal claim.
       - A singleton-matched null cannot exist: no outside head has `s_h` within 0.08 of L07.H02's 0.140, nor near L17.H04's 0.489.
       - So the best-ranked outside set is the hardest fair competitor.
       - For 410M, it is also the set "MD-2's own criterion would call reads" outside T's layers: the stage heads of L21–L23 (S7).
  2. **Reword §1 and H1 to what is tested.** "T's `rec` exceeds by more than 0.10: the 95th percentile of random equal-size sets from all layers; the 95th percentile of random equal-size sets of cue-attending heads outside T's layers; and the best-ranked outside set."
     - Alternatively, use the per-frame maximum for N-ALL and N-ATT. It is still predicted to pass, and it matches "no set".
  3. **Rename row 6 to what was beaten, without "PROPER".**
     - For example `READ_BEATS_RANDOM_CUE_ATTENDING_AND_BEST_OTHER_SETS`, keeping the `T160_` and `T70_` prefixes.
     - Add to the scope string: "specificity of the set against other heads' outputs, not of each member".
  4. **Write the implication into §7 as the power statement.**
     - "Given CARRIES, the decisive tests fail only if a null's per-frame 95th percentile reaches 0.40 in at least 2 carrying frames. On 103's tables and C₃ this is not expected. 104's decisive evidence is CARRIES on C₄ plus formal nulls; the uncertain test is S4."
     - The final report may say "turns 103's 'specific' into a real one" only for what passes. It must state which qualifications remain.
  5. **Adopt S4, or state the gap.** Without S4, write in the scope string and §10 that member specificity (L07.H10) is untested.

**B2. The rankings that the user authorized as controls are not tested at all.**
- **Design lines.**
  - §2, "Descriptive (no force): … Rankings: the DLA and the singleton rankings' top-k sets for k = 1, …, 6". No statistic is defined.
  - §10: "the rankings stay descriptive".
  - The authorization, verbatim: "tested once on new fresh frames against proper controls: about 100 random 3-head sets from all layers, attention-matched heads from other layers, and DLA/singleton rankings."
- **The problem.**
  - The user authorized three controls. The design gives force to the two that T would have beaten 36/36 on C₃.
  - It moves the third, the only one T did not beat on C₃ (B-DLA 8/36 and B-TOP 9/36 wins), to an unstated descriptive role.
  - That role is weaker than 103's no-force baseline family, which at least had a preregistered sign test, Holm and an outcome appended to the answer.
  - §10's rationale is sound: rankings that contain T's two main heads test selection, not specificity. But the departure from the authorization is not acknowledged. Taken together, the choices look like a design built to pass.
- **A failure scenario.**
  - 104 reports `READ_SPECIFIC_AGAINST_PROPER_NULLS`.
  - DLA's top 3 is again within 0.10 of T in about 28 of 36 frames, but it appears only in a descriptive table.
  - A reader of the authorization concludes that T passed "DLA/singleton rankings".
- **The fix.**
  1. Quote the authorization in §1, and state the departure and its reason.
  2. **Run the rankings as a preregistered selection family,** with 103 §6.3–6.4's statistics unchanged:
     - B-DLA and B-TOP keep 103's definitions: the |T| heads with the largest D1 DLA or singleton, T's heads included.
     - A set equal to T is `COINCIDES`.
     - Holm at 0.025 applies within the family, gated on `CARRIES`.
     - The outcome (`BEATS`, `NOT_BEATS`, `COINCIDES` or `NOT_TESTED`) is appended to every answer from row 3 on, as 103 appended its baseline family.
  3. **Preregister the predictions.** 410M: `NOT_BEATS` for both (C₃: 8/36 and 9/36 wins). 160M and 70M: `COINCIDES`.
  4. **Record the user's choice before the lock.**
     - Either the rankings stay without force, as recommended, since they test selection;
     - or they get force, and then 410M's expected answer is a failure, as on C₃.
     - The rankings over non-T heads (B1's N-BEST) carry the specificity question that rankings containing T's heads cannot.

## SHOULD

**S1. For 70M (|T| = 1), and for any small pool, sampling with repeats is the wrong estimator.**
- **Design line.** §4: "For 70M (|T| = 1) each set is one head, so the 50 draws repeat heads of an 18-head pool."
- **The problem.** With one-head sets, the "95th percentile of 50 draws" weights each head by how often the generator happened to draw it.
  - **N-ATT never draws L05.H07 in the simulation.** L05.H07 is 70M's own second-stage read, and the only outside head with a sizeable singleton (0.119).
    - On C₃, as 103's B-ATTN, it recovered up to 0.282.
    - Missing it in 50 draws has probability (17/18)^50 = 0.057, whatever the primitive.
    - 70M's "attention-matched" null would then be weaker than 103's own B-ATTN arm.
  - **N-ALL draws L05.H07 5 times in 100,** one short of making it the 95th percentile. So the null's value flips between about 0.01 and about 0.12 on a single draw.
- **A failure scenario.** 70M's N-ATT passes against {L00.H05, L01.H03, …} without ever facing L05.H07, and the report says "70M beats attention-matched heads".
- **The fix.**
  - When the number of distinct sets, C(|pool|, |T|), is no larger than the planned number of sets, use every distinct set once.
    - For 70M: N-ALL is the 47 single heads, and N-ATT the 18.
    - By nearest rank, the 95th percentile is then the 45th of 47, and the 18th of 18 (that is, the maximum).
  - Otherwise, sample as now.
  - State the pool sizes (47, 141 and 381; 18, 33 and 97). The lock refuses a pool with fewer than |T| heads.

**S2. The draw is not exactly specified.**
- **Design line.** §4: "the sets are drawn in order, and within a set the heads are drawn one after another from the canonically ordered pool."
- **The problem.** Different readings give different sets, and 103's reviews demanded this exactness for R. These are unstated:
  - the primitive: `randint` over the remaining pool, `randperm`, or something else;
  - whether each model gets a fresh generator, or one generator runs across models (and then in which order);
  - the canonical order;
  - whether a set is stored sorted;
  - whether a repeated set is measured once or once per draw.
- **The fix.** Write the rule:
  - "Per model, a fresh `torch.Generator().manual_seed(s)`, with s = 20261018 for N-ALL and 20261019 for N-ATT.
  - Per set, for each of |T| draws: `int(torch.randint(0, len(remaining), (1,), generator=g))` over the remaining pool, in `md1.label_parts` order.
  - The set is stored sorted by `label_parts`.
  - A set drawn twice is measured under each arm key, and its contrasts must be bit-identical, as 103's R0–R9 were.
  - The lock records every set, and confirm's preflight re-derives them."
- **Two additions.**
  - Compute the nearest rank in exact arithmetic, `math.ceil(Fraction(95, 100) * n)`, as 103's errata did for the bootstrap.
  - Keep the seeds of revision 1 in every revision. This review computed draws under one reading only to check the design. No seed may be chosen or changed once its draws are known.

**S3. The nulls' predictions are not numeric, and the additivity they rest on is unstated.**
- **Design line.** §2: "Each null's per-frame 95th percentile stays below 0.15 in most frames, on the spent singletons."
- **The problem.**
  - "Most frames" cannot be checked.
  - The step from singletons to sets assumes additivity, which T itself violates (410M D1: 0.792 against 0.638; L7's pair on C₃: 0.350 against 0.149).
- **The fix.**
  - The lock computes the additive proxy, Σ_{h∈X} `s_h`(D1), for every null set and every descriptive arm. It records the proxy as the preregistered point prediction, with no force.
  - §2 states, per model and null, the predicted 95th percentile and maximum of the proxies as drawn, and N-BEST's proxy: 410M 0.150 and 0.148, 160M 0.098, 70M 0.119.
  - The report prints measured against predicted, per set. That is a check of additivity on fresh frames, informative in its own right.

**S4. The one test whose outcome is uncertain is not preregistered.**
- **Design line.** §2, descriptive: "T minus its marginal head: for 410M, {L07.H02, L17.H04}".
- **The problem.** 103's report calls L07.H10 "marginal", from its singleton (0.009). But C₃ suggests it adds more jointly.
  - B-DLA and B-TOP replace L07.H10 with L23.H13 or L22.H11, whose own singletons are about 0.05.
  - T exceeds them by a median of +0.065 and +0.057 per frame.
  - So L07.H10's contribution given {L07.H02, L17.H04} is roughly 0.12, if the late heads add about their singletons. That is a rough estimate across arms; it was never measured.
  - That is right at the 0.10 margin. It is the only specificity question 104 could answer either way.
- **A failure scenario.** 104 passes, and "specific" is read to include L07.H10. Or the report calls it "marginal" again, without a test.
- **The fix: a preregistered member family** for every T with at least 2 heads (410M and 160M).
  - **The arms** are T − h for each h ∈ T.
    - 410M: {L07.H10, L17.H04}, {L07.H02, L17.H04}, and {L07.H02, L07.H10} (which is 103's LOO-L17).
    - 160M: the three are 103's LOO arms.
  - **The test.** T beats T − h by 103's 0.10 margin sign test, with Holm within the family, gated on `CARRIES`.
  - **The report.** Each member is `NEEDED` or `NOT_SHOWN_NEEDED`, beside the answer. Report also the count of frames with T − (T − h) > 0.
  - **The predictions,** from C₃'s arms:
    - L17.H04 is needed (T − {L07.H02, L07.H10} ≈ 0.50);
    - L07.H02 is needed (≈ 0.3–0.4, since {L17.H04} alone recovered 0.473 on C₃);
    - L07.H10 is uncertain (≈ 0.12).
  - **Optional:** a swap null, T − h + one random head not in T (20 sets, seed fixed), to match size.
  - **The cost:** at most 3 new arms per model (at most 216 runs).

**S5. "No contract and no discovery": "the same code paths" is not checked, and 104's runner is new.**
- **Design line.** §8: "103's 410M contract holds for the same code paths."
- **The problem.**
  - It is true today: all 39 files that `discovery-410m.json` binds equal HEAD.
  - But 104 adds a runner and code to draw the nulls, perhaps in `read_chain.py`.
  - Nothing verifies that the measurement path stays byte-identical, or that the new runner wires sources, positions and directions as 103's did. A wiring error would first show itself on C₄.
- **The fix.**
  1. **Pin the measurement path.**
     - Name its modules: at least `read_transfer.py`, `models.py`, `capture.py`, `interventions.py`, `read_discovery.py`, and the modules behind `pm` and `md1`.
     - `validate`, `lock` and confirm's preflight require their sha256 to equal the discovery record's `code_sha256`.
     - Any change is a revision that re-runs the contract.
  2. **Add a reproduction gate on spent D before the first C₄ ledger.** It costs no fresh data.
     - Per model: T's install and block on all 36 D frames (144 runs on 410M, about 35 s).
     - Each frame's `rec` is compared with the committed `per_frame` value, within 1e-9, as 103's retrodiction required:
       - `discovery-410m.json` → `per_frame["L07.H02+L07.H10+L17.H04"]`;
       - `md2-record.json` → 70M's `L03.H04` and 160M's `L03.H01+L07.H07+L11.H00`.
     - A mismatch is a code defect, an incident, before C₄ is spent.

**S6. C₄'s new candidates: their number, the shortfall remedy, and authorship.**
- **Design line.** §3: "…new candidates (190 onward) … until C₄ holds 36; otherwise the shortfall rule applies".
- **The problems.**
  - **(i) The count.** C₄ needs exactly 33 kept new rows, and the design does not say how many candidates are written. The authorization says "about 33".
    - In 103, the inanimate-verb batch (166–189) lost 2 of 24 rows, and the earlier batch 39 of 53.
    - With exactly 33 written, any flag is a shortfall.
  - **(ii)** The shortfall rule says that the freeze stops, not what follows.
  - **(iii) Authorship.** The assistant writes the candidates, and it has seen C₃'s per-frame results (for example, which words gave 70M its 0.611 frame).
    - Nothing in the design keeps that knowledge out of the word choice.
    - `CARRIES` on C₄ is 104's real test (B1).
- **The fix.**
  - Write a fixed number of candidates, for example 42 (190–231), and show them all in one human check. C₄ takes the first 33 kept rows, in number order.
  - A shortfall stops the freeze. A design revision then adds a further numbered batch for a second check; this is allowed, since no model has run any C₄ prompt.
  - State that the words follow the 103 rules alone, with no per-frame quantity from D or C₃ consulted.
  - Report C₄'s per-frame results by verb and adjective.
  - Use 103's checker instructions verbatim, and tell the user the check is about 42 rows.

**S7. "Attention-matched" and "the heads MD-2's own criterion would call reads" describe N-ATT inaccurately.**
- **Design lines.**
  - §1: "(the heads MD-2's own criterion would call reads, outside T's layers)".
  - §4: "N-ATT, the attention-matched null".
  - §6, row 5: `READ_NOT_SPECIFIC_VS_CUE_READERS`.
- **The problems.**
  - **(i) It is thresholded, not matched.** The pool's attention runs from 0.10 to 1.00, with a median of 0.216 in 410M, against T's 0.805, 0.557 and 0.653.
  - **(ii) It is previous-token attention.** Since `p_t = p_c + 1`, "attention from the target to the cue" is attention to the previous token. The pool is the heads that attend at least 0.1 to the previous token here: 97 of 384 in 410M, 80 of them outside any stage layer.
  - **(iii) MD-2's criterion asks for more.** It also needs a stage layer (Δ ≥ 0.05) and `s_h > 0`. The heads it would call reads outside T's layers are 410M's stage heads of L21–L23; that is N-BEST, not N-ATT.
- **The fix.**
  - Rename N-ATT the "cue-attending null" (N-CUE), and row 5 `READ_NOT_SPECIFIC_VS_CUE_ATTENDING_HEADS`.
  - Replace §1's parenthesis with "heads whose D1 attention from the target to the cue (the previous token) is at least 0.1, outside T's layers".
  - Add the previous-token fact to §10.
  - **A real matching is optional.** For each head of T, draw from the k = 8 pool heads nearest in D1 attention.
    - A ±0.15 band would be empty for 70M: no pool head lies within 0.15 of L03.H04's 0.738.

**S8. Redundancy is untested.**
- **Design lines.** §1: "no set of other cue-attending heads comes close". §10: "Specificity is among attention-head outputs only."
- **The problem.**
  - "Specific" could still be wrong in a way that 3-head draws cannot detect: carrying distributed across many outside heads, each near 0 alone.
  - T's own super-additivity shows that joints can exceed singleton sums.
  - Two arms would bound this.
- **The fix.** Two descriptive arms, with preregistered predictions and no force:
  - **U-CUE:** every head of N-ATT's pool at once (18, 33 and 97 heads).
  - **U-OUT:** every head not in T (47, 141 and 381).
  - **Report** `rec`, `ins`, `blk` and T − U per frame.
  - **State the reading.** In the two-run, heads after T's first layer read `p_t`'s residual, which carries T's own output. So a high U install is an upper bound on the routes that are independent of T.
  - **The cost:** 144 runs per model.

**S9. The answer's structure, and the role of 70M and 160M.**
- **Design lines.** §6: "104's answer is 410M's label". Rows 4–5 name only the first failure.
- **The problems.**
  - **(i)** A reader cannot see whether the other null passed.
  - **(ii) The positive-control suffix is dropped without a reason.** In 103, 70M had to carry, or the 410M answer took a suffix. A 70M failure on C₄ would point at C₄ (its new verbs), not at T₄₁₀.
  - **(iii)** Row 3 hides `CARRIES`' sub-label: `SUFFICIENCY_ONLY` or `NECESSITY_ONLY`.
  - **(iv)** Nothing requires the final report to say which of 103's qualifications 104 settled.
- **The fix.**
  - Append to every answer from row 3 on:
    - each decisive null's `BEATS`, `NOT_BEATS` or `NOT_TESTED`;
    - B2's selection family;
    - S4's member family;
    - the `CARRIES` sub-label.
  - Keep 103's suffix, `_POSITIVE_CONTROL_FAILED` or `_NOT_EVALUABLE` when 70M's T does not carry on C₄, or state why it is dropped.
  - The final report restates the three qualifications in 103's report, and 104's outcome for each.

## NOTE

- **N1. §7, "25 of 36 wins suffice at m = 2; Holm needs 26 and 25".**
  - The first clause is wrong. At m = 2 the smaller p must be ≤ 0.0125, which needs 26 wins: p(25) = 0.0144 and p(26) = 0.0057.
  - Two tests at 25 wins each both fail. Delete the clause. With N-BEST, m = 3 needs 26, 26 and 25 wins.
- **N2. Holm under a conjunctive label.**
  - Row 6 claims that every null is beaten. That is an intersection-union test, so testing each null at 0.025 already controls the error of the row-6 claim.
  - Holm is conservative here. It can label a model `NOT_SPECIFIC` even though each null was beaten at 0.025 (25 and 25 wins).
  - Keeping it (103's convention) is fine, but say so.
- **N3. The arms per model.**
  - The arm list is given for 410M only, and "marginal head" has no rule.
  - "163 arms" cannot be reconstructed from the text. For 410M I count 169 named arms: T, 100 + 50 null sets, T − L07.H10, 3 greedy sets, 12 ranking top-k sets, B-ATTN and ALL-LAYERS.
  - Removing the overlaps leaves 165:
    - both rankings' top-1 and top-2 sets coincide;
    - DLA's top-2 is T − L07.H10;
    - DLA's top-4 is T + L23.H13.
  - List every arm per model, with its rule and how duplicates are keyed. 165 arms are about 11,950 runs, or 48 min at 0.242 s/run, consistent with §8.
- **N4. The forced same-layer control is replaced, not re-tested.**
  - N-ATT excludes T's layers, and an N-ALL draw falls among the other 29 heads of T's layers with probability of only about 0.08.
  - So within-layer specificity still rests on 103's forced R, on ALL-LAYERS ≈ T (0.847 against 0.850), and on the singletons.
  - Either say so, or add a non-forced same-layer null: for each head of T, a random other head of its layer, from all of that layer's heads not in T, with no attention filter (100 sets, seed fixed).
  - Also, §1's "70M's R was in effect one set too" is loose: it was two single-head sets, {L03.H02} × 4 and {L03.H07} × 6.
- **N5. G7's sources.** List them as 103 §3 did:
  - the ledgers of 005–025 and 101 (005–019 are local and unauthenticated);
  - every 102 ledger: D, C and the raw contract prompts (the post-closure diagnostic ran D only);
  - 103's own ledgers (contract, retrodict, discover and confirm), read from 103's git-ignored state and authenticated against the accounting digests in 103's committed records, as 103 did for 102's.
  - The lock should bind the file digests that 103's lock bound: confirmation `84f9908d…`, md2 `7cfc95a3…` and discovery `f46cecb4…`.
- **N6. The runtime against the authorization.**
  - The user was told "about 30 min of 410M runs". The design's ~48 min, plus ~20 for 70M and 160M, is consistent with 103's 0.242 s/run, but the user should hear it.
  - Memory and disk are fine: 103's confirm `.pt` files were 1.0–1.2 MB for 1,080–1,368 runs, so about 10 MB per model here, with 9.3 GB free.
  - A detached run of about 70 min should hold a keep-awake for its whole duration.
- **N7. The model order.**
  - 410M, the primary, runs last, so it is the model most exposed to an interruption (row 1).
  - 103's order protected H3 and H4. Here, running 410M first would protect 104's answer. State the choice.
- **N8. The names.** H2 and H3 now mean 160M and 70M, while 103's H2, H3 and H4 meant 410M on C₃, 160M and 70M. Use names such as H1-410, H1-160 and H1-70.
- **N9. Add to §10.** Four limits are missing:
  - the decisive tests are nearly implied by `CARRIES` (B1);
  - the attention criterion is previous-token attention (S7);
  - null sets with heads after T's first layer can carry T-mediated information, which makes the nulls harder, so T is favoured conservatively;
  - singletons understate joints (S3).

## Coverage of the six questions

1. **The nulls.**
   - They answer "no all-layer control" only formally (B1). They replace the forced same-layer R without re-testing it (N4). They leave the rankings untested (B2).
   - The 95th percentile of random 3-head sets is not a meaningful bar when only 4 of 381 outside heads have `s_h` > 0.004.
   - Fixes: N-BEST (B1), the member family (S4), and the redundancy arms (S8).
2. **The statistics.**
   - The nearest rank and the margin sign test are 103's, and they are sound.
   - Holm's count statement is wrong (N1), and Holm is conservative under the conjunctive label (N2).
   - Gatekeeping and weak frames are handled as in 103.
   - The 70M case is ill-posed under sampling (S1). The draw is under-specified (S2).
3. **The data.**
   - C₄'s fill rule is correct, and the spares are verified.
   - Over-provisioning and the shortfall remedy are missing (S6), and G7's list should be explicit (N5).
   - Nothing leaks from C₃, apart from the authorship risk (S6 iii).
4. **The interpretation.**
   - The label overclaims (B1, S7), and the limits need four additions (N9).
5. **Feasibility.**
   - The runtime and memory are fine (N6).
   - Skipping the contract is sound only with a mechanical code-identity check and a reproduction gate on D (S5).
   - The run policy is 103's.
6. **What is missing.**
   - Numeric predictions for the nulls (S3) and a power statement for them (B1.4).
   - Small pools (S1), duplicates (S2), and the answer's structure and reporting (S9).
