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

## Re-check of revision 2 (`d359671`, `5d2bbd6`), 2026-10-18: READY WITH CHANGES, 0 BLOCKERs, 4 SHOULDs, 9 NOTEs; source sha256 `0cff1c7d2464d8a5643f07e1ac9a8d3b759915a63632a473c1f7892f038c4d19` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104 design, revision 2: focused re-check (2026-10-18)

## What I read and ran

- **Reviewed.** `docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md` at `5d2bbd6`.
  - sha256 `02533e68…3d88`, 315 lines.
  - Revision 2 is `d359671`, with the §7 p-value fix in `5d2bbd6`. The tree is clean.
- **Read.**
  - The authorization's second section (the user's "Separate verdict").
  - The reviews file. Its copy of my revision-1 review is verbatim: sha256 `e3a4b5f0…`, equal to my original.
  - 103's runner: `one_two_prompts`, `measure_c3`, `run_joint`, `joint_per_frame`, `tables`, `md2_rounds`, `retrodict`, `code_digests`, `ledger_digest`.
  - 102's `Inputs.d_prompts` and `Executor`.
  - `read_transfer.run_patch` and `_check_prompt`.
  - `plural_mechanism.capture_prompt`, `run_patched`, `Prompt` and `Frame`.
  - `capture.run_capture` and `scoped_hook_settings`.
  - `read_discovery.recovery` and `full_shift`.
- **Ran.** Only read-only Python. No model was loaded and no phase ran.
  - The null sets exactly as revision 2 specifies them, with their proxies and digests.
  - The package's import closure from 102's and 103's runners.
  - Each 103 ledger's digest from 103's state file, searched for in 103's committed accounting.
  - 102's ledger authentication, as 103's freeze recorded it.
  - The file digests that the lock binds, and the versions in the 102 and 103 records.

## Verdict: READY WITH CHANGES (0 BLOCKERs, 4 SHOULDs, 9 NOTEs)

- **All of revision 1's findings are addressed.** Both BLOCKERs are resolved: N-BEST, the member family, a separate selection verdict by the user's choice, honest power statements, and a narrowed label.
- **What still needs changing.** Two of revision 1's items are only partly done (S5, N5), and S9 is resolved except that its final-report rule sits only in §12's change table (N7). Four new SHOULDs, all on integrity rather than scientific logic:
  - the `reproduce` gate cannot yet tell a wiring defect from a cross-session float difference, and the latter could end 104;
  - the list of measurement modules misses 23 imported modules;
  - running 410M first makes the primary answer's suffix hostage to 70M, which now runs last;
  - C₄ is not guarded before confirm.
- **The outlook.** All fixes are text changes before implementation and the freeze, and none costs more than about 20 runs.

## (1) Status of the revision-1 findings

| finding | status | evidence in revision 2 (line numbers at `5d2bbd6`) |
|---|---|---|
| B1: decisive tests implied by `CARRIES`; label overclaims | **RESOLVED** | N-BEST is a decisive null (§4 l.143–148; row 6 l.190). The hypotheses are reworded to what is tested (l.35–45, 52–55). Row 7 is `READ_SET_SPECIFIC` (l.191), with its reading (l.204–205). The scope says "as a set" (l.17). §7's power statement (l.213–222) and §10 (l.275) say what is implied. One wording point remains (R-N2). |
| B2: rankings untested | **RESOLVED** | The authorization is quoted (l.9–10; authorization l.22–33). The selection verdict is preregistered, separate and gated, with `COINCIDES` (l.58–62, 169, 200–201). Predictions are given (l.81, 223). |
| S1: small pools | **RESOLVED** | Enumeration when there are at most n distinct sets; refusal below \|T\| (l.132–135). 70M's N-CUE maximum is L05.H07 (l.66–68). |
| S2: the draw | **RESOLVED** | Primitive, a generator per model and null, canonical order, sorted storage, repeats measured once, and the lock re-derives (l.136–142). Exact nearest rank (l.149–151). The seeds are unchanged. My computation of the sets reproduces §2's predicted proxies exactly (R-N8). |
| S3: numeric predictions | **RESOLVED** | Proxies are recorded in the lock as predictions (l.63–72); measured against predicted (l.176). |
| S4: member test | **RESOLVED** | The family, with predictions and Holm m = \|T\| (l.39, 56–57, 73–80, 168, 198, 222). A margin-0 count would sharpen it (R-N4). |
| S5: code paths | **PARTLY** | The `reproduce` gate and the digest list were added (l.233, 238–249). The list is not the import closure, and the gate cannot separate a wiring defect from a cross-session float difference (R-S1, R-S2). |
| S6: candidates | **RESOLVED** | 46 written; shortfall remedy; no per-frame quantity informs the words; results by verb and adjective (l.101, 106, 108, 117–119, 90). The user should hear the check's new size (R-N6). |
| S7: N-ATT mislabelled | **RESOLVED** | Renamed N-CUE, as previous-token attention, thresholded (l.129–131, 277–278). Row 5 relabelled (l.189). "MD-2's own stages" now names N-BEST (l.148). |
| S8: redundancy | **RESOLVED** | U-CUE and U-OUT, with their bias stated (l.86–88, 280–281). |
| S9: the answer's structure | **RESOLVED, except for one placement** | Outcomes appended, sub-label shown, 70M suffix kept (l.187, 193–202). The rule that the final report addresses Q1–Q3 appears only in §12's change table (l.307), not in the body (R-N7). The suffix's scope and the model order raise a new issue (R-S3). |
| N1: Holm counts | **RESOLVED** | l.224–225 (`5d2bbd6`): 0.0144, 0.0057 and 0.0020. |
| N2: intersection | **RESOLVED** | l.171–172. |
| N3: arms per model | **RESOLVED** | l.82–90 and 259–260. My count for 410M is 171 distinct sets, so "about 175" holds. |
| N4: forced R | **RESOLVED** | l.283–285. |
| N5: G7 sources | **PARTLY** | Sources listed (l.120–123) and file digests bound (l.100; I verified all three). But 103's contract ledger has no accounting digest (R-N1), and 104's own ledgers and the C₄ guard are missing (R-S4). |
| N6: runtime | **RESOLVED** | l.11–12 and 259–261; the authorization's second question told the user. |
| N7: order | **RESOLVED as worded** (l.250), **but my own advice was incomplete** | 70M, the positive control, now runs last (R-S3). |
| N8: names | **RESOLVED** | l.49–50. |
| N9: limits | **RESOLVED** | l.275–285. |

## (2) Revision 2's new parts, checked adversarially

- **N-BEST** (l.143–148).
  - **The sets.** I computed them from the committed tables:
    - 410M: {L21.H02, L22.H11, L23.H13} (singleton, proxy 0.150) and {L22.H11, L23.H11, L23.H13} (DLA, 0.148);
    - 160M: {L09.H03, L10.H09, L11.H07} for both (0.098);
    - 70M: {L05.H07} for both (0.119).
  - The per-frame maximum over two sets is conservative for T. The sets match §2.
  - **For 70M, N-BEST is redundant.**
    - N-CUE enumerates its 18 heads, and its "95th percentile" is the 18th of 18: the per-frame maximum, which includes L05.H07.
    - So N-CUE is at least N-BEST in every frame. Since Holm is monotone, `BEATS_CUE_ATTENDING_HEADS` implies `BEATS_BEST_OTHER_HEADS`, and row 6 cannot occur for 70M (R-N3).
  - **N-BEST is also expected to pass widely.** On C₃, 70M's N-BEST ({L05.H07}, as 103's B-ATTN) stayed at least 0.329 below T in every frame. So it is the hardest null, not an uncertain one (R-N2).
- **The member family** (l.56–57, 73–80, 168).
  - The predictions match C₃'s arms:
    - 410M: L17.H04 costs about 0.50 and L07.H02 about 0.35; L07.H10 costs about 0.08–0.12.
    - 160M: L11.H00 costs about 0.12.
  - Holm at m = \|T\| needs 26, 26 and 25 wins; the family is gated on the precondition and `CARRIES`. Sound.
  - Two gaps: 70M's appended outcome is undefined (it has no family, R-N5), and the margin-0 count is missing (R-N4).
- **The selection verdict** (l.58–62, 169, 200–201).
  - It is separate, gated and Holm-controlled (m ≤ 2), and it neither changes nor is changed by specificity. That matches the user's answer.
  - Two gaps: when B-* equals T and `CARRIES` fails, revision 2 does not say whether `COINCIDES` or `NOT_TESTED` applies (103 revision 5 chose `COINCIDES`, R-N5). And no correction is applied across the three families, which is right for separate answers but should be stated (R-N5).
- **The outcome table** (rows 1–7, l.183–191), **and the appended outcomes** (l.196–199).
  - The order is right: incident, precondition, `CARRIES`, then the three nulls from weakest to hardest.
  - Holm's step-down cannot reorder the rows wrongly: a later failure implies every larger-p failure.
  - Appending each null's outcome, the members and the sub-label from row 3 on resolves S9(i) and (iii).
- **The positive-control suffix** (l.193–195).
  - Its scope is 410M's and 160M's rows 3–7, which mirrors 103 S-B.
  - But it qualifies only the specificity label, not the member outcomes or the selection verdict. Those rest on the same C₄ and are part of "104's answer" (l.202).
  - With the new order, 70M runs last, so an interruption in its few minutes gives 410M `_POSITIVE_CONTROL_NOT_EVALUABLE` (R-S3).
- **The `reproduce` gate** (l.233, 238–242). It is well-defined, and exact equality is the right expectation, with two caveats.
  - **The same token sequences.**
    - D's prompts in 102 and 103 carry 020's pool labels (`Inputs.d_prompts`: `pm.Prompt(frame, rt.CUE_TOKENS[cue], self.labels[cue])`), while `one_two_prompts` labels them `ref`/`two`.
    - The label enters only `Prompt.key` (`frame_id|label|token_id`), that is, the ledger key.
    - `rt._check_prompt` compares the cue token id (581/767), and `token_ids` is `frame.prompt_ids(cue_token_id)`. So the sequences are identical.
  - **The same computation.**
    - Every plain run (`pm.capture_prompt`) and every patch (`pm.run_patched`) runs under `pm.ATTN_SETTINGS` (`use_attn_result=True`), whatever the capture set.
    - Capture hooks clone and return the activation unchanged.
    - `Executor.contrasts` is the same float64 mean.
    - The full shift is c̄(two) − c̄(ref) in both: `md1.full_shift`, and confirm's `c["two"] − c["ref"]`.
    - The shifts subtract the same c̄(ref), and `rec` is `md1.recovery` in both, since `md2.shares` calls it.
    - Same versions and runtime in 102's and 103's records: torch 2.14.0, TransformerLens 3.9.0, 4 threads, CPU float32.
  - **Caveat 1 (70M and 160M).**
    - `md2-record.json`'s `per_frame` comes from 103's retrodiction with `measure01=False`. Its plain contrasts and sources were 102's archives (`retrodict-p70-a1.pt`, `discover-p160.pt`), not fresh runs.
    - So the gate also asks that today's fresh plain runs equal 102's archives bit for bit.
    - 103 showed this for 70M (its rehearsal: 2,736 contrasts bit for bit). It never showed it for 160M: 103 ran no fresh 160M plain run on D.
  - **Caveat 2 (all models).**
    - Round 0 captured the residual inputs, every head's result, every layer's attention pattern and the last output. Confirm's plain runs capture head results only.
    - That is passive by construction, and 103 revision 5's change of the capture set was re-verified bit for bit on 70M. It is not shown for 160M or 410M.
  - **The consequence.** A cross-session float difference, not a wiring defect, would count as a "code defect", and "a second unexplained mismatch ends 104" (l.241), including 410M's answer even if only 160M differed (R-S1).
- **The measurement modules** (l.243–247).
  - All 11 named paths are in the discovery record's `code_sha256` (39 paths), and all 39 equal HEAD today.
  - But the list is not what the runners load. 102's and 103's runners import 32 of the 37 package modules transitively, and importing any submodule also runs `__init__.py`, so 33 files load.
  - 23 imported modules are not listed. Among them:
    - `components.py`: `resolve_component`, behind every capture and patch hook;
    - `read_intervention.py`: `ri.ratio`, inside `md1.recovery` and `md2.shares`;
    - `candidate_screening.py` and `behavior.py`, imported by `plural_mechanism`;
    - `readout_calibration.py` and `provenance.py`.
  - Only `logit_lens`, `prompt_elicitation`, `scale_comparison` and `selectivity` are outside the closure (R-S2).
- **Enumeration, sampling and the exact nearest rank** (l.132–142, 149–151).
  - Revision 2's rule gives:
    - 70M: N-ALL enumerates 47 single heads (proxy 95th percentile 0.013) and N-CUE 18 (0.119);
    - 160M: N-ALL samples 100 sets (0.011) and N-CUE 50 (0.073);
    - 410M: N-ALL samples 100 sets (0.002) and N-CUE 50 (0.051).
  - All sets are distinct, and the values equal §2 exactly. The `Fraction` ranks give 95, 48, 45 and 18, as stated.
- **G7's sources** (l.120–123).
  - **102:** 12 of 13 authenticated is right (`contract|p160|a1` is not).
  - **103:** I computed each ledger's digest from 103's state file (`outputs/experiment-103/results.json`). 11 of 12 match an accounting digest in 103's committed records:
    - `confirm|p70`, `confirm|p160` and `confirm|p410`, in `confirm-result.json`;
    - `discover|p410|R0`, `R1`, `J1` and `JM`, in `discovery-410m.json`;
    - `retrodict|p70|a1|J1` and `JM`, and `retrodict|p160|a1|J1` and `JM`, in `md2-record.json`.
  - The exception is `contract|p410|a1` (6 neutral raw prompts). It has no accounting digest, though `contract-410m.json`'s `raw_prompts` lists their token ids (R-N1).
  - So "authenticated against 103's committed accounting digests" is true for 11 of 12.
- **The runtime** (l.259–261).
  - 410M has 171 distinct sets, or 12,384 runs: about 50 min at 0.242 s/run, plus U-OUT's larger patches.
  - 160M has about 165 arms (about 16 min); 70M about 60 arms (2–3 min); `reproduce` 432 runs (about 1 min).
  - That is about 70–75 min in all, as the user was told.

## (3) New findings

### SHOULD

**R-S1. The `reproduce` gate cannot separate a wiring defect from a cross-session float difference.**
- **Lines.** l.238–242.
- **The problem.** Caveats 1 and 2 above: the gate's mismatch rule can end 104 for a reason that is not a code defect.
- **A failure scenario.** 160M's fresh plain runs differ from 102's archive in the last bit. The rec differs by about 1e-8, and this is counted as a code defect. A review re-run gives the same difference, and 104 ends with no 410M answer, although 410M reproduced exactly and C₄'s measure needs no cross-session equality.
- **The fix.** Replace l.238–242 with:
  > - **`reproduce`** spends no fresh data: 144 runs per model on D's sequences.
  >   - Before any run, for each of D's 36 frames, `one_two_prompts(frame)` must give the token sequences of `inputs.d_prompts(frame)["ref"]` and `["two"]`. The labels differ only in the ledger keys.
  >   - Per model and frame, it records three comparisons:
  >     - (a) the fresh `c̄` of `one` and `two` against the archive's: 70M `retrodict-p70-a1.pt` and 160M `discover-p160.pt` (102's), and 410M `discover-p410.pt` (103's), each checked by its sha256; exactly;
  >     - (b) the fresh results of T's heads at `p_t` against the archive's slices, with `torch.equal`;
  >     - (c) T's `rec` against the committed `per_frame`, within 1e-9.
  >   - All three hold: a pass.
  >   - (a) or (b) fails: `REPRODUCE_ENVIRONMENT_MISMATCH`, which is not a code defect. 104 stops for a review and goes on only by a committed decision, since C₄'s measure is within one session.
  >   - (a) and (b) hold and (c) fails: a code defect, fixed with a reviewed re-run before `lock`; a second one ends 104.
  >   - An interrupted `reproduce`, or one that ends in an incident, re-runs with a committed review.
  >   - The lock binds `reproduction.json` by sha256, and confirm's preflight checks it.

**R-S2. The measurement modules' list is not the import closure.**
- **Lines.** l.243–247.
- **The problem.** 23 imported modules are unpinned, including `components.py` and `read_intervention.py`, which are on the measurement and scoring path.
- **A failure scenario.** A later edit to `components.py`, say for 1B, changes hook resolution. Every check passes, and confirm measures with different code from the code the contract and the reproduction certified. The gate would catch only effects on T's 3-head patch.
- **The fix.** Replace l.243–245 with:
  > - **The code.** Every file whose sha256 103's discovery record binds (`code_sha256`: the 37 files of `src/neural_decompiler`, 102's runner and 103's runner) must be unchanged. 104's new code lives only in 104's runner (and new files), bound by its own digest in the lock.

**R-S3. The confirm order and the suffix's scope.**
- **Lines.** l.193–195, 202 and 250.
- **The problem.** 410M runs first and 70M last.
  - An interruption or incident in 70M's few minutes, or in 160M's run before it, gives 410M's label `_POSITIVE_CONTROL_NOT_EVALUABLE`, although 410M completed. My revision-1 N7 overlooked this interplay.
  - Separately, the suffix qualifies only the specificity label, while 104's answer also includes the member outcomes and the selection verdict, which rest on the same C₄.
- **The fix.**
  - Replace l.250 with: "**The order:** 70M, then 410M, then 160M. The positive control (about 3–5 min) completes first, so a later interruption cannot suffix 410M's answer, and 410M is still next."
  - In l.193, after "rows 3–7", add: "and to their member outcomes and selection verdicts".

**R-S4. C₄ is not guarded before confirm, and 104's own ledger is not in the barrier.**
- **Lines.** l.266–267 and 120–123.
- **The problem.**
  - 103 guarded C₃ in every phase before confirm. Revision 2 guards only 102's C and reserve and 103's C₃.
  - `reproduce` runs a model after the freeze, so a wiring slip could execute C₄ prompts before confirm: C₄ spent, irrecoverably.
- **The fix.** Replace l.266–267 with:
  > - **G7:** C₄'s freshness against every executed ledger (005–025, 101, 102, 103, and 104's own `reproduce`). The guards: C₄ in every phase before `confirm`; 102's C and reserve, and 103's C₃, always. A barrier in confirm's preflight.

### NOTE

- **R-N1. 103's contract ledger.** In l.123, write: "103: retrodict, discover and confirm (11 of 12 ledgers) against 103's committed accounting digests; the contract ledger (6 neutral raw prompts) against `contract-410m.json`'s `raw_prompts`."
- **R-N2. "The real specificity test".** In l.44 and l.220, N-BEST is the hardest null, and it too is expected to pass by a wide margin. Write:
  > N-BEST is the hardest specificity null, and a pass is expected by a wide margin (on C₃, 70M's N-BEST stayed at least 0.329 below T in every frame). The genuinely uncertain answers are M-410 (L07.H10), M-160 (L11.H00) and SEL-410.
  - Also, l.215–216's "no non-T set came within 0.59" should read "neither non-T set measured on C₃ (R, B-ATTN) came within 0.59".
- **R-N3. 70M's N-CUE dominates its N-BEST.** Add to §4:
  > For 70M, N-CUE's value is the per-frame maximum of its 18 heads, which include L05.H07. So `BEATS_CUE_ATTENDING_HEADS` implies `BEATS_BEST_OTHER_HEADS`, and row 6 cannot occur. Given `CARRIES`, a single head at 0.40 in 2 carrying frames would fail N-CUE.
- **R-N4. The member margin-0 count.** Add to §5, "Reported, with no force": "for each head of T, the number of frames with `rec_f(T) − rec_f(T − {h}) > 0`". That separates "adds a little in most frames" from "adds nothing", which is the L07.H10 question.
- **R-N5. Precedence and the missing cases.** Add to §2:
  > `COINCIDES` takes precedence over `NOT_TESTED` (a fact about the sets, as in 103 revision 5). 70M has no member family (\|T\| = 1), and its appended member outcome is `NONE`. No correction is applied across the three families; each is a separate preregistered answer at one-sided 0.025 (the user's "Separate verdict").
- **R-N6. The size of the human check.** The user was told "about 33 new sentences" and then about the runtime, not that the check is now 46 rows. Tell them before the check.
- **R-N7. Q1–Q3 in the body.** Move "the final report states, for each of Q1–Q3, 104's outcome and what remains open" from §12's table (l.307) into §6.
- **R-N8. Pin the drawn sets.** §2's proxies show the sets are already computed, so pin them; the lock refuses if its sets differ. The digests are of the canonical JSON (`pm.canonical_json`) of the list of sorted sets, in draw or enumeration order, as computed by this review from the committed tables:

  - 70M N-ALL (enumerated, 47): `246f65650739a32658f170c08c345aec4a92ad5a3fdf4b18809fb44d327cc335`
  - 70M N-CUE (enumerated, 18): `e66443ea99845ba6368b3583643abfe2b30b28f836b41f43e47fe722e8029d38`
  - 160M N-ALL (sampled, 100): `70f907028b59627c20094e39010b1ee20a84f57833c9bd33003738b836f61279`
  - 160M N-CUE (sampled, 50): `223d0c6ec4802fe4517e4be55511a1d72a68bdc5f5392ad86ef57f700e29df5c`
  - 410M N-ALL (sampled, 100): `472a32be9da2a6bf6fa2cf25debd4c53bdff4a3a4c33e29129a276bce534aaf0`
  - 410M N-CUE (sampled, 50): `a6a34b0459e67ced8f2efee61afefb88972afdc1af419c53573b48db23c9b0f1`
  - The implementer should recompute them independently from the design text before pinning them.
- **R-N9. A smoke test for the one new patch shape.** U-OUT patches up to 381 heads at once, and 103's largest patch was 32 heads (ALL-LAYERS). Add U-OUT's install and block on two D frames per model to `reproduce`, with no target: they must land exactly and complete. Then a failure there is not an incident that voids a model mid-confirm. The cost is 4 runs per model, since the gate already runs the plain runs.

## Exact text fixes before implementation and the freeze

1. **§8, the `reproduce` bullet** (l.238–242): replace it with R-S1's text.
2. **§8, the code** (l.243–245): replace it with R-S2's text.
3. **§8, the order** (l.250): replace it with R-S3's order. **§6** (l.193): extend the suffix to the member outcomes and the selection verdicts.
4. **§9, G7** (l.266–267): replace it with R-S4's text.
5. **§3** (l.123): apply R-N1's wording.
6. **§1** (l.44) **and §7** (l.215–216, 220): apply R-N2's wording.
7. **§4:** add R-N3's sentence and R-N8's six digests.
8. **§5,** "Reported, with no force": add R-N4's count.
9. **§2:** add R-N5's three sentences.
10. **§6:** add R-N7's final-report sentence.
11. **§8, `reproduce`:** add R-N9's smoke test.
12. **Tell the user** that the check is 46 rows (R-N6), and record it in the authorization file.
