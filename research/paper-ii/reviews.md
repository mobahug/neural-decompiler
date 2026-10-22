# Independent reviews of the paper II drafts

Every review here is an AI review (Claude), not human validation, recorded verbatim.

## Review of draft v0 as first written (2026-10-21): READY WITH CHANGES

The draft was revised before its first commit: all seven BLOCKERs (B1–B7) and the SHOULDs S1–S11 and S13 were applied,
S12 in part (the related-work corrections and the nearest neighbours from the verified review; the targeted new search
is left for v1, and the "not aware of" sentence was replaced by a statement that it is still to be done), S14 in part
(full traces with line ranges, no line-initial comments; the checker's pin is not yet moved), and the NOTEs N1, N2, N3,
N5, N6, N7, N8 and N10. The prioritized v1 list at the end stands as the plan for draft v1. Line numbers refer to the
draft as first written.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope of the review.** I read `research/paper-ii/draft-v0-2026-10-21.md` and `README.md` (both untracked, on `c004-exp102-design` at `ad5e7b1`) and checked them against these records:
- the five final reports: 101 at `a9b6b33` (an ancestor of HEAD, identical there), 102 at `fcb11c5`, 103 at `56ae875`, 104 at `999c84f` and 105 at `ad5e7b1`;
- for 105: `report.md`, `confirm-result.json` (`24b0b46`) and `discovery-105.json` (`1a9a11a`);
- every integrity review the draft cites;
- the designs, the authorizations and the human-check JSONs;
- the literature review and the first paper's references.

I loaded no model and wrote no file, and every git call used `--no-optional-locks`. I also ran the project's read-only trace checker, `research/synthesis/checks/check_source_map.py`, with `.venv` Python 3.12 (the system `python3` is too old to run it).

## Verdict: READY WITH CHANGES

The draft can be committed as v0 once the seven BLOCKERs below are fixed. All seven are text fixes; none needs new analysis.
- **Numbers.** Almost every number matches its record. The exceptions are one wrong statement about 105's stages, an adjective-pairing count, and the effect "about 0.04–0.05", which no record states.
- **Repeated overstatements.** Two overstatements reappear that 105's final-report review already corrected (its R5 and R8).
- **Wrong example sentence.** The example given for template 2 was flagged by the human check and never frozen.
- **Process and AI-use claims.** Several statements about the process and the author's role are false as written.
- **Labels.** All 14 labels in backticks occur in the records at `ad5e7b1` (checked with `git grep`).

**Numbers that match their records** (everything not named in a finding):
- **§2:** 79 nouns; −1 nat; 0.60, 27/36, 0.50, 0.10, α 0.025, 30 frames; 10,000 resamples.
- **§4:** 36/36 precondition; R and I 36/36 with medians 1.006 and 1.035, p 2⁻³⁶; D 28 and 36 (25 needed); P 33 (27 needed); head shares 0.894 and 0.882.
- **§5:** L*=3; Δ₃ 0.844; joint 0.83; 36/36; cosine 0.95; shifts −4.1 to −7.3; largest drop 0.420; 0.989, 1.002, 0.49; 14/10/0 against 27; profile 0.420/0.291/0.071/0.148.
- **§6:** 0.283, 0.413, 0.489, 0.140, 0.009, 0.493, 0.792, 0.807; the whole C₃ table; 0.850 vs 0.847; 0.35–0.47; 0.475; 0.778, 0.771; 8 and 9 frames; all three labels.
- **§7:** the whole C₄ table; 0.301, 0.506 (35 and 36 wins); 0.099 (18 wins); 10 and 11 wins; 0.06; 0.225, 0.171, 0.175; 0.90–0.95.
- **§8:**
  - the human check and the gate: 84, 19, 16, 15, 35 pairs; 2,736 and 288 contrasts;
  - the discovery: 17,712 runs; −9.08 to −3.79; 0.818 and 0.835; 3 : 2; +0.0002 and rank 51; coverage 0.374, 0.4115 and 0.4121; ranks 1 and 2; Spearman 0.594 and 0.849;
  - the confirmation: 28,872 runs (stated in the lock review, `lock-2026-10-20/integrity-review.md@ad5e7b1:96`); the whole C₂ table; 0.134, 22 of 25, 0, −0.0005, 0.0032, 0.861; the paired table; 0.731 vs 0.791; 36/36 and 0.038.

**Mechanical check: 54 failures.**
- 15 citations written as `(…/10x…/…)` do not parse.
- 17 lines begin with an HTML comment.
- 8 strings are straight-quoted.
- 14 labels "fail" only because the checker is pinned at `d7c5e62`, which predates 101–105.
- 9 traces give section names or no line numbers (draft lines 85, 239, 244, 249, 257, 267, 278, 305, 310), so the checker skips them without checking.

## BLOCKER

**B1. §8 line 253 and §6 lines 173–175: the stages are misstated.**
- **Records.**
  - 105: MD-2 found four stages, L17, L7, L23 and L15. Only T₂'s stage layers are {7, 17} (final report `@ad5e7b1:68–69`; `discovery-105.json` md2.stages). The same error was R5 of `final-report-review-2026-10-21.md@ad5e7b1:27–28`.
  - 103: there were five stages, with "L23, L21 and L22: one head each" (final report `@56ae875:41–49`).
- **Replace line 253 with:** "- MD-2 found four stages with Δ ≥ 0.05: L17 (0.390), L7 (0.365), L23 (0.060) and L15 (0.055). The read met both joint thresholds after the first two, so T₂'s stage layers are exactly {7, 17}, as H1 predicted. <!-- (experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@ad5e7b1:68–69) -->"
- **Replace lines 173–175 with:** "The profile dropped twice, at L7 (Δ 0.283) and at L17 (Δ 0.413), with smaller drops at L21–L23 (0.05–0.06); MD-2 formed five stages. The greedy path took L17, {L17.H04} (D1 singleton 0.489), then L7, {L07.H02 (0.140), L07.H10 (0.009)}; L23, L21 and L22 had one head each."

**B2. §8 lines 296–297 and 308–310: "The labels … are the same on both frames" and "a transfer of … its labels".**
- **Records.**
  - C₂'s label is `X_READ_TRANSFERS`, which is weaker than C₄'s `READ_SET_SPECIFIC` (final report `@ad5e7b1:60–62`).
  - The design says `X_READ_TRANSFERS` "is never reported as `READ_SET_SPECIFIC`: it rests on N-BEST alone" (design `@522a487:522`).
  - Review R8 corrected the same wording (`final-report-review…@ad5e7b1:36–45`).
- **Replace lines 296–297 with:** "**How large is the transfer?** The member outcomes are the same on both frames and T₄₁₀ again beats its best-ranked competitors, but `X_READ_TRANSFERS` is by design a weaker label than C₄'s `READ_SET_SPECIFIC` (it rests on N-BEST alone), and for 410M the effect is smaller: C₄'s 0.858 lies above C₂'s 95 % interval. <!-- (experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@ad5e7b1:60–62) -->"
- **Replace lines 308–310 ("Per frame, … effect sizes.") with:** "Per frame, the recovery on one template does not predict the other for 410M and 160M (Spearman −0.143 and 0.148), so the design's expectation that C₂ is “partly predictable from C₄” fails frame by frame for these two models<!-- (experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@ad5e7b1:152–154) -->. What carries across the frames is the localization and the member outcomes, not the size of the effect."

**B3. §8 lines 232–233: the example is a rejected row.**
- **Records.**
  - Row 301, "The florist decorated with {cue} lovely", was flagged with the reason "AI flag upheld by the user: rule 1: "decorated" with no object" (`human-linguistic-check.json@09f9413`).
  - Its kept alternate is 401, and D₂ = [401, 302–313, …] (freeze review `@d073751:47`).
  - The draft copied the example the design gave before the check (`@522a487:52–53`).
- **Replace with:** "for example “The stylist accessorized with {cue} lovely” (D₂'s frame 401, paired with C₃'s “Victor and Wanda planted {cue} lovely”)". Both frames are frozen. The C₃ frame is `confirmation-103.json@56ae875`, frame 0.

**B4. §8 lines 236–237 and §10 lines 327–328: the adjective pairing is overstated.**
- **Records.** C₂ shares its adjectives with C₄ in "35 of 36, all but 198"; spare 374 has `paired: null` (freeze review `@d073751:53–55`). The confirmation review's "all 36 cue–adjective bigrams" should read 35 (final report `@ad5e7b1:93, 247`).
- **§8 replacement:** "The adjective tokens are paired: D₂ uses all 36 of C₃'s adjectives, and C₂ uses 35 of C₄'s; its 36th frame is a spare (374) with a new adjective."
- **§10 replacement:** "35 of the 36 confirmation frames share their adjective token and cue ids with a C₄ frame (the spare's adjective is new), and every D₂ frame shares its adjective with a C₃ frame."

**B5. Contribution 6 (lines 73–74): "we report every deviation (§3, Appendix)", but none is reported.**
- **Replace with:** "6. **Process.** Every phase used frozen manifests, guarded launches, exact-once ledgers, recomputation from saved measurements and independent AI integrity reviews; Appendix B lists the deviations, process lapses and errata to AI reviews that the records state."
- **Add Appendix B**, one traced line per experiment:
  - **101:** the freeze install commit preceded its review's hand-back; the audit hooks of the calibrate and lock launchers could fail open; the first freeze dry run's launcher was not preserved (closure `@a9b6b33:156–161`).
  - **102:**
    - the human check upheld all 17 AI flags;
    - the assistant committed the four records reserved for the user;
    - one generic launcher replaced the per-phase launchers;
    - the eight intervals used 101's seed 20261001, not the locked 20261015;
    - three launcher defects, each refused before any model ran (final report `@fcb11c5:54–64`).
  - **103:** no design deviation; errata to two AI reviews (final report `@56ae875:154–158`).
  - **104:** the runner fixes and the check file's wording fixes were committed and used by the freeze before review; one erratum (final report `@999c84f:256–268`).
  - **105:**
    - the freeze ran under revision 5;
    - D₂'s halves lost their 3/3 preposition balance, and C₂ has with 7 and toward 5;
    - the cue shifts run from −3 to +2;
    - revision 6 lowered the memory floor from 3 to 2.25 GiB;
    - the state does not keep confirm's run id;
    - two corrections to the confirmation review (final report `@ad5e7b1:238–255`).

**B6. §3 lines 105–121: the protocol is described as uniform.**
- **Records.**
  - 101 has no recorded human check. Its frames are the first 36 tokenizer-eligible candidates (design `@a9b6b33:533–536`). Its phases were freeze, calibrate, lock, stage 1, confirm and report (README `@a9b6b33:3–6`).
  - 102's phases were contract, retrodict, discover, calibrate, lock, stage 1 and confirm (authorization `@fcb11c5:17–20`).
  - 102's human check "is not an independent line-by-line human review" (authorization `@fcb11c5:32–33`).
  - In each of 102–105, every AI-flagged row was flagged and every other row kept (the `method` field of each `human-linguistic-check.json`).
  - Two records were committed before their reviews: 101's freeze (closure `@a9b6b33:156`) and 104's check-file fixes (`@999c84f:256–258`).
- **Replace line 105 with:** "Experiments 102–105 followed this sequence, with the variations noted, every step committed before the next; 101 had a calibration and a committed prediction table in place of steps 2–4, and no human linguistic check is recorded for its frames."
- **Replace item 2 with:** "2. **A frozen frame set** from candidate sentences the assistant wrote, with the author's keep-or-flag decisions (the human linguistic check); in each of 102–105 the author flagged exactly the rows the advisory AI review flagged and kept the rest, and 102's record notes that its check was not an independent line-by-line review."
- **Replace item 3 with:** "3. **A gate on spent data** before any new data ran: a retrodiction of the discovery code (102, 103) or a bit-for-bit reproduction gate (104, 105)."
- **Replace lines 119–120 with:** "Every committed record had an independent AI integrity review, which recomputed what it could from the saved measurements; the records note two exceptions to review-before-commit (101's freeze; 104's check-file and runner fixes; Appendix B)."

**B7. AI-use statement, lines 37–40: the author's role is overstated.**
- **What the records show.**
  - The human checks are as in B6. 101 has no check, and "of all new sentences" is false.
  - The assistant wrote the sentences and the alternates (105 design `@522a487:242–244, 649–650`; 103 design `@56ae875:75–89`).
  - Design choices were delegated to the assistant (102 authorization `@fcb11c5:37–46`; 103 design `@56ae875:421–429`; 105 design `@522a487:656–667`).
  - The overnight instruction was "choose recommended one" (105 authorization `@ad5e7b1:54–56`).
  - In every recorded case where the assistant marked an option "(Recommended)", the author chose it (102–105 authorizations and human checks).
- **Replace lines 37–40 ("The author chose … reviewed the work.") with:** "The author set the research priority (that the method of finding the mechanism be made explicit and shown to generalize), chose each follow-up and each option put to them among options the assistant proposed (recorded verbatim in each experiment's authorization file; in every recorded case where the assistant marked an option as recommended, the author chose it), delegated the remaining design choices to the assistant (listed in each design), and for 105's last phases delegated each decision to the reviewed, recommended option. The author made the keep-or-flag decisions of the human linguistic checks of 102–105, on sentences the assistant wrote, each time flagging exactly the rows the advisory AI review flagged; no human linguistic check is recorded for 101's frames. The author authorized 102–105; 101's design and authorization are recorded as the project's reviewer's (its design, §14), and who held that role, and whether another AI tool proposed its decisions as the first paper's audit found for that role, is for the audit to confirm. The assistant also committed the records the plans reserved for the author, each after an AI integrity review. No human expert has reviewed the work."

## SHOULD

**S1. Title.** "Heads That Read a Number Cue" is correlational wording ("Read" means attention from the adjective to the cue: `report.md@ad5e7b1:276`). "Across Pythia Sizes" overstates: there was one blind transfer, and T₁₆₀ is post hoc (103 `@56ae875:129–134`).
- **Replace with:** "Finding, Blind, the Heads That Carry a Number Cue's Effect: A Frozen Discovery Procedure Tested Prospectively in a Larger Pythia Model and a Second Sentence Frame".

**S2. Abstract.**
- **Line 17, "rediscovered 70M's read blind".** The record calls this partly in-sample, "a consistency check", with thresholds "chosen with knowledge of 70M's values" (102 design `@fcb11c5:111–113, 121–122`). Replace with: "recovered 70M's known read from spent frames (a consistency check: its thresholds were set with knowledge of 70M)".
- **Lines 25–26.** Replace with: "the frozen procedure again chose all three heads of the first-frame read, both needed ones included, plus a fourth head of no measurable effect, an outcome close to implied by the single-head ranking, where the two needed heads rank first and second on both frames" (`@ad5e7b1:70–71, 183–184`).
- **Line 27, "about 0.04–0.05".** No record states this. Replace with: "smaller (median 0.822 against 0.858; paired median −0.051 over 35 pairs)" (`@ad5e7b1:52–53`).
- **"Every test was preregistered, run once on data it was not built from".** Replace with: "Every confirmatory test was preregistered and run once on frames no model had run".
- **"survives a change of sentence frame".** Replace with: "survives one change of the material before the cue, with the cue, its adjacency and the adjective held fixed, at a smaller effect size for 410M" (`@ad5e7b1:201–204`).
- **"the compact set … that carries a behavior's cue".** Replace with: "a compact set … that carries the cue's effect".

**S3. Contributions.**
- **Contribution 2: add the limits of the specificity tests** (104 `@999c84f:190–200, 207–213`). Add: "the random and cue-attending nulls were nearly implied by `CARRIES`; the best-ranked disjoint sets, drawn from ranks about 3–6 and chosen on D1, are a weak test; selection is not shown better than DLA or single-head rankings".
- **Contribution 4: retitle it** "Invariance of the localization to one change of frame". State that the label is `X_READ_TRANSFERS`, which rests on one weak null; that T₂ includes L07.H10 and an inert L07.H13; and that per-frame effects fail to carry across frames for 410M and 160M only (70M's per-frame Spearman is 0.483).
- **Contribution 5: retitle it** "Causal evidence for a decoded read coordinate in 70M, within its label's scope". Add: "…in coordinated frames, for the one/two pair from which the read was estimated (§4)" (101 `@a9b6b33:10–15`).

**S4. §2.**
- **Define "read".** Add: "We call a head set found by MD-1 or MD-2 a “read” because its heads attend from the target to the cue; with p_t = p_c + 1 this is previous-token attention, and the word is a label, not a claim that the heads read number." Trace to `report.md@ad5e7b1:276`.
- **Retitle "Statistics" as "Statistics (103–105)".** Add 101's and 102's own families (101 design `@a9b6b33:242–272`).
- **Add 102's seed deviation** (`@fcb11c5:58–60`).
- **Add:** "exact p-values describe these frames under a sign-symmetric null, not a population rate" (101 closure `@a9b6b33:80`).
- **Trace the Models paragraph** to 102 design `@fcb11c5:83–89` and the statistics to 103 design `@56ae875:278–334`.

**S5. §4 (101).**
- **Lines 125–126: correct the background** (first paper `draft-v3@8e571ba:21–24`). Replace with: "The first paper of this project localized 70M's singular–plural contrast, on exploratory and calibration data, to the layer-0 MLP at the cue position, L03.H04 and the layer-4 and layer-5 MLPs; its one preregistered confirmation failed its behavioral precondition. L03.H04 reads the cue position along a decoded covector `w_c` of the residual entering layer 3, estimated from the one/two (and each/several) pairs on exposed frames (101 design `@a9b6b33:64–66`)."
- **Define R and I by their meaning.** The read removal leaves F_rem −0.009 of the shift, against 1.000 for the off-read removal; the read installation gives F_ins 1.004, against −0.033 (closure `@a9b6b33:20–22`). The medians 1.006 and 1.035 are differences of these fractions.
- **Quote the scope verbatim,** including "as every reader of that residual sees it", "from which the read was estimated" and "this checkpoint and these frames".
- **Add the confirmation review's caveats** (closure `@a9b6b33:45–48, 77–80`): R and I follow partly from `w_c`'s definition along the head-mediated route; site, layer, template and checkpoint specificity were not tested; P is close to a recomputation.
- **Line 136.** Replace with: "of the read edit's removal and installation effects are reproduced by changing only L03.H04's output at p_t (secondary, descriptive)".

**S6. §5 (102).**
- **Give MD-1's exact rule** (102 design `@fcb11c5:131–138`):
  - behavior in at least 30 of 36 frames;
  - L* = argmax Δ, accepted only if Δ ≥ 0.5 and R_c(L*) ≥ 0.7;
  - candidate heads with attention ≥ 0.1;
  - the shortest prefix of at most 3 heads with joint recovery ≥ 0.70 on D1 and ≥ 0.60 on D2;
  - then a read covector derived from the heads' weights.
- **Add the retrodiction qualification** from S2.
- **Say that the 70M battery tests 101's residual read coordinate (C004's variable), not head patching** (`@fcb11c5:209–210`).
- **Name the failed components with all their counts.**
  - `PROJECTION_SUFFICIENCY_NOT_SUPPORTED`: DX 14, MD 10, GRAD 0 frames of 36, against 27.
  - `FRAMES_NOT_WITHIN_SPREAD`: the per-frame predictions held for NEC-READ 30, NEC-DX 33, NEC-MD 34 and SUF-MD 27, and failed for SUF-READ 23, SUF-DX 25 and both GRAD arms (0 and 18) (`@fcb11c5:38–41`).
  - These two are qualifier components, not "secondary families".
- **After "serial chain", add** 103's disclaimer: "no claim is made that the heads compose serially: every head reads the cue directly into the target, and joint patching does not test dependence between heads" (103 design `@56ae875:35–38`).

**S7. §6 (103).**
- **Give MD-2's exact rules** (103 design `@56ae875:123–153`):
  - stages are the layers with Δ ≥ 0.05;
  - candidate heads need attention ≥ 0.1 and are ranked by D1 singleton;
  - heads are added while the summed singleton is below 0.5·Δ, at most 3 per stage, each with a positive singleton;
  - caps of 6 stages and 8 heads;
  - the first j with joint recovery ≥ 0.70 on D1, then a second pass if none reaches it;
  - replication ≥ 0.60 on D2.
- **Add how the rules were set:** the floor was chosen on spent 70M/160M data (`:130–131`), and the rules were the assistant's choice under the author's delegation (`:421–425`).
- **Fix the trace at line 171.** It cites 16–24, which do not hold the rules.
- **Add the missing facts.**
  - D was 102's discovery set, spent for 70M and 160M (final report `@56ae875:95`).
  - Eight of the ten robustness cells give T (`:52–53`).
  - H4's minimum was 0.611, below the predicted 0.75 (`:87–88`).
  - C₃'s verbs differ from D's (`:135–136`).
- **Label "the confirmation's adversarial review" as an AI integrity review.**

**S8. §7 (104).** Add the following (104 `@999c84f`):
- N-BEST was chosen on D1 (`:193–194`).
- Specificity was tested only against heads, not against MLPs or the residual stream (`:48–49, 216–221`).
- N-ALL's prediction missed its 2× bound, with no force (`:142–146`).
- "MD-2's stage logic and stopping rule are untested by 104" (`:213`).
- About 21 % of the shift survives blocking T (`:214–215`).

**S9. §8 (105).**
- **After the `X_READ_TRANSFERS` sentence, add:** "It rests on CARRIES and one weak null (three late heads, median 0.134); T₄₁₀ was not tested against N-ALL or N-CUE on C₂, and p = 2⁻³⁶ reflects how weak the null is" (`@ad5e7b1:194–198`).
- **Add:** "CORE_SAME is close to implied by the singleton ranking; the other eight robustness cells give T₂ itself" (`:183–184, 83–84`; discovery review `@1a9a11a:51`).
- **Line 263: say why L07.H13 entered.** L7's three cue-attending candidates were all taken, which is the rule's maximum (`discovery-105.json` stages[1]; 103 design `@56ae875:135–136`).
- **Lines 289–290: give the exact labels.** They are `T160_READ_SET_SPECIFIC` and `T70_READ_SET_SPECIFIC`, with 160M's heads each `NEEDED` (36, 36 and 27 wins). Add: "their nulls and selection sets come from template-1 tables, so their specificity on C₂ is measured against template-1 competitors, and no positive-control suffix applies" (`@ad5e7b1:126–130`).
- **Line 285:** "adds nothing" should read "adds nothing measurable".
- **Lines 241–243: use the final report's account of the human check** (`@ad5e7b1:6–8`). The author chose the recommended option twice: flag exactly the 19 AI-flagged rows, then keep 15 alternates and decline 446.
- **Line 248:** "36 new 410M runs" should read "36 410M runs repeating archived ones on spent D" (reproduce review `@2ef0768:43–47, 58`).
- **Add the cue shifts:** −3 in 2 pairs, −2 in 4, −1 in 16, 0 in 11, +1 in 1, +2 in 1 (`@ad5e7b1:155–158`).
- **Add the H1–H5 outcomes:** H3's median was 0.821 against about 0.85, and H5's medians were above the predicted 0.85 (`:160–174`).
- **Add:** "D₂'s cue–adjective bigrams are C₃'s, which 410M ran in 103's confirmation" (freeze review `@d073751:54`).

**S10. §9.**
- **Separate the two kinds of intervention:** 101–102 edit the decoded residual coordinate at p_c, within 101's scope; 103–105 patch head outputs at p_t.
- **Under Prediction,** add that the rediscovery is close to implied by the ranking.
- **Under Localization,** give the numbers per frame:
  - C₄: 0.858 for T against 0.851 for all heads of its layers;
  - C₂: 0.822 against 0.819 (`report.md@ad5e7b1:66–67, 93`);
  - all 381 other heads together: 0.225 on C₄ and 0.277 on C₂.

**S11. §10.**
- "about a fifth" should read "about 21 % on C₄ and about 27 % on C₂" (confirm review `@24b0b46:78`). The same correction applies at line 359.
- "one informative null" should read "CARRIES and one weak null".
- "the read was not compared with random sets there" should read "T₄₁₀ was not compared with random or cue-attending sets there (T₂, within 0.0032 of it in every frame, was)".
- Split "The specificity test against nearby sets is weak": the disjoint N-BEST is weak, and nearby sets that share T's heads gave a mixed answer.
- **Add these limits:**
  - `w_c` was estimated in-sample from the same pair it edits;
  - the template, cue pair and nouns were selected on 70M (102 design `@fcb11c5:96–97`);
  - MD-2 is "not blind in authorship" (103 design `@56ae875:271–274`);
  - the half-coverage rule can leave part of a drop behind (`:411–413`);
  - the verbs differ between D and C₃/C₄;
  - specificity was tested against heads only;
  - joint patching is not monotone;
  - `rec` exceeds 1 in a few frames;
  - the human checks adopted the AI flags.

**S12. §11, related work.**
- **The closest neighbors are missing, although they are in the verified review.**
  - Tigges et al. 2024: circuits across training and scale in Pythia (review lines 534–536).
  - Bayat Makou et al. 2026: interchangeable circuits in Pythia 70M–1.4B, including agreement (529–533 and 220–221).
  - Dong 2026: a constant frozen on five Pythia models predicted held-out models inside a preregistered band (1066–1077).
  - Merullo et al. 2024, Nainani et al. 2024, Lieberum et al. 2023 and Trott 2025 (769–776, 1234–1240).
- **The "not aware of" sentence** may stay only after a new, protocol-first search aimed at this paper's contribution: cross-model and cross-scale transfer of localizations, previous-token heads, and evaluation on held-out models.
- **"In these works discovery and evaluation happen within one task distribution" overgeneralizes.** Wang et al. tested a prediction on a new input class (review 621), and circuit tracing used features from other prompts (659–660). Restrict the sentence to the automated-discovery methods.
- **Shi et al.:** "pass some and fail others" should read "the indirect-object and greater-than circuits pass none of the idealized tests, while all four beat random circuits on the graded tests" (675–679).
- **"share their caveat":** the review gives no such caveat to Shi et al. Replace with "and, like them, cannot show that a set is the model's unique mechanism".
- **Missing points in two summaries:**
  - Hanna et al.: judge circuits by faithfulness, not overlap (637–638);
  - Finlayson et al.: head results inconsistent under number swaps (418).
- **"which read each work's text":** the review read Goldowsky-Dill, Syed and Hanna as abstracts only.

**S13. Conclusion.**
- "kept their role" should read "kept most of their measured share of the effect (less for 410M)".
- "frames no model had seen" should read "frames no model had run".
- Complete the failures list:
  - 102's per-frame transfer predictions and projection sufficiency (PT, PS);
  - 103's forced control;
  - H4's minimum;
  - 104's L07.H10 `NOT_SHOWN_NEEDED`;
  - 105's weaker label, inert head, smaller effect and failed per-frame expectation.

**S14. Traces.** Use full `path@commit:lines` everywhere and drop the abbreviations and section names. Do not start a line with a comment. Quote with “…” plus a citation. Trace §2, §3, §4's first paragraph and §5's rule. Make the draft pass the checker under a pin at or after `ad5e7b1`.

## NOTE

- **N1.** Spearman 0.59 and 0.85 should keep the record's precision, 0.594 and 0.849.
- **N2.** The 105 design says "80 exposed nouns" (`@522a487:55, 209`). The code scores 79 (`read_intervention.py`: `n_scored_nouns=79`). Reconcile in §2.
- **N3.** The README lists a `reviews.md` that does not exist yet.
- **N4.** Friedman et al. 2024 has no PMLR volume or pages, unlike the other ICML entries; verify them. Cite the first paper (anonymized for TMLR's double-blind review).
- **N5.** "Coordinated noun-number agreement" does not describe template 2, which has no coordination; define the term or rename it.
- **N6.** In the §8 heading, H3 belongs to Q4, not Q5.
- **N7.** Worth adding (design `@522a487:638–639`): "about 100 heads in 410M attend at least 0.1 to the cue, so CORE_SAME is not forced by previous-token attention".
- **N8.** Keep 101's stratum failure (no force): `many` would read DIRECTION_NOT_ESTABLISHED under the primary rules (closure `@a9b6b33:54–57`).
- **N9.** Report that the AI integrity reviews themselves needed errata (103, 104 and 105).
- **N10.** §1: "We answer it in five experiments" is not accurate. 101 answers a different question; the discovery question is answered by 102–105.

## Prioritized list for v1

1. Apply B1–B7, which are needed before committing as v0.
2. Add a Methods section:
   - MD-1's and MD-2's exact rules, as pseudo-code with thresholds, saying who set each rule and on which data;
   - the measure;
   - the statistics, experiment by experiment;
   - the definition of "read";
   - a data-set table (D, C, C₃, C₄, D₂, C₂: size, freshness, pairing, human check).
3. Add one table of every label, member and selection outcome, and every no-force prediction against its measurement, for 101–105, with every miss and failure kept.
4. Add Appendix B (deviations, lapses and errata to AI reviews), from B5.
5. Restructure: move 101 and 102's 70M battery into a short "70M read coordinate" background on residual edits, kept apart from the head-patching results of 103–105, and rework §9 to match.
6. Add figures:
   - a protocol and data timeline;
   - R_c(l) profiles and stages for 70M, 160M and 410M on D, and for 410M on D₂;
   - per-frame `rec` of T against its nulls on C₃, C₄ and C₂;
   - a scatter of the paired C₂ and C₄ recoveries.
7. Related work: run the targeted search and engage the works in S12; keep "we are not aware of" only if it survives.
8. Consolidate the limitations (S11), the title, the abstract and the contributions (S1–S3, S13).
9. Make the traces pass the mechanical check (S14).
10. Audit the AI-use statement as was done for the first paper, including the reviewer role for 101 and whether ChatGPT held it.
11. Obtain a human expert review before presenting the paper, and anonymize the manuscript for TMLR.

## Review of draft v1 (`83606bc`, 2026-10-21): READY WITH CHANGES

Applied in the commit that follows `83606bc`: B1, B2, S1–S4 and the NOTEs N1–N6 and N8–N13. N7 was applied in part: the
three quotes now carry their citations directly after them, and the straight quotes and the checker's reading of Table 1
as an overview table remain for a later pass. The figure data were unchanged by the fixes: `figure-data.json` was
rebuilt byte for byte. The figures were redrawn with the corrected titles and the drawing details. Line numbers refer to
v1 at `83606bc`.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** I reviewed `research/paper-ii/draft-v1-2026-10-21.md`, `figures/` and `reviews.md` at `83606bc` on `c004-exp102-design`. I checked them against:
- the ten source records named in `figures/README.md`;
- the five final reports and 105's `report.md`;
- the designs and the integrity reviews that the draft cites.

How I worked:
- I loaded no model and used `--no-optional-locks` for every git call.
- I wrote nothing in the repository; the working tree is still clean.
- All scratch work is in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/`. It holds my own extractor (`audit.py`), scratch copies of both figure scripts, and the project checker re-pinned at `83606bc`.

## Verdict: READY WITH CHANGES

v1 stands once B1 and B2 are fixed; S1–S4 should go in the same pass. Every fix is a text or caption change, and none needs new analysis.

- **Figures.** All 780 plotted values equal the committed records exactly. I located each head set by its head list, not by the locks' names.
  - `figure_data.py`, re-run in scratch, reproduces `figure-data.json` byte for byte.
  - `make_figures.py`, re-run in scratch, reproduces all four PNGs pixel for pixel. The SVGs differ only in their timestamps and random marker ids.
  - No value falls outside the axis limits.
  - No panel needs a computation the records lack. No panel is rejected.
- **Joins.** Each model has 35 pairs, built from `frames-105.json` `paired` → `confirmation-104.json` `number`.
  - In every pair the adjective token ids and the cue ids are equal.
  - The pair set, and every value to 3 decimals, equal `report.md`'s per-pair tables.
  - C₂ 374 and C₄ 198 are the unpaired frames.
- **Printed numbers.**
  - 0.850, 0.858 and 0.822 equal `carries.median_rec`.
  - F3's eight medians equal the records' `medians` blocks.
  - −0.051, +0.035 and +0.035, and 26, 7 and 8 of 35, equal `report.md` and the 105 final report.
- **v0's fixes.** B1–B7 are correctly applied. I checked each against its record: 105's stages and deltas, 103's five stages, frames 401 and 101, the 35/36 pairing, the cue shifts, the prepositions, the human-check method fields, 101 design §14 and the Appendix B lines.
- **SHOULD spot-checks.** S2, S5, S6, S7, S9 and S11 match their records, with one nit (N12).

## BLOCKER

**B1. Table 1 leaves out misses that the records state.** This matters because the table is presented as having "the misses kept".
- **What the records say:**
  - 104's final report (`@999c84f:142–152`) says the N-ALL 2× bound "is missed at the median frame in 70M, and in individual frames in every model (10, 10 and 21 of 36 frames)".
  - The same lines say N-CUE exceeds 2× in one 70M frame.
  - They say T − L07.H02 measured 0.535, "above the predicted range" of 0.48–0.50.
  - They say "All four N-BEST sets measured below their proxies".
  - v1's own §8 (lines 398–399) says T₂'s median of 0.821 was below the predicted 0.85, and that 160M's and 70M's medians were above it.
- **What Table 1 shows:**
  - The 104 160M and 104 70M rows show "—", though 70M is the model whose median frame missed.
  - The 104 410M row lists only the N-ALL miss.
  - The 105 410M C₂ row omits T₂'s median.
  - The 105 160M and 70M rows omit their medians.
- **Replace lines 107–109 with:**
  - `| 104 | 410M | C₄ | `READ_SET_SPECIFIC` | L07.H02 and L17.H04 `NEEDED`; L07.H10 `NOT_SHOWN_NEEDED`; B-DLA and B-TOP `NOT_BEATS` | N-ALL above its predicted 2× range in 10 of 36 frames; T − L07.H02 0.535, above the predicted 0.48–0.50; N-BEST below its proxies (all no force) |`
  - `| 104 | 160M | C₄ | `T160_READ_SET_SPECIFIC` | all three `NEEDED`; selection `COINCIDES` | N-ALL above its predicted 2× range in 10 of 36 frames (no force) |`
  - `| 104 | 70M | C₄ | `T70_READ_SET_SPECIFIC` | `NONE`; selection `COINCIDES` | N-ALL above its predicted 2× range at the median frame (2.3×) and in 21 of 36 frames; N-CUE above 2× in one frame (no force) |`
- **Replace the final cells of lines 111–113 with:**
  - 105 410M C₂: "a smaller effect (paired −0.051); T₂'s median 0.821 against the predicted ≈ 0.85; per-frame expectation failed (no force)"
  - 105 160M: "median 0.895 against the predicted ≈ 0.85; per-frame expectation failed (no force)"
  - 105 70M: "median 0.888 against the predicted ≈ 0.85 (no force)"
- **For consistency (optional).** The same rule would add 103's H3 and H4 medians, which also came out above their predictions (`@56ae875:86–88`). Either add them, or state in the caption that only shortfalls are listed.
- **Fix the traces:**
  - `@999c84f:29–37, 142–146` → `@999c84f:29–37, 137–152`
  - `@ad5e7b1:32–40, 52–62` → `@ad5e7b1:33–41, 52–62, 152–154, 160–174`. Line 41 holds 70M's label.

**B2. Figure 2 misstates the stages and hides the last-layer stage of each model.**
- **What the records say:**
  - `md2-record.json@c49984d` gives 70M two stages: L3 (Δ 0.844) and L5 (Δ 0.133, L05.H07).
  - 103 design `@56ae875:34` says: "70M has a second, small stage too (L5, Δ 0.133 …)".
  - `figure-data.json` itself carries `"stages": [3, 5]`.
- **Why the stages are hidden:** MD-2 sets R_c(n_layers) := 0 (103 design `@56ae875:126`; 102 design `@fcb11c5:134`). The curves end at the last layer, so each last-layer drop is never drawn. That hides 160M's L11 stage (0.148), which holds T₁₆₀'s L11.H00, although §5 lists it.
- **Replace the caption at lines 263–266 with:** "**Figure 2. Where the cue position stops carrying the effect.** The cue-position profile R_c(l): the median share of the one→two shift recovered by patching the residual entering layer l at the cue position, on the discovery frames. Each curve ends at the model's last layer; MD-2 defines R_c(n_layers) := 0, so each last layer's drop is a stage the curves do not draw (410M L23, 0.060 on both templates; 160M L11, 0.148; 70M L5, 0.133). Left: 410M on D (template 1, 103) and on D₂ (template 2, 105), both with their two large drops at L7 and L17 (shaded) and smaller stages of 0.05–0.06 (L21–L23 on D; L15 and L23 on D₂). Right: 160M on D, with stages at L3, L7, L10 and L11 (MD-1 stopped), and 70M on D, with a large drop at L3 (0.844) and a small stage at L5 (0.133). Values from the committed discovery records (figures/README.md)."
- **Change the panel titles in `make_figures.py` `figure_3()`:**
  - `"410M: two drops, on both templates"` → `"410M: two large drops, on both templates"`
  - `"160M steps, 70M one drop (D)"` → `"160M: four stages; 70M: L3 and a small L5 (D)"`

## SHOULD

**S1. The Figure 1 caption and the figures README say "each set's preregistered comparator", which is not accurate.**
- 103's decisive family was R and B-1L. B-1L, the best single-layer triple, has median 0.475 and is not plotted.
- C₄ had three nulls; only N-BEST is plotted.
- **Replace the caption at lines 119–122 with:** "**Figure 1. The blind 410M read on three sets of fresh frames.** Per-frame `rec` of T₄₁₀ = {L07.H02, L07.H10, L17.H04} on C₃ (103) and C₄ (104), both template 1, and on C₂ (105), template 2, each beside one of its preregistered comparators: on C₃ the same-layer control R, which was one forced set (103's other decisive comparator, the best single-layer triple B-1L, median 0.475, is not shown); on C₄ and C₂ the best-ranked disjoint heads N-BEST (on C₄ the per-frame larger of two sets; on C₂ one set; C₄'s random and cue-attending nulls, medians 0.003 and 0.047, are not shown). Bars mark medians. Values from the committed confirmation records (figures/README.md)."
- **In the README's F1 row,** replace "with each set's preregistered comparator: … or the best-ranked disjoint heads N-BEST (104, 105)" with: "with one preregistered comparator per set: the forced same-layer control R (103; B-1L not shown) or the best-ranked disjoint heads N-BEST (104, 105; N-ALL and N-CUE not shown)".

**S2. The §8 trace at line 331 points to text that contradicts the sentence it supports.**
- Design `@522a487:52–53` holds the pre-check florist example, which the human check flagged.
- Design `@522a487:75` says C₂ "uses all 36 adjectives of 104's C₄".
- **Replace the trace with:** `<!-- (docs/superpowers/specs/2026-10-19-experiment-105-cross-template-read-design.md@522a487:45–48, 57–61, 69–71, 635–640) --><!-- (experiments/105-cross-template-read/evidence/freeze-2026-10-19/integrity-review.md@d073751:47–55) --><!-- (experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@ad5e7b1:29–31) -->`.
- **Put each example's citation directly after its quote:** `…lovely”<!-- (experiments/105-cross-template-read/frames-105.json@d073751:1) -->` and `…lovely”<!-- (experiments/103-multi-stage-read-discovery/confirmation-103.json@56ae875:1) -->`.

**S3. Contribution 2 (lines 77–78) claims more than the records support.**
- "in every fresh frame" is too broad. T₄₁₀ faced random and cue-attending nulls only on C₄. On C₃ its controls were R and B-1L; on C₂ only N-BEST (`@ad5e7b1:194–195`).
- **Replace with:** "As a set, the read beats random, cue-attending and best-ranked disjoint head sets in every frame of C₄".

**S4. The Conclusion (lines 516–519) drops the weak-null qualifier.** It also says "(less for 410M)" about heads that are 410M's.
- **Replace with:** "…and those heads kept most of that share when the sentence frame changed (a median 0.822 against 0.858; paired median −0.051): on a second frame they still carried most of the effect, beat the best-ranked disjoint heads (a weak null) in every frame, and the same two of them were each needed."

## NOTE

- **N1. The figure scripts' description of N-BEST is inaccurate.** The `figure_data.py` docstring and the README's "Note on F1" say a per-frame maximum is taken. The code takes no maximum; it reads the stored values. In 105 both rankings give one set.
  - **Replace with:** "N-BEST's per-frame values are read as the records store them: 104's `null_values.N-BEST` is the per-frame larger of its two best-ranked sets; in 105 both of D₂'s rankings give one set, {L22.H11, L23.H11, L23.H13} (`x.n_best`)."
- **N2. The README's list of printed medians is incomplete.** Append: "; and F3's 0.86/0.82, 0.53/0.53, 0.76/0.69 and 0.34/0.32 (C₄/C₂), equal to the `medians` blocks of 104's and 105's `confirm-result.json`."
- **N3. The script names are crossed.** In `figure_data.py`, the variable `f2` holds F4's data and `f4` holds F3's. In `make_figures.py`, `figure_2()` draws F4, `figure_3()` draws F2 and `figure_4()` draws F3. Rename them to match.
- **N4. Two drawing details.**
  - F1: C₃'s 36 R diamonds, all within ±0.006 of 0, are hidden under the median bar. Draw the bar below the points (a lower zorder).
  - F4 prints "-0.051" with a hyphen. Use "−".
- **N5. Table 1 details.**
  - 101: "head-only share about 0.89" → "head-only shares 0.894 (installation) and 0.882 (removal)".
  - 103 160M and 70M: add "B-DLA and B-TOP `COINCIDES` (no force)", matching the 104–105 rows.
- **N6. The §9 Localization trace is incomplete.** Add `experiments/104-read-specificity-controls/evidence/final-report-2026-10-19.md@999c84f:124–127` and `report.md@ad5e7b1:99`. Line 99 is X:U-OUT, 381 heads, 0.277; line 92's 0.277 is T₂'s U-OUT over 380 heads.
- **N7. The project checker reports 34 failures on v1.** I re-pinned a scratch copy at `83606bc`. All 68 citation groups and 25 labels resolve. The failures:
  - 20 arise because Table 1 is parsed as an overview table, whose labels the checker expects in the experiments' READMEs.
  - 11 are straight-quoted strings.
  - 3 are quotes without a citation directly after them: the two example frames, and “partly predictable from C₄”, whose citation follows the sentence.
- **N8. The header overstates what v1 adds.**
  - Lines 3–5 → "It is [draft v0](…) with item 3 of v0's review's v1 list (Table 1) and three of item 6's four figures plus a figure of the members, all drawn only from committed records; the protocol and data timeline and the rest of that list are still to do."
  - Lines 10–11 → "v0's AI review and its list for v1 are in reviews.md; v1's own AI review is pending."
- **N9.** The body text never cites Table 1 or Figures 1–4. Add in-text references.
- **N10. The AI-use statement does not cover the figures.** Change "drafted the reports and this manuscript" to "drafted the reports and this manuscript, and wrote and ran the scripts that draw its figures from the committed records".
- **N11. §2 says the models "run deterministically".** The records show `deterministic_algorithms: false`; the bit-for-bit reproduction gates are what establish reproducibility. Replace with "run on CPU in float32 with four threads; reruns reproduced archived values bit for bit (the reproduction gates)", traced to the 102 design `@fcb11c5:87–89`.
- **N12. One detail of MD-2's rule is missing (line 247).** Change "fills each stage to its top 3 candidates" to "fills each stage to its top 3 candidates with a positive single-head recovery" (`@56ae875:144–146`).
- **N13. "The Heads That Carry" in the title suggests a complete set.** The read is "neither complete nor unique" (`@999c84f:214–215`). Consider "Finding, Blind, Heads That Carry Most of a Number Cue's Effect: …".

## Figure-data audit

| panel | status | evidence |
|---|---|---|
| F1 (C₃, C₄, C₂) | VERIFIED | All 216 values match the records. **C₃:** 103 `per_frame.T.rec`, and `random_rec`, which equals R0…R9 (the ten sets are identical). **C₄:** 104 `per_set.S0.rec`, and `null_values.N-BEST`, which I recomputed as the per-frame maximum of S151 and S152 (it matches). **C₂:** 105 `per_set.S154.rec`, and `x.n_best`, which equals S170. Printed medians equal `carries.median_rec`. Caption: S1. |
| F2 left (410M on D and D₂) | VERIFIED | 48 values equal `md2.profiles.r_c` in `discovery-410m.json@759d4ef` and `discovery-105.json@1a9a11a`. The shading at L7 and L17 matches T's stage layers in both records. Caption: B2. |
| F2 right (160M and 70M on D) | VERIFIED (data) | 18 values equal `md2-record.json@c49984d` `models.{p160,p70}.profiles.r_c`. The record's stages are [3, 7, 11, 10] and [3, 5], which the caption and title contradict (B2). |
| F3 (members) | VERIFIED | 288 values match. Sets located by their heads: 104 S0, S153, S154, S155; 105 S154, S171, S161, S172. The eight printed medians equal the `medians` blocks. Removing L07.H10 lowers `rec` in 36 of 36 frames on both C₄ and C₂, so the caption holds. |
| F4 410M | VERIFIED | 35 pairs joined by `paired` → `number`. Adjective and cue ids are equal in each pair, and every value equals `report.md`'s per-pair table to 3 decimals. Median difference −0.0511; lower in 26 of 35. |
| F4 160M | VERIFIED | Same join and checks. Median difference +0.0347; lower in 7 of 35. |
| F4 70M | VERIFIED | Same join and checks. Median difference +0.0350; lower in 8 of 35. |

## Review of draft v2 (`3863fa9`, 2026-10-21): READY WITH CHANGES

Applied in the commit that follows `418f676`: B1, B2, S1–S5 and the NOTEs N1–N6. N2's further uses of D went into a
sentence below Table 2 rather than into the "used in" cell, and its suggested "models run" column was not added. N3's
limitation in §10 names the discoveries of 102 and 103, which ran on D; 105's discovery ran on D₂, which the human check
covered. N7, the straight quotes, is left for the checker pass of v3. Line numbers refer to v2 at `3863fa9`.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** I reviewed `research/paper-ii/draft-v2-2026-10-21.md` at `3863fa9` on branch `c004-exp102-design`.

What I read:
- **The diffs.** I read v1 (`b09e841`) → v2 and v2's two commits (`e041ef7` → `3863fa9`). Only the header (lines 3–13) and §2's insertion (lines 157–194) changed.
- **Table 2, against the designs:** 102 §3.3, §4, §8.6, §15 and §19 @`fcb11c5`; 103 §3, §4 and §6 @`56ae875`; 104 §3 @`999c84f`; 105 §1–§5 @`522a487`.
- **Table 2, against the frozen frame files:** 102's `confirmation-v1.json` and `evidence/freeze-2026-10-17/REVIEW.md` @`fcb11c5`; `confirmation-103.json` @`13252e5`; `confirmation-104.json` @`daebe73`; `frames-105.json` and its integrity review @`d073751`.
- **Table 2, against the four human-check JSONs** (@`fcb11c5`, `48c9593`, `591f194`, `09f9413`). I recounted every number from the JSON itself.
- **The pseudo-code, line by line,** against the frozen design text and the code that ran:
  - MD-1: `src/neural_decompiler/read_discovery.py` and `experiments/102-…/run.py` @`fcb11c5`;
  - MD-2: `src/neural_decompiler/read_chain.py` and `experiments/103-…/run.py` @`56ae875`, which 105 called unchanged through its adapter;
  - the stage records in 103's `discovery-410m.json` and 105's `discovery-105.json` (@`1a9a11a`).

How I worked:
- I recomputed the D1/D2 split of D and of D₂ from the frame ids with sha256.
- I ran the project checker from scratch copies re-pinned at `3863fa9` (on v2) and at `b09e841` (on v1).
- I loaded no model and wrote nothing in the repository; the working tree is clean.
- Every git call used `--no-optional-locks`. Scratch files are in `…/scratchpad/review-v2/`.
- HEAD moved to `418f676` during the review. That commit only adds `research/paper-ii/literature-review/protocol-2026-10-21.md`; the draft is unchanged.

Line numbers below are v2's at `3863fa9`.

## Verdict: READY WITH CHANGES

v2 stands once B1 and B2 are fixed, and S1–S5 should go in the same pass. Every fix is a change to text or traces; none needs new analysis.

- **Table 2.** Five of its six rows (D, C₃, C₄, D₂, C₂) match the records, with wording notes N2–N4. Row C's source is wrong: it gives the design's pre-check plan, not the set that was frozen.
- **The pseudo-code.** These all match the frozen designs and the code: thresholds, inequalities, halves, medians, R_c(L) := 0, and the six stop names it uses. But it is missing three things:
  - one of MD-1's four frozen stops (`NO_COMPACT_READ`);
  - two of MD-2's branches (`PROFILE_UNDEFINED`, and every stage skipped → `NO_STAGE`);
  - an unambiguous coverage rule: as written, one reading of it changes 103's result.
- **No regression.** Outside the header and §2's insertion, v2 is v1 byte for byte. The checker reports the same 31 failures as on v1, and all 10 new citation groups resolve.

## BLOCKER

**B1. Table 2's row C (line 164) describes a set that was never frozen.**
- **The draft says:** source = "101's unused candidates 37–60 and the first 12 eligible new candidates".
- **The record says:** the frozen C is `selected` = 38, 40, 42, 45–47, 51, 52, 54, 56, 57, 59–72, 75–79, 90, 91, 94, 97–99 (`experiments/102-blind-read-discovery-transfer/confirmation-v1.json@fcb11c5:1`). The freeze review agrees: "exactly the first 36 kept candidates in order" (`evidence/freeze-2026-10-17/REVIEW.md@fcb11c5:10–12`).
  - So C is 13 of 37–60 plus 23 new candidates, not 24 plus 12.
  - The human check flagged 11 of 37–60 (37, 39, 41, 43, 44, 48, 49, 50, 53, 55, 58; `human-linguistic-check.json@fcb11c5`).
  - §15's replacement rule then filled those slots with the next kept new candidates (102 design `@fcb11c5:606–610`).
  - The cell copies the design's pre-check plan instead: `@fcb11c5:104` ("after the human linguistic check of §15") and `@fcb11c5:604` ("so C would take 61–72; the freeze re-checks and decides").
  - Commit `3863fa9` made D, C₃ and C₄ "exact from the designs" but left C unchanged. A design is not the record of what was frozen.
- **Fix:**
  - Source cell → "13 of 101's unused candidates 37–60 (its 11 flagged ones dropped) and the first 23 kept candidates written for 102 (61–72, 75–79, 90, 91, 94, 97–99)".
  - In line 170's trace group, change the 102 design range `99–108` to `99–108, 604–610`.
  - Add `<!-- (experiments/102-blind-read-discovery-transfer/confirmation-v1.json@fcb11c5:1) --><!-- (experiments/102-blind-read-discovery-transfer/evidence/freeze-2026-10-17/REVIEW.md@fcb11c5:10–12) -->`.

**B2. The MD-1 pseudo-code leaves out MD-1's frozen stop `NO_COMPACT_READ` (line 184).**
- **The draft says:** "T := the shortest prefix (≤ 3 heads) with joint rec ≥ 0.70 on D1", with no else-branch. MD-1 thus shows three stops, and `NO_COMPACT_READ` appears only under MD-2 (line 192).
- **The record says:**
  - Step (d) stops with "`NO_COMPACT_READ` (no candidate, or no prefix reaches 0.70)" (102 design `@fcb11c5:136`).
  - It is one of 102's preregistered verdicts: `MD1_DISCOVERY_STOPPED_<NOT_CONCENTRATED | NO_COMPACT_READ | NOT_REPLICATED>` (`@fcb11c5:409`).
  - The code has four stops (`read_discovery.py@fcb11c5:49–53`). It returns `NO_COMPACT_READ` both when L* has no candidate and when no prefix reaches 0.70 (`@fcb11c5:229–234`).
  - Someone re-implementing from line 184 has no rule for either case.
- **Fix:**
  - Line 184 → `T := the shortest prefix (at most 3 heads, or all candidates if fewer) with joint rec ≥ 0.70 on D1   (no candidate, or none reaches it: stop NO_COMPACT_READ)`.
  - In §5's prose (line 264), after "reaches 0.70 on D1", add "(otherwise MD-1 stops, `NO_COMPACT_READ`)".

## SHOULD

**S1. MD-2's stop set is incomplete too (lines 178, 187–189).**
- **The draft:** says nothing about an undefined profile. "(a stage without one is skipped)" does not say what happens when every stage is skipped.
- **The record:**
  - "An undefined profile stops `PROFILE_UNDEFINED`" (103 design `@56ae875:128`; `read_chain.py@56ae875:35, 165–166`). 105's design lists it among the possible stops (`@522a487:95`).
  - "If every stage is skipped, stop `NO_STAGE`" (`@56ae875:137–138`). The code returns NO_STAGE whenever the path of non-skipped stages is empty (`read_chain.py@56ae875:167–169`). The pseudo-code as written would carry on to NO_COMPACT_READ instead.
  - In MD-1's code, an undefined profile counts as "not concentrated" (`read_discovery.py@fcb11c5:133–138`). That rule is in the code only, not in the design.
- **Fix:**
  - Append to line 178: `(an undefined median: MD-1 not concentrated; MD-2 stop PROFILE_UNDEFINED)`.
  - Append to line 189: `(a stage with no candidate of s > 0 is skipped; every stage skipped: stop NO_STAGE)`.

**S2. The coverage rule (line 188) has two readings, and they give different results on 103's data.**
- **The draft says:** "add its heads with att ≥ 0.1, ranked by s, while their summed s < 0.5·Δ_l, at most 3, each with s > 0".
- **The code:** always takes the top candidate if its s > 0. It then adds each next candidate while the summed s of the heads *already taken* is below 0.5·Δ_l (`read_chain.py@56ae875:87–99`: `heads, total = [ranked[0]], top`; break when `total >= coverage * delta`).
- **The other reading:** the sum including the candidate must stay below 0.5·Δ_l. With the record's numbers (`experiments/103-…/discovery-410m.json@56ae875`, `md2.stages`), that reading would give a different read:
  - L17.H04 would not enter: s 0.4890 against 0.5·Δ₁₇ = 0.2064.
  - L07.H10 would not enter either: 0.1396 + 0.0092 = 0.1489 against 0.5·Δ₇ = 0.1417.
- §6's account (line 305) settles the question only for a reader who reads both places.
- **Fix:** lines 188–189 → `for each stage l: candidates := its heads with att ≥ 0.1, ranked by s; take the top one if s > 0 (else skip the stage); then add the next while the summed s of those taken is < 0.5·Δ_l and its own s > 0, at most 3 in all`.

**S3. Line 151 now contradicts the new sentence at lines 172–173.**
- **The draft says:**
  - line 151: "A weak frame takes the worst value (−∞) in every median and counts as a loss in every comparison";
  - lines 172–173: in MD-1 and MD-2, "every quantity is a median over non-weak frames".
- **The record:**
  - The −∞ rule belongs to the confirmations: 103 design `@56ae875:284–285` (§6), 104 `@999c84f:187`, 105 `@522a487:434`.
  - Discovery medians are taken over the non-weak frames: 102 design `@fcb11c5:126–127`; `read_discovery.py@fcb11c5:115–118`; 103 `run.py@56ae875:955–966, 1061–1064`.
  - So line 173 is right, and line 151 claims too wide a scope.
- **Fix:** line 151 → "In the confirmations (103–105), a weak frame takes the worst value (−∞) in every median and counts as a loss in every comparison; the discovery procedures take their medians over the non-weak frames (below)."

**S4. Two of Table 2's human-check cells have no supporting trace (line 170).**
- **Row C, "60 candidates; the 17 AI-flagged rows flagged".** None of the cited lines holds this; the 102 design lines 99–108 are the data table. Add `<!-- (experiments/102-blind-read-discovery-transfer/human-linguistic-check.json@fcb11c5:326) -->`. That line is the method field: "The user read the 60 candidates … 'I uphold all 17 ⚑ flags'".
- **Rows D₂ and C₂, "84 candidates and 16 alternates; 19 flagged, 1 alternate declined".** The cited freeze-review lines 44–58 hold the composition and the pairing, but not these counts. "84 rows + 16 alternates" is at line 73, and the 19 flags and the decline of 446 are not in that file. Add `<!-- (experiments/105-cross-template-read/human-linguistic-check.json@09f9413:7) --><!-- (experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@ad5e7b1:6–8) -->`.

**S5. The header (lines 3–7 and 12–13) leaves items off the to-do list and speaks too early about the reviews.**
- **Missing from the to-do list:**
  - the rest of item 2 of v0's v1 list (`reviews.md@3863fa9:272–277`): who set each rule and on which data, beside the pseudo-code; and the statistics experiment by experiment, since §2 gives only 103–105's;
  - the anonymization for TMLR, which is part of item 11 (`:290`).
- **Not stated:** whether item 8 (`:287`) is done.
- **Not yet true:** "The AI reviews of v0 …, v1 and v2 are in reviews.md". At `3863fa9`, reviews.md holds only v0's and v1's.
- **Fix:**
  - Lines 5–7 → "Still to do from that list: who set each rule and on which data, beside the pseudo-code, and 101's and 102's statistics (the rest of item 2); the protocol and data timeline figure; the restructuring of 101 and 102's 70M battery as background; the targeted literature search; the checker pass; the audit of the AI-use statement; and a human expert review and the anonymization for TMLR."
  - State item 8's status.
  - Commit this review together with v2's fixes, or write "v2's is pending" until it is committed.

## NOTE

**N1. Details a re-implementer needs (lines 176–192).**
- **Line 176:** D1 is the first 18 frames in sha256("102|split|" + frame id) order (102 design `@fcb11c5:109–110`; `read_discovery.py@fcb11c5:46, 91–98`). I reproduced this split for D and for D₂.
- **Line 180:** att(h) is, per frame, the mean of the `one` and `two` runs' attention from p_t to p_c, then the median over D1 (`@fcb11c5:136`; 102 `run.py@fcb11c5:1263–1272`; 103 `run.py@56ae875:956–965`). R_c is computed on all of D.
- **Lines 182, 183, 187 (ties):** L* and the stage order go to the lower layer; rankings break ties in canonical head order (`@fcb11c5:135–136`; `@56ae875:130, 134`).
- **Line 190:** should read "the first j non-skipped stages; a stage that would take the union past 8 heads ends the path" (`@56ae875:142–143`; `read_chain.py@56ae875:113–125`).
- **Line 192:** should read "its top 3 candidates (att ≥ 0.1) with s > 0, whatever the coverage" (`@56ae875:147–149`).
- **Notation:** `L` here is the number of layers, but §5 (lines 260–261) uses `L` for a single layer. Say so.
- **Line 173:** "every quantity is a median" also covers the behavior check, which is a count. "Every statistic" would be exact.

**N2. Row D (line 163).**
- "spent on 70M; never run on 160M (102) or 410M (103)" reads as if D was never run on 160M. By 103 it had been: "D is spent for 70M and 160M" (`@56ae875:64`). Suggest "spent on 70M, and on 160M from 102 on; never run on 410M before 103".
- "used in" leaves out three uses of D:
  - 102's calibration on D (`@fcb11c5:103`);
  - 105's reproduction gate on spent D;
  - the D1 tables that chose N-BEST, B-DLA and B-TOP in 104 and 105.
- A "models run" column would also help: C ran on 70M only, and D₂ on 410M only.

**N3. "none recorded in 102–103" is narrower than it needs to be.** I found no human linguistic check recorded before 102 anywhere: no match in `experiments/0*`, the 2026-09 specs or `research/paper`. Write "none recorded". Consider adding to §10 that both blind discoveries ran on frames no human checked.

**N4. "never run" for D₂ and C₂ (lines 167–168) is true of the sentences only.** Their cue–adjective bigrams ran as C₃'s and C₄'s (105 design `@522a487:81–82`). Line 379 says this for D₂ only. Suggest "never run (its cue–adjective bigrams ran as C₃'s / C₄'s)".

**N5. Trace precision.**
- The 103 and 104 human-check JSONs have 528 and 262 lines, so `:1` points at a lone `{`. Use `@48c9593:7` and `@591f194:7, 254–261`.
- D's "never run on 410M" is at 103 design `@56ae875:63–65`, just outside the cited 66–74. Use `63–74`.
- The pseudo-code's split rule is at 102 design `@fcb11c5:109–110`, outside the cited 116–138.

**N6. The README.** `research/paper-ii/README.md@3863fa9` does not list v2.

**N7. The checker.**
- Re-pinned at `3863fa9`, on v2: 3 quotes, 84 citation groups, 5 hashes and 25 labels, with 31 failures.
- Re-pinned at `b09e841`, on v1: 74 citation groups and the same 31 failures, identical line for line. These are 11 straight-quoted strings and 20 Table 1 rows checked as overview rows against the experiments' READMEs.
- All 10 new citation groups parse, and every cited line exists.
- The stop labels sit inside the fenced block, so the checker does not check them. All six do occur in the committed code and designs.

## Checks that passed

- **Diff.**
  - `b09e841` → `3863fa9` changes only lines 3–13 and inserts lines 157–194.
  - `e041ef7` → `3863fa9` changes only rows D, C₃ and C₄ and the trace group.
  - The figures, reviews.md and the README are unchanged.
- **Table 2, recounted from the frozen files and the JSONs:**
  - every set holds 36 frames;
  - C₃ = 101, 105 and 110 plus 33 frames within 114–185; the file is identical at `13252e5` and `56ae875` (sha256 84f9908d…);
  - 103's check: 84 rows (7 reserve, 77 new); 45 flagged, which are exactly the 45 AI-flagged rows; 39 kept; four answers (method field);
  - C₄ = 186 and 187 plus 34 frames within 190–229;
  - 104's check: 46 rows; 7 flagged, exactly the 7 AI-flagged; spare 188 withdrawn;
  - D₂ = 30 paired rows plus 6 alternates;
  - C₂ = 26 paired rows, 9 alternates and spare 374;
  - pairing: the adjective tokens are equal in 36 of 36 pairs (D₂–C₃, 36 distinct partners) and 35 of 36 (C₂–C₄);
  - 105's check: 84 rows and 19 flags; 16 alternates, of which 15 were kept and 446 declined;
  - 102's check: 60 rows; 17 flagged, exactly the 17 AI-flagged;
  - D's source;
  - "never run" for C, C₃, C₄, D₂ and C₂.
- **The pseudo-code, against design and code:**
  - thresholds: 30 of 36, −1 nat, 0.5, 0.7, 0.1, 0.70, 0.60, at most 3 heads, 0.05, 0.5·Δ, 3 per stage, 6 stages, 8 heads;
  - inequalities: ≥ for att, Δ and joint recovery; strict < for coverage; strict > 0 for s;
  - R_c(L) := 0 in both procedures;
  - the profile on all of D; att and s on D1; j* on D1; replication on D2;
  - medians over the non-weak frames throughout discovery;
  - the second pass runs only when the first finds no j*, and a first-pass j* that fails D2 stops `NOT_REPLICATED` at once;
  - all six stop names used are the frozen ones;
  - D₂ uses the same `md1.split_d` (105 design `@522a487:264–265`; recomputed).
- **Hidden traces.** Each new group supports its sentence, apart from the gaps in B1, S4 and N5: the two 102 design ranges, 103 design 66–74 and 91–105, 104 design 111–137, the two one-line confirmation JSONs, and freeze review 44–58 for D₂'s and C₂'s composition and pairing.
- **The rest of the draft.** I found no new overstatement or conflation. These agree with Table 2 and the pseudo-code, apart from what B2 and S1–S3 list:
  - §5's and §6's prose rules;
  - §6's L07.H10 account (coverage 0.4926);
  - §8's L07.H13 account (0.3741, 0.4115, 0.4121, as in `discovery-105.json@1a9a11a`);
  - §10's pairing statements.

## Review of draft v3 (uncommitted, at `58b3417`, 2026-10-21): READY WITH CHANGES

Applied before v3's first commit: B1, S1–S7 and the NOTEs N1–N12, N14 and N15.
- **S1:** 101's and 102's stage-1 runs were added to Figure 2 as their own events (open stars), each checked against its
  run record, so the figure has 30 events; 101's report-phase read of 70M's weights was added to what is not drawn.
- **S4:** both pending markers were added.
- **S5:** the limitation was reworded to the protocol's form, without the new citation.
- **N10:** the sentence now says "used as controls".
- **N11:** Lieberum et al. (2023) is now cited, as the 55th reference, from the search's screened entry, which was read
  from the abstract, and from its arXiv record.
- **N13:** the README no longer lists `tmlr-build/`, which will be committed with its own review.

In addition, the Xu 2026a and 2026b labels were swapped in the draft, so that they match the labels BibTeX assigns by
title in the build. Line numbers below refer to the working-tree v3 that the review read.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** I reviewed the uncommitted `research/paper-ii/draft-v3-2026-10-21.md` (868 lines, sha256 `1fc88d6d40fa…`) on branch `c004-exp102-design` at HEAD `58b3417`, which did not move during the review. The review also covered:
- the uncommitted figure files and scripts, `checks/check_paper_ii.py`, and the two READMEs;
- the full diff from v2 at `b7a5ebc`, the review of v2 and v0's list for v1 in `reviews.md`;
- the AI-use audit at `091d537` (revision 3) in full, plus the headings and verdicts of its review file;
- the literature protocol at `418f676`, and the literature review and its verification at `58b3417`, both in full.

I checked every new or changed sentence and all 27 new hidden traces at their commits. For §3 and Appendix B I read the records that the audit's §6 item 6 cites:
- **101:** README, plan, closure, confirmation review and launcher run records.
- **102:** authorization, plan, the freeze, contract and calibration reviews, the retrodiction review, the final report and `30856c4`.
- **103:** `4177a69`, the freeze review and the final report.
- **104:** the final report.

I rebuilt the figures in a scratch tree and listed every evidence run record of 101–105 with its model loads. I ran the checker with `-B`. Nothing was written in the repository, every git call used `--no-optional-locks`, and no model was loaded. Scratch files are in `…/scratchpad/review-v3/`.

## Verdict: READY WITH CHANGES

Most of v3 matches its records:
- §4's statistics;
- §3's and Appendix B's review exceptions;
- the record-supported part of the statement on AI tools;
- §11 and the 54 references;
- Figure 2's 28 events, which reproduce byte for byte.

The checker passes. v3 stands once B1 is fixed: §3 and contribution 6 still open with a universal claim about reviews that the records, the audit and the draft's own next sentence contradict. S1–S7 should go in the same pass:
- Figure 2 leaves out two model-running stage-1 phases, although its caption claims every phase;
- one trace is misplaced, and a new claim about the human checks has no trace;
- the statement drops one of the audit's pending brackets;
- §10's new limitation breaks the protocol's wording rule;
- the search's scope is overstated;
- the header misstates what remains.

Every fix is to text, traces or the event list; none needs new analysis.

## BLOCKER

**B1. Universal claims about review coverage that the records contradict.**
- **The draft says:**
  - line 259: "Every committed phase record had an AI integrity review, which recomputed what it could from the saved measurements."
  - lines 101–102 (contribution 6): "Every phase used frozen manifests, guarded launches, exact-once ledgers, recomputation from saved measurements and AI integrity reviews".
- **The record says:**
  - 101's report phase rendered report.md, which was committed in `a9b6b33` with no review of its own. The closure's list of reviews names none (`experiments/101-…/evidence/closure-2026-10-14.md@a9b6b33:154–155`). The confirmation review speaks of the report only in the future tense: "report.md will show 36 of 36" (`…/confirmation-review-2026-10-14/REVIEW.md@a9b6b33:335`).
  - 102's human check `30856c4` holds only the check file and the authorization, and its message names no review.
  - The audit found the v2 form "Contradicted in part" (`research/paper-ii/ai-use-audit-2026-10-21.md@091d537:366–367, 376–377, 392–397`) and asked for §3 to be brought into line (`:674–677`). Its proposed method text contains no universal (`:640–649`).
  - The draft's own lines 261–262, 847 and 852 state both exceptions.
  - The freezes have no ledger: "the results state still holds only the freeze, with no ledger" (`experiments/102-…/evidence/contract-2026-10-17/README.md@fcb11c5:7`).
- **Fix:**
  - Lines 259–261 → "The phase records had AI integrity reviews, which recomputed what they could from the saved measurements. Separate read-only Claude agents, briefed by the operating session, wrote them, except for 102's freeze, contract and calibration records, which the operating session reviewed itself. Two committed records had no recorded review, 102's human check and 101's rendered report; 102's guarded launcher …" (the rest unchanged).
  - Lines 101–102 → "Every phase used frozen manifests and guarded launches, the model-running phases used exact-once ledgers, and every report recomputed its scores from saved measurements; the phase records had AI integrity reviews, almost all by separate agents. Appendix B lists the deviations, process lapses, review exceptions (two records had no recorded review) and errata to AI reviews that the records state."

## SHOULD

**S1. Figure 2 leaves out two model-running phases, and its "Not drawn" list is incomplete.**
- **The draft says:**
  - lines 270–271: "Every phase of 101–105 that … ran a model";
  - lines 273–274: stars "(101's and 102's in two committed stages)";
  - lines 276–277: "Each model in each event is checked against the launcher's run record";
  - `figures/README.md` lines 17–19 and 37: "every … model-running phase".
- **The record says:**
  - 101's stage 1 ran 70M on C₁₀₁: `experiments/101-…/evidence/stage1-2026-10-14/production_run_20261014T130926706170Z.json@f4e3a06` (load_model 1, 12,240 sanctioned forwards, head `961e814`; the table was committed in `59d8ec4`).
  - 102's stage 1 ran 70M on C: `experiments/102-…/evidence/stage1-2026-10-17/run-stage1-2026-10-17T081034.276639Z.json@c06f96a` (model_loads 70M, head `fb2d02e`).
  - 102's design counts stage 1 among the "six model-running phases" (`…102…design.md@fcb11c5:595`).
  - `F5_EVENTS` has one star per experiment, at `a9b6b33` and `fcb11c5`, and checks only stage 2's run record.
  - 101's report phase loaded 70M's weights without a forward pass (`evidence/report-2026-10-14/check_run_…174409….json` and `production_run_…182222….json@a9b6b33`, load_model 1). Lines 275–276 do not name it.
- **Fix:** add these two events to `figure_data.py`, before each star, and redraw. Both records exist at those commits, and the date order holds.
  - `("101", "confirmation", "C₁₀₁ (stage 1)", ["70m"], "59d8ec4", f"{E101}/stage1/table.json", (f"{E101}/evidence/stage1-2026-10-14/production_run_20261014T130926706170Z.json", "f4e3a06"))`
  - `("102", "confirmation", "C (stage 1)", ["70m"], "c06f96a", f"{E102}/stage1-table.json", f"{E102}/evidence/stage1-2026-10-17/run-stage1-2026-10-17T081034.276639Z.json")`

  If one star per confirmation is kept instead, the caption and README must say: "for 101 and 102 one star, at the closing commit, stands for both stages; stage 1's run is not checked". In either case, add "101's report-phase read of 70M's weights" to "Not drawn" in the caption, in `figures/README.md` and in the comment in `figure_data.py`.

**S2. One trace is misplaced, and the sentence on authorizations has none (lines 241–242).**
- **The draft says:** "The authors authorized 102–105 and decided the options put to them …", followed by `(…102…design.md@fcb11c5:12–14)`.
- **The record says:** those lines read "Revisions 4 and 5 have not been re-reviewed as a whole." That supports the parenthesis on lines 238–239, not the authorizations.
- **Fix:**
  - Move that trace to after "re-reviewed as a whole)" on line 239.
  - After "put to them", add:
    - `experiments/102-…/evidence/authorization-2026-10-17.md@fcb11c5:17–26`;
    - `experiments/103-…/evidence/authorization-2026-10-17.md@56ae875:14–17`;
    - `experiments/104-…/evidence/authorization-2026-10-18.md@999c84f:18–20`;
    - `experiments/105-…/evidence/authorization-2026-10-19.md@ad5e7b1:17–21`.

**S3. §3 item 2's new claims about the human checks have no trace and over-generalize to 102 (lines 243–247).**
- **The draft says:** "in each of 102–105 … kept the rest, including rows that AI advisories rated weak or borderline, as the recommended options proposed". The only trace is 102's authorization, lines 32–33.
- **The record says:**
  - The audit gives kept rows rated weak or borderline for 103, 104 and 105 only: "six rows in 103, five in 104 and nine alternates in 105" (`ai-use-audit@091d537:500–502`).
  - 102's answer carried no Recommended mark (`:283–284`).
  - The sources of the flags are in the check files' method fields.
- **Fix:**
  - Reword to "… and kept the rest (in 103–105 including rows that AI advisories rated weak or borderline, as the recommended options proposed)".
  - Add traces to `experiments/102-…/human-linguistic-check.json@fcb11c5:326`, `103…@48c9593:7`, `104…@591f194:7` and `105…@09f9413:7`.

**S4. The statement on AI tools drops one of the audit's pending brackets and leaves an author declaration unmarked.**
- **The draft says:**
  - line 48 ends with "the design choices that the designs and authorizations list.";
  - line 64: "The authors take full responsibility for the manuscript.";
  - the preamble (lines 42–44) says the unmarked parts are what "the records support".
- **The record says:**
  - The audit's §8 continues that sentence with "[question 14: as taken under the authors' general instruction to continue the research, which the authors did not decide individually]" (`ai-use-audit@091d537:592–593`).
  - Revision 3's N2 moved only the recorded act outside the bracket (`:823–824`); the bracket itself was to stay.
  - Taking responsibility is a declaration only the authors can make; question 12 asks whether they adopt the statement (`:718–719`).
- **Fix:**
  - Line 48 → "… the designs and authorizations list [pending, question 14: as taken under the authors' general instruction to continue the research, which they did not decide individually]."
  - Mark line 64's last sentence "[pending, question 12]", or say in the preamble that it is the authors' declaration.

**S5. §10's new limitation goes beyond the protocol's wording rule (lines 571–573).**
- **The draft says:** "the targeted search found no published head-level account … on which it could have drawn".
- **The record says:**
  - The protocol: "the draft may say only that we are not aware of such work" (`literature-review/protocol-2026-10-21.md@418f676:88–89`).
  - The review's optional item 11 gives the reason, that language-model systems can reproduce published results from memory (Haklay et al., 2026), and offers that reference "only if item 11 is taken" (`review-2026-10-21.md@58b3417:1261–1265, 1303–1304`).
  - The verification notes that the reference is missing (`verification-2026-10-21.md@58b3417:498, 511–513`). Item 11's wording lay outside the items 2–9 that it checked (`:7–8`).
- **Fix:**
  - Replace with: "The procedures were written by an AI assistant, and language-model systems can reproduce published results from memory (Haklay et al., 2026); we are not aware of a published head-level account of numeral-cued noun number in Pythia-410M that it could have reproduced (absence in a bounded search is not evidence of absence)."
  - Add the reference as given at review lines 1303–1304, making 55 references.

**S6. The scope of the search is overstated (lines 105–106 and 695–696).**
- **The draft says:** "§11 places each contribution beside the closest work …" and "The targeted search found related work for each of this paper's contributions".
- **The record says:**
  - The protocol's five candidates are contributions 1–4 plus "the findings about numeral-cued noun number" (`protocol@418f676:16–36`). Contribution 5 (101's coordinate, line 98) and contribution 6 (process, line 101) are not among them.
  - The verification places the one process-related work it saw "outside the candidates" (`verification@58b3417:306–309`).
- **Fix:**
  - Line 105 → "§11 places contributions 1–4, and the findings on numeral-cued noun number, beside the closest work …".
  - Lines 695–696 → "The targeted search found related work for each of the five candidates its protocol states (contributions 1–4 and the findings); we are not aware …".

**S7. The header misstates what remains (lines 3–8).**
- **The draft says:** "What remains is the author's: the audit of the AI-use statement against the record and the author's answers (item 10) …". The list of what v3 changed names only items 2, 5, 6, 7 and 9.
- **The record says:**
  - The audit against the record is done (`091d537`, revision 3).
  - Its "What follows" (`ai-use-audit@091d537:671–679`) leaves:
    - step 1, the author's answers;
    - step 2, a final read-only check of revision 3, which is not recorded: the review file holds only revision 1's review and revision 2's re-check (`ai-use-audit-review-2026-10-21.md@091d537:1, 226`);
    - steps 3–4, the statement's completion and its check, after the answers.
  - v3 already replaces the statement, §3 and Appendix B from the audit, before step 1.
- **Fix:**
  - Rewrite the sentence as: "Item 10's audit is done (revision 3, `091d537`); v3 takes its §8 proposal, with the parts that wait for the author's answers marked pending, and its exceptions for §3 and Appendix B. What remains: the author's answers to the audit's §9, the audit's steps 2–4, a human expert review, and the anonymization and submission for TMLR (item 11)."
  - Also list v3's other changes: the §10 limitation, contribution 4, the captions, the renumbering, the quotes, and "the authors".

## NOTE

- **N1. 101's Holm rule (lines 320–321).** "R and I needed Holm thresholds of 26 and 25" reads as 26 for R and 25 for I. The design says "26 of 36 for the better family and 25 of 36 for the other" (`…101…design.md@a9b6b33:262–265`).
  - **Fix:** "26 of 36 for whichever has the smaller p-value and 25 for the other", and add that trace.
- **N2. 102's battery (lines 322–324)** leaves out three parts of the rules (`…102…design.md@fcb11c5:317, 325–328, 356–359`):
  - H's non-inferiority;
  - PS's ±0.05 band on the median signed deviation;
  - the M criterion.
  - **Fix:** add them.
- **N3. Two straight-quoted strings remain:** lines 69–70 ("where is the effect … data?") and 150–151 (template 2). Both span a line break, and the checker's pattern excludes line breaks (`research/synthesis/checks/check_source_map.py@58b3417:137`).
  - **Fix:** use backticks at lines 150–151, as at line 439, and rephrase lines 69–70.
- **N4. "Independent" reviews.** The abstract (lines 36–37) still says "checked by independent AI reviews", while contribution 6, §3 and the statement say separate agents. The audit cautions that agents of the same session are not independent (`ai-use-audit@091d537:45–49, 733–736`). The README's line 18 calls the audit's review "independent".
  - **Fix:** say "AI reviews by separate agents" in both places.
- **N5. Appendix B, 102 (lines 851–852).** It says "the four records reserved for the user … and the human check", but the plan reserved five, the human check among them (`ai-use-audit@091d537:170–173`; `authorization@fcb11c5:27–29`).
  - **Fix:** "the five records reserved for the user: four, each after an AI integrity review, and the human check, which has no recorded review".
- **N6. Appendix B, 101 (line 846).** "The user committed the lock and the stage-1 files" is the records' account (`README@a9b6b33:5–6, 93–96`), which the audit's question 9 asks the author to confirm (`ai-use-audit@091d537:712–714`). "The user" (lines 845–846, 851) also differs from the body's "the authors".
  - **Fix:** "by the records' account, the user (the authors) committed …".
- **N7. Line 866: "§4's replacement rules".** The paper's §4 is now the 70M background.
  - **Fix:** "the 105 design's §4 replacement rules".
- **N8. Lines 49–50** can be read as saying that every phase ran after the lock.
  - **Fix:** "ran every phase of every experiment, each single confirmation run after that experiment's preregistration lock had been committed".
- **N9. Line 596's note on reading depth** omits Wang and Veitch (2025), cited at line 656, which the search read from its abstract only (`review@58b3417:707–711`).
  - **Fix:** add it to the list.
- **N10. Lines 649–650: "common controls (Xu, 2026a, 2026b)".** "Common" rests on two papers by one author. The review's summary also names Prakash et al. (`review@58b3417:68–69`).
  - **Fix:** add Prakash et al., 2024, or write "are also used as controls".
- **N11. Lieberum et al. (2023) is still not cited.** v0's review asked for it (`reviews.md@58b3417:234`, under item 7 at line 286). The search screened it as a caution for candidates 3 and 4 (`review@58b3417:688–691`).
  - **Fix:** cite it or record why not.
- **N12. Tables 3–6 and A1 are captioned but never referenced in the text.**
- **N13. README line 23 lists `tmlr-build/`.** It is untracked and outside this review, and the header says the anonymization remains the author's.
  - **Fix:** list it only once it is committed and reviewed.
- **N14. Trace placement.**
  - In Appendix B the plan@fcb11c5:958 trace (line 856) supports only the launcher rule. Move it after "before its phase".
  - Line 260 ("Separate read-only Claude agents … wrote them") has no trace. Cite `ai-use-audit@091d537:335` or `experiments/104-…/evidence/freeze-2026-10-19/integrity-review.md@daebe73:1`.
- **N15. Carried from v2.** Lines 234–236 say 101 had "a calibration and a committed prediction table in place of steps 2–4". Lines 253–254 have the lock bind "every … prediction".
  - 101 froze its frames, with no recorded human check.
  - In 101 and 102 the per-frame prediction table was committed after the lock, in stage 1 (`…102…design.md@fcb11c5:371–373`; `…101…design.md@a9b6b33:530–532`).
  - **Fix:** say so.

## Figure 2 audit

- **Reproduction.** I copied both scripts into a scratch tree, with `GIT_DIR` pointing at the repository so that git only read from it, and ran them with `.venv` Python 3.12.
  - `figure-data.json` and all 15 figure files equal the working tree byte for byte.
  - F1–F4's PNGs equal HEAD's. Their SVGs differ from HEAD only in `dc:date` and the ids, and their PDFs only by the 40-byte CreationDate.
  - In `figure-data.json`, `sources` and F1–F4 equal HEAD's; F5 is new.
- **Events (28).**
  - Every commit exists, and each event's record was added at exactly that commit.
  - The 27 consecutive pairs form an ancestry chain, and the committer dates never decrease.
  - All 16 run records' model sets equal the events' models (recomputed independently).
- **Every evidence run record with a model load:**
  - **Drawn (16):**
    - 101: calibrate `production_run.json@3621eec` (70M, 685,440 forwards) and confirm `…174234…` (673,200 forwards);
    - 102: contract `…065237…`, retrodict, discover (160M), calibrate and confirm;
    - 103: contract (410M), retrodict (70M and 160M), discover (410M) and confirm (three models);
    - 104: reproduce and confirm (three models each);
    - 105: reproduce (70M and 410M), discover (410M) and confirm (three models).
  - **Not drawn, but named in the caption:**
    - 101's calibrate smoke run (19,040 forwards) and confirm smoke run `…173725…` (18,700), both on the spent frame coordinated-adjective-1;
    - 101's confirm rehearsal (model loaded, 0 forwards);
    - 102's two verify runs (70M and 160M);
    - the weight reads of 101's `lock_run.json` and `dryrun_run.json` and of 102's lock.
  - **Not drawn and not named (S1):** 101's and 102's stage-1 runs, and 101's report-phase check and production runs (weights only).
  - **Not a model run:** 102's first contract launch (`…065102…`, exit null) lists 160M in `model_loads`, but the load was refused before any weight was read (`contract/README.md@fcb11c5:3–8`).
  - **Outside the phases:** the AI reviews of 101's stage-1 and confirm launchers loaded 70M and ran one neutral sentence (`stage1-launcher-recheck…/out/d_load_forward_events.json`; `confirm-launcher-review…/out/d_live_guards_load_forward.json`).
- **The caption's claims hold:**
  - No lock ran a prompt:
    - 101's lock loaded the model, sealed every module and made no module call;
    - 102's lock read 70M's weights only, and its review finds no new ledger;
    - 103–105's locks loaded no model.
  - Contracts ran neutral prompts (102: design@fcb11c5:107, 493; 103: neutral prompts and the L0 pair, per the message of `0b279e8`).
  - MD-1's record (`2e270d7`) precedes 160M's discovery (`c5de9b7`), and MD-2's (`c49984d`) precedes 410M's (`759d4ef`). Before that, 410M had run only the neutral contract.
  - The filled circles are true discoveries on frames the model had never run (D₂ as sentences).
- **Cosmetic.** The two retrodictions share their commits with the procedure records and are drawn right of the dotted line, although they ran before those commits (102 at `5a319b5`, 06:54Z; 103 at `0b279e8`).

## Checks that passed

- **The diff, v2 → v3.** Table values are unchanged, and the v2 review's B1, B2, S1–S5 and N1–N6 fixes are intact. There are 27 new hidden traces: 25 support their sentences, one is misplaced (S2) and one is loosely placed (N14). The one removed trace was replaced by two narrower ones.
- **The checker** (`check_paper_ii.py`, pin `58b3417`): 7 quotes, 118 citation groups, 6 commit hashes and 26 labels; PASS. The same wrapper reports 11 straight-quote failures on v2. Its re-pin and its overview rule, which reads the final reports because 103–105 have no README, are documented.
- **§3 and Appendix B exceptions:** all 12 match audit item 6 and the cited records. They include:
  - the 102 freeze and calibration REVIEW.md headers (line 3) and the contract README (line 15);
  - `30856c4`;
  - `f96d969` and the retrodiction review's NOTE 3;
  - plan line 958;
  - 101's closure (lines 4–5, 154–161), README (lines 93–96, 111–112) and confirmation review (line 335);
  - `4177a69` committed at 18:34:24, with the freeze run at 18:34:28 (UTC+3), and the freeze review (lines 11, 62–67);
  - 104's final report (lines 256–260).
- **§4's statistics:** 5 thresholds for 101 (D5, §7) and the stage structure for 102 (§8, 301–303, 315–342, 356, 373). All match, apart from N1 and N2.
- **The statement on AI tools:** all 9 unmarked sentences match the audit's §8 text (revision 3), apart from S4. The pending markers cover questions 1–2 and the authors' part. No sentence in the draft still claims review before every commit, an authorization of 101 by the authors, or advisory-only flags.
- **§11:** I checked every new or changed statement about the 52 works cited in §11 against the review's entries and the verification (items 2–9, corrections 1–16, remaining fixes 1–3); all are supported, apart from S6 and N9. Both "we are not aware" sentences follow the protocol's rule. Unchanged summaries that rest on the first review (Chan, Ameisen, Méloux, Sutter, Rushing, Gong) were not re-read.
- **References:** 54 entries, all cited, and no citation is missing from the list. 37 are identical to the review's verified list, and the other 17 are unchanged from v2.
- **Numbering:** the 5 figures are numbered in order of first mention (lines 108, 265, 367, 498, 521), matching the README's map, and Tables 1–6 and A1 run in sequence.

## Draft v3 revised after the AI-use audit's final check (2026-10-21)

The final read-only check of the AI-use audit's revision 3 also checked draft v3's statement on AI tools, §3 and
Appendix B against the audit (its step 4, in part). It is recorded verbatim in
[ai-use-audit-review-2026-10-21.md](ai-use-audit-review-2026-10-21.md) and was not repeated here. Its findings on the
draft were applied to v3 in place:
- **S2:** the header and the statement's lead say that *the authors* stands for *the user* of the records and waits
  for question 11. Appendix B's 102 entry marks the reserved commits as the records' account (question 9).
- **S3:** "two committed phase records".
- **N2:** the authors answered the questions the assistant asked them.
- **N6:** the search clause cites the committed search records.
- **N7:** each pending marker names its questions, and §3 names question 15.
- **N8:** the launcher defects were each found before any model ran in the affected launch.
- **N9:** no record names who authorized 101's freeze, calibration and lock runs (question 13).
- **N10** and **N11:** 101's closure and 102's final report are among the exceptions, and 101's design reviews are
  kept condensed and name no model.

## Review of draft v4 (uncommitted, at `d6eeeca`, 2026-10-22): READY WITH CHANGES, then a re-check: READY WITH CHANGES

Applied before v4's first commit: the review's SHOULD-FIXes 1–13 and NOTEs 14–26, and the re-check's SHOULD-FIX 1 and
NOTEs 2–8. Two exceptions and the choices made in applying them:
- **The review's N19, in part:** the inner straight quotes of the quoted preregistered reading stay, because the quote
  must be verbatim.
- **S1 (the overfull page):** the new cells of Tables 1 and 2 were trimmed, and Table 2's Markdown block moved after
  the pseudo-code and its paragraph, so that the unbreakable pseudo-code is set before LaTeX places the table. The
  converter is unchanged, and the build log has no overfull box (29 pages, main text to page 22).
- **S3:** Table 1's 106 row keeps its misses short; §9 compares all three E₆ medians in full.
- **C₆'s selection rule** moved from Table 2 into §9's text, with the design's trace (the re-check's N5).
- **S12 and N20, and the re-check's N8:** Figure 6 is retitled; its panels follow Table 7's order (70M, 160M, 410M);
  each median's value is printed under its strip, in the tick label, so no label covers a point. F1–F5 rebuild
  byte-identical.

Line numbers in the review refer to the first working-tree v4, and in the re-check to the revised one.

*This is an AI review (Claude), read-only. It is not human validation.*

**The review** (report received 2026-10-22T10:27:21.501Z):

**Verdict: READY WITH CHANGES.** I found no BLOCKER, 13 SHOULD-FIXes and 13 NOTEs.

This is an independent AI review by a separate Claude agent. It is not human validation. It was strictly read-only: no repository file was modified, created or moved, nothing was committed, and no phase, launcher, build or model ran. `git status` is unchanged from the start. My scratch scripts, recomputations, the scratch figure rebuild and the rendered PDF pages are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review-paper-v4/`.

## What checks out

- **Checker.** `check_paper_ii.py` on v4 gives PASS: 8 quotes, 154 citation groups, 8 commits, 31 labels. v3 still passes with the edited checker.
- **Numbers.** I recomputed every 106 number in v4 from the committed records: `confirm-result.json@4d1a374` (medians from the per-frame values), `report.md@d6eeeca`, `exploration-106.json@05c2a50`, `preregistration.md@affa06e`, `user-check.json@398c021` and the final report.
  - Table 7 is correct in every cell.
  - Table 1's 106 row and Table 2's E₆ and C₆ rows are correct (19 frames; 44 of 130 flagged; all 36 of C₆ kept without a note; "never run").
  - These are also correct: the abstract's 0.809/0.730/0.572 and ≤ 0.016; the 0.83/0.74/0.68 part sums; the per-head 0.018, 0.431/0.366, 0.417/0.202; E₆'s 0.854/0.804/0.776; R_m's maximum of 0.110 (160M, entering L4); the second-round maximum of 0.123; 36/36 wins; p = 2⁻³⁶ (1/68719476736); the paired drops and their intervals; H1's 0.85–0.87.
  - Appendix A's row (d6eeeca) is correct.
- **Quote.** The preregistered reading (design@8ccad6d:346–348) is verbatim.
- **Labels.** `CUE_READ` (content), `CARRIES_AT_DISTANCE` and the distance-1 `CARRIES` hold in all three models, with prediction_met true.
- **Claims kept in bounds.** §10 keeps correlation, prediction, localization and causality apart, with attention under Correlation. No claim that the heads "read number" and no algorithm claim. C002/C003 are not upgraded. Author answers are not folded in, and the header says so (12726d6: Q5, 10, 12, 13, 15 open). AI reviews are labelled as AI.
- **Cross-references.** All § references after renumbering point to the right sections. Appendix A/B references and Tables 1–7 are consistent.
- **Figure 6 provenance.**
  - `figure_data.py` reads `confirm-result.json@4d1a374`, and its blob sha256 ad49ae36… matches. The per-frame values equal the record, and the plotted medians equal its `summaries`.
  - `figure-data.json` only gains lines.
  - A scratch rebuild with redirected paths reproduced `figure-data.json` and all 18 F1–F6 PNG/SVG/PDF files byte for byte.
- **Anonymous build.**
  - `main.tex` has no names, paths, hashes, URLs or "EEST". The only "the user" occurrences are v3's Appendix B text for 101/102.
  - The nested lists render correctly at 3-space depth: contribution 5's sub-list, the §9 qualifier list, §11, and Appendix B to three levels.
  - Table 7 and Figure 6 render. One layout regression is in finding 1.

## SHOULD-FIX

**1. Build regression on PDF page 6.**
- *Evidence:*
  - `build/main.log:450` has "Overfull \vbox (64.51582pt too high)" on page 6.
  - The rendered page shows the MD-2 pseudo-code running into the bottom margin, with the page number "6" printed over "would take the union past 8 heads ends the path".
  - v3's build review recorded 0 overfull boxes (`tmlr-build/reviews.md:19, 148`).
  - The cause: Table 2's two new rows (draft l.212–213) now share the page with the unbreakable pseudo-code minipage (`md2tex.py:343–344`).
- *Fix (untested, since I was not to run the build):* do either or both of the following, then rebuild and confirm that `main.log` has no `Overfull` line.
  - Make the pseudo-code breakable by dropping the minipage wrapper.
  - Shorten the new rows, e.g. E₆ source "C₃'s 19 frames with a gradable adjective (AI check)", check "none (AI gradability check only)"; C₆ check "AI check (44 of 130 flagged); the authors kept all 36 (Appendix B)".

**2. "Every set holds 36 frames" (l.198) is now false.** E₆ holds 19.
- *Fix:* "**The frame sets.** Every discovery and confirmation set holds 36 frames, and 106's exploration set E₆ holds 19; Table 2 says where each came from and what had run on it before."

**3. The E₆→C₆ comparison is reported selectively (l.663–664; also l.157 and l.44).**
- *Evidence:*
  - The lock recorded all three E₆ medians as predictions (`preregistration.md@affa06e:12, 17, 22`).
  - The draft says "predicted … the medians closely" but quotes only rec(T), the closest.
  - `rec_cue` was 0.839/0.743/0.618 on E₆ against 0.809/0.730/0.572 on C₆. 70M's and 410M's E₆ values lie above C₆'s 95 % intervals [0.796, 0.829] and [0.557, 0.595].
  - Table 1 lists such point-prediction misses for 103 and 105, but not for 106.
- *Fix, l.663–664:* "**The exploration predicted the labels.** The lock also recorded E₆'s medians, compared descriptively: `rec(T)` 0.854, 0.804 and 0.776 (C₆: 0.848, 0.785, 0.786); `rec_cue` 0.839, 0.743 and 0.618 (C₆: 0.809, 0.730, 0.572); `rec_mid` 0.021, 0.010 and 0.005 (C₆: 0.016, 0.006, 0.005)." Trace: final-report@d6eeeca:163–169.
- *Fix, Table 1's 106 "misses" cell:* "whole read weaker at distance 2 in 160M and 410M (paired −0.075, −0.073; 70M −0.010, interval includes 0); `rec_cue` below E₆'s medians in 70M and 410M (0.809 and 0.572 against 0.839 and 0.618) (all no force)".
- *Fix, abstract l.44:* change "as the lock had predicted from an exploration" to "the labels the lock had predicted from an exploration".

**4. Sufficiency and necessity are omitted for 106, and they qualify "carries most of the effect".**
- *Evidence* (`report.md@d6eeeca:26–31, 61–66, 96–101`; `confirm-result.json`):
  - 410M's cue part: ins 0.864, blk 0.299.
  - The whole read's blk falls from 0.780/0.790 at distance 1 to 0.600/0.653 at distance 2 (410M/160M), while ins stays at 0.92–0.98. So the distance-2 drop is in necessity, as on template 2 (§8).
  - By `CARRIES`' thresholds, the 410M cue part alone would not qualify: median 0.572 < 0.60, blk < 0.50. `CARRIES` was never applied to parts.
  - Tables 3–5 report ins and blk; Table 7 does not.
- *Fix, Table 7:* add rows "`rec(T)` ins / blk, d1": 0.905/0.820, 0.952/0.790, 0.963/0.780; "d2": 0.903/0.792, 0.923/0.653, 0.976/0.600; "`rec_cue` ins / blk": 0.887/0.742, 0.883/0.586, 0.864/0.299.
- *Fix, "Carried, not unchanged":* add "The drop is in necessity: blocking T at distance 2 removes a median 0.653 (160M) and 0.600 (410M) of the shift, against 0.790 and 0.780 at distance 1. In 410M the cue part is mostly sufficiency (ins 0.864, blk 0.299)."
- *Fix, contribution 5 and §10:* change "carries most of the effect" to "recovers a median 0.81, 0.73 and 0.57 of the shift (in 410M mostly as sufficiency)".
- *Fix, §11 l.733–734:* append "; at distance 2 on C₆, about 40 % survives blocking it in 410M (106)."

**5. The abstract omits the distance-2 drop (l.40–44),** although it reports 105's smaller effect and contribution 5 and §13 state the drop.
- *Fix:* after "at most 0.016;" insert "the whole reads were weaker there than at distance 1 in 160M and 410M (paired medians −0.075 and −0.073), not clearly in 70M (−0.010);".

**6. §9 does not explain why the output is split, and its "Three limits stay" list (l.681–687) is incomplete.**
- *Evidence:*
  - "relay" appears nowhere in v4. `RELAY_READ` is called "the mirror case" with no explanation. Design@8ccad6d:29–33 gives the reason for the split.
  - The final report (l.235–252) and design §9 (l.381–386) also state these limits, which the draft lacks: "content" is an attention rule, not a causal test; the query changes between the two forms; C₆ differs from earlier frames (sub-word names, Latinate adjectives, multi-token verbs).
- *Fix, insert before "The source split":* "Carrying the effect at distance 2 would not by itself exclude previous-token heads: if `very`'s representation took up the number from the cue in earlier layers, a head attending to `very` could relay it. So 106 splits each read's output by the position it reads from."
- *Fix, l.681:* replace "Three limits stay:" with "The limits that stay:" and add two bullets:
  - "**Content is an attention rule, not a causal test.** The causal evidence is the source split. The query also changes between the forms: at distance 2 the adjective follows `very`."
  - "**C₆ differs from 103's frames** (rare names split into sub-words, longer Latinate adjectives, many multi-token verbs); the paired comparison within C₆ is unaffected."

**7. The second round's cap is under-described (l.666).**
- *Evidence:* recomputed from `attention_all`, the second round tested all 16 cue-attending heads in 70M, 32 of 37 in 160M and 32 of 82 in 410M, on E₆ only. The final report's review (S3) required stating this.
- *Fix:* "The second round tested, each alone and on E₆ only, the heads outside T attending at least 0.1 to the cue at distance 2, capped at 32 per model: all 16 in 70M, 32 of 37 in 160M, 32 of 82 in 410M. None carried more than 0.123 through the cue (70M's L05.H07); untested heads and joint effects are not covered." Trace: final-report:183–187.

**8. 410M's L07.H10 on E₆ is omitted (l.659–660).**
- *Evidence:* on E₆ it attended more to `very` than to the cue (0.406 against 0.344), and its own qualifier was *mixed* (exploration-106.json@05c2a50). The final report's "For paper II's limit" paragraph keeps this (final-report:227–228).
- *Fix:* append to the bullet: "on E₆ it attended more to `very` than to the cue (0.406 against 0.344; its own qualifier there was *mixed*)."

**9. "not in where they look" (l.646–647) can read as attention being irrelevant,** which contradicts the attention finding.
- *Fix:* "…not in a change of where they look between the `one` and `two` runs" (final-report:99).

**10. Figure 2's caption gives a wrong reason for not drawing 106 (l.314).** The figure's own inclusion criteria (froze a frame set, locked, ran a model) cover 106's freeze, gate, exploration, lock and confirmation.
- *Fix, l.314:* "The figure ends at 105; 106's phases (freeze, reproduction gate, an exploration on E₆, whose distance-1 forms had run in 103, the authors' check, lock and confirmation on C₆, in that order) are not drawn (§9, Appendix B)."
- *Fix, l.300–301:* "…and each confirmation of 101–105 ran."

**11. The conclusion (l.857–882) drops 106's failure and its main scope limit.**
- *Evidence:*
  - The failure list includes 105's "smaller effect" but not 106's.
  - "What this is" and "What it is not" drop the verb confound that the preregistered reading carries.
  - l.862, "took the effect from the cue's position", is too strong for 410M (0.572 of 0.786).
- *Fix:*
  - l.862: "took most of the effect from the cue's position and almost none from the inserted word".
  - Add the bullet "in 106, a smaller effect at distance 2 for 160M and 410M;".
  - Append to "What it is not": ", or a test that separates attraction to the cue from avoidance of the verb".
  - Add to the next steps: "a test that separates attraction to the cue from avoidance of the verb (e.g. a non-verb two tokens before the adjective at distance 1)".

**12. Figure 6's title overclaims (`make_figures.py:245`).** "T's effect comes from the cue's position" does not fit 410M, where the figure itself shows 0.572 against 0.786.
- *Fix:* "With “very” inserted, most of T's effect is read from the cue's position", then rebuild.

**13. The figures README's F6 entry sits outside the table.** It was appended at `figures/README.md:51` after the "Note on F1" paragraph, so it renders as paragraph text and the provenance table lacks F6.
- *Fix:* move it after l.40, inside the table.

## NOTEs

14. **Header and stale ranges.** The header's change list omits §2's "Behavior and frames" parenthetical and the "Statistics (103–106)" heading, so "nothing else changes" is not literal. Stale ranges remain:
    - l.189 "(103–105)": 106 uses the same weak-frame rule.
    - l.215: D also served 106's gate.
    - l.318–319: "§5–§8" and "103–105".
15. **§8's "(§9 inserts a word to test this)" (l.487).** "this" is telling number-reading heads from previous-token heads, and §9 tests only the previous-token reading. Suggest "(§9 tests the previous-token reading; what the heads look for stays open)".
16. **Table 7 and Figure 6 are never cited in the body text.** Every other table and figure is. Add "(Table 7, Figure 6)" in §9.
17. **The new AI-tools sentence (l.66–68) is ambiguous.** Suggest: "…before the freeze, a check the authorization had reserved for the authors; the authors' own check of the frozen rows came before the lock (Appendix B)."
18. **Appendix B 106 (l.1041–1053) could be more complete.**
    - The restatement listed only the d2 forms with "two", and gave no AI verdicts, spares or E₆ sentences.
    - The question form added option descriptions ("lock and confirm run next").
    - The results were also in the assistant's memory file.
    - The gate's two sentences had no check.
    - "130 candidate rows" is more precise than "sentences".
    - Worth adding: C₆ was frozen before the exploration ran, and no row was changed, so no row was chosen after it (user-check.json:224, 228; deviation@1d250f4:56–59).
19. **Wording.**
    - "the attention left beside the offset-1 key" (l.612): suggest "not on the offset-1 key".
    - Label the share row of Table 7 as a paired median (content needs ≥ 0.10).
    - The inner straight quotes in l.676 render as nested double quotes.
20. **Figure 6 cosmetics.** The median labels are overprinted by the points (0.572, 0.730, 0.809). The panel order (410M first) is the reverse of Table 7's. The caption could note that the parts need not add up to the whole, and point to Table 7 for 410M's self part (0.100).
21. **The split's exactness is not reported.** A referee will ask. Identity errors are ≤ 3.4e-6, and the all-sources split matched the whole patch within 3.2e-4 nat (final-report:277–286). Consider adding the split formula (design §5.4) and the per-head fixed-value caveat (final-report:129–131).
22. **l.131–133.** The search's candidates were contributions 1–4 and the findings (l.851). Contribution 5 was not judged by the search, which ran before 106; its cluster C did cover position tests. Say so.
23. **§3 step 3 (l.283–284).** 106's gate also rehearsed the d2 path on new sequences (two spent D frames with `very`). Only some of those arms are bit-for-bit.
24. **"What the heads look for" (l.50, 684–685, 876).** Add "or something else" (final-report:239–241).
25. **Length.** The abstract grew from 441 to 584 words, and the main text now runs to p. 21 (v3: about 17 pages). The AI footnote now sits wholly on p. 2. `tmlr-build/README.md` still describes v3's layout. The title does not name the position test; that is the author's decision.
26. **Contribution 5 (l.118–122) lacks its interpretive limits.** Suggest adding "(the verb confound and what the heads look for remain open; §9)".

**The re-check of the revised draft** (report received 2026-10-22T10:38:52.466Z):

**Re-check verdict: READY WITH CHANGES.** I found 0 BLOCKERs, 1 SHOULD-FIX and 7 NOTEs.

This is an AI review by a separate Claude agent, not human validation. It was read-only: no repository file was changed and no build was re-run. I ran only the checker; the figures were rebuilt and the pages rendered in scratch only (`/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review-paper-v4/`).

**Applied as stated:** S1–S13 and N14–N26, except where noted below.
- **Checker:** PASS (8 quotes, 163 citation groups, 8 commits, 31 labels).
- **Build:**
  - `main.log` has no overfull box, only 5 underfull vboxes.
  - The pseudo-code fits on p. 6 and Table 2 is on p. 7.
  - The PDF has 29 pages, with references from p. 23.
  - `main.tex` was built after the draft's last save and has no identifying strings.
- **Numbers:**
  - Table 7's ins/blk rows match `report.md@d6eeeca` (lines 28–31, 63–66, 98–101) and `confirm-result.json`.
  - "About 40 %" is 1 − 0.600 (`report.md:65`).
  - The E₆ medians match `preregistration.md@affa06e` (lines 12, 17, 22).
  - The second-round counts (16/16, 32/37, 32/82) and L07.H10's 0.406/0.344 and *mixed* match `exploration-106.json`.
- **Literature search timing:** it ran 2026-10-21 02:50–04:44, before 106's design at 22:57, as l.137 says.
- **Figures:** a scratch rebuild reproduces `figure-data.json` and all 18 figure files byte for byte. F1–F5 equal HEAD, and the F6 PDF in the build equals the repository's.

**SHOULD-FIX**

1. **Table 1, l.164: "`rec_cue` below E₆'s in 70M and 410M".**
   - C₆'s `rec_cue` is below E₆'s in all three models, including 160M (0.730 against 0.743).
   - Only 70M's and 410M's E₆ values lie outside C₆'s intervals, which §9 states correctly.
   - *Fix:* "`rec_cue` below E₆'s in all three, outside C₆'s intervals in 70M and 410M (no force)".

**NOTEs**

2. **l.281:** "verbatim for 102–105" should be "102–106". 106's design and implementation reviews are both recorded verbatim (`docs/superpowers/specs/2026-10-21-experiment-106-design-reviews.md`, `…/2026-10-22-experiment-106-implementation-reviews.md`).
3. **Length and footnote placement.**
   - l.10 says "about 21 pages". `tmlr-build/README.md:80` says "about 22 for v4", and the PDF agrees with 22: p. 22 is full main text and the references start on p. 23. Use "about 22".
   - The README's line that the AI statement "starts as a footnote on page 1 and continues on page 2" is stale: the abstract now fills p. 1 and the statement sits wholly on p. 2.
4. **l.623:** "The split is exact up to float error" states as fact what the record gives as an attribution: the review "attributed this to the float32 floor, which was not tested directly for 410M" (final report, lines 280–281).
   - *Fix:* "…within 3.2e-4 nat, which the gate's AI review attributed to float32 rounding (not tested directly for 410M), and…".
5. **l.640:** the trace for "the first 36 eligible, fresh rows … kept without a note (it flagged 44)" points to final report lines 6–16 and 155–161, which state none of those facts.
   - *Fix:* add `design@8ccad6d:87–89, 96` or `user-check.json@398c021:224`.
6. **Abstract, l.48:** "These were the labels the lock had predicted" follows a sentence of numbers and drops, not labels.
   - *Fix:* "The labels these give (`CUE_READ`, content, and `CARRIES_AT_DISTANCE`, in all three models) were those the lock had predicted from an exploration."
7. **l.679:** "The drop is in necessity" is slightly too strong, because 160M's installation also falls (0.952 → 0.923; `report.md:28, 30`).
   - *Fix:* "mostly in necessity".
8. **Figure 6:** the white label boxes (alpha 0.85) hide a few points just above each median, e.g. 70M "from the cue" at 0.84–0.86. Optionally, put the labels beside the bars.
