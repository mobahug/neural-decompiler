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
