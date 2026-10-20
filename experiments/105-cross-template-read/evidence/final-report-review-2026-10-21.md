# Experiment 105: the AI review of the final report (2026-10-21), verbatim

The review covered the first draft of `final-report-2026-10-21.md`. All of its required (R1–R9), recommended (S1–S4)
and optional (O1–O9) changes were applied before the commit; the line numbers below refer to that draft.

*This is an AI review (Claude), read-only. It is not human validation.*

## Verdict: COMMIT WITH CHANGES

There are 9 required changes: one statement no record supports, plus several mismatches or overstatements. There are also 4 recommended and 9 optional changes. Everything else matches the records (see "What matches" at the end).

## Required

**R1. Lines 228–230 are not supported by any record.** No committed record mentions an "orphaned" server or a "plungeon" project; the authorization and design §19 do not. Replace the bullet with:
> - Before that, at the user's request, the assistant quit Chrome and Kap, stopped two leftover `tail` processes and stopped every godot-ai MCP server (the user: "you can stop mcp servers, i can restart them just name which project you stop").

**R2. Lines 232–233: "Their digests are in the records" is true for the measurements only.** I hashed the copies read-only. The five `.pt` copies equal the records' sha256s (55ce171d…, cd3905c4…, b9c8bd52…, 2e3e3780…, 7df1055a…). No committed record or commit message holds the state's digest. Replace with:
> - **The git-ignored outputs** (the saved measurements and the state) were copied outside the repository, to `myprojects/neural-decompiler-backups/experiment-105/`. The five measurement copies match the sha256s in the records. No committed record holds the state's digest; its copy (`results-final.json`, identical to `outputs/experiment-105/results.json` on 2026-10-21) has sha256 `cde31dbf0c5ca08a2b0748e95790774a4d299766f6974766f1d5c4ca4444d1e0`. Both checks were made by this report's AI review.

**R3. Line 220, "No phase deviated from design revision 6", needs correcting.** The freeze ran under revision 5 (`frames-105.json` binds `fcd3524`). The freeze's departures from the design's stated balance appear nowhere in the report (freeze review N1–N2; `d073751` calls them "recorded deviations from the rows as written"). Replace with:
> - **No phase deviated from the rules of its design revision** (the freeze ran under revision 5, `fcd3524`; revision 6 changed only the memory floor). The freeze's departures from the rows as written follow from §4's rules and are recorded in `d073751` (the freeze review's N1–N2): D₂'s halves lost their 3/3 balance of prepositions (D1: across 1, against 4, on 4, through 3, toward 2, with 4; D2: across 5, against 2, on 2, through 3, toward 4, with 2), C₂ has with 7 and toward 5 instead of 6 each, and the cue shifts are those quoted above.

**R4. Line 199 is inaccurate.** Revision 1 had the design review and revision 2 the re-check. Revision 3 was reviewed together with its implementation. Replace lines 199–201 with:
> - Revision 1 had an AI design review and revision 2 an AI re-check (both READY WITH CHANGES).
> - Revision 3 with its implementation (`151a7a2`) had an AI review (READY WITH CHANGES), then revision 4 with its fixes (`43643eb`) an AI re-check (READY, 7 NOTEs, applied as revision 5).

**R5. Line 58: the record has four stages, not two.** `md2.stages` is L17, L7, L23 and L15, all at or above the 0.05 floor. H1 is about T₂'s stage layers. Replace with:
> - **Stages:** MD-2 found four with Δ ≥ 0.05: L17 (0.390), L7 (0.365), L23 (0.060) and L15 (0.055). The read met both joint thresholds after the first two, so T₂'s stage layers are exactly {7, 17} (H1 holds).

**R6. Lines 159–160: H5's medians did not "hold".** They came in 0.04 and 0.05 above the predicted 0.85. Line 151 treats H3's smaller miss (−0.03) neutrally, and here the order of the two medians is ambiguous. The confirmation review called H3–H5 "met"; this keeps H3 and H5 consistent. Replace with:
> - **H5:** both smaller reads `READ_SET_SPECIFIC` with medians of about 0.85, and 160M's heads `NEEDED`. The labels and 160M's members held; the medians were 0.888 (70M) and 0.895 (160M), above the predicted 0.85.

**R7. Lines 41–44 quote the preregistered reading only in part, with no ellipsis.** The quote leaves out its second sentence, the invariance claim, and T2_VS_T410's reading; `report.md` renders both. Replace with:
> There were no incidents. The preregistered reading (design §8, rendered mechanically in `report.md`) is the row (`X_READ_TRANSFERS`, `CORE_SAME`): "The read found on template 1 carries the effect on template 2, beyond the best other heads; and MD-2, blind, picks its two needed heads again. The localization is invariant to the frame (the subject, the verb, and the noun phrase's role, which is a prepositional object in every row), with adjacency, cue and adjective held fixed." It carries the qualification that applies because |T₂| = 4: "the two heads are in T₂, among other stages or heads". T2_VS_T410's reading: "The transferred read is not shown to do worse than MD-2's template-2 read." The invariance holds for the labels, not for the size of the effect (below).

**R8. Lines 46–52 overstate the result, and the block labelled N3/M2 is incomplete.**
- "The labels … are invariant" is too strong. On C₂ the label is `X_READ_TRANSFERS`, which rests on N-BEST only and is weaker than C₄'s `READ_SET_SPECIFIC`.
- N3 asked for the Spearman, L07.H13 and L07.H10 to sit beside the reading, and M2 asked the same for DLA-TOP6. The confirmation review also notes that C₄'s 0.858 lies above C₂'s interval.

Replace line 46 with:
> **The magnitude, beside the labels** (descriptive, no force; the confirmation review's N3; the report review's M2):

Replace line 52 with:
> - Per frame, C₂ does not track C₄ (Spearman −0.14). DLA-TOP6 is higher than T₄₁₀ by more than 0.10 in 21 of 36 frames. L07.H13 adds nothing measurable (0 of 36 wins); removing L07.H10 lowers `rec` in 36 of 36 frames, but it is not shown needed (22 wins, 25 required).
> - So the member outcomes equal C₄'s and T₄₁₀ again beats its best-ranked competitors, but `X_READ_TRANSFERS` is a weaker label than C₄'s `READ_SET_SPECIFIC` (it rests on N-BEST alone), and the effect is smaller: C₄'s 0.858 lies above C₂'s 95 % interval.

**R9. Lines 128–129 misstate M3:** a median cannot be a subset of a median. Replace with:
> The C₄ medians over these 35 pairs (0.862, 0.856 and 0.860) are taken over a subset of 104's 36 frames, whose medians are 0.858, 0.854 and 0.861.

## Recommended

**S1. Line 6: the human check upheld AI flags.** Every flag reason reads "AI flag upheld by the user", and in both rounds the user took the recommended option (`human-linguistic-check.json`; `09f9413`). Replace with:
> - **The human linguistic check is the user's**, in two rounds (`human-linguistic-check.json`). In both the user chose the recommended option: flag exactly the 19 rows carrying advisory AI flags, then keep 15 alternates and decline 446, the one the AI advisory still rated a likely flag (`evidence/human-check-ai-reviews-2026-10-19.md`).

**S2. Line 169: the discovery review says CORE_SAME is close to implied by the ranking.** Replace with:
> - MD-2, frozen since 103, found a read containing the same two needed heads on template-2 data alone. That is close to implied by the singleton ranking, where the two heads rank 1 and 2 on both templates.

**S3. Line 180: T₂'s label is only a little stronger than T₄₁₀'s.** Design §9 says N-ALL and N-CUE are nearly implied by CARRIES. After "`READ_SET_SPECIFIC` belongs to T₂." append:
> Its extra nulls, N-ALL and N-CUE, are nearly implied by `CARRIES` (design §9); its informative null is again N-BEST (median 0.146).

**S4. Line 69: the discovery review's N1 says not to imply EXACT under a stricter threshold.** Replace with:
> - **`EXACT` = false is a threshold effect, not a measured role for L07.H13.** On C₂ it adds nothing measurable (below). Whether a stricter threshold would have returned T₄₁₀ exactly is unmeasured: that is what the two `UNMEASURED` cells would have shown.

## Optional

- **O1, after line 224:** add "  - The confirmation review's "all 36 cue–adjective bigrams" (§3) should read 35: spare 374's adjective is new."
- **O2, line 121:** "- GREEDY+1 (T₂ ∪ {L23.H13}, the next head on D₂'s greedy path) reaches 0.870." As written, it reads as T₄₁₀ plus one head.
- **O3, lines 213–214:** "  - it ran once through the guarded launcher (write and model allow-lists; O_EXCL sentinels for the model phases and the freeze; the memory preflight before reproduce, discover and confirm);"
- **O4, line 187:** "- **`CORE_SAME` includes a head with no measurable effect here** (L07.H13: 0 of 36 wins, median −0.0005). MD-2's selection is not shown to beat the rankings: B-DLA's median is higher than T₂'s."
- **O5, line 140:** replace "It holds weakly for 70M." with "For 70M the per-frame Spearman is 0.48 (descriptive)."
- **O6, line 36:** design §8 makes H2 a secondary observation for Q5. Label the row "410M, the discovery (Q4; H2 is Q5's secondary observation)".
- **O7, line 181:** "T₄₁₀ is lower on template 2 (paired median −0.051; the 36-frame medians differ by 0.036), mostly in necessity, and late heads add a little there."
- **O8, after line 171:** add "Joint patching is not monotone, so U-OUT's 0.277 is not a strict bound (104). No label says that a head outside a read has no causal role." (The second sentence is `report.md`'s own footer.)
- **O9, small edits:**
  - Line 226: "… never met on this 8 GB machine while the desktop app was open (1.26–1.8 GiB for about 13 hours; 2.52 GiB after closing applications)".
  - Line 239: "`d165c2b` (answers added in `518bdae` and `12c1d62`)".
  - Line 152: add "(no prediction for L07.H10 or L07.H13)".

## What matches

I recomputed these from the records, with set names mapped to ids through the lock. All of them match.

**Labels and members:** every label and member outcome, all win counts and the p values (2⁻³⁶; 22/36; 21/36; 0/36; 9/36).

**410M numbers:**
- T₄₁₀ 0.822 [0.801, 0.841], ins 0.932, blk 0.731, minimum 0.655; T₂ 0.821 [0.802, 0.842].
- N-BEST medians 0.134 (T₄₁₀) and 0.146 (T₂); N-ALL 0.005; N-CUE 0.048.
- B-DLA is above T₄₁₀ in 36/36 frames, by a median of 0.0381. DLA-TOP6 exceeds T₄₁₀ by more than 0.10 in 21/36.
- max |T₂ − T₄₁₀| is 0.00322; X:U-OUT 0.277; GREEDY+1 0.870.
- No frame is weak in any model.

**160M:** member wins 36, 36 and 27.

**Paired comparison:**
- C₂ lower in 26, 7 and 8 of 35 pairs; Spearman −0.143, 0.148 and 0.483.
- Per-preposition differences from −0.014 to −0.064; the shift groups.
- C₄ medians: 0.862, 0.856 and 0.860 over the 35 pairs; 0.858, 0.854 and 0.861 over 104's 36 frames.

**Discovery:**
- 17,712 runs, 49.4 min, G3 1.81e-6, shifts −9.08 to −3.79.
- Joint recovery 0.8176 and 0.8351.
- L07.H13's singleton is rank 51 of 384. Coverage 0.374 and 0.4115.
- 8 robustness cells give T₂ and 2 are UNMEASURED. Ranking Spearman 0.594 and 0.849.

**Integrity:**
- Preflight 2.326, 2.396 and 2.707 GiB.
- Confirm ledgers 4,392 + 12,600 + 11,880.
- All 20 commit hashes in the records table.
- The scope string is identical in all five records.

**Review caveats:** all of the confirmation review's §3 and the report review's M1–M8 are present, except M3 (misstated; R9) and the N3/M2 items that are not beside the reading (R8). The confirmation review's N1 and N2 and the report review's N2 are present.

**Process:** no model was loaded and nothing was written to the repository. Every git call used `--no-optional-locks`. I also hashed `outputs/experiment-105/results.json` and the backup copies outside the repository, read-only.
