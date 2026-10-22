# Experiment 106: the AI review of the final report (verbatim)

An AI review (a Claude subagent), not human validation, of `evidence/final-report-2026-10-22.md`, and its re-check of the
revised report. Both reports follow unchanged (only the harness's two-space indentation is removed), each after a line of
the assistant's naming it; the assistant's dispositions follow them.

---

**The review** (report received 2026-10-22 10:10 EEST):

**Verdict: ACCURATE WITH CHANGES.** I found 0 BLOCKERs, 6 SHOULD-FIXes and 12 NOTEs.

This is an independent AI review by a separate Claude agent. It is not human validation. It was read-only: no repository file was modified, no runner phase or launcher ran, and no model was loaded. My scratch scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review106-final/` (`check_confirm.py`, `check_explore.py`, `check_profiles.py`).

**What checks out**
- **Labels and predictions:** all as stated. `CUE_READ`, content, `CARRIES_AT_DISTANCE` and d1 control `CARRIES` hold in all three models.
  - `prediction_met` and `distance_prediction_met` are true. `predicted_qualifier` equals `qualifier`.
  - There are no incidents and no void runs. Holm results, p = 2⁻³⁶, and 36/36 wins against 0/36 in reverse.
- **Every number in the three confirmation tables:**
  - medians, 95 % intervals, attention and share differences;
  - the per-head table, the paired d2 − d1 medians and intervals;
  - the relay medians (0.017/0.008/0.005 against 0.016/0.006/0.005);
  - the part sums (0.83/0.74/0.68 against 0.85/0.78/0.79);
  - 70M's d2 Δc range [−5.68, −2.19], and L11.H00's 0.997.
- **The E₆ → C₆ table.** All values are correct.
- **The exploration numbers:** 70M's R_c (0.97 to 0.11), 410M's R_c (0.98, 0.46, 0.08), the R_m maxima (0.018, 0.110, 0.037) and the round-2 maxima (0.123 for L05.H07, 0.012, 0.044).
- **Reproduction gate:** 2.7e-6 and 3.2e-4 are correct, and 103's archive was reproduced bit for bit.
- **Confirmation G0:** identity maxima 1.8e-6, 2.1e-6, 3.4e-6 against tolerances 1e-3, 0.030, 0.047; agreement within 2.2e-16.
- **Refused launch:** 2.06 GiB < 2.25 GiB (`confirm-106.log`); the launcher then measured 2,501,754,880 bytes (2.33 GiB).
- **Durable copies:** every sha256 in `~/myprojects/neural-decompiler-backups/experiment-106/` matches `outputs/`.
- **Reviews:**
  - three design reviews, with B1 as stated;
  - code reviews GO WITH FIXES, GO WITH FIXES, then GO;
  - all six phase integrity reviews PASS WITH NOTES.
- **Commits and repository state:**
  - every commit hash and its contents are as stated;
  - only `position_test.py` was added under src/, and no scientific path changed after 63a087b;
  - nothing is pushed, and no paper or claim file changed.
- **Quotes:**
  - The §8 quote is verbatim, with a marked ellipsis.
  - The 105 quote is verbatim, minus "(§12)".
  - Paper II v3 l.46 is verbatim.
  - "the user does the human linguistic check" and "about equally likely" are verbatim.
  - The user-check deviation and the "row 707 most" statement are accurate.
  - 104's `NOT_SHOWN_NEEDED` is correct.
  - 008's "attended normally" and "0.07–0.29" match 008's README (T/R1); see N5.

**Item 3:** "That reading now applies to all three models" is supported. The §8 condition (CUE_READ, content, d1 CARRIES) holds in all three, and the quote keeps "within the limit of §9". The overclaim is in the paper II sentence (S4).

## SHOULD-FIX

**S1. The scope "quote" is not verbatim (l.20–24).**
- *Evidence:* run.py:82–86 `SCOPE` is carried identically by frames-106, reproduction, exploration-106, preregistration-lock, confirm-result and report.md. The report's version:
  - drops "; joint and value only";
  - replaces "where the read heads take the cue's information from at distance 2, not the model's algorithm" with "exploration on E₆ (C₃'s gradable frames), confirmation on C₆; not the model's algorithm";
  - drops the limit "; no claim beyond the inserted word, the template and the three models".
- *Fix:* Scope (every runner record and `report.md` carry it): "106 v1; coordinated one/two noun-number agreement on Pythia-70M/160M/410M-deduped; 103's frozen reads (T70, T160, T410); the cue directly before the adjective (distance 1) against one inserted word, " very" (distance 2); joint head-output patching at the target, whole and split by source position (the cue, the inserted word, the target, the prefix; joint and value only); where the read heads take the cue's information from at distance 2, not the model's algorithm; no claim beyond the inserted word, the template and the three models". If wanted, add outside the quote: "Exploration on E₆, confirmation on C₆."

**S2. 410M's self part is attributed to L17.H04 as an established "two-step route" (l.101–103, 123, 198–199, 268).**
- *Evidence:*
  - Per-head arms are whole, cue and mid only (design §3 H4; `per_arm` keys). No per-head self part exists.
  - L17.H04's whole − cue − mid = 0.417 − 0.202 − 0.004 = 0.211. That is twice T's self part (0.100), so "the rest is the self part above" is numerically wrong.
  - T's self part pools all three heads, and the L07 heads also read p_t.
  - §8–§9 say this "can" be the two-step route.
  - At d1, 410M's whole already exceeded its cue part by 0.116 (0.847 against 0.731).
  - The confirm review's N5 disposition promised to present "the 410M self part as descriptive only".
- *Fix, l.101–103:* "In 410M a part of 0.100 comes from the adjective's own position (`rec_self`, T's three heads together; per-head self parts were not measured). Design §8–§9 allow this to be T's own read in two steps, but 106 does not test it. At distance 1, where only the cue part was split, 410M's whole read already exceeded its cue part by 0.12 (0.847 against 0.731)."
- *Fix, l.123:* "L17.H04's whole part (0.417) is about twice its cue part (0.202), and its mid part is 0.004. The remainder (about 0.21) is not measured by source. It is consistent with L17.H04 carrying most of T's self part, but the parts are not additive, so this is an inference."
- *Fix, l.198–199:* "In 410M, a tenth of the shift comes through T's reading of the adjective's own position (`rec_self` 0.100); which head carries it, and what wrote it there, are not measured."
- *Fix, l.268:* "Which 410M head carries the self part, and what writes the cue's effect to the adjective's position before it is read there?"

**S3. The second round is overgeneralized (l.151–153).**
- *Evidence:*
  - Design §4 caps the second round at 32 heads.
  - Heads outside T with a median d2 cue attention of at least 0.1: 16 in 70M, 37 in 160M and 82 in 410M. Only 16/32/32 were tested, each alone, on E₆ only.
  - "No head outside T reads the cue at distance 2 at T's scale" is therefore unbounded.
- *Fix:* "**Second round:** the heads outside T with the highest median attention to the cue at distance 2 (at least 0.1, at most 32 per model: all 16 in 70M, 32 of 37 in 160M, 32 of 82 in 410M), each patched alone on E₆. Their single-head `rec_cue` is at most 0.123 (70M's L05.H07, which attends to the cue more than T does: 0.81 against 0.70), 0.012 (160M) and 0.044 (410M). No tested head reads the cue at T's scale; untested heads and joint effects are not covered."
- *Also, l.176:* "…on E₆ only and capped at 32 heads per model, found no tested outside head…"

**S4. The paper II sentence is stronger than §8 (l.182–184; also l.260–261).**
- *Evidence:*
  - §8 says the limit "is lifted … for this behavior, frames and measure, within the limit of §9". The report's "the read heads are not previous-token heads" is a categorical type claim and drops that bound.
  - "carry its number" conflicts with l.194 ("Not 'the heads read number'") and with the authorization's own retraction of "they read number".
  - "the read heads" includes 410M's L07.H10. On C₆ it gives 0.366 of its attention to " very" (cue − " very" only +0.058). On E₆ it was "mixed" (−0.063; explore review N3).
- *Fix:* "**For paper II's limit:** with one inserted word (" very", before a gradable adjective), T does not behave as a set of previous-token heads. At distance 2 its heads attend past " very" to the cue (0.66 / 0.83 / 0.53 against 0.14 / 0.05 / 0.16), and the part of T's output read from the cue's position carries most of the one→two shift (0.81 / 0.73 / 0.57), in all three models. This is the preregistered reading of `CUE_READ`, content (design §8), for this behavior, frames and measure, within the limits below. Attraction to the cue is not told apart from avoidance of the verb at distance 1, and only one word was inserted. 410M's L07.H10, which carries almost nothing at distance 2, gives 0.37 of its attention to " very" (more than to the cue on E₆)."
- *And l.260–261:* "…could replace that sentence, stated with its remaining limits, as an addendum…"

**S5. One R_c number is wrong, and one drop is unmeasured (l.147).**
- *Evidence:*
  - R_c(8) = 0.1557, which rounds to 0.16, not 0.15 (0.15 is R_c(9) = 0.1525).
  - R_c(11) = 0.112 is the residual *entering* layer 11. No profile exists after the last layer, so no drop "after layer 11" is shown.
- *Fix:* "160M: from 0.98 (entering layer 3) to 0.39 after layer 3 and 0.16 after layer 7; 0.11 is still at the cue entering layer 11, where L11.H00 reads it (no profile exists after the last layer);"

**S6. The user check is summarized selectively (l.9–11, 203).**
- *Evidence:* user-check.json `deviation` and `how_asked`.
  - The chat listed each row only in its d2 "two" form, with no AI verdicts, spares or E₆ sentences.
  - The committed sheet had been sent earlier as a file, and whether the user opened it is "not known".
  - The answer was the single option "Keep all 36".
- *Fix, l.9–11:* "Before the lock, the user answered "Keep all 36" for the 36 frozen C₆ rows (`user-check.json`, `398c021`). They answered a restatement in the chat in which rules 3, 4 and 5 were worded more narrowly and each row was listed only in its distance-2 form with "two". The committed sheet, with both forms, had been sent earlier as a file; whether the user opened it is not recorded. The `deviation` field states every difference."
- *Fix, l.203:* "…on a narrower restatement of rules 3–5, from a chat listing of the distance-2 "two" forms."

## NOTEs

- **N1 (l.99):** "as strong" over-reads a non-significant difference.
  - *Fix:* "70M's whole read shows no clear drop (−0.010; the interval [−0.025, 0.002] includes 0), though its cue part is slightly weaker (−0.025 [−0.041, −0.003])."
- **N2 (l.149–150):** 160M's R_m(4) is 0.110, so "to any extent that matters" is too strong.
  - *Fix:* "small at every layer: at most 0.018, 0.110 (160M, entering layer 4; ≤ 0.035 from layer 5 on) and 0.037; T reads almost none of it (`rec_mid` ≤ 0.016)."
- **N3 (l.85–87):** Add in place: "(A head that avoids the verb, the offset-2 token at distance 1, would also show a rise; §9.)"
- **N4 (l.84):** Replace "the number travels" with "the effect travels", to match l.194.
- **N5 (l.196–197):** Name 008's measure.
  - *Fix:* "In 008 (E-patch signal fractions on 18 frames of 005–007), 70M's L03.H04 attended to a, this and another as much as to the reference cue (0.87–1.24), while its output carried only 0.03–0.19 of the plural cue's signal (0.07–0.29 of its own input's, T/R1)…"
- **N6 (readability):**
  - Define rec: "rec = ½(ins + blk), the fraction of the one→two shift Δc_full that a patch moves; ins = Δc(install)/Δc_full, blk = 1 − Δc(block)/Δc_full".
  - Rename the table row "share difference" to "cue's share at d2 − offset-2 share at d1 (paired median)".
  - Define C₃ (103's confirmation set) and G0.
- **N7 (l.223):** "the float32 floor" is the reproduction review's attribution, and for 410M it was not tested directly. Say so.
- **N8 (integrity):**
  - The final GO covered freeze → reproduce → explore.
  - The first wrapper (2.5 GiB threshold) was stopped before it launched anything.
  - The records table's code row should list `8f2a34f, c425dc7, 63a087b` (the launcher came in 8f2a34f).
- **N9 (l.12–13):** The records' qualifier string does not name the deviation; this report adds it (lock review N3, confirm review N4). Say so.
- **N10 (l.49–50):**
  - *Fix:* "The table's 'met' is `prediction_met` (label only). The predicted qualifier also equals the observed one (no separate field), and `distance_prediction_met` is true."
- **N11 (l.231–233):** Optionally add that the assistant's memory file for 106 also held the results and was not shown (user-check.json `blindness.note`).
- **N12 (l.104):** Optionally say "sum of the part medians"; the median of the per-frame sums is 0.84/0.75/0.70.

---

**The re-check of the revised report** (report received 2026-10-22 10:13 EEST):

**Re-check of the revised final report: ACCURATE WITH CHANGES.** Two NOTEs remain, one of them optional. There are no BLOCKERs or SHOULD-FIXes.

This is an independent AI re-check by a separate Claude agent, not human validation. It was read-only: no file was modified, and no phase, launcher or model ran.

**Verified as applied:**
- **S1:** the scope is now verbatim (it equals `SCOPE` and every record's `scope`). "Exploration on E₆, confirmation on C₆." stands outside the quote.
- **S2:** the self part is T's pooled part, and per-head self is stated as not measured. The d1 gap 0.12 (0.847 − 0.731), L17.H04's remainder (≈ 0.21) as an inference, and the open question are all correct.
- **S3:** the 16/16, 32/37 and 32/82 counts recompute from `attention_all`. L05.H07's 0.81 against T's 0.70 is correct.
- **S4:** the paper II paragraph is correct (0.66/0.83/0.53 against 0.14/0.05/0.16; 0.81/0.73/0.57). L07.H10 gives 0.37 to " very" on C₆ and more to " very" than to the cue on E₆ (0.406 against 0.344).
- **S5:** the R_c values are correct.
- **S6:** the user-check wording matches `user-check.json` `deviation`/`how_asked`.
- **The twelve NOTEs are applied:**
  - 008's figures (0.87–1.24; 0.03–0.19; T/R1 0.07–0.29) match its README.
  - The rec/ins/blk definitions match `md2.shares`.
  - The final GO's scope, the stopped 2.5 GiB wrapper, the code row and the memory file all match the records.
- **Other checks:**
  - The §8 quote is still verbatim.
  - The new reference `evidence/report-2026-10-22/integrity-review.md` (N1–N6, PASS WITH NOTES) exists, and its dispositions match the text.
  - No leftover overclaims remain ("two-step route", "the rest is the self part", "not previous-token heads", "carry its number", "as strong", "any extent").

**Remaining:**
1. **NOTE (a number in the wrong context; it came from my own earlier suggested fix):** l.177 in the E₆ section says "T reads almost none of it (`rec_mid` ≤ 0.016)". On E₆, T's `rec_mid` is 0.021 / 0.010 / 0.005; 0.016 is the C₆ maximum.
   - *Fix:* "(`rec_mid` at most 0.021 on E₆ and 0.016 on C₆)".
2. **NOTE (optional):** the per-head section (l.129–130) does not carry §9's H4 caveat, which the `report.md` review's N5 disposition cites.
   - *Fix:* add "For a multi-layer T, each patch uses fixed values from the plain runs, so a later head does not respond to an earlier one's patch, and a later head's parts can carry what an earlier head wrote at the adjective (§9)."

---

## Dispositions (by the assistant)

- **The review's S1–S6 and N1–N12** were all applied, in the revision the re-check verified (its "Verified as applied").
  The same revision applied the `report.md` review's N1–N6 (`evidence/report-2026-10-22/integrity-review.md`).
- **The re-check's note 1:** applied. The E₆ section now reads "`rec_mid` at most 0.021 on E₆ and 0.016 on C₆".
- **The re-check's note 2 (optional):** applied. The per-head section now carries the reviewer's sentence on §9's caveat
  for a multi-layer T.

The committed final report is the re-checked revision plus these two edits.
