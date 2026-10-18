<!-- The reviewer (an AI subagent) could not write files ("Subagents should return findings as text"); the assistant saved its returned text here verbatim. -->

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of `report.md`, `evidence/report-2026-10-18/` and `evidence/final-report-2026-10-18.md` (HEAD `1a19d0c`), 2026-10-18

## What I checked
- **Script `r1`** (read-only; no model; nothing written):
  - it re-renders `report.md` by running `Runner.report`'s body without its write: it recomputes every score and the answer from `confirm/*.pt`, then calls `render_result`;
  - it recomputes all 150 bootstrap intervals (3 models × arms × rec/ins/blk) with my own nearest-rank code: a fresh seed 20261017 per interval, 10,000 resamples, and the ⌈pN⌉-th smallest.
- **I read the final report line by line** against the records and my earlier reviews.
- **I checked the scratch folders** that the operational note names.
- **Afterwards:** `git status` shows only the three expected untracked paths.

## Verdict
- **`report.md` and `evidence/report-2026-10-18/`: GO as they are.**
- **The final report: GO after the 6 required wording fixes below.** Fix 6 adds errata for errors in two of my own committed reviews; F3 and F4 correct errors I introduced.
- Nothing in it overclaims composition, the model's algorithm or human validation. But three numbers are wrong, one sentence about Holm is misleading, one about DLA overstates the negative, and one claims a verification is recorded where it is not.

## (1) `report.md` and its run record
- **`report.md` is exactly what `Runner.report` renders.** The re-rendering is byte-identical (10,889 bytes), and every score and the answer recompute (G0).
- **All 150 bootstrap intervals** equal my independent nearest-rank computation.
- **Its content:**
  - the three labels and the baseline family;
  - the discovery section: stages and coverages, the greedy curve (D1 0.489, 0.792, 0.830, 0.878, 0.927), MD-1's 2-prefix at 0.488, and all ten robustness cells;
  - each model's precondition, CARRIES, decisive and baseline results, and the measured minimum rec beside its predictions (p70 0.611, p160 0.701; p410 has no prediction);
  - MD-1's rule for 70M, every arm's medians with their intervals, and T against all heads;
  - the closing caveat.
- **The run record:** `head` `1a19d0c…`, exit 0, 6 s, no model load, no refusal. Its only writes are the run lock and `report.md` (`.part` and rename). There was no state write, because no run mark needed settling.
- **Cosmetic only:** the 410M section has a doubled blank line (it has no prediction line), and the baseline family is printed as a dict.

## (2) The final report, line by line
**Correct, and matching the records:**
- **Status, scope, records and reviews:**
  - the status, the scope string, the authorization, the human check "in four answers", and "every review … AI, not human validation";
  - the question, the labels and the "what it answers" column (with "the same-layer control", not "random"), and the records table.
- **The discovery's numbers:**
  - behavior 36/36; the stages and heads; L17.H04 0.489, L07.H02 0.140, L07.H10 0.009;
  - T, j* = 2 and D2 0.807;
  - "eight of the ten robustness cells give the same set; joint +0.1 adds L23.H13; coverage 0.3 needs an unmeasured joint". This is right: **my discovery review's "Nine cells give T" was wrong** (see F6).
  - 17,856 runs in 1 h 12 min; G3 1.5e-6.
- **The confirmation's numbers:** the table (0.850 [0.825, 0.863] / 0.945 / 0.755, and so on), the context arms, the leave-one-stage-out values, the R medians, and the predictions, including H4's minimum of 0.611.
- **The separation of correlation, prediction, localization and causality** is sound:
  - "read" is stated as correlational;
  - causality is limited to joint head-output patching, this template and this measure;
  - "not … the model's algorithm, nor … how the heads compose (none is tested)".
- **The limits are stated faithfully:** R forced in 410M (and in effect in 70M; random at two of 160M's layers); B-DLA and B-TOP not beaten, sharing T's two main heads; the marginal third head; B-1L containing L17.H04; H3 as a replication of a post hoc finding; generality; C₃ against D (3 of 33 verbs shared).
- **Integrity:** "2,736 contrasts" is right (R0 144 + profile patches 864 + head patches 1,728; the earlier "3,888" was not). "No deviation from the design occurred in any phase" is accurate as far as I can verify: §6.6's quantities are all present, and every phase ran once by its rules.
- **The operational note is consistent with what remains, as far as can be checked:**
  - `scratchpad/pt` and the `exp101/confirm-launcher-review` clone are gone;
  - `exp102-recheck4–7` and `exp102-rereview-b` keep their `REVIEW.md` and scripts, and their subdirectories were removed at 18:54, when discover was launched;
  - git shows no repository change.
  - The "about 4 GB" cannot be verified after the deletion.

**Required fixes** (exact text):
- **F1 (l.49–50):** "then 0.831, 0.878 and 0.927" → "then 0.830, 0.878 and 0.927". The exact value is 0.83045, and `report.md` shows 0.830.
- **F2 (l.53–54):** "Its own 2-head prefix on L17 reaches only 0.489." → "Its own 2-head prefix on L17 reaches only 0.488 on D1." The prefix is 0.48846; 0.489 is L17.H04's singleton.
- **F3 (l.95):** "and ≥ 0.70 in every frame." → "and at least 0.698 in every frame." 410M's minimum per-frame rec is 0.6984. My confirmation review made the same error (F6).
- **F4 (l.69–70):** "Each win count of 36/36 has an exact one-sided sign-test p of 2⁻³⁶. Holm passes in both families wherever the precondition and CARRIES gate it." → "Each win count of 36/36 has an exact one-sided sign-test p of 2⁻³⁶ and passes Holm in its family (decisive: R, and B-1L for 160M and 410M; baseline: B-ATTN). On 410M, B-DLA (8/36) and B-TOP (9/36) do not pass (no force)."
- **F5 (l.123–124):** "It does not choose a better set than DLA did here." → "It is not shown to choose a better set than the DLA ranking here: T is higher by a median 0.065 per frame, but by more than 0.10 in only 8 of 36 frames."
- **F6 (l.139–140, and one new bullet in Integrity):**
  - "a focused verification, all verbatim in the specs folder. Their findings were fixed before any phase ran." The verification of `9c18253` (V-1 to V-7) is **not** in the repository; only the design's errata cite it. So either:
    - record it verbatim in `2026-10-18-experiment-103-implementation-reviews.md` (scratch `VERIFY.md`, sha256 `11744d6c584f7b4921bc11d84b455774722fbd606b94da78eb8f3186b4fb3a7c`), as was done for the other reviews; or
    - reword it as: "…two AI implementation reviews, verbatim in the specs folder, and a focused AI verification of `9c18253`, cited in the design's errata. Their findings were addressed before any phase ran: fixed, or deferred with stated reasons (N-1(b), N-12, N-15; S-6 was operational)."
  - **Add:** "Errata to two AI integrity reviews (their texts are kept verbatim): the discovery review's 'Nine cells give T' should read eight (joint +0.1 adds L23.H13; coverage 0.3 is unmeasured), and its L7 coverage 0.4924 should read 0.4926. The confirmation review's '≥ 0.70 in every frame' should read 'at least 0.698'."

**Recommended** (precision; not blocking):
- **l.46:** "covered 0.492 of Δ₇" → "covered 0.493 of Δ₇" (0.49260).
- **l.94:** "from spent-style data (D) alone" → "from its own runs on D alone (102's 36 discovery frames, which 410M had never run)".
- **l.100:** "Both depths are needed" → "Both depths contribute". This avoids a mechanistic reading of "needed".
- **l.104–105:** add "a median": "gives a median 0.945 of the shift … removes a median 0.755 of it".
- **l.41–43:** after "drops twice", add "and declines gradually between them (0.705 → 0.580 over L8–L17, in steps below the 0.05 floor, the largest 0.049 at L15)".
- **l.144:** "O_EXCL sentinels" → "O_EXCL sentinels for the model phases and the freeze" (`lock` and `report` have none, by the launcher's design).

## (3) Anything else
- **Nothing implies composition, the model's algorithm, generality beyond the scope string, or human validation.** "A prospective, blind prediction of where the effect lives" (l.96) is acceptable within the measure.
- **Both of my review errors** (nine cells; ≥ 0.70) sit in committed, verbatim evidence files: `evidence/discover-2026-10-18/integrity-review.md` l.52 and `evidence/confirm-2026-10-18/integrity-review.md` l.77. Correct them by errata (F6), not by editing those files.

## GO / NO-GO
- **Commit `report.md` and `evidence/report-2026-10-18/`: GO.**
- **Commit `evidence/final-report-2026-10-18.md`: GO after F1–F6.** The recommended fixes are optional. If you choose to record the verification verbatim (F6), commit it in the same commit.
