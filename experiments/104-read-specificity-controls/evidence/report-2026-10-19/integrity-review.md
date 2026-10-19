<!-- The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim. -->

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104: integrity review of `report` and the final report (HEAD `ab10ec0`)

## Verdict
- **Commit `report.md` with `evidence/report-2026-10-19/`: GO.**
  - The committed `report.md` is exactly what `Runner.report` renders: byte for byte, sha256 `70ed7e05…`.
  - G0 passes for all three models and for the answer.
  - My own independent recomputation of every descriptive section matches line for line.
  - The run record is clean.
- **Commit the final report: NO-GO as written. GO once the required fixes R1–R9 below are applied.**
  - Every number I checked is correct.
  - The problems are in the wording:
    - one prediction miss reported selectively;
    - one wrong statement about a review;
    - post hoc counts turned into a conclusion;
    - three phrasings that overstate;
    - an incomplete list of review notes that were not applied;
    - a missing qualifier: the result rests on one blind transfer.
  - None of these touches a label.

## What I checked and ran
- **Where:** all scripts are in `…/scratchpad/verify104-report/`. They ran with `.venv/bin/python -I -B` and `HF_HUB_OFFLINE=1`, loading one `.pt` at a time (peak memory 482 MB).
- **`rerender.py`** reproduces the body of `report()` (`run.py:1321–1354`) without the run lock and without the write.
  - It loads the state and checks that there is no `running` mark, so `_recover` is a no-op.
  - It checks that `confirm-result.json` verifies.
  - It checks the lock: committed, and its sha256 equals the result's `lock_sha256`.
  - It checks each `.pt` sha256, then runs `Runner.score(Runner.recoveries(…))` and compares canonically with the stored scores, then does the same with `Runner.answer`.
  - It then calls `render_result` with the same header and trailer.
  - It ran under an audit hook that refuses any write, rename, removal, mkdir, chmod, utime, link or temporary file inside the repository. This is stricter than the launcher's hook: it covers `.git` and `.venv` too.
  - `TransformerBridge.boot_transformers` was replaced with a refusal, so no model could load.
- **`indep.py`, run under the same hook:** my own scorer.
  - It imports no runner, `md1`, `md2` or `neural_decompiler` code.
  - It reads the contrast vectors with `torch.load(weights_only=True)` and computes Δc with exact `math.fsum` means.
  - It implements design §4–§6 itself: nearest rank ⌈0.95n⌉ over all draws, repeats included; ½(ins + blk); weak frames.
  - Its bootstrap follows the documented rule: a fresh `torch.Generator().manual_seed(20261017)`, 10,000 × n indices, and the 250th and 9,750th of the sorted medians.
  - It rebuilt every line of `report.md`'s descriptive sections and checked that each appears verbatim in its model's section.
- **Other checks:** `git --no-optional-locks` for history and blobs, `shasum` for digests, and `snapshot.py` for the sizes and mtimes of all 75,231 paths, before and after.
- **Not done:** I loaded no model, ran no pytest, ran no runner phase and did not re-run `report`.
- **Disclosure.** My first two commands included a plain `git status`, at 10:10:40Z and 10:16:49Z. Plain `git status` takes and releases `.git/index.lock`, so the `.git` directory's mtime changed. Nothing else did:
  - no file, the index (mtime still `ab10ec0`'s commit time), HEAD or any ref changed;
  - every later git call used `--no-optional-locks`;
  - from my snapshot after that call to the end, the tree is identical.

## 1. `report.md`
- **Byte-identical.**
  - The re-render is 43,622 bytes with sha256 `70ed7e05098f260858a184db31188b5fe7f0dfe7b3179c2af42eb200136d7752`, equal to the file.
  - G0 passes for p70, p410 and p160 (score canonical equality), and for the answer.
  - The hook refused nothing. The only subprocesses were the two read-only git calls of `committed()`. No weights file was opened, and the `.pt` files were opened read-only.
- **Independent recomputation: 0 mismatches.** The rebuilt lines were:
  - all set rows (68, 73 and 71 table rows per section, including the five largest null sets with their draw counts and proxies, and the 36 frame rows);
  - the rec, ins and blk bootstrap intervals;
  - the nulls' per-frame median, 95th and maximum;
  - the "T > null" counts;
  - the N-ALL, N-CUE and N-BEST summary lines;
  - the margin-0 counts.
- **Float agreement with the runner:** per-set values differ by at most 5.5e-16. The bit-identical counts (4,298, 9,227 and 11,132) are exactly those the confirm review reported.
- **Exact p-values, recomputed:**
  - 36 wins: 1/2³⁶;
  - 35: 37/2³⁶;
  - 33: 7807/2³⁶;
  - 18: 19448653009/34359738368;
  - 11 and 10: 17082536771/17179869184 and 17146083485/17179869184.
- **Holm** at 1/40 gives the printed decisions.
- **Every descriptive item of design §2 and §5 is present.** There are no weak frames: Δc_full ranges over [−5.83, −1.35] for 70M, [−9.22, −4.97] for 410M and [−7.04, −3.89] for 160M.
- **No defect.** Note: the run record does not carry `report.md`'s digest; this review records it.

## 2. The run record (`run-report-2026-10-19T100745.831760Z.json`, sha256 `9f226aed…`)
- **Exit and loads:** exit 0 at head `ab10ec0`, 10:07:45–10:07:57Z. `allowed_models` is {}, `model_loads` is [] and `refused` is [].
- **Writes, all allowed:**
  - `outputs/experiment-104/.run.lock` (an `a+` open; the file is still empty with its old mtime);
  - `.report.md._rzkra4b.part`;
  - its rename to `report.md`.
  - There was no state write, which is correct.
- **Digests equal the HEAD blobs and the working tree:**
  - launcher `361ee344…`;
  - `run.py` `d203b150…`, which is also the lock's `runner_sha256`;
  - 103's runner `83df4d78…`.
- **No later code change:** no commit after `2a09a3d` touches `run.py` or the launcher, and none since `56ae875` touches `src/`, 102's runner or 103's runner.
- **One record per phase:** each of the five phase folders holds exactly one run record, all with exit 0 and nothing refused. The freeze, reproduce and confirm folders have their sentinels.

## 3. The backup (integrity section)
- **The copy exists** at `/Users/gaborhorvath-ulenius/myprojects/neural-decompiler-backups/experiment-104/`. Its sha256 values equal `outputs/experiment-104/` for all five files:
  - `results.json` `ea423f31…`: in the confirm commit message in full;
  - p70 `42b7e2ec…`, p410 `d833a89f…`, p160 `4c421cd5…`: by prefix in the commit message, in full in `confirm-result.json`;
  - `reproduce-a1.pt` `de47e97d…`: in full in `reproduction.json` and the reproduce review, and in no commit message (see REC-7).

## 4. The final report, checked against the records
**Verified correct:**
- **T's numbers:** medians, intervals and minima (0.750 / 0.762 / 0.788; 410M's is 0.74997).
- **The null summaries and wins.**
- **Median T − null:** 0.855/0.813/0.729, 0.840/0.791/0.751 and 0.834/0.757/0.757.
- **Smallest gaps to N-BEST:** 0.507, 0.610 and 0.612. No disjoint triple, among all 153 in 410M including B-ATTN, comes within 0.5; the largest is 0.243.
- **The member and selection tables;** margin-0 counts 36/36 for the members and 30 and 31 for selection.
- **The descriptive arms;** U-CUE has 97, 33 and 18 heads.
- **Post hoc counts:** 21 at a 0.08 margin and 30 at 0.05.
- **The measure:** T's rec is above 1 in one 160M frame (1.039); the frame closest to weak is −1.35.
- **The integrity numbers:** 444 = 3 × 148 reproduce runs, with largest differences 0.0; the accounting is planned = executed with `void` [], and each ledger digest equals its manifest digest.
- **Every commit hash in the records table** exists and holds what is said. Two nuances:
  - `517cc54` is the first authorization; later answers were appended in `d359671`, `3d79616` and `70e7642`.
  - `2a09a3d` also holds the verbatim re-check.
- **The scope string** is verbatim.
- **"No phase deviated from design revision 4":** I found no deviation in the records. C₄'s 36 frames, the model order, the counts, the statistics and the bootstrap all match.

**Findings:**
1. **The N-ALL prediction miss is reported selectively** (`final-report…md:132–133`, `:155`).
   - The report gives the per-frame maximum only for 70M. Against the design's own predicted levels (0.002 / 0.011 / 0.013):

     | model | median frame | maximum frame | frames above 2× |
     |---|---|---|---|
     | 410M | 1.6× | 3.1× | 10/36 |
     | 160M | 1.3× | 2.8× | 10/36 |
     | 70M | 2.3× | 6.0× | 21/36 |

   - Against the lock's unrounded proxy for 410M (0.00152), 410M's median frame is 2.1× and 19 frames exceed 2×.
   - N-CUE exceeds 2× in one 70M frame (2.1×).
   - None of this has force, but "70M's misses" implies the others held.
2. **"Found no defect" is wrong** (`:235–236`).
   - The freeze review found no blocking defect, with 8 non-blocking notes.
   - Its note 1 is a gap in R1, one of the very fixes that ran unreviewed.
   - The re-check had also said the runner fixes "can follow the freeze".
3. **Post hoc counts are turned into a conclusion** (`:190–193`). "So the rankings are slightly worse, not equal" rests on post hoc margin-0 counts. "MD-2's shown advantage … nil to small" mixes what was shown (nil) with what is descriptive (small).
4. **"Q3: answered negatively"** (`:55`) turns `NOT_BEATS`, "not shown", into a negative answer. Design §6 reads it as "a simple ranking does about as well; MD-2 is not shown to select better".
5. **"Two of the three are each necessary"** (`:66`) upgrades `NEEDED` within T to "necessary".
6. **The headline answer omits that it rests on one blind transfer** (`:64`, Generality `:202–206`). 103's final report listed "one blind transfer"; 104's drops it.
7. **The list of review notes not applied is incomplete** (`:238–239`). It names only freeze note 1. Also recorded and not acted on:
   - freeze notes 2–5, 7 and 8;
   - reproduce notes 2–4 (left for the next runner);
   - lock notes N1–N3. The lock review's footer says these were recorded "for the report". N3 corrects design §10's "about 8 %": that holds per drawn head, and per 3-head set it is 21 %.
   - confirm's run-id note.
8. **"Recover less than a quarter of the shift"** (`:125`) is true only of the medians. U-OUT exceeds 0.25 in 14, 2 and 6 frames; its maximum is 0.38, in 410M.
9. **"In four answers"** (`:5`, `:220`) is inaccurate. The check file holds two of the user's four answers: the 2026-10-18 check and the fourth answer.

## 5. Readings
- **Q1 is faithful.** It is "answered", with what is still open listed.
  - "No such set reaches 0.25" is correct for 410M (0.243). It would not hold for 70M, where the largest draw is 0.253, but the sentence is about T₄₁₀.
- **Q2 is faithful and properly hedged.** The margin-0 count is correctly called preregistered and descriptive (§5), and "unnecessary" is explicitly avoided.
- **Q3:** the content is faithful, but the heading overreaches (finding 4).
- **The overall answer** is justified once findings 5 and 6 are fixed. "Not shown to choose better heads than ranking heads by their D1 effect" is right.
- **What is not claimed:** nothing claims composition, the model's algorithm or human validation. C002 and C003 are explicitly unchanged.
- **Separation:** correlation, prediction, localization and causality are kept apart, and causality is limited to total effects at p_t.
- **Partly selective:** the N-ALL miss (finding 1). 410M's N-BEST below its proxies, the weakness of N-BEST and T's incompleteness are all reported.
  - In fact all four N-BEST sets measured below their proxies.

## Required wording fixes (old → new)
- **R1, lines 132–133.** Old:
  ```
  - **N-ALL's per-frame 95th percentile:** predicted near the proxies (0.002 / 0.011 / 0.013), "up to about 2×". Measured
    0.003 / 0.014 / 0.029. **70M's misses the 2× bound:** 2.3× at the median frame and 6× at the maximum. This has no force.
  ```
  New:
  ```
  - **N-ALL's per-frame 95th percentile:** predicted near the proxies (0.002 / 0.011 / 0.013), "up to about 2×". Measured
    0.003 / 0.014 / 0.029 at the median frame (1.6×, 1.3×, 2.3×) and 0.006 / 0.031 / 0.078 at the maximum (3.1×, 2.8×,
    6×). **The 2× bound is missed at the median frame in 70M and in individual frames in every model** (10, 10 and 21
    of 36 frames; against the lock's unrounded 410M proxy, 0.0015, 410M's median frame is 2.1× and 19 frames exceed
    2×). N-CUE exceeds 2× in one 70M frame. None of this has force.
  ```
  Line 155. Old: `  - 70M's N-ALL level exceeded its stated range, which has no force.` New: `  - N-ALL's level exceeded its stated range at the median frame in 70M and in individual frames in every model, which has no force.`
- **R2, lines 235–236.** Old: `The freeze's integrity review then covered both, and found no defect.` New: `The freeze's integrity review then covered both and found no blocking defect; of its 8 non-blocking notes, note 1 is a gap in one of those unreviewed fixes (R1, the re-run route after an environment mismatch).`
- **R3, lines 190–193.** Old: `So the rankings are slightly worse, not equal.` and `Across the three models, MD-2's shown advantage over cheap rankings is nil to small.` New: `Descriptively, the rankings' triples measured slightly below T; NOT_BEATS does not mean they are equal, and these counts do not show that MD-2 selects better.` and `Across the three models, no advantage of MD-2 over the cheap rankings is shown (410M NOT_BEATS; 160M and 70M COINCIDES); descriptively, the 410M difference is small (a median of about 0.06).`
- **R4, line 55.** Old: `- **Q3 (selection): answered negatively, as predicted.**` New: `- **Q3 (selection): not shown, as predicted.** MD-2's set does not beat either ranking at the preregistered margin (NOT_BEATS); per design §6, a simple ranking does about as well.`
- **R5, line 66.** Old: `and two of the three are each necessary.` New: `and two of the three are each NEEDED within the set.`
- **R6, line 64.** Old: `- **Within this scope, yes.**` New: `- **Within this scope, and in one blind transfer (410M), yes.**` Also add a Generality bullet after `:204`: `  - one blind transfer (410M).`
- **R7, lines 238–239.** Old:
  ```
  - **Not applied, with reasons recorded:** the freeze review's note 1, a hardening of the re-run route after an
    environment mismatch. That path was never taken: the gate passed on its first attempt.
  ```
  New:
  ```
  - **Not applied, with reasons recorded in each review's footer:** the freeze review's note 1, a hardening of the re-run
    route after an environment mismatch (never taken: the gate passed on its first attempt); its notes 2–5, 7 and 8 and
    the reproduction review's notes 2–4 (left for the next runner); the lock review's N1–N3 (N3: design §10's "about 8 %"
    holds per drawn head; per 3-head set it is 21 %); and the confirm review's run-id note.
  ```
- **R8, line 125.** Old: `recover less than a quarter of the shift.` New: `recover a median of less than a quarter of the shift (above 0.25 in 14, 2 and 6 of 36 frames; at most 0.38, in 410M).`
- **R9, lines 5 and 220.** Old: `in four answers` (both places). New: `in two of the user's four answers (the 2026-10-18 check and the fourth answer)`.

## Recommended (non-blocking)
1. **`:156`:** "a second prospective replication" → "a second prospective test on fresh frames (after 103's C₃), by the same pipeline and template; not an independent replication".
2. **`:154`:** design §1 named three genuinely uncertain answers (M-410, M-160, SEL-410). Say that SEL-410 resolved as expected.
3. **`:59`:** "within a median 0.06" → "within a median of about 0.06 (0.057 and 0.063)".
4. **`:185`:** the interval [0.073, 0.129] used the review's own generator. Under the design's bootstrap rule (seed 20261017) it is [0.071, 0.129]. Cite that, or label the source.
5. **`:68`:** "where MD-1 stopped (102)" mixes two cases. Say "in 410M, where MD-1's rule would have stopped (103's discovery record); on 160M, where MD-1 stopped (102), MD-2's read was found after 160M's data shaped MD-2".
6. **`:138`:** after 0.535, add "(above the predicted range; NEEDED as predicted)".
7. **`:241`:** the full digests are in `confirm-result.json` and `reproduction.json`; the confirm commit message has the state in full and the `.pt` files by prefix. Say so.
8. **Add an errata line, as 103 did:** the confirm review's "rec ≥ 0.75 in every frame" should read "at least 0.74997 (0.750)".
9. **Generality:** note that T₁₆₀ is a post hoc read (103's H3), now tested prospectively a second time.
10. **Small precision fixes:**
    - "independent sets of fresh frames" → "disjoint";
    - "carry 0.225" (`:160`) → "a median 0.225";
    - `:151`: the design's predictions were committed (`70e7642`); the lock binds the sets, draws, thresholds and proxies;
    - the headline could point to N-BEST being a weak test.

## GO / NO-GO
- **`report.md` + `evidence/report-2026-10-19/`: GO.**
  - Commit the exact bytes: `report.md` `70ed7e05…` and the run record `9f226aed…`.
  - Save this review verbatim in that folder.
  - Touch no scientific path, and keep `ab10ec0` an ancestor of HEAD.
- **The final report: GO only after R1–R9.** The edits are wording-only. If any change goes beyond these lines, check it against §4's numbers again before committing.

## Digests of the reviewed bytes
- `report.md`: `70ed7e05098f260858a184db31188b5fe7f0dfe7b3179c2af42eb200136d7752`
- `evidence/report-2026-10-19/run-report-2026-10-19T100745.831760Z.json`: `9f226aed2a158a89086a8aaa5414fee4751a65f98266e513fdf3d73492e73409`
- `evidence/final-report-2026-10-19.md`, as reviewed, before the fixes: `a40d94f396d81889760936c3f3f3969cd283a10e993df1fd9bb9758be225c70f`

---

**What the assistant did with this review (2026-10-19).**
- Committed `report.md` and the run record with exactly the reviewed bytes. Their digests were re-checked before the commit.
- Applied R1–R9 to the final report, and recommended fixes 1–10, with these deviations:
  - R6's Generality bullet also carries recommendation 9;
  - R3's second sentence is split into two bullets;
  - recommendation 4 cites the design-rule interval [0.071, 0.129], which the assistant recomputed with `md2.bootstrap_interval`.
- Before the commit, the assistant independently recomputed the new numbers taken from this review:
  - U-OUT above 0.25 in 14, 2 and 6 frames, at most 0.382;
  - N-ALL at 1.59×, 1.26× and 2.27× at the median frame, and 3.10×, 2.84× and 6.01× at the maximum;
  - 10, 10 and 21 frames above 2×;
  - against the unrounded 410M proxy (0.001519), 2.09× at the median frame and 19 frames above 2×;
  - N-CUE above 2× in one 70M frame.
