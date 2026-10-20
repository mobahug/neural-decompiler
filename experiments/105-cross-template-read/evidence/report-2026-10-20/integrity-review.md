# Experiment 105: the AI integrity review of the report (2026-10-21), verbatim

The review covered `report.md` (sha256 `7057e2b82a646f42e348ca22282cb672822b8c252df61709030b273d47f0cbff`) and this
folder's launcher run record, at HEAD `24b0b46`. Both were committed as reviewed. `report.md` is the runner's frozen
rendering; the misreading risks below are addressed in the final report (`evidence/final-report-2026-10-21.md`).

*This is an AI review (Claude), read-only. It is not human validation.*

## Verdict: COMMIT

`report.md` and `evidence/report-2026-10-20/run-report-2026-10-20T221617.664163Z.json` can be committed. `report.md` is exactly what the runner renders from the committed records: I reproduced it byte for byte in memory, by two routes. All six checks pass, and nothing in `report.md` is wrong. Below are one NOTE and the misreading risks. Their fixes go in the commit message or in the final report; `report.md` itself stays frozen.

## Findings

**N1 (NOTE): bind the rendering in the commit message.** The run record lists the writes but not the content digest.
- **Fix:** add "report.md sha256 7057e2b82a646f42e348ca22282cb672822b8c252df61709030b273d47f0cbff, reproduced byte for byte in memory from the committed records at 24b0b46."

**N2 (NOTE): the confirmation review's 160M Spearman is off by one in the third decimal.** It gives +0.149; the exact value is 0.148459, so `report.md`'s 0.148 is correct.
- **Fix:** the final report quotes 0.148 (or 0.15). Leave the committed review as it is.

**Misreading risks in `report.md` (check 6), each with its fix for the final report:**

- **M1. `READ_SET_SPECIFIC` belongs to T₂, not T₄₁₀.** On line 61 the label appears unprefixed inside the p410 answer, beside `x_label`.
  - **Fix:** add "T₄₁₀'s `X_READ_TRANSFERS` rests on CARRIES and one null, N-BEST = {L22.H11, L23.H11, L23.H13} (median rec 0.134). It was never tested against N-ALL or N-CUE, and §8 never calls it `READ_SET_SPECIFIC`. p = 2⁻³⁶ reflects how weak that null is."
- **M2. "Invariant to the frame" (line 13) holds for the labels, not the size of the effect.**
  - **Fix:** next to the reading row, add "T₄₁₀ on C₂: median rec 0.822 [0.801, 0.841] vs 0.858 on C₄. Paired median −0.051, lower in 26/35 pairs. blk 0.731 vs 0.791; ins 0.932 vs 0.950. B-DLA (T₄₁₀ ∪ {L22.H11}) is higher in 36/36 frames by a median of 0.038. DLA-TOP6 is higher by more than 0.10 in 21/36 frames."
- **M3. The paired C₄ medians cover the 35 pairs, not 104's 36 frames.**
  - The values are 0.862, 0.856 and 0.860 (410M, 160M, 70M), against 104's 0.858, 0.854 and 0.861.
  - C₄ frame 198 has no partner: its C₂ row 346 was replaced by spare 374.
  - **Fix:** compare with 104's 36-frame medians, and label the 35-pair values as a subset.
- **M4. CORE_SAME includes an inert head, and one comparison is counted twice.**
  - L07.H13 has 0/36 wins and a median of −0.0005.
  - MEMBER-L07.H13 and X:T are the same set in the lock (rows 66 and 81 are identical). So T2_VS_T410 `NOT_BEATS` and MEMBER-L07.H13 are one comparison. NOT_BEATS is not an equivalence test, though the two sets agree within 0.0032 in every frame.
  - T₂'s selection is `NOT_BEATS`: B-DLA's median is 0.861 against 0.821, and T₂ wins 0/36.
  - **Fix:** state all three points.
- **M5. L07.H10 `NOT_SHOWN_NEEDED` does not mean "not needed".** Removing it lowers rec in 36/36 frames, by a median of 0.122. It is above the 0.10 margin in 22 frames; Holm's last step at α = 0.025 needs 25 (24 wins gives p = 0.033, 25 gives 0.014).
  - **Fix:** use this wording.
- **M6. 70M's and 160M's nulls and selection sets are 104's template-1 plans, verbatim** (checked: the plans and sets equal 104's lock). `report.md` does not say so.
  - **Fix:** add "T70_ and T160_ specificity on C₂ is measured against template-1 competitors; no positive-control suffix applies."
- **M7. Two different Spearman figures can be confused.**
  - The per-frame paired values (0.483, −0.143, 0.148) are descriptive. For 410M and 160M they fail the design's expectation that C₂ is "partly predictable from C₄".
  - Line 23's "Spearman D₂ vs D" (0.849 DLA, 0.594 singleton) measures agreement of the head rankings, not frames.
  - **Fix:** name the two separately.
- **M8. The scope is narrower than "the frame".**
  - Each of the 35 pairs shares its adjective token and cue ids with its C₄ frame (checked).
  - Rows 442–471 are the human check's alternates (n + 100), with the same preposition and adjective; 374 is a spare.
  - So the result is invariance to the material before the cue, in one frame with six prepositions, and §12's previous-token caveat still applies.
  - Two of the ten robustness cells are UNMEASURED, which means undecidable, not failed.
  - **Fix:** state this, and quote the frozen shifts (−3:2, −2:4, −1:16, 0:11, +1:1, +2:1), not the figures in §1 and §12.

## Verification

**1. The rendering** (`reproduce_report.py`)
- Route A used `answer`, `render_result(…, paired_reads(…))`, and `report()`'s header and footer copied verbatim.
- Route B ran `Runner.report.__wrapped__` (no run lock) with `_write_atomic` replaced by a capture. It made one captured write, to `report.md`, and returned 0.
- Both outputs are byte-equal to `report.md` (39,500 bytes, sha256 7057e2b8…).
- G0 passed in both routes:
  - the discovery re-derives from `discover-p410.pt` (55ce171d…);
  - the p70, p410 and p160 scores recompute canonically from b9c8bd52…, 2e3e3780… and 7df1055a…;
  - the answer recomputes.
- The state has no running mark, so `_recover` did nothing.

**Independent check** (`independent_check.py`, no runner import): 0 mismatches.
- All 12 inputs equal their HEAD blobs.
- The header labels match, and the answer dicts match by value.
- All 82 table rows match: heads, proxies, medians, and confidence intervals from my own bootstrap.
- The discovery lines and the T₄₁₀ and T₂ dicts match the records.
- I recomputed the paired comparison with my own `rec` formula from 104's `.pt` files. Their sha256s match 104's `confirm-result.json`, and the values equal 104's recorded rec with a maximum deviation of 0.
- With my own Spearman code the values are 0.482913, −0.143417 and 0.148459.

**2. The reading** (`report.md` lines 12–15)
- All eight reading rows and the three T2_VS_T410 readings in the runner equal design §8's text, and §8 is unchanged since 12c1d62.
- The row is (`X_READ_TRANSFERS`, `CORE_SAME`). The qualification applies because |T₂| = 4 > 3; the stage layers [7, 17] do not trigger it.

**3. The binding line:** `run.py`'s sha256 a713796b… equals the lock's `runner_sha256`, the run record's `run_py_sha256`, and both values printed in `report.md`.

**4. The run record:**
- Phase `report`, head 24b0b46 (= HEAD), exit 0, `allowed_models` {}, `model_loads` [], `refused` [], no preflight.
- Writes:
  - `outputs/experiment-105/.run.lock` (opened);
  - `.report.md.cqyf5cec.part` (opened);
  - a rename of the `.part` file to `report.md`.
- The launcher, `run_104` and `run_103` sha256s equal the files at HEAD.
- `report.md`'s mtime, 22:16:26Z, falls inside the run window (22:16:17.66–22:16:26.08Z).
- `results.json` has not been written since confirm (22:01:37Z).

**5. Repository state:**
- Only the two expected files are untracked; nothing is modified or staged, and nothing is ignored inside the experiment folder.
- Since the lock's protocol commit 1a9a11a, only the lock and confirm commits' eight experiment files have changed. No scientific path (`src/`, the 102–105 `run.py` files) has changed.

**Guard and resources**
- The audit hook was installed before torch and before the runner import. It refuses writes, renames and removals in the repository, and any subprocess other than read-only `git --no-optional-locks`.
- Refusals inside the repository: 0 in both scripts. The self-test made 7 deliberate refusals, all probing a missing directory.
- Subprocesses: 16 `git ls-files` and 16 `git diff`.
- No model weights were opened. The only Hugging Face-matching file opened was `huggingface_hub`'s `entry_points.txt` (package metadata) at import.
- Peak RSS was 586 MB.
- A snapshot of 130 files (mtimes and sizes, including `.git/index`) and `git status` were identical before and after.

Everything is in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-report/`:
- scripts: `reproduce_report.py`, `independent_check.py`;
- outputs: `reproduce-output.txt`, `independent-output.txt`, `snapshot-before.txt`, `snapshot-after.txt`.
