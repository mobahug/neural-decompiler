# Experiment 105: the AI integrity review of the confirmation on C₂ (2026-10-21), verbatim

The review covered `confirm-result.json` (content sha256 `c9af202a…`), this folder's launcher run record and sentinel,
the git-ignored measurements `outputs/experiment-105/confirm/{p70,p410,p160}.pt` (sha256 `b9c8bd52…`, `2e3e3780…`,
`7df1055a…`) and the state, at HEAD `d67befe`. Everything was committed as reviewed.

*This is an AI review (Claude), read-only. It is not human validation.*

## 1. Verdict: COMMIT

The three untracked files can be committed: `confirm-result.json`, the run record and the sentinel, with this review added as `evidence/confirm-2026-10-20/integrity-review.md`. I wrote my own scorer from the design text (`independent.py`). It reproduces every label, win count, exact p and Holm decision in `confirm-result.json`, with 0 mismatches. All bindings hold except one: the state does not store confirm's run id (N1). The three findings below are notes; none blocks the commit.

## 2. The result

**410M.** No frame is weak (Δc_full from −8.66 to −5.17).
- **Discovery:** `MD2_FOUND`. H2 is `CORE_SAME` (not exact). |T₂| = 4, stage layers {7, 17}.
- **T₄₁₀ = {L07.H02, L07.H10, L17.H04}, cross-frame label `X_READ_TRANSFERS`.**
  - CARRIES: median rec 0.822 [0.801, 0.841], ins 0.932 [0.913, 0.940], blk 0.731 [0.687, 0.772]. rec ≥ 0.50 in 36/36 frames (minimum 0.655).
  - N-BEST: from D₂'s tables, both rankings give {L22.H11, L23.H11, L23.H13} (median 0.134, per-frame maximum 0.175). T₄₁₀ wins 36/36, p = 2⁻³⁶, so it passes Holm at m = 1.
  - Members (Holm m = 3):
    - L07.H02: 36 wins, `NEEDED`.
    - L17.H04: 36 wins, `NEEDED`.
    - L07.H10: 22 wins, p = 0.1215, `NOT_SHOWN_NEEDED`. {L07.H02, L17.H04} has median 0.694; the median difference is 0.122.
- **T₂ = {L07.H02, L07.H10, L07.H13, L17.H04}, label `T2_READ_SET_SPECIFIC`.**
  - CARRIES: rec 0.821 [0.802, 0.842], ins 0.932, blk 0.732; 36/36 frames.
  - The nulls, each beaten 36/36 with p = 2⁻³⁶ (Holm passes):
    - N-ALL: per-frame 95th percentile, median 0.005, maximum 0.024.
    - N-CUE: 89-head pool, median 0.048, maximum 0.083.
    - N-BEST: {L13.H12, L22.H11, L23.H11, L23.H13}, median 0.146.
  - Members (Holm m = 4):
    - L07.H02: 36 wins, `NEEDED`.
    - L17.H04: 36 wins, `NEEDED`.
    - L07.H10: 21 wins, p = 0.2025, `NOT_SHOWN_NEEDED`.
    - L07.H13: 0 wins, p = 1, `NOT_SHOWN_NEEDED`.
  - Selection:
    - B-DLA: 0 wins, p = 1, `NOT_BEATS`. Its median (0.861) is above T₂'s.
    - B-TOP: 9 wins, p = 0.9994, `NOT_BEATS`.
- **T2_VS_T410: `NOT_BEATS`.** It was tested: 0 wins forward, 0 in reverse. The median difference is −0.0005, and |T₂ − T₄₁₀| ≤ 0.0032 in every frame. This is the same comparison as MEMBER-L07.H13: both use set S154 = T₄₁₀.

**70M: `T70_READ_SET_SPECIFIC`.**
- T₇₀ = {L03.H04}: rec 0.888 [0.875, 0.917], ins 0.895, blk 0.880.
- Nulls beaten 36/36/36; N-CUE and N-BEST are both L05.H07 (median 0.135).
- Members `NONE`; selection `COINCIDES` for both.

**160M: `T160_READ_SET_SPECIFIC`.**
- T₁₆₀ = {L03.H01, L07.H07, L11.H00}: rec 0.895 [0.876, 0.913], ins 0.954, blk 0.835.
- Nulls beaten 36/36/36; N-BEST median 0.078.
- Members (all `NEEDED`): L03.H01 36 wins, L07.H07 36, L11.H00 27 (p = 0.0020).
- Selection `COINCIDES` for both.

**Against 104's C₄ values:**

| read | C₄ median rec | C₂ median rec |
|---|---|---|
| 410M | 0.858 | 0.822 |
| 160M | 0.854 | 0.895 |
| 70M | 0.861 | 0.888 |

- For 410M the drop is mostly in necessity: blk 0.791 → 0.731, ins 0.950 → 0.932.
- C₄'s 0.858 lies above C₂'s bootstrap interval for T₄₁₀ (descriptive only).

**Paired comparison.** 35 pairs; spare 374 is unpaired; no pair is excluded. My numbers and the runner's `paired_reads` are identical.

| read | Spearman | median C₂ − C₄ | C₂ lower than C₄ |
|---|---|---|---|
| T₄₁₀ | −0.143 | −0.051 | 26/35 |
| T₁₆₀ | +0.149 | +0.035 | 7/35 |
| T₇₀ | +0.483 | +0.035 | 8/35 |

**The reading row** is (`X_READ_TRANSFERS`, `CORE_SAME`), with the CORE_SAME qualification ("the two heads are in T₂, among other stages or heads"). The qualification applies because |T₂| = 4; the stage layers are {7, 17}, so they do not trigger it. T2_VS_T410's reading: "the transferred read is not shown to do worse than MD-2's template-2 read". The runner's `reading()` gives the same row.

The predictions for H3, H4 and H5 were met. T2_VS_T410 carried no prediction for this case (T₄₁₀ plus a layer-7 head).

## 3. What the result does not establish

- **`X_READ_TRANSFERS` rests on CARRIES plus one weak null.** That null is three late heads with median 0.134. By design the label is never `READ_SET_SPECIFIC`. The p = 2⁻³⁶ values reflect how weak the nulls are, not how strong the localization is. As a descriptive point, all 381 heads outside T₄₁₀ patched together recover only 0.277.
- **"Invariant to the frame" holds for the labels, not for the size of the effect.**
  - On template 2, T₄₁₀ recovers less: the paired median is −0.051, and blocking the three heads leaves about 27 % of the shift (blk 0.731).
  - Late heads add a little: B-DLA (T₄₁₀ ∪ {L22.H11}) exceeds T₄₁₀ in 36/36 frames, by a median of 0.038. DLA-TOP6 exceeds T₄₁₀ by more than 0.10 in 21/36 frames.
- **The per-frame recovery does not carry across templates** (Spearman −0.14 for 410M, 0.15 for 160M). The design's expectation that C₂ is "partly predictable from C₄" fails frame by frame for 410M and 160M.
- **Several things are held fixed and shared with C₄:** adjacency, the cue words, and all 36 cue–adjective bigrams. So the claim is invariance to the material before the cue, in one alternative frame with six prepositions. The design cannot tell a number-reading head from a previous-token head (§12).
- **CORE_SAME includes a head that does nothing measurable.** L07.H13 has 0 wins and a median effect of −0.0005. MEMBER-L07.H13 and T2_VS_T410 are one observation, not two. MD-2's selection is not shown to beat rankings: B-DLA has the higher median.
- **L07.H10 `NOT_SHOWN_NEEDED` does not mean "not needed".** Removing it lowers rec in 36/36 frames (median 0.12); it misses the test with 22 frames above the margin against 25 required. This is its second near-margin result after 104's 18 wins.
- **70M's and 160M's nulls come from template-1 tables** (104's plans), so their specificity on template 2 is against template-1 competitors, and no positive-control suffix applies. One model family, one behavior, and "read" stays correlational.

## 4. Findings

- **N1 (NOTE): the state keeps no confirm run id.** 104's code behaves the same way: `_begin` puts the run id in the `running` mark, and `confirm` removes that mark when it finishes. So "the record's run id equals the state's" cannot be checked directly. The record (`run` 99117ec7d82d4b0baba7e62ba7a6223d) is tied to the state instead by:
  - identical measurement sha256s, accounting digests and scores;
  - `status: complete`, with no `running` mark;
  - exactly three `confirm|` ledgers.

  **Fix:** change nothing in the record or the frozen runner. Add to the commit message: "the state does not retain confirm's run id (104's behaviour); binding verified by measurement and accounting digests." In any future runner, set `block["run"] = run_id` before removing `running`.
- **N2 (NOTE, already raised in the freeze review as N1/N2): the frozen C₂ shifts differ from §1/§12.** Over the 35 pairs they are −3:2, −2:4, −1:16, 0:11, +1:1, +2:1. The prepositions over the pairs are with 6, toward 5, and 6 each for the rest. **Fix:** `report.md` and the final report quote this distribution (the runner's `by_shift` already does), not the figures in §1/§12.
- **N3 (NOTE): the mechanical reading needs its magnitude context.** **Fix:** in the final report, beside the rendered row and qualification, add: "T₄₁₀ on C₂: median rec 0.822 [0.801, 0.841] vs 0.858 on C₄ (paired median −0.051; blk 0.731 vs 0.791; per-frame Spearman −0.14); L07.H13 inert; L07.H10 positive in 36/36 frames but not shown needed."

## 5. Verification numbers

**Guard and resources**
- The audit hook was installed before every script and before the runner import. It refuses writes, renames and removals in the repository, and any subprocess other than read-only `git --no-optional-locks`.
- Refusals inside the repository: 0 in every script. The self-tests deliberately triggered 6 file refusals in a scratch zone and 3 subprocess refusals.
- No model was loaded. Peak RSS was 344 MB; scripts ran one at a time.

**Bindings**
- `lock_sha256` 8f5d9e70… equals the committed lock blob and the working file.
- Content digests verify: lock 0fd82f5d…, result c9af202a….
- `.pt` sha256s match the records: p70 b9c8bd52…, p410 2e3e3780…, p160 7df1055a….
- Ledgers have 4,392 / 12,600 / 11,880 keys, which is 36 × (2 + 2 × 60 / 174 / 164) sets. Each key appears once; each ledger equals the manifest as a set and matches, key for key, my rebuild of `arm_keys` over C₂ in the lock's set order.
- Accounting digests (17bc9ec8…, 5bc198cc…, 6b3a416c…) equal the sha256 of the sorted ledger and `manifest_sha256`. Planned = executed; nothing is void.
- The state's digest verifies, and its confirm block equals the record's.

**The run record**
- HEAD d67befe, exit 0, `run_104_sha256` d203b150… (equal to 104's `run.py` at HEAD).
- `run_py` a713796b… equals the lock's `runner_sha256`.
- Model loads, in order: 70M e93a9faa…, 410M c4fc8d58…, 160M 582159a2….
- Preflight: 2.707 GiB (= 16,384 × 177,420 pages; floor 2.25 GiB) and 20.67 GB of disk free.
- All writes were inside `outputs/experiment-105/` or to `confirm-result.json` and its `.part` file; nothing was refused.

**Recomputation**
- Per-frame ins, blk and rec agree with the record to at most 5.4e-16; medians to at most 3.3e-16.
- No decision is within 1e-9 of a threshold.
- The runner's own `score_model` and `answer` also recompute canonically, which is what `report`'s G0 will check.
- Binomial tails at n = 36: 24 wins 0.0326, 25 wins 0.0144, 26 wins 0.0057, 27 wins 0.0020.
- 104's C₄ values were recomputed from its `.pt` files, whose sha256s match 104's `confirm-result.json`. They agree with 104's recorded rec to at most 2.2e-16.

**Repository state**
- Only the three expected untracked files; no tracked changes.
- Since the lock's protocol commit 1a9a11a, no scientific path has changed (`src/` and the 102–105 runners); only the lock commit's four files did.
- The outputs are git-ignored. Every output file's mtime is 22:01:37Z, the end of the run; nothing was written after it.

My scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-confirm/`: `independent.py` and `compare.py` (the scorer and the comparison), `bindings.py`, `review_numbers.py` (medians, intervals, paired comparison) and `runner_check.py` (the runner's own checks).
