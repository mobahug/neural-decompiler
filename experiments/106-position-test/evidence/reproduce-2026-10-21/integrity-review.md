# Experiment 106: the AI integrity review of the reproduction (verbatim)

An AI review (a Claude subagent), not human validation. Its report follows unchanged; its notes need no change (the all-sources gaps are the float32 floor; local state backed up before explore).

**Experiment 106 `reproduce` (the gate on spent data, design rev. 4 §7 step 4): integrity review of its outputs**

*This is an AI review by an independent Claude agent, not human validation. I worked read-only on the repository at HEAD `4704bfb`: no edits, no commits, no model loads, no runner phases. I only read the saved tensors and 103's archives with torch.*

**Verdict:** PASS WITH NOTES

Nothing should stop the commit of `reproduction.json` and `evidence/reproduce-2026-10-21/`, or the start of `explore`. Every numbered check below passed. The notes are about interpretation and process; none needs a fix in this phase.

## Findings

1. **NOTE: the all-sources split gaps are float32 noise, not an error in the split's algebra. They do not matter for any label.**
   - **The algebra.** The `all` replacement is r̃ = r^R + Σ_s(c^D − c^R) = r^D + (e^R − e^D), cast to float32, where e is a head's identity error. So it differs from the whole patch's replacement by at most the two identity errors plus ½ ulp per component. That is at most about 5e-6 (L2) per head, against residual norms at the target of 10–30 (the `norm_max` values in 102's and 103's contracts): about 1e-7 relative, which is float32 resolution. A smooth, linear response to a change that small would be far below 1e-4 nat. The observed gaps are what float32 rounding does downstream once any input changes by an ulp.
   - **70M.** All 16 plain contrast vectors lie exactly on the 2^-13 grid. That means the logits have magnitude 1024–2048, which matches 005's note that 70M logits reach about 1.6e3. Every nonzero per-noun all-vs-whole difference is a multiple of 2^-13 (smallest 1.22e-4), with balanced signs (e.g. 41/33, 38/40). The per-noun SD is 8.8e-4, so the mean over 79 nouns should vary by about 9.9e-5. Observed |gap|: median 5.5e-5, max 2.6e-4.
   - **160M.** The grid is 2^-14 (smallest 6.10e-5). Per-noun SD is 5.8e-4, so about 6.6e-5 is expected for the mean. Observed: median 5.7e-5, max 1.4e-4.
   - **410M.** The logits are small (grids 2^-21 to 2^-28), so rounding at the logits contributes about 1e-5 at most. Here the differences shift all nouns together: 78 of 79 negative in frame 120 INS, 76 of 79 in fresh-1 INS, 71 of 79 positive in frame 2 INS. That is a shift of the final state after the 7–17 layers that follow T's heads.
     - The model's own float32 floor fits this. 103's 410M contract measured attention rows and head outputs differing from a float64 recomputation by up to 3.9e-3 (max-abs) and 4.7e-3 (L2). Any ulp-level change re-rolls that rounding.
     - 101's calibration traced 70M's floor to attention scores with common offsets of 1e4–1e5.
     - 005 recorded float32 differences of up to a few 1e-3 nat per contrast on 70M from reordering the computation alone.
   - **INS vs BLK.** INS gaps exceed BLK gaps in 410M (INS 4.5e-5–3.2e-4, BLK 1.0e-5–5.5e-5). This is descriptive only; four frames support no inference.
   - **Labels.** rec = ½(ins + blk), so a gap δ moves rec by δ/(2|Δc_full|): at most 2.7e-5 on these frames, and at most 1.6e-4 per direction even at the weak-frame boundary of 1 nat. The cutoffs are 0.10, 0.30, 0.50 and 0.60, so a label could flip only if a frame sat within about 1e-4 of a cut and was decisive for a count sitting exactly at its threshold. This rounding noise is not specific to the split; every patched run of 102–105 carries it.
   - **The 1e-3 nat tolerance.** It has a margin of only 3.1× (410M), 3.9× (70M) and 7.4× (160M) over the observed maxima. But the `all` arm and that check exist only in `gate` (`run.py:1171–1205`). `explore` uses `t_arms`, the profile arms and the round-2 arms, with no `all`, so the thin margin cannot stop a later phase. The identity check, which does run in `explore` and `confirm`, has margins of 877× to 1.8e4×.
   - **Fix:** none needed. Optionally, say in the commit message that the gaps are the float32 floor (the 2^-13 and 2^-14 grids), so no one later reads 3.2e-4 as a split error.

2. **NOTE: the gate's identity errors can be read only from the record, not re-derived.** `reproduce-a1.pt` holds contrasts only. I could check that the recorded identity errors are within tolerance, cover exactly the split heads in both plain runs, and that their maxima recompute, but I could not recompute the errors themselves. This is acceptable for a gate that passed, since nothing downstream uses these numbers. `explore` does save contrasts, attention rows and identity errors (`run.py:1361`), which the lock re-derives. **Fix:** none now. If a revision ever re-runs the gate, save `identity` beside the contrasts.

3. **NOTE (cosmetic): no `inputs_sha256` in the record.** 105's `reproduction.json` had one; 106's does not. The inputs are bound by the frozen-blob pins in code (`rt.assert_frozen_blobs`, `ul.load_frozen_inputs`). The bit-for-bit match of all 79 per-noun contrasts with 103's archive shows the noun set and its order are unchanged. Also cosmetic: the record's `at` (22:56:35Z) is the start of the runs, after the mark, not the time the file was written (about 22:57:10Z). This matches 105's practice. **Fix:** none.

4. **NOTE (process, around `explore`):**
   - **(a) User check order.** Design §2 says the user sees the C₆ material before any exploration result. That material (`evidence/user-check-material-2026-10-22.md`) was fixed at `4704bfb`, before any model phase. Show it before any `explore` output, or record `exploration_results_shown: true` in `user-check.json`.
   - **(b) Back up local state.** The git-ignored files `outputs/experiment-106/results.json` and `measurements/reproduce-a1.pt` are now essential: the runner refuses to start fresh without the state, and the record pins the `.pt` by sha256. Back them up outside the repository before `explore`.
   - **(c) Memory.** At launch, free+inactive+speculative memory was 2.84 GiB against the 2.25 GiB floor, with 2.57 of 3.07 GB swap in use. `explore` is the long phase (the design estimates about 20–25 minutes on 410M), and the launcher checks memory only at launch. Close heavy applications first.
   - **(d) Code freeze.** The commit should contain only `reproduction.json` and `evidence/reproduce-2026-10-21/`. Do not touch `src/` or any of the five runners before `explore`: it refuses if those paths changed since `4704bfb` (`run.py:1247`).

## Verification results

All 206 scripted checks passed; no failures.

**Item 1: `reproduction.json` and the saved contrasts**
- **Record digest:** `content_sha256` `f68a4e66…` verifies, and the file is byte-identical to its canonical JSON. `protocol_commit` equals HEAD; attempt 1; design revision 4 at `8ccad6d`.
- **Frames file:** `frames_sha256` matches the committed, clean `frames-106.json` at HEAD.
- **Measurements:** the `.pt` sha256 `f580276a…` verifies.
- **103's records:** `confirm-result.json` is the pinned file (`a03332d8…`), committed and clean, and its own digest verifies. The record's archive pins equal its pins, and the three archive files' sha256 (`ebad5e8f…`, `cf648d6d…`, `ae8ba32f…`) verify.
- **(a) Archive comparison, all three models, frames 120 and 130:** plain `ref`/`two` and `P6-T-whole` INS/BLK equal 103's `MD1|R0|PLAIN|ref|-`, `MD1|R0|PLAIN|two|-` and `MD1|R2|JOINT|C3-T|INS`/`BLK`. The comparison was done with `torch.equal` and on raw bytes (dtype float64, shape [79]). The recomputed `full` values equal both the record's and 103's archived ones exactly.
- **(b) D frames:** on both distance-2 forms, `RM-L00` and `T-prefixV` equal the plain recipient run in bytes, for both directions. No other arm equals its plain run, so every real patch changed something.
- **All-sources gaps:** all 24 recompute exactly to the record's floats. Maxima: 70M 2.596e-4, 160M 1.360e-4, 410M 3.235e-4, all at most 1e-3.
- **Identity errors:**
  - Tolerances: 1e-3 (70M), 0.0304 (102's contract) and 0.0475 (103's contract).
  - Maxima: 1.14e-6, 1.82e-6 and 2.66e-6.
  - The entries cover exactly T's heads (plus L00.H00 on the D frames) in both plain runs.
- **Runs:** every planned arm ran: 72, 84 and 84 runs; planned = executed, no void runs. The saved tags are exactly the design's arm list, the frames are exactly the gate's four, and the runtime was CPU, float32, 4 threads.

**Item 2: the run record and the state**
- **Code digests:** the launcher, `run.py`, `position_test.py` and 105's, 104's and 103's runners all match their committed files at HEAD and the clean tree. `git diff 63a087b HEAD` is empty for `src/`, the five runners and the launcher.
- **Model loads:** exactly 70M, 160M and 410M, in that order, at the source pins (`e93a9faa…`, `582159a2…`, `c4fc8d58…`). The loader reads `TransformerBridge.boot_transformers` at call time, so the launcher's guard saw every load.
- **Writes:** none refused. All 11 written paths are under `outputs/experiment-106/` or are `reproduction.json` and its `.part` file. The write order fits the runner: the run mark, three ledgers, the `.pt`, the record, then the final state.
- **Launch:** exit code 0. Preflight memory was 185,917 pages × 16 KiB = 2.837 GiB (floor 2.25 GiB); disk 14.02 GB (floor 10 GB). The sentinel matches the launch.
- **State file:** `state_sha256` verifies. The phases are only `freeze` and `reproduce`. `reproduce` holds one attempt (1, passed, commit `4704bfb`, run `4734eb45…`, the same as the record's run id), with no leftover running mark.
- **Ledgers:** only `reproduce|p70|a1`, `reproduce|p160|a1` and `reproduce|p410|a1`, with no repeated keys.
  - For each, the sha256 of the sorted keys equals the record's accounting sha256, and the keys are exactly the saved runs.
  - The frames are only the four gate frames, and the prompts are one/two (581/767) only.
  - By token sequence, nothing overlaps E₆ (76 sequences), C₆ (288) or the spares (104), checked with all four cues.
  - Frames 120 and 130 are outside E₆, and they are the first two C₃ frames outside it.
  - The D forms are "…displayed {cue} very small" and "…sorted {cue} very plain", with p_m = p_c+1, p_t = p_c+2 and the inserted token 1077.
- **Versions:** identical to 103's confirm (torch 2.14.0, transformer-lens 3.9.0, transformers 5.17.0, Python 3.12.13).

**Items 3 and 4:** see findings 1 and 4. One limit: I loaded no model, so for 410M the float32 explanation rests on the pattern of shared signs across nouns and on 103's contract measurements, not on a direct forward-pass experiment.

The scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/integrity106-reproduce/`:
- `verify.py`: items 1 and 2.
- `gaps.py`: the per-noun structure of the gaps.
- `grid.py`: the float32 grids.
