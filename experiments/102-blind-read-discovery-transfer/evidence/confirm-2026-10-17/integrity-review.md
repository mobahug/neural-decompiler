<!-- The independent AI integrity review of confirm-result.json and report.md, verbatim; source sha256 8d6758caa23faf07e414ab56300bb635d2206be7fe410fab6979972394f2afc6 -->

# Experiment 102 confirm and report: integrity review (2026-10-17)

*This is an AI review (Claude), read-only. It is not human validation.*

**Verdict: COMMIT.** Stage 2 ran once, at the locked commit, exactly as locked: the 4,284 keys of the lock's S2 manifest, 70M only, with no void and no gate failure. All ten 70M labels and the 160M verdict recompute independently from `p70.pt`, the lock, the stage-1 table and the discovery record by the locked rules. There is no BLOCKER. There is one SHOULD: the bootstrap intervals in the result and the report use 101's seed 20261001, not the locked 20261015. They carry no decision force, and no label changes. Of the 65 scripted checks, 64 pass (`verify_confirm.py`, `verify_output.txt`, `verify_results.json`); the one FAIL is SHOULD-1. The extra checks pass (`extra_checks.py`, `extra_output.json`, `seed_crosscheck.py`).

## Files and commits checked
- **HEAD** = `protocol_commit` = both launches' `head` = the sentinel = `c06f96a37538d2aeac48e0cf8bfbf865c9ae09c3`, committed at 15:15:22Z; confirm launched at 15:15:28Z. The lock was committed in `2c79faf` (protocol commit `03c777d`), the table in `c06f96a` (protocol commit `fb2d02e`).
- **Uncommitted:** `confirm-result.json` `ef54e45d020f23c3eba021aa229aadba588f20eca6bb07e7279dfbfee671b5dd` (content `78eff59f…`); `report.md` `6b26e57f836fe9bb1a7391c66db780602a906410f8393570264d1655a58f6406`.
  - `evidence/confirm-2026-10-17/`: run record `3395a2e5…`, `production.log` `74b82875…`, sentinel `c2bda0e8…`. `evidence/report-2026-10-17/`: run record `492ba281…`, `production.log` `be749992…`.
- **Git-ignored:** `outputs/experiment-102/results.json` `c3073a6108aef0a2cbd486d35610554a004cdce27545f5f67c078f47ee8ca9c0`, `confirm/p70.pt` `648602b46d32533f1b3afe41df47313476405d7b5f0ed466815d57c4bdb46c76`, and `stage1/p70.pt` `f0dc6d92…` (unchanged since the stage-1 review).
- **Committed** (each working file = its HEAD blob): the lock `f5c3d4a1…` (= its `2c79faf` blob; content `3ceb1b4e…`), `preregistration.md` `0b28b771…`, `stage1-table.json` `fb62ab99…` (content `b52c05c9…`), confirmation `e17ffa98…`, contract `4a9e7bf6…`, MD-1 `4f9f4283…`, discovery `080f13bd…`, `calibration-p70.json` `5ca61816…`.
  - `run.py` `f222e73a…`, `read_transfer.py` `113cd961…` and `launch_102.py` `da4addb5…` equal the run records' digests.
- **Method.** Python ran under `guard.py`, which refuses repository writes, non-git subprocesses, `boot_transformers` and `Module.__call__`; the self-test passed and nothing was refused. Measurements were read with `weights_only=True`.
  - The statistics are my own code: medians, exact binomial tails, Holm, interpolation, bootstrap row medians. `run.py` was imported only for `inputs`, `confirmation_frames`, `c_prompts`, `_plain_keys`, `_arm_keys`, `_score` and `_verdict_from` (the last two read first: both pure).
  - The repository snapshot before and after the review is identical.

## Checks
1. **Bindings and the barrier: PASS.** The logits digests themselves are covered under NOTE-1.
   - **The result.** Its content digest verifies, and `protocol_commit` = HEAD = the launch head. No `src/` or `run.py` path changed since `2c79faf`, `03c777d` or `fb2d02e`, and none is uncommitted.
   - **The bound files.** Every one has its bound sha256 and equals its HEAD blob. The table's `lock_sha256` is the lock's; `preregistration.md` is the lock's rendering; the confirmation sha256 is the same in the file, the result, the lock, the table and the state.
   - **G6.** The run exited 0 with no incident; a digest mismatch would have raised one. Independently, all 144 stage-2 plain c̄ and Δc_full equal the table's bit for bit, each c̄ is the mean of its saved 79 contrasts, and Δr from stage 1's captures reproduces the 216 recorded DX/MD/GRAD ρ exactly.
   - The table's 144 digest keys are the S1 manifest and map 1:1 onto the S2 plain keys.
2. **What ran: PASS.**
   - **The ledger.** `confirm|p70` is exactly the S2 manifest: 4,284 distinct keys, sha256 `c2d0699d…`. In run order it equals `_plain_keys + _arm_keys`, and the schedule rebuilt from the lock's reads equals its 119 (tag, class) entries.
   - **The accounting.** planned = executed = 4,284, `void` is [], and sha256(sorted executed) is the manifest's: no key ran twice or was missed. The file holds 4,140 arm entries and 144 plain contrast sets, no void, `failures` {}.
   - **Isolation.** No S2 key is in another 102 ledger or in 005–025, 101 or 101-calibration; no C or reserve sequence is among the 48,101 earlier sequences. Every key names a C frame with its cue token; no reserve frame id (40) or sequence (160) occurs.
   - **No 160M run.** There is no `confirm|p160` ledger and no `p160.pt`; the lock and the result hold p70 only. The measurement file's sha256 equals the result's binding.
3. **The labels, recomputed: PASS.** All ten equal the recorded labels and their detail, and `_score` reproduces the recorded score byte for byte.
   - **The values.** My 36 × 10 per-frame values equal the recorded ones exactly. The precondition is 36/36 (the largest Δc_full is −2.60).
   - **Stage 1.** R 36/36 (median N 0.9889) and I 36/36 (median S 1.0015), each p = 2⁻³⁶; Holm 26/25 gives `READ_EFFECTS_ESTABLISHED`.
   - **M.** Median F_rem 0.00396 ≤ 0.5 and median F_ins 0.97619 ≥ 0.5: `READ_CARRIES_HALF_OR_MORE`.
   - **Holm 26/26/26/25, all four pass.** Position 34/36 (p 9.7e-9; median Z′ 0.374 ≥ 0.10; evaluable, ratio 0.980); direction 36/36 (median A_neg 0.982 nat); B 36/36 (median 0.491 ≥ 0.10); H 36/36 (median 0.937 ≥ 0.05; non-inferior in 31/36, medians 0.058 and −0.011). The cosine is 0.941 < 0.98, so H takes no suffix.
   - **PS** (ε 0.05/0.05, informative). Agreement DX 14, MD 10, GRAD 0 of 36, all below 27; signed medians DX +0.048/−0.008, MD +0.060/−0.009, GRAD −0.461/−0.065: `NOT_SUPPORTED`. The 216 recorded ρ and λ recompute from the saved Δ and stage 1's captures (≤ 5.6e-16).
   - **PT.** Within τ (NEC/SUF): READ 30/23, DX 33/25, MD 34/27, GRAD 0/18; all 8 arms informative: `FRAMES_NOT_WITHIN_SPREAD`. The table's 288 predictions and τ re-derive exactly from the lock's ladders.
   - **PER_ITEM.** 2,843 cells, shares 0.8435 and 0.9328 (≥ 0.80); 0 exception nouns (no noun's median F_ins is below 0.8, under either seed); noun-level PS 0.8815 ≥ 0.75 (ε_noun 0.10): `PER_ITEM_COMPLETE`.
   - **PC.** BREAD/BOFF: R 36/36 (median 0.966), I 36/36 (median 0.988): `PC_PASSED`.
   - **The gates, from the saved values.** G2 ≤ 2.4e-7 and G3 ≤ 8.8e-7 (tolerance 1e-4); NOOP's contrasts equal PL's exactly; G5 6.9e-6/1.1e-5 (tolerance 1e-4/1e-3).
4. **The 160M verdict: PASS.** The committed discovery record verifies, equals the lock's entry, and is a stop: CONSUMPTION_NOT_CONCENTRATED.
   - Design §8.6 gives `MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`, "H1 is answered negatively for MD-1 as frozen", and the locked scope.
   - Nothing is appended: PC passed, and §8.5 never appends to a stop. `rt.verdict_160m` and `_verdict_from` agree, and the state's verdict equals the file's.
5. **The report: FAIL on its intervals only (SHOULD-1); everything else PASSES.**
   - It states exactly the ten labels, the verdict and scope, the precondition 36/36, that no arm is void, and both required sentences. Its text equals a reconstruction from the recorded result, apart from the timestamp (15:20:38Z, inside the run); it claims nothing beyond the labels.
   - Its eight medians equal mine exactly. Its 16 interval bounds equal the bootstrap with seed 20261001, not the locked 20261015.
6. **The runs: PASS.**
   - **The run records.** Both show exit 0, `refused` [], argv [confirm] and [report], and head = HEAD. There is one record per phase, and the sentinel names this run.
   - **Model loads.** confirm's `model_loads` = [[`EleutherAI/pythia-70m-deduped`, `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`]], rt.P70's pin; all five snapshot files re-hash to their pins. The report's is [].
   - **Writes.** confirm wrote `.run.lock`, `results.json` ×3, `confirm/p70.pt` and `confirm-result.json`; report wrote `.run.lock`, `report.md` and `results.json`. Each went through a `.part` file and a rename; no `.part` or incident file is left.
   - The evidence files are the launcher's sentinel and run records; each `production.log` equals the console log captured at run time.
   - **The state.** Its digest verifies; `confirm` is {complete, commit HEAD} with the file's results and verdict; no running mark or incident; `report` is rendered. Without `confirm|p70` and the confirm and report blocks, it equals the stage-1-time state byte for byte (`eb620ddc…`).
   - **Timing.** `p70.pt` and the result fall in 15:15:28–15:20:12Z; `report.md` and `results.json` in 15:20:33–15:20:40Z. The runtime, versions, pins and configuration equal the lock's and the table's.

## Findings
- **SHOULD-1 (the intervals use 101's bootstrap seed).**
  - **Cause.** `run.py` calls `ri.bootstrap_index(len(ids))` (line 2723) and `ri.bootstrap_index(len(f_ins))` (line 2685) without `seed=`, so `ri`'s default 20261001 is used. Design §8, plan revision 10 (§ Reuse, § Constants), the API map ("pass 102's seed 20261015") and the lock's `statistics.seed` all say 20261015.
  - **Effect.** The eight intervals in `confirm-result.json` and `report.md` are not the locked ones. With seed 20261015 (my code, and also `ri.median_with_interval`):
    - N [0.951514979379545, 1.0636953993215523]; S [0.9856935608508592, 1.0223987085152113]; Z′ [0.2779874661329069, 0.48885474895761066];
    - A_neg [0.7296714299841769, 1.3073328718354427]; B [0.420752268582825, 0.5394847810533474]; H [0.9046299807089089, 0.9700853799567806];
    - F_ins [0.9588937662518959, 1.001286743863604]; F_rem unchanged.
  - **No label moves.** The intervals carry no force, and PER_ITEM's exception rule first needs a noun median below 0.8, which no noun has.
  - **Fix.** Re-rendering cannot fix this, because the code is bound by the lock. Commit a deviation note with the result (for example in `evidence/report-2026-10-17/`) giving the cause and these intervals; pass the seed, with a test, before the code is reused.
- **NOTE-1 (UNVERIFIED: these need the weights).** Three things cannot be checked without a forward pass or a model load: the 144 stage-2 plain logits digests (`p70.pt` keeps no logits), the c̄ values themselves, and run-time G1. A mismatch or a G1 failure would have been an incident (exit 2). The bit-identical c̄, Δc_full and Δr corroborate G6.
- **NOTE-2 (presentation).** `report.md` omits the verdict's "answers" field, which is in the result. Neither file states 160M's compound label `DISCOVERY_STOPPED` (design §8.6); the verdict carries it. The label detail keeps the stage-2 and stage-3 decisions but not their counts (given above).
- **NOTE-3 (what to commit).** Commit `confirm-result.json`, `report.md`, `evidence/confirm-2026-10-17/` (3 files) and `evidence/report-2026-10-17/` (2 files), with SHOULD-1's note.
  - `p70.pt` is bound by the result's sha256. `results.json` is git-ignored and bound by no record, so its sha256 above is its only record.
