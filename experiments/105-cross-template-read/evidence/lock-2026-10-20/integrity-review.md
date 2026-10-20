# Experiment 105: the AI integrity review of the lock (2026-10-20), verbatim

The review covered `preregistration-lock.json` (content sha256 `0fd82f5d…`, file sha256 `8f5d9e70…`), `preregistration.md`
and this folder's launcher run record, at HEAD `1a9a11a`. Everything was committed as reviewed.

*This is an AI review (Claude), read-only. It is not human validation.*

## Verdicts

- **Committing the lock: GO.** Everything I recomputed matches the lock and its rendering. I found no blocker and nothing that should change before the commit.
- **Running confirm once: GO, with four conditions:**
  1. Commit first: the three untracked files plus this review, verbatim, in one commit. It must touch no `src/` path and none of the four runners.
  2. Launch at that commit (or a descendant with no scientific change), through `evidence/launch_105.py confirm`. Use `caffeinate -i`, `HF_HUB_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`. Run it detached and polled, once.
  3. The launcher's preflight must pass at launch: at least 2.25 GiB of memory (2.86 GiB now) and at least 10 GB of disk (19 GB now). Nothing else may write to `outputs/experiment-105` meanwhile.
  4. A refusal before the first `confirm|` ledger spends nothing. After that ledger, confirm is never re-run.

## What the lock fixes for 410M

**T₂ = {L07.H02, L07.H10, L07.H13, L17.H04}.** Its plan is 104's control plan, run on D₂'s tables with 105's seeds:
- N-ALL: 100 draws from 380 heads (seed 20261020).
- N-CUE: 50 draws from 89 heads with attention ≥ 0.1 outside layers 7 and 17 (seed 20261021).
- N-BEST: {L13.H12, L22.H11, L23.H11, L23.H13} by both rankings.
- Four members, T₂ − {h}.
- Selection, neither coinciding with T₂:
  - B-DLA = {L07.H02, L07.H10, L17.H04, L22.H11};
  - B-TOP = {L07.H02, L17.H04, L22.H11, L23.H13}.
- 18 descriptive arms: GREEDY+1 and +2, DLA-TOP1–6, SINGLETON-TOP1–6, B-ATTN, ALL-LAYERS (32 heads), U-CUE (89) and U-OUT (380).

**T₄₁₀ = {L07.H02, L07.H10, L17.H04}:**
- X:T;
- X:N-BEST = {L22.H11, L23.H11, L23.H13} by both D₂ rankings (the tables are "D2"; no fallback);
- three members;
- X:U-OUT (381 heads) and X:ALL-LAYERS.

`t2_vs_t410.coincides` is False.

**The dedup.** 185 named sets become 174 measured sets. Nine keys are shared:
- S151 = N-BEST-SINGLETON and N-BEST-DLA;
- **S154 = T₄₁₀ = MEMBER-L07.H13 = DLA-TOP3 = X:T;**
- S156 = B-DLA = DLA-TOP4;
- S157 = B-TOP = SINGLETON-TOP4;
- S160 = DLA-TOP1 = SINGLETON-TOP1;
- S161 = {L07.H02, L17.H04} = DLA-TOP2 = SINGLETON-TOP2 = X:MEMBER-L07.H10;
- S165 = DLA-TOP6 = SINGLETON-TOP6;
- S167 = ALL-LAYERS = X:ALL-LAYERS;
- S170 = both X:N-BEST sets.

**The families (Holm, wins needed at n = 36):**

| family | tests | wins |
|---|---|---|
| T₂ specificity | N-ALL, N-CUE, N-BEST | 26, 26, 25 |
| T₂ members | four heads | 26, 26, 26, 25 |
| T₂ selection | B-DLA, B-TOP | m = 2 |
| T2_VS_T410 | one | 25 |
| T₄₁₀ cross-frame | N-BEST only | 25 |
| T₄₁₀ members | three heads | m = 3 |

70M and 160M keep 104's plans verbatim, with manifests rebuilt for C₂.

## Findings

No blockers and no SHOULDs; five notes.

- **N1, nested tests.** S154 = T₄₁₀ stands for both MEMBER-L07.H13 and X:T.
  - So T₂'s member test of L07.H13 and T2_VS_T410 use identical per-frame differences, rec(T₂) − rec(T₄₁₀). L07.H13 `NEEDED` (Holm, m = 4) implies T2_VS_T410 `BEATS` (m = 1).
  - Likewise, T₂ against B-DLA (= T₄₁₀ + L22.H11) only swaps L07.H13 for L22.H11.
  - These outcomes measure L07.H13, not frame invariance. On D₂, L07.H13's singleton is +0.0002 (rank 51) and its DLA rank is 217.
  - Fix: none to the lock. The report should present MEMBER-L07.H13 and T2_VS_T410 as one observation.
- **N2, no design pins for T₂'s draws.** 104 pinned its nulls in its design; 105 cannot, because N-CUE's pool depends on D₂'s attention table. I re-derived the draws independently, and all are distinct (100/100 and 50/50).
  - Fix: record these digests with this review: N-ALL `4bb3864d0d7d8f221d9534e46a2b5ff2d6b13be6e71cd10fc97ce022c7699f3c`, N-CUE `dab9e9b1d4809fb8d50dd81886920461b17b8bdafef608934e61165941a12228`.
- **N3, 104's runner.** 105 scores with 104's `score`, `model_answer` and `draw_sets`, but the lock does not hold 104's `run.py` digest. It is guarded by `require_committed_code` and `require_unchanged_since` (104's runner counts as a scientific path), and the launcher records it.
  - Fix: in confirm's review, check the run record's `run_104_sha256` = `d203b15014c6aa4cfd8a73e18c13004e15227ee06412d836c9dccef9dc87c64d`.
- **N4, the rendering.** `preregistration.md` omits T₄₁₀'s descriptive arms and the dedup map. The lock holds them, bound by its digest. Fix: none.
- **N5, how to commit.**
  - One commit holding the lock, `preregistration.md`, `evidence/lock-2026-10-20/run-lock-…json` and this review, e.g. as `evidence/lock-2026-10-20/integrity-review.md`.
  - Do not re-save `results.json` or any `.pt`.
  - Use `git --no-optional-locks status`.

## Verification numbers

1. **The lock's file**
   - `content_sha256` `0fd82f5d…` verifies, and the file is canonical JSON plus a newline (file sha256 `8f5d9e70…`).
   - `files` (4), `files_103` (5) and `files_104` (4) equal the files' sha256s and the runner's pins.
   - `modules` equals 103's 39 bound files, and the files on disk match.
   - `runner_sha256` `a713796b…` equals `run.py`.
   - `inputs_sha256` `0e830d6e…` equals 103's MD-2 record, the discovery and the reproduction. It also recomputes from the production inputs.
   - `statistics`: α 1/40, 0.60, 0.50, 27, 0.50, 0.10, 30, 100, 50, 20261020, 20261021, 20261017, 10,000, plus 104's percentile 19/20.
   - `c2` is the 36 ids in order. `protocol_commit` is 1a9a11a = HEAD. The design is revision 6 at 12c1d62, and §7–§8 are unchanged at HEAD.
2. **410M's plan**
   - My own implementation (top-k, pools, `torch.Generator` draws, naming, dedup) equals `plan_t2` and `plan_x` key by key, the 185 names and the 174 sets exactly, and the proxies exactly.
   - All four N2 predictions are confirmed. B-DLA and B-TOP also equal MD-2's own baselines in the discovery record.
3. **70M and 160M.** Plan, sets, names and proxies equal 104's committed lock (`81a8d9d5…`, whose digest verifies) verbatim: 60 and 164 sets.
4. **The manifests**
   - Rebuilt with `Runner.arm_keys` over C₂, each equals the lock's, with matching sha256: p70 `17bc9ec8…`, p410 `5bc198cc…`, p160 `6b3a416c…`.
   - Runs: 4,392 + 12,600 + 11,880 = **28,872**, each 36 × (2 + 2n). No key repeats, and every joint tag is `C2-<key>`.
   - The keys' sequences are exactly C₂'s 72 one/two prompts. None is a D₂, D, C₃ or C₄ sequence (144 each), or one of 102's C (144) or reserve (160).
   - The forbidden map (724 sequences) admits every key.
   - G7: C₂'s 144 sequences are fresh against 48,533 executed sequences. That is 48,389 earlier ones plus D₂'s 144 from discover; reproduce's 144 are D's, already counted.
5. **The rendering** is 2,190 bytes, byte-identical to `render_preregistration(lock)`.
6. **The state and the run record**
   - The state's digest verifies. `lock` is {written, 1a9a11a}, and no phase carries a running mark. Discover is `result` (run 21061538…) and reproduce `passed`. There is no confirm phase, ledger or result.
   - The run record shows phase `lock`, exit 0, no model loads, no models allowed and nothing refused. Its 7 write events are all in 105's paths; its 3 renames land on the lock, its rendering and the state. The launcher, 105, 104 and 103 runner digests match the files.
7. **Confirm's preflight, imitated step by step**
   - **Pass now:**
     - committed code, and no change since the lock's commit;
     - `load_state`, where `_recover` is a no-op;
     - confirm not yet run;
     - `require_frozen`;
     - the digests of `files`, the 103 and 104 records, the modules and the runner;
     - the 103 and 104 records with their pins;
     - the committed discovery, and `lock_models` recomputing equal to the lock;
     - `inputs_sha256`, and the ledger authentication;
     - all 15 pinned snapshot files (streamed sha256);
     - `check_runtime` for each model (cpu, float32, 4 threads);
     - the G7 barrier;
     - the ordered keys equal to each manifest;
     - the Executor's guard test on every key.
   - G0 also passes: `discover-p410.pt` (`55ce171d…`) and `reproduce-a1.pt` (`cd3905c4…`) match their records, and `rederive_discovery` passes.
   - **Need the commit:** `committed(lock)` (the file is untracked), and `preregistration.md` being tracked and clean (its text already equals the rendering).
8. **Git.** Only the 3 untracked files exist; nothing is staged or modified. There is no diff since 1a9a11a. Since 2ef0768, only the discovery record and its evidence changed, with no scientific path. The lock files are not ignored, and there is no `.gitattributes`.

**Process**
- No model was loaded.
- The audit hook was installed before every runner import. It refused 0 operations in each of the 8 scripts that read the repository, and 9 of 9 probes in its self-test on a scratch directory.
- Peak RSS was at most 1.42 GiB, while the production inputs loaded.
- One disclosure: my first `git status`, run before I set `GIT_OPTIONAL_LOCKS=0`, took git's optional index lock, which changed the `.git` directory's mtime (23:52:32). `.git/index` is unchanged (mtime 23:51:59, before the review). All my later git calls used `--no-optional-locks`.
- Scripts and outputs are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-lock/`.
