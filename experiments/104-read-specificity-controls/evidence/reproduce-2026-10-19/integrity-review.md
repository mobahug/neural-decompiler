<!-- The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim. -->

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104: integrity review of `reproduce`, attempt 1 (HEAD `daebe73`)

## Verdict

- **Commit `reproduction.json` together with `evidence/reproduce-2026-10-19/`: GO.**
- **Run `lock` after that commit: GO.**
- **Blocking defects: none.**
- **What I verified independently:**
  - Gate checks (a) and (b) hold bit for bit on all three models.
  - T's `rec` equals 103's committed `per_frame` exactly with the runner's arithmetic, and within 2.2e-16 with my own implementation.
  - Beyond the gate, 104's joint install and block contrasts for T are bit-identical to 103's own joint contrasts.

## What I checked and ran

**Read**
- Design revision 4, in full (§8 and §9 closely).
- 104's `run.py`, in full.
- `launch_104.py`.
- From the libraries: `md2.shares`, `md1.recovery`, `ri.ratio`, 102's `Executor`, `rt.run_patch`, `pm.run_patched` / `_check_execution`, and 103's helpers.
- The freeze integrity review.

**Ran**
- Scripts and outputs are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/verify104-reproduce/`.
- Any script that imported project code ran under `guard.py`, an audit hook that refuses every write inside the repository. It recorded 0 refusals.
- No model was loaded, and the archives were loaded one at a time.
- The scripts:
  - `v1_record.py`: the record's digest, its canonical form and its file bindings.
  - `v2_records103.py`: 103's records, their pins, and T.
  - `v3`, `v4`, `v6`, `v7`: the structure of the `.pt` files.
  - `v5_state.py`: the state and its ledgers.
  - `v8_gate.py <tag>`: an independent recomputation of the gate, once per model.
  - `v9_g7.py`: G7 and the confirm barrier.
  - `v10_validate_lockpre.py`: `validate` in-process, plus lock's preconditions.
- **`validate`:** exit 0. Its log line is identical to the freeze review's: G7 48317 sequences, 102: 12 ledgers authenticated and 103: 11, distinct sets {p70 60, p410 171, p160 164}.
- I did not run pytest, because it would write caches inside the repository. The code is byte-identical to the code the freeze review tested.
- **Afterwards:** `git status` and HEAD are unchanged, and the mtimes in `outputs/experiment-104` are unchanged.

## 1. `reproduction.json`

**Digest and form**
- `content_sha256` `bc68ce8e…` verifies with my own canonical JSON (run.py:368–372).
- The file is exactly canonical JSON plus `\n`.
- It contains no non-finite markers and no `None`.

**Provenance**
- `protocol_commit` = HEAD `daebe73d…`.
- `design` is {70e7642, revision 4}. The design file was last changed at 70e7642.
- The scope string equals the design's, character for character.
- `tolerance` = 1e-09 (= `MATCH_TOLERANCE`).
- `run` `58703c35…` equals the state's.
- `versions` are identical to 020's reference and to 102's and 103's records: hub 1.31.0, python 3.12.13, torch 2.14.0, transformer-lens 3.9.0, transformers 5.17.0.
- `runtime` is cpu / float32 / 4 threads / non-deterministic algorithms, identical to 103's discovery, MD-2 and confirm records.

**`measurements` binding**
- The sha256 of `reproduce-a1.pt` is `de47e97d…`, the record's.

**T, per model**

| model | T | matches 103's record |
|---|---|---|
| p70 | {L03.H04} | `md2-record.json` |
| p160 | {L03.H01, L07.H07, L11.H00} | `md2-record.json` |
| p410 | {L07.H02, L07.H10, L17.H04} | `discovery-410m.json` |

- Each of these records equals 103's lock pin (`7cfc95a3…`, `f46cecb4…`).

**Flags and differences**
- Every flag is true, every largest difference is 0.0, `max_difference` is 0.0, and frames = 36.

**Smoke test head counts**
- 48 − 1 = 47, 144 − 3 = 141 and 384 − 3 = 381, which are also the U-OUT sizes from `plan_for`.

**Accounting**
- planned = executed = 148 and void = [] for each model.
- From `arm_specs` (run.py:799–810): 2 plain runs plus 2 per set per frame. That gives 36 × 4 + 2 × 2 = 148, so 444 in all.
- The digest `cfe541cc…` equals sha256 of the sorted keys of each state ledger (102 run.py:484–491).
- It is identical across the three models because the keys encode neither the model nor the heads; this is expected.

**Archives**
- Each file's sha256 matches, and each archive is also bound in its producer's record: 102's `md1-record.json` and `discovery-160m.json`, and 103's `discovery-410m.json`.

## 2. The gate, recomputed from the saved `.pt` and the archives

| | p70 | p410 | p160 |
|---|---|---|---|
| (a) plain contrasts `torch.equal`, same dtype (float64, 79) | 72/72 | 72/72 | 72/72 |
| (b) T's head results `torch.equal`, same dtype and shape (float32 [1,1,1,d]) | 72/72 | 216/216 | 216/216 |
| (c) own `rec` (fsum mean, ½(ins+blk)) vs 103 `per_frame`: max \|diff\| | 1.1e-16 | 2.2e-16 | 1.1e-16 |
| (c) md2.shares arithmetic (torch mean) vs 103: bit-identical | 36/36 | 36/36 | 36/36 |
| extra: C4-S0 INS/BLK equal to 103's joint contrasts of T | 72/72 | 72/72 (archive `joint`) | 72/72 (103 `retrodict-p160-a1.pt`, sha256 = MD-2 record's) |
| extra: Δc_full vs 103 `full_shift` | 8.9e-16 | 1.8e-15 | 8.9e-16 |
| weak D frames | 0 | 0 | 0 |

- My own formula is mathematically equal to `md2.shares` and `md1.recovery` (read_chain.py:327, read_discovery.py:110). `ri.ratio` differs only at a zero shift, and no D frame has one.
- For 70M, S0 also equals 102's round-1 singleton runs of L03.H04 (72/72).
- **The smoke shares:**
  - My values match the record within 1.7e-16.
  - The runner's arithmetic reproduces the record bit for bit.
- **The tags:**
  - All 36 frames are in D's pool order.
  - Frames 3–36 hold exactly plain ref/two and C4-S0 INS/BLK.
  - Frames 1–2 (`coordinated-adjective-1` and `-2`, D's first two) hold those plus C4-SMOKE INS/BLK.
  - The plain slices hold exactly T's heads for both cues.

## 3. The state's ledgers

- `state_sha256` `c4bafccc…` verifies.
- Phases are {freeze, reproduce}. Reproduce has one attempt, outcome passed, a run id equal to the record's, status passed, and no `running` mark.
- **The three ledgers** (`reproduce|p70|a1`, `reproduce|p410|a1`, `reproduce|p160|a1`):
  - each has 148 keys, all distinct;
  - all 444 keys name D frames with ref/581 or two/767;
  - they give 72 distinct sequences, which are D's one/two prompts.
- **Freshness of those 72 sequences:**
  - all 72 were already executed before 104, so they are spent;
  - they share nothing with C₄ (144 sequences), with 102's C and reserve, or with 103's C₃ (436 sequences);
  - my own guarded ∪ C₄ equals `runner.guarded()`.
- **Confirm's barrier, computed exactly as confirm will compute it** (`g7_sequences(…, exclude=("confirm|",))`, run.py:1169):
  - it holds 48317 sequences;
  - 104's ledgers add 0 new sequences;
  - its intersection with C₄ is empty.
- So the reproduce ledgers cannot block C₄.

## 4. The launcher's run record

- Exit 0, `argv` ["reproduce"], head `daebe73`, nothing refused.
- **Model loads:** the three pinned pairs, each once, in the order 70M, 410M, 160M. They equal `MODELS`' specs and `allowed_models`. `load_model` resolves `boot_transformers` at call time, so the guard saw every load.
- **Writes:** 15 events, all inside `outputs/experiment-104/` or `reproduction.json` and its `.part`.
  - There are 5 state writes: the begin mark, one per model's ledger, and the final one.
  - The record was written before the final state write.
- **Digests:** the launcher (`361ee344…`), run.py (`d203b150…`) and 103's run.py (`83df4d78…`) equal `git show HEAD:`.
- **No change since the reviewed runner:** `git diff 2a09a3d daebe73` touches no scientific path, and no launcher change.
- **The sentinel:** its name and bytes match the launcher's format (launch_104.py:221–228).
- The evidence folder holds only the sentinel and the record.

## 5. Anything that should stop `lock`

**Nothing blocking**
- **Determinism:** with `deterministic_algorithms=False` on CPU at 4 threads, the plain and joint runs reproduced archives written days earlier, bit for bit.
- **Environment:** identical to 102's and 103's runs.
- **Lock's preconditions, checked read-only:**
  - all six null-set digests equal the design §4 pins;
  - `inputs_sha256` equals 103's MD-2 record;
  - the manifests are 4392 + 12384 + 11880 = 28656, as in §8;
  - the `.pt` is present and its sha256 matches.
- **Commit hygiene:** there is no `.gitattributes` and no autocrlf, so committing keeps the bytes.
- **§8, checked:**
  - the D-sequence pre-check (run.py:899–903, verified independently);
  - (a), (b) and (c);
  - the smoke test;
  - the saved measurements;
  - the order;
  - records before the state;
  - the code binding (`validate`).
- **§8, not verifiable:** whether `caffeinate -i` held during the run. This is moot for a 3-minute run.
- **§9:** G0 (recomputed), G7, the inputs digest, the snapshots (`validate`), the code and execution safety all hold.

## 6. U-OUT smoke test (descriptive, no force)

| model | frame | U-OUT ins / blk / rec | T ins / blk / rec |
|---|---|---|---|
| p70 (47) | 1 | 0.170 / 0.161 / 0.165 | 0.860 / 0.785 / 0.822 |
| p70 (47) | 2 | 0.257 / 0.165 / 0.211 | 0.883 / 0.746 / 0.814 |
| p410 (381) | 1 | 0.363 / 0.090 / 0.226 | 0.965 / 0.674 / 0.820 |
| p410 (381) | 2 | 0.261 / 0.099 / 0.180 | 0.956 / 0.795 / 0.876 |
| p160 (141) | 1 | 0.272 / 0.075 / 0.174 | 0.931 / 0.755 / 0.843 |
| p160 (141) | 2 | 0.208 / 0.086 / 0.147 | 0.918 / 0.791 / 0.854 |

**The reading is right as a description.** On each of these 6 model-frame pairs, all non-T heads patched jointly recover less than T. This holds for `rec` (a gap of at least 0.59) and for `ins` and `blk` separately.

**Caveats** (for this review, the commit message, and any text that cites these numbers):
- **It is weak evidence.** There are only 2 frames, and they are spent D, the frames on which T was found and replicated, so they favour T. The smoke test was a mechanical check, with no inference attached.
- **What the patch measures.** Patching is at `p_t` only, while T's heads and every MLP recompute.
  - In U-OUT's runs, T still reads the unpatched cue, and its later member reads a query changed by the patched earlier heads.
  - So U-OUT measures the non-T outputs given a working T. It does not measure what other heads could carry without T, and it says nothing about other positions or MLPs.
- **Non-additive.** A joint patch of up to 381 heads is not a decomposition. rec(T) + rec(U-OUT) ≈ 0.99–1.06 here, which is descriptive only.
- **`rec` hides an asymmetry** in 160M and 410M: U-OUT's `ins` is 0.21–0.36 against `blk` 0.08–0.10.

**Where the caveat goes.** Not into `reproduction.json`: it is a digest-bound machine record, and editing it would break its provenance. C₄'s U-OUT arm (36 fresh frames, descriptive) supersedes these numbers.

## Required (blocking) fixes

None.

## Recommended (non-blocking)

1. **Do not change the runner before `confirm`.**
   - A scientific change makes `lock` refuse (run.py:1024).
   - Once the lock is committed, `confirm` refuses (run.py:1138).
   - Either way, a change would force a reviewed re-run of `reproduce`.
   - So note items 2–4 here for the next experiment rather than fixing them now.
2. **NaN blind spot in (c)** (run.py:948–949, 959). `max()` with a NaN difference, followed by `worst > 1e-9`, would let a NaN `rec` pass. It was not triggered: all 108 values are finite, and I verified them independently. A future runner should require `math.isfinite` on each difference.
3. **The record does not attest landing.** Landing is attested only by the exit code and by `pm._check_execution` raising on failure. A future record could store each smoke run's count of executed replacements.
4. **Smaller notes:**
   - Confirm's preflight does not authenticate 104's own reproduce ledgers against the record's `accounting.sha256`. This is harmless: they add no sequences.
   - The D runs carry `C4-` tags, which is cosmetic.
   - The record's `at` is the start of measurement, not the time it was written.
5. **Back up the git-ignored files** `outputs/experiment-104/results.json` and `measurements/reproduce-a1.pt` outside the repository. Lock and confirm need both.
6. **For `confirm`, not `lock`: memory.** The machine has 8 GB and is swapping heavily. `confirm` runs once, and a kill during 410M would make 104's primary answer `NOT_EVALUABLE_INCIDENT`. Free memory first, and use `caffeinate -i` as §8 requires.

## GO / NO-GO

- **Commit `reproduction.json` + `evidence/reproduce-2026-10-19/`: GO.** Commit them together, bytes unchanged. `lock` needs the record tracked and clean.
- **`lock`: GO**, once that commit lands, with no scientific change in between. The lock and its rendering then get their own integrity review before they are committed.

---

**What the assistant did with this review (2026-10-19).**
- Committed `reproduction.json` and this folder as they are.
- No runner change before `confirm`, per recommendation 1. Items 2–4 are noted for the next experiment's runner.
- The git-ignored state and measurements were copied outside the repository, into the session's scratchpad (recommendation 5).
- Memory (recommendation 6): the assistant does not close the user's applications on its own. Confirm runs under `caffeinate -i`, detached, as 103's did on the same machine. The user is told about the risk.
