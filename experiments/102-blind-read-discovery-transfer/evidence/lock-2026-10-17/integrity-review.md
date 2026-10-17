<!-- The independent AI integrity review of the lock, verbatim; source sha256 3ce4ad649bfe7f41648fdb90c85b290e5c4466bc4bd302ac31418f56fe90bbb3 -->

# Experiment 102 lock: integrity review (2026-10-17)

*This is an AI review (Claude), read-only. It is not human validation.*

**Verdict: COMMIT.** The lock binds exactly the committed records and the rules. There is no BLOCKER and no SHOULD. All 78 scripted checks pass, none fail (`verify_lock.py`, `verify_output.txt`, `verify_results.json` in this folder).

## Files and commits checked
- HEAD = the launch's `head` = the lock's `protocol_commit` = `03c777d009871a9a975d2294c1d9d29403654feb`. The calibration's commit is `c5de9b778e32234e5addc2b018d50ceb269e5d24`. The design `6f22c20` is unchanged at HEAD. Since the plan's `dbc7364`, only the task-12 checklist changed (`9708418`).
- The uncommitted files:
  - `preregistration-lock.json` `f5c3d4a17209e124c2edb7a94e6492bd16476152c0134d81d567c707f73cd8a8` (content `3ceb1b4e3d10f33932d0215d53ce60cf85b0f518485ab7802f62128f0a3df5d1`) and `preregistration.md` `0b28b7717f909dbbc36ca0068abf984816908584985d3fe5907a7f03959d84b6`;
  - `outputs/experiment-102/results.json` (git-ignored) `e1509b38cbc5be8c47c475620d7e1be777b279f1193fc830f59c18bfb1349482`; in `evidence/lock-2026-10-17/`, `run-lock-…075303.973372Z.json` `7992eaf6…af4c` and `production.log` `21681f4e…8b50`.
- The committed files (in each case the working file equals the HEAD blob, and the file is tracked and clean):
  - `confirmation-v1.json` `e17ffa98…ae82`, `contract-v1.json` `4a9e7bf6…28b2`, `md1-record.json` `4f9f4283…ac4a`, `discovery-160m.json` `080f13bd…e968`, `calibration-p70.json` `5ca61816…26f1`;
  - `run.py` `f222e73a…6740`, `read_transfer.py` `113cd961…7b73`, `launch_102.py` `da4addb5…1c72`; 011's lock, whose content digest is `769bfeac…` (= `LOCK_011_SHA256`).
- **Method.** Python ran under guards: an audit hook refused writes inside the repository and any subprocess other than read-only git, and `boot_transformers` and `torch.nn.Module.__call__` were refused (the guards' self-test passed). `run.py` was imported with importlib, and only the allowed read-only helpers were called. A snapshot of `experiments/102…`, `outputs/experiment-102` and `src` taken before and after the review is identical. No model was loaded, no forward pass ran, no phase ran, and nothing was written in the repository.

## Checks
1. **Bindings: PASS.**
   - The lock file is canonical JSON, and its content digest verifies. `protocol_commit` = HEAD = the run record's `head`.
   - Each of the four `files` digests and `calibration_sha256` equals the sha256 of the committed file. Every bound record's content digest verifies. The confirmation's sha256 agrees in the lock, the state, the calibration, MD-1, the discovery record and the contract, and the records' cross-digests agree.
   - Since `c5de9b7`, only `calibration-p70.json` and its evidence were committed. The uncommitted paths are the lock pair and the lock evidence. No scientific path changed, and the runner's own `scientific_changes` agrees.
   - `stopped` = {}. `discovery` = {stop, CONSUMPTION_NOT_CONCENTRATED}, which matches the committed record (consistent with its MD-1 section, `found` = false). `models` = ['p70'], so 160M is absent, per O3.
2. **The 70M model block: PASS.**
   - **Reads.** Layer 3, T = [L03.H04], k = 1, source `lock_011`. The primary read is exactly `space_to_json(space_from_lock_011)`, with w_c and d̂_T at 101's digests (`253a4733…`, `ec1c0dfb…`). The held-out read is MD-1's `held_out` (`75e6414a…`), and the positive control is MD-1's read (`a16c8b01…`). Every read reproduces its digests, and the reads equal the calibration's.
   - **Directions.** `direction_digests` equal the calibration's 13 direction digests. Every direction, the 7 WS covectors and the ATTN naive read reproduce their in-record digests (NOTE-1).
   - **Margins, recomputed.** e90_rem 0.13836 gives ε_rem = max(0.05, 0.03459) = 0.05; e90_ins 0.11700 gives ε_ins = 0.05; both are informative. Recomputing e90 from the 36 stored D ladders (rank 33) agrees, and so does `rt.ps_margins`.
   - **Other frozen quantities.** All of these equal the calibration's:
     - ε_noun 0.10 (e90 0.13296; 2,843 cells; informative); the pooled curves, which recompute as the medians of the D ladders; the OFF medians and the ladders;
     - position evaluable (median ratio 0.9795 ≥ 0.5, recomputed from D's per-frame ratios); collinearity 0.377 (not collinear); principal cosine 0.9405 (recomputed from the two spaces);
     - the naive heads (ATTN is L05.H07; DLA and TOP are both L03.H04, which is in T); the tolerances, equal to `rt.TOLERANCES_70M`.
   - **Schedule.** It equals `rt.arm_schedule(p70, k=1, L*=3)` and the calibration's: 119 arms (117 plus NEC/SUF-ATTN). I wrote out the plan table's classes independently: 10 verdict, 23 qualifier and 86 secondary arms, with no mismatch. Rows 1–75 and the rest are in the plan's order.
   - **Gatekeeping.** "stage 1, then one Holm stage over position, direction, B and H", as in design §8.2, plan § Statistics and the 70M branch of `rt.model_label`.
3. **Manifests: PASS.**
   - C is the confirmation's 36 frames in order (from coordinated-adjective-101-38 to coordinated-adjective-102-99).
   - S1 is the sorted `_plain_keys(…, "S1:")`, 144 keys. S2 is the sorted `_plain_keys` plus `_arm_keys(…, "S2:")`, 4,284 keys. Neither has a duplicate, an independent string construction gives the same keys, and every key names a C frame (none a reserve or D frame). `manifest_sha256` matches: S1 `d6e3e69b…`, S2 `c2d0699d…`.
   - **C is still unexposed.** The manifests cover 144 token sequences, the reserve 160. None is among the 48,101 executed sequences from `g7_sequences(inputs, state)` (005–025, 101, 101-calibration and all 11 ledgers of 102). No manifest key, tagged or untagged, is among the 154,230 ledger keys.
4. **Statistics: PASS.**
   - The block equals rt's constants and the plan's literal values: Holm α 1/40; floors R 0.05, I 0.05, position 0.10, direction none, B 0.10, H 0.05; M 0.5; H non-inferiority 0.10; PS 27, PT 27, PS band 0.05; bootstrap 10,000 with seed 20261015; WORST as in the plan.
   - The rules the block does not carry also match: Holm by rank is 25 | 26/25 | 26/26/25 | 26/26/26/25; H's count is 26; collinearity 0.9; near-redundancy 0.98; the ε and τ floors and caps are design §7's.
   - **The precondition is 30 of 36, not 24** (design §8.1, plan `PRECONDITION = 30`). `n_frames` is 36. The scope is `SCOPE_STRING` (MD-1 v1), and the versions equal 020's reference.
5. **preregistration.md: PASS.** It is byte for byte `Runner.render_preregistration(lock)`. It has LF line endings only, the repository has no `.gitattributes`, and the file is not ignored.
6. **The run: PASS** (G1 itself is UNVERIFIED; see NOTE-3).
   - **The launcher's record.** There is one run record: exit 0, `refused` [], code digests equal to the HEAD blobs. `model_loads` lists only `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`; I re-hashed that snapshot against its pins, and it matches.
   - **Writes.** The run wrote only `.run.lock`, the lock and `preregistration.md` (each through a `.part` file and a rename), and `results.json` (through a `.part` file). No `.part` file is left, and the lock's `at` (07:53:24) lies in the run's window (07:53:03–07:53:24Z).
   - **The state.** Its digest verifies. It holds 11 ledgers, exactly the ones whose digests the committed MD-1, discovery and calibration records account for; the contract's ledger holds the 6 raw prompts only. It has no stage1 or confirm phase or ledger. Its `lock` block, {written, `03c777d…`, [p70]}, agrees with the files.

## Findings
- **NOTE-1 (the WS covectors and the ATTN read are bound by file digest).** `direction_digests` lists only the 13 `directions`. The 7 WS covectors and the ATTN naive read are bound through `calibration_sha256`, which `_check_lock` verifies before stage 1 and at the barrier, and through their own digests inside the record, which `_directions_from` checks. This binding is adequate.
- **NOTE-2 (some rules are bound by reference).** The labels, Holm by rank, H's 26 of 36, PER_ITEM, collinearity, near-redundancy and the ε/τ caps are not written in the lock. They are bound by `protocol_commit` and the scientific-path rule (`require_unchanged_since(lock)` in stage1 and confirm), and by the design and plan pins. The preregistration's phrase "bound by the lock's digest" is true only in this sense.
- **NOTE-3 (G1 is not recorded).** The lock records no G1 values, and I did not recompute them because that needs a model load. Their pass rests on the run's exit 0 (the runner refuses on a G1 failure) and on the 70M weights having loaded. The calibration's G1 values (reads 0.0, unit 6.7e-16) and stage 1's own G1 check (an incident on failure) cover it.
- **NOTE-4 (the launcher's lock entry is loose).** `MODELS["lock"]` allows both p70 and p160, while its docstring says the lock loads no model. Only 70M loaded, so this is cosmetic.
- **NOTE-5 (the review brief).** The preregistered precondition is 30 of 36, not 24.
- **NOTE-6 (G7 against 005–019).** For 005–019, novelty rests on local ledgers that have no committed digest (the runner reports them as unauthenticated). The ledgers of 020–025, 101 and 101-calibration are authenticated. Design §9 G7 accepts this.
- **NOTE-7 (what to commit).** `results.json` is git-ignored, so the digest above is its only record at lock time. Commit the lock, `preregistration.md` and `evidence/lock-2026-10-17/` together, because `_check_lock` needs `preregistration.md` tracked and clean.
