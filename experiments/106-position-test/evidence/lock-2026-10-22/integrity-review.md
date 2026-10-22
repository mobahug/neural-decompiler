# Experiment 106: the AI integrity review of the lock (verbatim)

An AI review (a Claude subagent), not human validation, of `preregistration-lock.json`, `preregistration.md` and this folder's
run record, before their commit. Its report (received 2026-10-22T06:18:17.071Z) follows unchanged (only the harness's two-space indentation is
removed); the assistant's dispositions follow it.

---

**Verdict: PASS WITH NOTES.** I found 0 BLOCKERs, 0 SHOULD-FIXes and 8 NOTEs. Nothing should stop committing the three new paths as they are.

**How I checked.** This is an independent AI review (a separate Claude agent), not human validation. I wrote three read-only scripts in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/integrity106-lock/`: `check_pure.py`, `check_spent.py` and `guard.py`.
- They ran with `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -I -B`, under an audit hook that refuses any write outside that scratch folder.
- `TransformerBridge.boot_transformers` was patched to refuse model loads. No load was attempted, no runner phase ran and the launcher was not run.
- Git calls used `--no-optional-locks`, except one plain `git status` at the very start.
- The repository and the outputs are unchanged by the review:
  - `git status` is still exactly the three new paths.
  - results.json is still `71b71f61…`.
  - The lock file is `efc915a1…`, the md `753af6ef…` and the run record `79026eb6…`.
  - The explore .pt files still have their 02:16–02:33 mtimes.

### Items 1–10

1. **Record integrity: OK.**
   - `content_sha256` `0af05815…` recomputes with `rc.content_digest`.
   - The file is exactly `pm.canonical_json(lock)+"\n"`, with no non-finite values. Its key set is exactly the runner's.
   - `protocol_commit` equals HEAD `398c021d94a0ce6b31bd282eb354a058a18b034a`.
   - `design` equals `run.DESIGN`: revision 4 at 8ccad6d (full hash `8ccad6d27d694566cb4c21b91bf84efc0ce487db`).
   - The design file is unchanged since 8ccad6d. The blob is `dec15467f1fcb05fcc30d97ad0ad97c6b45d01ed` at both commits, the file's sha256 is `a498b3c3f5edde9d5ae370ef785409dbee10c2489a13854f9bad2a22c8ca6033`, no commit touches it since, and it is clean in the tree.
   - Since the exploration's protocol commit `aaf5087`, only evidence files, exploration-106.json and user-check.json changed. `scientific_changes` of those paths is empty. No path under src/ and none of the five runners changed since `63a087b` (the revision-4 implementation).
   - scope, setup and versions equal the runner's and the exploration's.

2. **C₆: OK.**
   - `c6` equals all of these:
     - frames-106.json's 36 `c6` numbers, sorted;
     - frames-106.json's `chosen`;
     - `Runner().final_c6(frames)` with `require_committed=True`.
   - In the user check, all 36 rows are decided "keep", no spare is needed, `exploration_results_shown` is false and there is no waiver.
   - `checked` is exactly the required string, and it equals `run.CHECKED["user"]`.
   - `user_check_sha256` `0b34de95…` matches both the working-tree file and the HEAD blob.

3. **Manifests: OK.** For each model the manifest equals two independent rebuilds:
   - **Runner helpers:** `plan_keys` with `t_arms(gap=False, per_head=False)` at d1 and `t_arms(gap=True, per_head=True)` at d2, over the final C₆.
   - **My own builder from the key grammar:** plain keys `…|MD1|R0|PLAIN|<cue>|-`, and `MD1|R2|JOINT|P6-<arm>|INS` on the "one" prompt and `|BLK` on the "two" prompt.

   The other properties also hold:
   - Counts are 792 / 1440 / 1440, matching design §7: 22 or 40 runs per row × 36.
   - Each manifest is sorted and has no duplicates.
   - The keys cover exactly the 72 frame ids `pos-106-d1/d2-{n}` of the 36 rows, each with both the one (581) and two (767) prompts.
   - The raw frames-106.json entries agree: d2 has the same prefix as d1 plus [1077, adjective] and the gap template.
   - Each `manifest_sha256` equals the sha256 of the manifest's canonical JSON.
   - `lock_payload(frames, exploration, numbers)` reproduces `models`, `predictions` and `c6`, which is the check confirm itself makes. `confirm_model`'s manifest check also holds.

4. **Predictions: OK.**
   - Each model's `predictions` equal `exploration-106.json` `models[tag].predictions` in canonical JSON.
   - preregistration.md equals `Runner.render_preregistration(lock)` byte for byte, which confirm also requires. Every label, qualifier, median and manifest sha appears under its model.

5. **Bindings: OK.**
   - `files` (check, user_check, frames, reproduction, exploration) match both the working tree and the HEAD blobs.
   - `records` equal `spent.record_pins`, which equal `PINS_103` plus `PIN_102_CONTRACT`, which equal the HEAD blobs.
   - `modules` (42 paths) equal `Runner().modules(spent)`, the files and the HEAD blobs. They include position_test.py, the 102–105 runners, and every `src/neural_decompiler/*.py` through 103's code binding.
   - `runner_sha256` `f4591cc9…` matches run.py.
   - `statistics` match both design §6 and the module constants:
     - source median 0.3, margin 0.1, content margin 0.1, value share 0.5, count fraction 0.75;
     - carries constants 0.6 / 0.5 / 27, share median 0.5;
     - alpha "1/40", bootstrap seed 20261017, 10,000 resamples, precondition 30.
   - Tolerances (0.001 / 0.030435… / 0.047492…) match `spent.tolerances` and reproduction.json.
   - Derived thresholds hold: 27 of 36 and 30 of 36; for E₆, 15 of 19 and 16 of 19. The 27-of-36 binomial tail is 0.00197, below 0.025/6.
   - `reproduction_run` `4734eb45…` equals reproduction.json's run.

6. **G0: OK.**
   - `Runner().rederive_exploration(exploration, frames)` passes. The round-2 heads (16 / 32 / 32), the void runs (0), T's void runs (0), the d1 comparison with 103's archive (all equal), the identity maxima, the scores and the predictions all re-derive from `explore/*.pt` and 103's pinned archives.
   - `exploration_stops(exploration)` is `{}`.

7. **Run record: OK.**
   - phase lock, argv ["lock"], exit 0, head 398c021, `model_loads` [], `allowed_models` {}, `preflight` null, `refused` [].
   - The 7 writes are `.run.lock`, then the two records and results.json, each written as a `.part` file and renamed.
   - The launcher, run.py, position_test.py and 103–105 runner digests in the record match the files and the lock.
   - The lock started 4 s after 398c021 was committed. There is one lock folder and one record.
   - There is no sentinel and no memory preflight. That is as designed for a no-model phase: `MODELS["lock"]` is empty and the launcher's hook is unchanged since its passing self-test (c425dc7 changed only its docstring).
   - `git status` shows exactly the three new paths.

8. **Local state: OK.**
   - results.json is canonical and its `state_sha256` (`0e4d5888…`) verifies.
   - `phases.lock` is `{"status":"written","commit":"398c021d…"}`.
   - With `phases.lock` removed, the state equals the pre-lock backup exactly (backup `state_sha256` `6cb362c6…`). That backup is byte-identical to the post-explore backup, so nothing touched the state between explore and lock.
   - There are no running marks and no confirm phase or ledgers. The 9 ledgers of 106's own runs authenticate against the accounting digests in reproduction.json and exploration-106.json.

9. **preregistration.md: OK, with N1–N3.** It renders the lock faithfully and contains nothing the lock does not contain.

10. **Other: nothing blocks.**
    - I emulated confirm's pre-mark checks, leaving out only the commit-state check. All pass now:
      - `require_committed_code`, `require_unchanged_since(lock)` and `require_frozen`;
      - the `lock.files` digests, and the records, modules and runner digests;
      - `lock_payload` and `checked`.
    - The confirm barrier passes: 288 C₆ sequences are fresh against 48,605 executed sequences plus 84 of 106's own.
    - The guards are right: the 144 one/two prompts are lifted, while the 144 three/many prompts and all 13 spares stay guarded.
    - The precondition threshold is 30 for every model.
    - The explore .pt files and reproduce-a1.pt match their records' sha256. The pinned snapshot folders exist; I did not hash them, to spare memory.
    - **Commit constraint:** the lock's commit must touch no scientific path (src/ or the five runners), or confirm's `require_unchanged_since` will refuse.

### Findings (all NOTE)

- **N1 (NOTE): the md cites design §6 instead of stating the rules.**
  - *Why it is adequate:* the md says the rules are "bound by the lock's digest and the protocol commit". The design prose is bound through the protocol commit, whose tree holds the design file unchanged from revision 4. The numbers are bound in `statistics`, and the label code by digest: position_test.py `f6adc81d…`, read_chain.py `c7b89d04…`, run.py `f4591cc9…`.
  - *The weakness:* the lock itself carries only the short hash "8ccad6d" and no digest of the design file. Its digest therefore binds the prose only through git.
  - *Fix:* write in the lock's commit message and integrity review the design's full commit hash, its blob id and sha256 (above), and a pointer to §6, lines 258–298. Do not change the code: the md's format is fixed by run.py, and editing run.py now would be a scientific change after explore.

- **N2 (NOTE): useful details are in the lock JSON but not in the md.**
  - The md leaves out that E₆'s predictions were made on 19 frames with the scaled thresholds (count 15, precondition 16).
  - It also leaves out the tolerances, the arms and the file digests.
  - Models appear as p160, p410, p70 (canonical key order) rather than the run order.
  - *Fix:* as for N1, mention these in the commit message. No change to the files.

- **N3 (NOTE): the user check's recorded deviation is not visible in the lock or md.**
  - The user answered a narrower restatement of rules 3–5. This is documented in user-check.json `deviation` and was reviewed PASS WITH NOTES.
  - It is bound only through `user_check_sha256`. The lock's `checked` string, the md, and later the report carry the design's standard qualifier without it.
  - *Fix:* name the deviation in the lock's commit message, and carry it beside the qualifier in the final write-up.

- **N4 (NOTE): two label-deciding constants are not in `statistics`.**
  - LEFTOVER_MIN 0.02 decides the "undefined" qualifier, and the weak threshold of −1 nat is `md1.WEAK_SHIFT`.
  - Both are bound through module digests that confirm re-checks. No fix needed; you may mention them in the review.

- **N5 (NOTE): the lock does not bind launch_106.py** (`574f05c5…`).
  - *Fix:* the confirm integrity review should check that confirm's run record shows the same `launcher_sha256`.

- **N6 (NOTE, operational, before confirm): memory and disk headroom is thin.**
  - Free + inactive + speculative memory is 2.47 GiB against the 2.25 GiB floor (explore had 2.84).
  - Free disk is 12.69 GB against the 10 GB floor (explore had 13.99, so 1.3 GB was lost since), with 2.26 GB of swap in use.
  - A launcher refusal costs nothing. But running out of disk or memory mid-run would void that model's labels in a once-only phase.
  - *Fix:* free a few GB of disk and close heavy apps until both are at least at explore-time levels.

- **N7 (NOTE): a stale-looking bytecode cache exists, but it is harmless.**
  - `experiments/106-position-test/__pycache__/run.cpython-312.pyc` was written at 08:39 by an import outside the launcher. `PYTHONDONTWRITEBYTECODE` stops writing caches, not reading them.
  - Its header matches run.py's mtime (01:08:54) and size (127040), and run.py equals the committed blob, so it cannot have changed the lock.
  - *Optional:* delete the git-ignored `__pycache__` folders before confirm.

- **N8 (NOTE): the lock can still be rewritten until it is committed.**
  - The lock phase has no sentinel by design, and `lock()` refuses only once the lock is tracked. A re-run before the commit would silently produce a new `at` and a new digest.
  - Exactly one run exists, and its `at` (06:05:10Z) matches the record.
  - *Fix:* commit the three paths now, unchanged, and do not re-run the lock.

### Key verified values

| item | value |
|---|---|
| C₆ | 36 rows: [630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728]; checked by the user; user check `0b34de95…` |
| p70: T {L03.H04} | 792 keys, manifest `1de69e12…`; predicted CUE_READ (content), CARRIES_AT_DISTANCE; medians rec(T) 0.8538, rec_cue 0.8389, rec_mid 0.0213 |
| p160: T {L03.H01, L07.H07, L11.H00} | 1440 keys, manifest `8bfc1597…`; predicted CUE_READ (content), CARRIES_AT_DISTANCE; medians 0.8038, 0.7430, 0.0103 |
| p410: T {L07.H02, L07.H10, L17.H04} | 1440 keys, manifest `4dd85c84…`; predicted CUE_READ (content), CARRIES_AT_DISTANCE; medians 0.7763, 0.6180, 0.0054 |
| E₆ basis of the predictions | 19 frames; count threshold 15; precondition 16 |
| lock | content_sha256 `0af05815…`; file sha256 `efc915a1…`; protocol commit 398c021 |
| other files | md `753af6ef…`; runner `f4591cc9…`; run record `79026eb6…`; state `0e4d5888…` (pre-lock `6cb362c6…`) |

---

## Dispositions (by the assistant)

| note | disposition |
|---|---|
| N1. The md cites design §6 instead of stating the rules | applied in the lock's commit message: the design's full commit `8ccad6d27d694566cb4c21b91bf84efc0ce487db`, its blob `dec15467f1fcb05fcc30d97ad0ad97c6b45d01ed`, its sha256 `a498b3c3f5edde9d5ae370ef785409dbee10c2489a13854f9bad2a22c8ca6033`, and §6 at lines 258–298; no file changed (run.py fixes the md's format, and editing it now would be a scientific change after explore) |
| N2. Details in the lock JSON but not in the md | applied in the commit message: E₆'s 19 frames with the scaled thresholds (count 15, precondition 16), the tolerances, and the md's model order (canonical key order); no file changed |
| N3. The user check's deviation is not visible in the lock or md | applied in the commit message; the final write-up carries the deviation beside the qualifier |
| N4. LEFTOVER_MIN and the weak threshold are not in `statistics` | recorded here: LEFTOVER_MIN 0.02 (position_test.py) and the weak shift −1 nat (`md1.WEAK_SHIFT`) are bound through the module digests that confirm re-checks; no change |
| N5. The lock does not bind launch_106.py | the confirm integrity review will check that confirm's run record shows launcher sha256 `574f05c5…` |
| N6. Memory and disk headroom is thin | confirm runs only if the launcher's designed preflight passes (2.25 GiB memory, 10 GB disk, 105's revision 6 §10); the assistant does not delete the user's files or close their apps; the numbers at launch are in confirm's run record |
| N7. A bytecode cache from an import outside the launcher | no change: the reviewer verified it matches the committed run.py, and the cache folders are git-ignored |
| N8. The lock can be rewritten until committed | applied: the three paths are committed unchanged, and the lock was not re-run |
