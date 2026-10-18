*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of the preregistration lock (`preregistration-lock.json`, `preregistration.md`, `evidence/lock-2026-10-18/`; HEAD `759d4ef`), 2026-10-18

## What I checked
- **Read:** the lock (uncommitted; content digest `4898420f…`), `preregistration.md`, the state, the run record, and the committed C₃, MD-2 and discovery records.
- **Script `l1`** (read-only; `nn.Module.__call__` and `load_model` refused):
  - it re-derives the lock's models with the runner's `lock_models` and the manifests with `arm_keys`;
  - it checks every key against all executed ledgers, and C₃ against G7;
  - it compares `preregistration.md` byte for byte;
  - it evaluates confirm's preflight without a mark. The snapshot files are hashed; no model is loaded.
- **Afterwards:** `git status` is unchanged.

## Verdict: GO
- Every check passes.
- Commit `preregistration-lock.json`, `preregistration.md` and `evidence/lock-2026-10-18/`, then launch `confirm` once, **detached**.
- Confirm's preflight passes now in every part that does not depend on the commit.

## (1) The lock's fields
- **Digest:** the content digest verifies, and the file is canonical JSON.
- **Files:** `files` equals the sha256 of the committed, clean C₃ (`84f9908d…`), the MD-2 record and the discovery record.
- **Provenance:** `protocol_commit` is `759d4ef687ab…`; `design` is revision 5 / `5a313d9`; `scope` is `md2.SCOPE`; `setup_name` is `production`.
- **`statistics` equal §6 exactly:**
  - alpha "1/40", equal to `md2.ALPHA`;
  - CARRIES: median 0.60, frame 0.50, count 27; share median 0.50; margin 0.10; precondition 30;
  - bootstrap: 10,000 resamples, seed 20261017; random sets: 10, seed 20261017.
- **`predictions` equal §2:**
  - H3 (p160): rec 0.81, ins 0.92, blk 0.70;
  - H4 (p70): rec 0.83, ins 0.86, blk 0.80, minimum 0.75.
- **`frames`** are C₃'s 36 frame ids, in order.
- **`discovery_410m`** is {result, no stop, T = [L07.H02, L07.H10, L17.H04]}, equal to the discovery record.

## (2) The models, re-derived
- **`lock_models`** (C₃, MD-2 record, discovery record) equals the lock's `models` in canonical JSON, for p70, p160 and p410.
- **Every model's** arms, comparison sets, read set and stage layers equal the source record's (MD-2 record for p70/p160, discovery for p410).
- **Manifests** equal the sorted `arm_keys` over C₃, and each `manifest_sha256` verifies. Within each model the ordered keys are unique:

  | model | arms | keys = 36·(2 + 2·arms) |
  |---|---|---|
  | p70 | 14 | 1,080 |
  | p160 | 18 | 1,368 |
  | p410 | 18 | 1,368 |

  In all, 3,816 confirm runs.
- **No manifest key is an executed key:** none of the 3,816 keys appears among the 170,178 executed ledger keys (005–025, 101, 102's ledgers, 103's own).
- **The G7 barrier:** none of C₃'s 144 sequences (all four cues) is among the 48,245 executed sequences, and `assert_fresh` passes as confirm runs it.

## (3) `preregistration.md`
It equals `render_preregistration(lock)` byte for byte (1,656 bytes): the lock's digest, its commit, the scope, the 410M discovery, each model's T, arms and manifest digest, and "design revision 5 §6".

## (4) The state
- The `lock` block is `{status written, commit 759d4ef…, models [p160, p410, p70]}`.
- There is no `confirm` phase and no `confirm-result.json`.
- `check_bindings` passes: the MD-2 record is the last attempt's pass under the frozen C₃ and the inputs, and the discovery record binds the MD-2 record, contract, C₃, inputs and the state's run.

## (5) The run record
- `head` is `759d4ef…`; exit 0; 17:12:53 → 17:13:14.
- `allowed_models` {}; `model_loads` []; `refused` [].
- **Allowed writes:** only the run lock, the lock record (`.part` and rename), `preregistration.md` (`.part` and rename) and one state write.
- **No sentinel:** the launcher makes sentinels only for the model phases and `freeze`. `lock` may be re-run until its record is committed; after that, `lock()` refuses ("the lock is committed; it is never rewritten").

## (6) Confirm's preflight and runtime
- **These pass now:**
  - all three snapshots verify (files hashed), and the runtime equals the reference with 4 threads;
  - C₃ is frozen and committed, and `check_c3` passes;
  - the lock re-derives from its records, and the bindings and the barrier pass (above);
  - no scientific path has changed since the MD-2 record or the lock's commit, and none is uncommitted;
  - in confirm, the guard keeps 102's C and reserve (292 sequences) and unguards only C₃'s.
- **These need the commit:** the lock and `preregistration.md` must be committed and unchanged, and the lock's file digests must hold. They already do in content.
- **Runtime:** 3,816 runs. 410M takes about 1,368 × 0.244 s (discover's rate) ≈ 5.6 min, plus heavier plain captures; 160M ≈ 1.6 min; 70M ≈ 0.5 min; the loads and the preflight about 1–2 min. **About 10 min; budget 20.**
- **An interruption:**
  - before the first confirm ledger, the run is withdrawn (not spent);
  - after it, the result keeps the completed models, and every later model is `NOT_EVALUABLE_INCIDENT`.
  - Run it **detached** (`nohup`/`run_in_background` under `caffeinate -i`, power connected), poll the state, and run nothing else meanwhile.

## For the report: how random the R controls are (from the lock's arms)
- **p410 (N-1): forced to one set.** Outside T, the attention-≥-0.1 pools are {L07.H09, L07.H13} for two L7 draws and {L17.H00} for one L17 draw, so all 10 sets are {L07.H09, L07.H13, L17.H00}. Their D1 singletons are about −0.0003 to −0.0004. `BEATS_RANDOM_SAME_LAYER` for 410M is therefore T against the other cue-attending heads of T's layers, not a random sample.
- **p70: two sets, and in effect one.** The draws alternate between {L03.H02} (4 sets) and {L03.H07} (6 sets). With 6 of 10 values equal, the per-frame median is always rec({L03.H07}). This has no consequence, because H4 is CARRIES only and does not use R.
- **p160: genuinely random at L3 and L11, fixed at L7.** There are 10 distinct sets: L3 draws from 6 heads (H00, H02, H04, H08, H10, H11), L11 from 7 (H03, H05, H07–H11), and L7 is always L07.H03, the only other attending head of L7.
- All three follow §6.3 as frozen. The report should state them beside the R outcomes.

## GO / NO-GO
- **Commit the lock, `preregistration.md` and `evidence/lock-2026-10-18/`: GO.**
- **Launch `confirm` (once, detached): GO,** at a HEAD where the lock is committed and nothing scientific has changed since `759d4ef`.
