# Experiment 106: the AI integrity review of the exploration (verbatim)

An AI review (a Claude subagent), not human validation. It contains exploration results: per design §2, the user's check of C₆ is put to the user before these are shown. Its report follows unchanged; its notes need no change to the record.

**Experiment 106 `explore` (E₆ on Pythia-70M, -160M and -410M): integrity review of the exploration's outputs**

*This is an AI review by an independent Claude agent, not human validation. It was read-only: I made no edits or commits, loaded no model and ran no runner phase. Every check ran with `HF_HUB_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`, under an audit hook that refuses any write inside the repository. It recorded no write attempts, and `git status` is unchanged.*

**Verdict:** PASS WITH NOTES

## Findings

1. **NOTE: the lock depends on local files that git ignores.**
   - **Evidence:** `.gitignore` ignores `outputs/experiment-106/*`. The lock calls `rederive_exploration`, and through it `require_measurements`, which checks the sha256 of:
     - `outputs/experiment-106/explore/p70.pt` (`1764ca78…`)
     - `outputs/experiment-106/explore/p160.pt` (`9eded010…`)
     - `outputs/experiment-106/explore/p410.pt` (`d7794d2a…`)
   - The lock also needs `outputs/experiment-106/results.json`, whose explore run id must equal the record's (`2ea75c51c9fa471594ed4fdef5673456`). If any of these files is lost or changed, the lock and the report refuse.
   - **Fix:** leave these files untouched through the report and back them up. The record needs no change.

2. **NOTE: the user's check now follows an exploration whose results exist.**
   - **Evidence:** design §2 says the user is shown the C₆ material "before any exploration result". That material was fixed beforehand in `evidence/user-check-material-2026-10-22.md`, and `user-check.json` does not exist yet. This review's table, and E₆'s labels in any commit message, are exploration results.
   - **Fix:** put the committed material and question to the user before passing on this review's numbers or the labels. Record `exploration_results_shown` truthfully: true if the user saw any result first. The lock accepts either value, so this is a duty to record what happened, not a blocker.

3. **NOTE: two record fields have no force and could be misquoted.**
   - **Evidence:**
     - Every model's `score.relay_qualifier.qualifier` is "value". It is computed for every model, but `qualifier_of` ignores it under `CUE_READ`.
     - `score.cue_qualifier_heads` holds per-head descriptives that differ from T's in two heads: 160M L11.H00 is "undefined" and 410M L07.H10 is "mixed" (median attention to the cue minus to " very" is −0.063).
     - The prediction's qualifier is T's, computed from T's mean attention as §5.5 and §6 fix it: "content" in all three models.
   - **Fix:** none needed in the record. When the lock and preregistration are written, quote `predictions.qualifier`.

Nothing should stop the commit of `exploration-106.json` and the evidence folder. Nothing in the exploration's outputs should stop the lock; it still waits for the user's committed `user-check.json`.

## Verification results

**1. The record and G0**
- **Record digests:** `content_sha256` (`e9ad316c…`) recomputes, and the file is byte-for-byte the runner's canonical rendering. Each model's `measurements` sha256 equals its `.pt` file.
- **Bindings:**
  - `frames_sha256` and `reproduction_sha256` match the committed files.
  - `protocol_commit` is aaf5087, which is HEAD.
  - The design is revision 4 at 8ccad6d, and the design file is unchanged since that commit.
  - 103's five records and 102's contract equal their pins.
- **The runner's G0:** `Runner().rederive_exploration(record, frames_106())` passes. It compares score and predictions exactly (canonical JSON, no rounding), and also `round2_heads`, `void`, `t_void`, `identity_max` and `d1_plain_equal_103`.
- **My own recomputation from the saved `.pt` files** used the design's definitions, not the runner's scoring code. Every value equals the record exactly:
  - the shift Δc_full for all 38 frames per model;
  - weak frames: none;
  - each frame's recovery for T's seven arms (largest difference 0);
  - the medians, the win counts and the sign-test p of 1/524288;
  - the scaled carry test, the precondition, the source label and the cue qualifier;
  - T's and each head's attention medians;
  - the second-round selection;
  - the identity maxima: every value is finite and under tolerance, with every split head checked in both runs of every frame;
  - the distance-1 plain pairs, bit for bit against 103's archives (each archive's sha256 matches its pin);
  - the predictions.
- **Additional consistency checks:**
  - At layer 0, the inserted-word profile arm reproduces the plain contrasts bit for bit, and the cue arm is a full swap bit for bit, in every frame of every model.
  - The attention rows have p_t+1 keys and sum to 1 within 2.2e-7.
  - Every saved contrast is finite and covers the 79 nouns.
  - No rehearsal-only arm and no distance-1 arm ran in explore.
  - E₆'s frames are C₃'s prefixes with " very" (token 1077) inserted, with p_c from 4 to 7.

**2. Stops, accounting and predictions**
- `exploration_stops(record)` returns `{}`.
- In every round of every model, planned = executed = ledger length, and nothing is void:

  | model | round 1 runs | round 2 runs |
  |---|---|---|
  | 70M | 798 | 1,216 |
  | 160M | 1,596 | 2,432 |
  | 410M | 2,508 | 2,432 |

  That is 42, 84 and 132 runs per frame in round 1, plus 4 per second-round head (16, 32 and 32 heads), as §7's arithmetic gives.
- The predictions follow §6 mechanically:
  - The thresholds are 15 = ⌈0.75·19⌉ and 16 = ⌈(30/36)·19⌉.
  - The precondition holds in 19 of 19 frames at both distances.
  - There was no incident and no void arm of T, so no model gets `NONE`.
  - The label is the first matching row of §6.
  - The qualifier comes from T's cue qualifier: all leftovers are at least 0.02, so it is defined.
  - The distance label comes from the scaled carry test.

**3. The run record and the state**
- **Code:** the sha256 of the launcher, `run.py`, `position_test.py` and the 103, 104 and 105 runners equals HEAD's files. The scientific code is unchanged since 63a087b, and there are no tracked changes.
- **Launch:**
  - Models loaded: only 70M, 160M and 410M at their pinned revisions, once each.
  - Refused writes: none. Exit code: 0.
  - The head equals the sentinel's. There is one explore sentinel and one explore run record.
  - Writes were limited to `results.json` (11 atomic writes), the three `.pt` files and `exploration-106.json`.
- **Preflight:** 3,052,093,440 B of memory against the 2.25 GiB floor, and 13.99 GB of free disk against 10 GB. Swap use (2.56 of 3.07 GB) was recorded only.
- **State:**
  - The digest verifies.
  - Explore is recorded once: status complete, run id equal to the record's, and no running mark.
  - Neither a lock nor a confirm phase is present.
  - Each model's state entry equals its record entry.
- **Ledgers:**
  - There are exactly six explore ledgers, one per round per model. Each one's sha256 equals the record's accounting digest, and each equals the planned key list in order.
  - The keys name only E₆'s 19 distance-2 frames and their 19 C₃ distance-1 frames, with the one and two prompts only. The distance-1 keys are plain runs only: 38 per model, all in round 1.
  - No ledger key reruns a token sequence of C₆ (288 sequences), the spares (104), the gate (8 + 8), the other C₃ frames (68) or any three/many prompt.

**Recomputed key numbers** (all 19 frames at both distances; no weak frames)

| | 70M | 160M | 410M |
|---|---|---|---|
| Δc_full at distance 2, range (nat) | −5.730 to −2.609 | −7.015 to −4.138 | −9.225 to −5.267 |
| Median rec, T-whole | 0.8538 | 0.8038 | 0.7763 |
| Median rec, T-cue | 0.8389 | 0.7430 | 0.6180 |
| Median rec, T-mid | 0.0213 | 0.0103 | 0.0054 |
| Frames with rec_cue − rec_mid > 0.10 (needs 15) | 19 | 19 | 19 |
| Whole patch (scaled test) | CARRIES, 19 frames | CARRIES, 19 frames | CARRIES, 19 frames |
| T's attention to the cue / to " very" at distance 2 | 0.7035 / 0.1391 | 0.8169 / 0.0497 | 0.5456 / 0.1735 |
| T's attention to the cue / to offset 2 at distance 1 | 0.6961 / 0.1149 | 0.9112 / 0.0413 | 0.6934 / 0.0570 |
| Share difference (needs 0.10) / cue − " very" attention | 0.3275 / 0.5659 | 0.3240 / 0.7482 | 0.4590 / 0.3748 |
| Prediction | `CUE_READ`, content, `CARRIES_AT_DISTANCE` | same | same |
| Second-round heads | 16 | 32 | 32 |
| Largest identity error (tolerance) | 3.35e-6 (1e-3) | 1.81e-6 (0.0304) | 3.11e-6 (0.0475) |

The check scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/integrity106-explore/` (`check_a_record.py` through `check_d_provenance.py`, with the guard in `guard.py`).
