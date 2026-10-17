<!-- The independent AI integrity review of discovery-160m.json, verbatim; source sha256 0d6cdcbf726f7da41ce0c2db600a5f0772e617097fcfbc5988cfe73c3e715578 -->

# Experiment 102: integrity review of the 160M discovery record (2026-10-17)

*This is an AI review (Claude), read-only. It is not human validation.*

Scope: integrity only (did MD-1 run on 160M exactly as committed?); neither the design nor MD-1's thresholds are re-litigated, and the result is not judged. Method: `review_discovery.py` here (43 automated checks, all PASS; output in `review_results.json`) and `extra_checks.py` (descriptive), run with
`HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python`. An audit hook refused any write inside the repository (0 refusals); `boot_transformers` and `torch.nn.Module.__call__`
raised (0 attempts). No model was loaded; no phase, launcher or `verify` was run; the state was read as JSON; only `inputs`, `discovery_digests`, `confirmation_frames` and `durable_records` were called on a `Runner()`.

## Verdict: **COMMIT**

## Commits and files checked (sha256)
- Launch HEAD = `protocol_commit` = HEAD = `2e270d79eeb5fb452cad7ebf5ca82e5f567c14fd` (committed 07:14:38Z, 7 s before the launch; nothing since). MD-1 record: `5a319b50eee0…`; contract: `50ff09c7ed26…`.
- `discovery-160m.json` `080f13bd3e30f14e2358b11a0571ddf4d15e037a9ed00f89784ca9a6cff9e968` (its `content_sha256` `95025e00…` verifies); `results.json`
  `16571dadf6d374891803e30a12e41166ced0c9e0896e2217515cd5893db39fde`; `discover-p160.pt` `a8648020cfe9f222b71e467b36fd59fdddb30a2b2484c4b1f05f8b5872628873`.
- Committed records: `md1-record.json` `4f9f4283…`, `contract-v1.json` `4a9e7bf6…`, `confirmation-v1.json` `e17ffa98…`. Code: `run.py` `f222e73a…`, `read_transfer.py`
  `113cd961…`, `read_discovery.py` `d43d3d9b…`, `launch_102.py` `da4addb5…`; each equals its blob at `2e270d7` and both run records' digests.
- Evidence: `run-discover-2026-10-17T071445.097325Z.json` `e1857509…`, `discover-2e270d79eeb5.sentinel` `4a0caa11…`, `production.log` `27957385…`;
  `run-verify-2026-10-17T073009.512370Z.json` `771a43dc…`, `production-discovery.log` `f60529aa…`.

## Checks
1. **Record integrity: PASS** (the run-id cross-check is UNVERIFIED by design; see NOTE 1).
   - The content digests verify (the record's, with `rc` and my own canonical JSON; the MD-1 record's, the contract's, the state's own). `protocol_commit` = the discover
     run record's `head` = the sentinel's commit = `state.phases.discover.commit` = the verify run's head = HEAD.
   - `git diff --name-only` from `5a319b5` and from `50ff09c`, to `2e270d7` and to HEAD, lists 10 and 15 paths, none under `src/` and not `run.py`. The working tree is
     clean; only the six new record and evidence files are uncommitted.
   - `md1_record_sha256` = the file = its HEAD blob = the state's `verify.md1` sha256; `contract_sha256` = the file = its HEAD blob. `discovery_path` = the MD-1 record's =
     `Runner().discovery_digests()` (92 = 92 = 92, no difference). `inputs_sha256` `0e830d6e…` = the MD-1 record's = `inputs_digest(Runner().inputs())`.
     `confirmation_sha256` = the file = its HEAD blob = the state's = the MD-1 record's = the contract's.
   - `status` `stop` and `stop` `CONSUMPTION_NOT_CONCENTRATED` equal `md1.stop`, `md1.discovery.stop` and the state's; `md1.found` is false, there is no `read` section, and
     `_discovery_consistent` is true. The configuration (`md1_thresholds_160m` null), design r5, plan r10, model (`rt.P160`), `md1.VERSION`, `md1.THRESHOLDS` and versions all match.
2. **MD-1's decision, recomputed: PASS.** I recomputed it from `discover-p160.pt` twice, once with md1's functions and once with my own arithmetic and median, under
   `thresholds_for("p160")` (= 70M's: 0.5, 0.7, 0.1, 0.70, 0.60). Every value is bit-identical to the record's.
   - Split 18/18, equal to my own sha256 sort and to the MD-1 record's D1/D2. Behavior: Δc_full ≤ −1 nat in 36 of 36 frames (≥ 30); the weakest is −4.126; all 36 values bit-equal.
   - Profile: R_c = 1.000, .992, .981, .977, .557, .544, .539, .538, .247, .246, .219, .148. The largest drop is Δ_3 = 0.4200 (runner-up Δ_7 = 0.291), so L* = 3.
     R_c(3) = 0.977 ≥ 0.7 but Δ_3 < 0.5, so the layer is not CONCENTRATED: `CONSUMPTION_NOT_CONCENTRATED`. R_t matches. `decide` and my own rule chain both give that
     stop, with layer 3, `read_set` null and detail {profile}.
   - After a (c) stop the rules evaluate no candidates, T or k, and the record holds none. Reported with no force, and all matching: attention and s_h (D1, D2) for all
     144 heads; layer-3 candidates (≥ 0.1) H00, H01, H02, H04, H06, H08, H10, H11; the same top three (H01, H06, H02) at attention 0, 0.1 and 0.2, giving the prefixes
     H01, H01+H06, H01+H06+H02; joint recovery D1 0.3386/0.3497/0.3461 and D2 0.3447/0.3468/0.3502. No prefix reaches 0.70, so no k would exist.
   - The robustness map (11 cells, all computable) equals the record's: Δ 0.4 gives `NO_COMPACT_READ`; every other cell gives `CONSUMPTION_NOT_CONCENTRATED`. Also matching:
     the naive picks (ATTN L11.H10, TOP L03.H01, DLA L11.H00), the attribution medians from the 18 saved gradients, G3_max 1.21e-6, GG 0 and the file's accounting.
   - Why R1 and R2 ran after the stop: R1 contains the profile patches, so (c) cannot be decided before it. Plan § MD-1's execution requires both: R1 "runs to completion
     whatever the profile shows", and R2 "runs even after a (c) stop, so that the map's lower-threshold cells are computable" (design §4). `_md1` runs R2 whenever the
     profile's argmax exists; the Δ 0.4 cell uses R2's joints (0.420 ≥ 0.4 reaches (d)). R2 = 36 frames × 2 multi-head prefixes × 2 directions = 144.
3. **Measurements and verify: PASS.** `md1.measurements` names the path and `a8648020…`, the file's sha256. `state.phases.verify.discovery` reads `reproduced`, with sha256
   `080f13bd…` (the record as it is now), commit `2e270d7` and time 07:30:31Z, inside the verify run. The verify run record: `verify --record discovery` at `2e270d7`; exit 0;
   loads only 160M @ `582159a2…`; `refused` []; 4 threads; its only writes are the lock and the state. Its log reads "every MD-1 number recomputes … bit for bit", then exit 0.
4. **Ledgers and isolation: PASS.**
   - `discover|p160|R0/R1/R2` (144, 12114, 144) are, key for key and in order, the keys of `round0_specs`, `round1_specs(ids, D1, 12, 12)` (36·48 + 36·288 + 18) and
     `round2_specs(ids, needed)`. Their 144 distinct untagged keys are exactly D's prompt keys, and their token sequences are D's 144 (also rebuilt from `d_prompts`).
     Accounting: in each round planned = executed = the ledger's size, `void` is [], and `sha256` = sha256 of the sorted ledger.
   - No C or reserve prompt (36 + 40 frames, 304 sequences) appears in any of 102's 8 ledgers, by sequence or by frame id, nor in the 23 earlier experiments' ledgers.
   - The only other 160M ledger, `contract|p160|a1`, holds 6 raw `102-raw-*` keys: the contract's raw prompts, none of them a D sequence. The retrodict ledgers still
     match the MD-1 record's digests, and the state's retrodict, contract and `verify.md1` blocks still agree with the MD-1 and contract records.
   - The saved file is complete: 12,384 logits digests (one per non-GRAD key); 1,728 G3 values (one per PROF key); 344 contrasts per frame, each 79 finite float64 values;
     18 gradients (D1) × 144 heads; plain slices = `round0_sites`; the plain runs' digests and contrasts recompute from their saved logits.
5. **The launcher record: PASS.** discover: exit 0; `model_loads` only `EleutherAI/pythia-160m-deduped` @ `582159a2dfe3e712a8d47ae83dec95ae3bde8e7e` (= allowed = `rt.P160`);
   `refused` []; 4 threads (also the state's runtime). Its 19 write events are all in `outputs/experiment-102/` or are `discovery-160m.json` and its `.part`, in the runner's
   order: lock, begin mark, R0 ledger, R0 `.pt`, R1 ledger, R1 `.pt`, R2 ledger, final `.pt`, record, end state. The sentinel reads "discover launched at
   2026-10-17T07:14:45.097325Z on 2e270d79…". The log has the stop line and exit 0, with no incident or traceback. Timeline: commit 07:14:38Z, launch 07:14:45Z, finish
   07:29:26Z, verify 07:30:09–07:30:32Z; the record's `at` (07:15:06Z) is its provenance time, taken before round 0. Durable records: contract, discovery, md1,
   retrodiction-a1; no incident file or entry, no running mark, no leftover `.part`.
6. **Gates: PASS.** G3: all 1,728 profile patches have a value, and the maximum, 1.208e-6, is within the contract's 160M tolerance of 1e-4. G0: the L0 patch at p_c
   reproduces the other prompt's logits digest and contrasts in 72 of 72 cases. Landing: `pm.run_patched` raises on any inexact replacement or change outside the site,
   `Executor.patch` does not catch it, and `discover` turns any exception after a ledger into an incident: none was recorded, exit 0, executed = planned. GG (recorded only): 0. No incident to explain.

## Findings
No BLOCKER.
- **SHOULD 1.** Commit `discovery-160m.json` byte for byte (`080f13bd…`, the hash the state's verify block binds), with `evidence/discover-2026-10-17/` and the two new
  `verify-2026-10-17/` files, and with no scientific path. Leave `md1-record.json` and `contract-v1.json` untouched, since `calibrate` re-checks the record's
  cross-digests. None of these files is git-ignored, and no attribute, filter or autocrlf applies.
- **NOTE 1.** By design, the run id `a59547f7…` lives only in the transient running mark (which `_end` removes) and in the record. It is in no surviving state, run record
  or log, so it cannot be cross-checked. It differs from the contract's and the MD-1 record's ids.
- **NOTE 2.** The DLA values need the weights, so I could not recompute them; their argmax was taken over the record's table. Only the launcher-run `verify --record
  discovery` (exit 0) covers them. They carry no force, and the stop does not depend on them.
- **NOTE 3.** Scale: the whole launch took 881 s for 12,402 passes (12,384 forward, 18 forward–backward), ≤ 0.071 s per pass (70M's retrodiction: 4,914 at ≤ 0.043 s). The contract's 0.45 s
  is the median of 4 forwards capturing 252–276 sites each, like R0's 144 plain runs (229–265); R1's and R2's patches capture at most 15 (PROF) or none. Completeness rests on checks 3 and 4, not on speed.
- **NOTE 4.** Descriptive only. The 72 PROFt L00 patches are no-ops by construction: the token at p_t is shared, so source and target are bit-equal. 1,234 of 10,368
  head patches, all in layers 7–11, leave the logits bit-identical: in 1,174 the head's result at p_t is bitwise equal in both plain runs, and in 60 it differs by
  ≤ 1.5e-8. `pm` checks that every replacement landed exactly, so these are not skipped runs.
