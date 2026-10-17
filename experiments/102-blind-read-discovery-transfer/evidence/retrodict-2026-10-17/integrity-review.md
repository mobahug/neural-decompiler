<!-- The independent AI integrity review of md1-record.json, verbatim; source sha256 7c9d869701629b167c6eb0973196e22474798787bb0bfa86568b3dbb87465ce7 -->

# Experiment 102: integrity review of the 70M retrodiction's MD-1 record (2026-10-17)

*This is an AI review (Claude), read-only. It is not human validation.*

Scope: integrity only (did the phase run as committed?); neither the design nor MD-1's thresholds are re-litigated. Method: `review_md1.py` here
(44 automated checks, all PASS; output in `review_results.json`), run with `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python`. An audit hook
refused any write inside the repository (0 refusals), and `TransformerBridge.boot_transformers` and `torch.nn.Module.__call__` were patched to raise.
No model was loaded and no phase, launcher or `verify` was run. The state was read as JSON; only `inputs`, `discovery_digests`, `confirmation_frames` and `durable_records` were called on a `Runner()`.

## Verdict: **COMMIT**

## Commits and files checked (sha256)
- Launch HEAD = `protocol_commit` `5a319b50eee0dbd661e9a888531c52f37ad45d33`; HEAD `f96d969c882ce56edd5f573d4bce3f059c103fa2`.
- `md1-record.json` `4f9f42832ee68ef4796b908543210110fb01dd09f1878566117c074e0bc7ac4a`; `retrodiction-a1.json` `8c63d9a878f091caac93aecc67abfc1b3d61c347147dbe93282d2ee605a9ce96`.
- `results.json` `5e11d8ea3eadbf0c0b42968fd826737ee8b32c45c570aa948ca24950344b1c93`; `retrodict-p70-a1.pt` `c9ff91053c214ae5af91ce024a902e77364fea26444029f268936fc484b96c11`;
  `retrodict-p70-a1-RC.pt` `dc6f4fd477514b6fe17902ef1d4ba8a72f1179eafc0a284169c763e26871535e`.
- `confirmation-v1.json` `e17ffa98…`, `read_discovery.py` `d43d3d9b…`, `read_transfer.py` `113cd961…`, `run.py` `f222e73a…` each equal their blobs at
  `5a319b5` and at HEAD. `launch_102.py` is `2e181f6c…` at `5a319b5` and `da4addb5…` at HEAD. Evidence: `retrodict-2026-10-17/` (run record, sentinel, log) and `verify-2026-10-17/` (run record, log).

## Checks
1. **Record integrity: PASS.** The record's and the attempt file's content digests verify, and so does the state's own digest. `protocol_commit` = the attempt's `commit` =
   the run record's `head` = `5a319b5…`, an ancestor of HEAD. `git diff --name-only 5a319b5 HEAD` lists only `evidence/launch_102.py`, and nothing
   uncommitted is scientific. Run id `92a4db8b…` is the same in the record and the attempt file; the state holds one attempt, field-equal to both (NOTE 1).
   `version` ("MD-1 v1") and `thresholds` equal `md1.VERSION` and `md1.THRESHOLDS`, also in the MD-1 section, in `attempts[0]` and in the attempt file. `md1_source_sha256` =
   sha256(`read_discovery.py`). `discovery_path` = `Runner().discovery_digests()` (92 = 92, no difference). `inputs_sha256` = `inputs_digest(Runner().inputs())`
   (`0e830d6e…`). `confirmation_sha256` = the file's sha256 = HEAD's blob = the state's = the attempt's. The configuration, design (r5), plan (r10) and 70M model block equal the runner's.
2. **MD-1's decision, recomputed: PASS.** I recomputed it from `retrodict-p70-a1.pt` twice, once with md1's functions and once with my own arithmetic and
   median; every value is bit-identical to the record's.
   - Split: `split_d` and my own sha256 sort give the record's D1/D2, 18/18, disjoint, and their union is D's 36 ids.
   - Behavior: Δc_full ≤ −1 nat in 36 of 36 frames (≥ 30). The weakest frame is −2.604; all 36 `full_shift` values are bit-equal.
   - Profile: R_c = 1.000, 0.983, 0.965, 0.977, 0.133, 0.133. Δ_3 = 0.844 is the maximum (≥ 0.5) and R_c(3) = 0.977 (≥ 0.7), so L* = 3, CONCENTRATED. R_t matches.
   - Attention (median over D1): layer 3's candidates (≥ 0.1) are L03.H02 0.1165, L03.H04 0.7381 and L03.H07 0.1143; all 48 heads match.
   - s_h on D1 ranks them L03.H04 0.8289, L03.H07 0.0013, L03.H02 0.0002. The 5 required prefixes and their D1/D2 joint recoveries match.
   - T = {L03.H04} with the smallest k = 1: joint recovery 0.8289 on D1 (≥ 0.70) and 0.8250 on D2 (≥ 0.60), no stop. `decide` and the 11-cell
     robustness map equal the record's (L* = 3 and T = {L03.H04} in every cell).
   - Also matching: the naive picks (ATTN L05.H07, TOP and DLA L03.H04), the attribution medians, G3_max 1.09e-6 (≤ 1e-4), GG_gaps_max 0,
     the file's own accounting, and step (e)'s write and held-out axes (digests equal; see NOTE 2).
3. **Retrodiction verdict: PASS.** Structural: found, L* = 3, T = {L03.H04} as a set (`md1.RETRODICTION_EXPECTED`). Read check, recomputed from the RC file
   (its fractions bit-equal the record's): N_f > 0 in 36/36 frames, S_f > 0 in 36/36, medians 1.0136 and 1.0237 (≥ 0.5), minima 0.856 and 0.873; G2_max 1.9e-7
   and the RC's G3_max 5.7e-7 are within 1e-4. `passes` = structural ∧ read check = true, as stated in the record, the attempt summary and the state's
   `phases.retrodict.record` (which equals the file's sections). cos(w_c^MD-1, w_c^011) = 0.946143629125188 recomputes from the record's covector and 011's lock.
4. **Measurements and verify: PASS.** Both files' paths and sha256 equal the record's `measurements`. The state's `phases.verify.md1` reads `reproduced`; its
   `sha256` `4f9f4283…` equals the record's current sha256 and its commit equals HEAD. The verify run record shows exit 0, `verify --record md1` at `f96d969`,
   loads of only 70M @ `e93a9faa…`, `refused` [] and 4 threads; its writes are only the lock and the state under `outputs/experiment-102/`.
5. **Ledgers and isolation: PASS.** The `retrodict|p70|a1|*` ledgers (R0 144, R1 4338, R2 288, RC 144) are key for key, in order, the keys that
   MD-1's round specs and the read check's arms produce. Their 144 untagged keys are exactly D's prompt keys, all in `spent_70m()`. No ledger
   holds a C or reserve prompt, by token sequence (36 + 40 frames, 304 sequences) or by frame id. The only p160 ledger, `contract|p160|a1` (6 raw
   keys), holds no D key or D sequence. For each round, planned = executed = the ledger's size, `void` is [], and `sha256` = sha256 of the sorted ledger. The saved
   file's logits digests (4752), G3 entries (864) and per-frame contrasts match the ledgers.
6. **Launcher records: PASS.** The retrodict run: exit 0; `model_loads` only `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`
   (= `rt.P70`); `refused` []; 4 threads. All 25 write events fall in `outputs/experiment-102/` or the two records, in the runner's order (state, then each
   round's ledger and its `.pt`, then attempt, record, state). The sentinel reads "retrodict launched at 2026-10-17T06:54:01.173843Z on 5a319b50eee0…". Timeline:
   retrodict ran 06:54:01–06:57:32Z, `f96d969` was committed at 06:57:55Z, and verify ran 06:58:02–06:58:24Z. There is one attempt, no incident and no running mark.

## Findings
No BLOCKER.
- **SHOULD 1.** Commit `md1-record.json` and `retrodiction-a1.json` byte for byte (the state's verify block binds `4f9f4283…`), with both evidence folders and
  no scientific path, so that `discover`'s `require_unchanged_since(5a319b5)` holds. No git attribute, filter or autocrlf applies to these files, and none of them is ignored.
- **NOTE 1.** By the runner's design, the state's `phases.retrodict.attempts` carries no run id (the id lives only in the transient `running` mark, which `_end` removes).
  So the run-id bullet is checked on the record and the attempt file; the state's only entry matches them field for field (attempt 1, first, `5a319b5`, passed).
- **NOTE 2.** This review could not recompute the items that need the 70M weights: the covectors w_c, G1, P1 (R² 0.831, P1_SUFFICIENT), the position
  geometry, the value-path share and DLA. Only the launcher-run `verify --record md1` (exit 0) covers them; L* and T do not depend on them.
- **NOTE 3.** The launcher changed between the two runs by one hunk, which adds `"verify": ()` to `MODELS`. Each run record names its own commit's launcher digest.
  `f96d969`'s message says the first verify launch was refused by the phase table before anything ran. The code agrees: that refusal comes before
  the run folder and the hook exist, so it left no trace.
- **NOTE 4.** A stale, git-ignored `__pycache__/run.cpython-312.pyc` (Oct 16) sits in the experiment folder. Its header (source size 204197, not 205469) makes Python recompile
  `run.py` from source. The cached bytecode Python would load for `read_discovery`, `read_intervention` and `plural_mechanism` is code-identical to the sources.
- **NOTE 5.** Context only, with no force: L03.H02 (0.1165) and L03.H07 (0.1143) sit just above the 0.1 attention threshold, yet T = {L03.H04} in every robustness cell.
