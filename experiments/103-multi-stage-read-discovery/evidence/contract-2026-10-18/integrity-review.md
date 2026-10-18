*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of the 410M contract `contract-410m.json` (HEAD `13252e5`), 2026-10-18

## What I checked
- **Read:**
  - `contract-410m.json` (uncommitted; file sha256 `fcfd60dd…`; content digest `79a6cc1c…`);
  - the state `outputs/experiment-103/results.json`;
  - `evidence/contract-2026-10-18/` (the run record and the sentinel);
  - for comparison, 102's committed `contract-v1.json`, `discovery-160m.json` and `md1-record.json`, and 102's launcher records.
- **Script `c1`** (read-only; `nn.Module.__call__` and `load_model` refused; no model loaded):
  - it re-derives everything that needs no model: the raw prompts from the pinned tokenizer, the ledger keys, the raw frames, the guard sets, the tolerances, the stops and the median;
  - it checks the provenance against 020's runtime reference.
- **Afterwards:** `git status` is unchanged.

## Verdict: GO
Commit `contract-410m.json` with `evidence/contract-2026-10-18/`, then run `retrodict`. Nothing in this contract would make `discover` refuse or misbehave (point 5).

## (1) Digest, run and ledger
- **Digest:** the content digest verifies, and the file is exactly `canonical_json(record) + "\n"`. The state's digest verifies, and `load_state` accepts it.
- **The record matches the state.** The record's `run` (`3af9fb5c…`), `attempt` 1 and `protocol_commit` `13252e5136f9…` equal the state's contract block:
  - `status` is `complete`;
  - `attempts` is `[{attempt 1, kind first, outcome held, review null, run 3af9fb5c…, commit 13252e5…}]`;
  - there is no running mark and no incident.
- **Other phases:** the state holds only `freeze` and `contract`, and the frozen C₃ sha (`84f9908d…`) is unchanged.
- **The ledger:** `contract|p410|a1` holds exactly the 6 raw prompts tagged `CONTRACT` (l0-a, l0-b, neutral-1…4). The raw prompts' ids equal what the pinned tokenizer gives, and `raw_frames` equals their frames.
- **No guarded prompt:** none of the 6 sequences is guarded (D, C₃, 102's C or reserve; 580 sequences), and none holds a number cue. neutral-1 and l0-a share one sequence, as in 102.

## (2) Content
- **Architecture:** 24 layers × 16 heads, `d_model` 1024, `d_head` 64, `d_mlp` 4096, LN, `parallel_attn_mlp` true, rotary. `model` equals `P410` (revision `c4fc8d58…`).
- **Identities:**
  - `noop_bitwise`, `head_noop_bitwise` and `clamp_lands` are all true;
  - L0 is bitwise, at position 3, the only position where the L0 pair differs;
  - the backward pass is ok (`c_bar_gap` 0.0, 0.38 s).
- **G2 floors:** all 24 layers; their maximum is 9.47e-8 (L22), equal to `maxima.g2_floor` and within the limit 1e-5. The maximum norm is 52.1 (L21).
- **Maxima:** parallel block 8.92e-7 (limit 1e-2); G5 row 3.86e-3; G5 output 4.75e-3. `limits` equals `rt.CONTRACT_LIMITS`.
- **Stops:** recomputed from the record's own fields, they are `[]`, as recorded.
- **Tolerances:** they equal `rt.contract_tolerances(maxima)`:
  - G3 = max(1e-4, 10 × 8.92e-7) = 1e-4;
  - G5_row = 10 × 3.86e-3 = 0.0386; G5_output = 0.0475;
  - G1 and G2 are 70M's.
  - 103's MD-2 uses only G3. The G5 values (above 102's 160M ones, 0.0296 and 0.0304) are unused in 103.
- **Timing:** `forward_median` 2.143 s equals the median of the four recorded times (1.89, 2.12, 2.17, 2.43 s).

## (3) Provenance
- `design` is {revision 5, commit `5a313d9`} = `run.DESIGN`; `setup_name` is `production`; `scope` is `md2.SCOPE`; `experiment` is 103.
- `versions` (python 3.12.13, torch 2.14.0, transformer-lens 3.9.0, transformers 5.17.0, huggingface-hub 1.31.0) equal 020's reference.
- `runtime` {cpu, float32, deterministic false, 4 threads} equals the reference (without its seeds).

## (4) The run record
- `head` is `13252e5…`; exit 0; 15:40:35 → 15:42:19 (1 min 44 s).
- `allowed_models` and `model_loads` are exactly [`EleutherAI/pythia-410m-deduped` @ `c4fc8d58…`].
- **Allowed writes:**
  - the run lock;
  - three state writes, each a `.part` file and its rename (the mark, the ledger, the final state);
  - one record write, its `.part` file and its rename to `contract-410m.json`.

  `refused` is `[]`.
- **The code that ran:** `launcher_sha256`, `run_py_sha256` and `read_chain_sha256` equal HEAD's blobs, which are unchanged since `48c9593`.
- **One sentinel:** `contract-13252e5136f9.sentinel`, "launched … on 13252e5…". The contract ran once.

## (5) Consequences for `discover`
- **G3 = 1e-4 has a wide margin:**
  - 102 for comparison: 160M's contract parallel-block maximum was 8.15e-7, and its discovery's G3 maximum over all profile patches was 1.21e-6 (×1.5). 70M's retrodiction G3 maximum was 1.09e-6.
  - 410M's contract maximum is 8.92e-7. The same ratio predicts about 1.3e-6, roughly 75× below the tolerance.
- **The other contract checks support discover's patches:**
  - the L0 identity is bitwise, so discover's L0 check should hold;
  - the NOOP checks are bitwise and the clamp lands, so head and residual patches are exact.
- **Discover's own checks** (the committed contract, `run` equal to the last attempt's, `require_unchanged_since(contract)`, runtime equal to the reference with 4 threads) all hold now.
  - After any later scientific change, the contract must rebind before `discover`.

## Runtime estimates (calibrated on 102's launcher records)
- **Calibration:**
  - 102's 160M discover: its record's `at` 07:15:06 to its end 07:29:26 is 860 s for 12,402 runs, so 69 ms per run.
  - 160M's contract measurement (its `at` 06:52:57 to its end): about 15.5 s for about 200 small patched runs plus 4 heavy captures, so about 69 ms per small run. This agrees with the discover rate.
  - 410M's contract measurement (`at` 15:40:58 to 15:42:19): about 81 s for about 390 small runs plus 4 heavy captures (2.14 s each), so about 0.19 s per small run (×2.7).
- **`discover`** (R0 144, R1 3,456 + 13,824, J1 ≤ 432, J2 ≤ 432, JM ≤ 144; about 17.9k runs):
  - R1: about 17,280 × 0.19 s ≈ 54 min;
  - R0's heavy captures: about 2–3 min;
  - the joint rounds: ≤ 3 min;
  - loading, analysis, G0 and saves: about 3 min.
  - **About 1 h (55–70 min).** If hooks scale like the heavy forward (×4.8), the upper bound is about 1 h 40 min. Budget 2 h, detached and polled.
- **`confirm`:** about 8–12 min (410M about 1.2–1.5k runs).
- **`retrodict`:** about 2–4 min (about 720 joint runs on 70M and 160M, plus the DLA recomputations).

## GO / NO-GO
- **Commit `contract-410m.json` and `evidence/contract-2026-10-18/`: GO.**
- **Run `retrodict`: GO.** It needs the frozen C₃ (committed), the archives and the runtime, all of which verify. Launch it through the launcher, detached if convenient; after an interruption it re-runs with a review only.
