# Experiment 102 contract (2026-10-17)

**First launch at `b002ba8`: refused by the launcher, before anything ran.** The launcher's model allow-list named
`EleutherAI/pythia-160m`, but the pinned model is `EleutherAI/pythia-160m-deduped`
(`582159a2dfe3e712a8d47ae83dec95ae3bde8e7e`). The launcher's `TransformerBridge.boot_transformers` guard therefore refused
the load (`PermissionError`; `refused-launch-b002ba8.log`, `run-contract-2026-10-17T065102.743802Z.json`). The load
precedes the contract's running mark and its ledger: the results state still holds only the freeze, with no ledger;
no weight was read and no prompt ran. The launcher now takes each phase's model ids and revisions from the pinned
configurations (`rt.P70`, `rt.P160`) and refuses any other id or revision (probed without a load). The contract is
relaunched at the fixed commit; the sentinel of the refused launch stays.

**Second launch at `50ff09c`: held** (exit 0; `production.log`, the newer `run-contract-*.json`). Only the pinned
160M (`582159a2…`) loaded; nothing was refused; ledger `contract|p160|a1`.

## Integrity review (an AI review by the operator, not human validation)

- **Stops:** none. NOOP and head-NOOP bitwise; the L0 identity bitwise (position 3); the clamp lands; the parallel-block
  identity 8.2e-7 (limit 1e-2); the G2 floor 3.1e-8 at most, over every `RESID_PRE.l` (limit 1e-5); the backward pass
  ran (0.17 s; `c̄` gap 0).
- **Architecture:** 12 layers × 12 heads, `d_model` 768, `d_head` 64, `d_mlp` 3072, LayerNorm, parallel attention and
  MLP, rotary positions: Pythia-160M as pinned.
- **Tolerances:** 70M's G1/G2/G3; G5 from 10× the measured maxima (row 2.96e-3, output 3.04e-3), so 0.0296 and 0.0304.
  These maxima are about 700× 70M's tier-C maxima; recorded as measured. The plan sets 160M's tolerances from them and
  names no stop on their size. Being float32 numerics (a fused attention against a float64 recompute) is a plausible
  reading, not tested here.
- **Timing:** forward median 0.45 s, so MD-1 on 160M (≈13k forwards) takes about 1.6 h, within the plan's 45–110 min
  range at its upper end.
