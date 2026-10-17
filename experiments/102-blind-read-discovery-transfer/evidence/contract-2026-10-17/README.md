# Experiment 102 contract (2026-10-17)

**First launch at `b002ba8`: refused by the launcher, before anything ran.** The launcher's model allow-list named
`EleutherAI/pythia-160m`, but the pinned model is `EleutherAI/pythia-160m-deduped`
(`582159a2dfe3e712a8d47ae83dec95ae3bde8e7e`). The launcher's `TransformerBridge.boot_transformers` guard therefore refused
the load (`PermissionError`; `refused-launch-b002ba8.log`, `run-contract-2026-10-17T065102.743802Z.json`). The load
precedes the contract's running mark and its ledger: the results state still holds only the freeze, with no ledger;
no weight was read and no prompt ran. The launcher now takes each phase's model ids and revisions from the pinned
configurations (`rt.P70`, `rt.P160`) and refuses any other id or revision (probed without a load). The contract is
relaunched at the fixed commit; the sentinel of the refused launch stays.
