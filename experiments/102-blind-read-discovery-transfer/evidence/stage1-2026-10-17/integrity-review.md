<!-- The independent AI integrity review of stage1-table.json, verbatim; source sha256 0dadc7d1749c5cb281c65454cfc73b782e019beec9a49bd8dd692aab61bf6e21 -->

# Experiment 102 stage 1: integrity review (2026-10-17)

*This is an AI review (Claude), read-only. It is not human validation.*

**Verdict: COMMIT.** Stage 1 ran exactly as locked. It made 144 plain runs on C (REF, PL and stratum PL) and nothing else, and the PT table reproduces bit for bit from the saved captures and the lock. There is no BLOCKER and no SHOULD. All 61 scripted checks pass (`verify_stage1.py`, `verify_output.txt`, `verify_results.json`), and so does one extra check (`extra_checks.py`, `extra_output.json`). Three quantities need the weights and are UNVERIFIED (NOTE-1).

## Files and commits checked
- HEAD = `protocol_commit` = the launch's `head` = the sentinel = `fb2d02ef1b6a63e687d9d5bd2c516a271642b4e0`. The lock was committed in `2c79faf`; its own `protocol_commit` is `03c777d`.
- **Uncommitted:**
  - `stage1-table.json` `fb62ab990105936d074792430329ee873cca65b25f9fe85ec9f87d559b378543` (content `b52c05c9…27e0`);
  - in `evidence/stage1-2026-10-17/`: `run-stage1-…T081034.276639Z.json` `5254058e…6757c`, `production.log` `264674de…0e2a`, `stage1-fb2d02ef1b6a.sentinel` `a3e9af2a…2cfa`.
- **Git-ignored:** `outputs/experiment-102/results.json` `eb620ddc0c406a2a70e8af5db98e0fc8dd5901b3a2a1f6fa855faa82b874a09b` (state_sha256 `9b9a333b…`) and `outputs/experiment-102/stage1/p70.pt` `f0dc6d92b961e7e365f0c0bfc130116c308dd8cfe4f9bf839379d904c861306f`.
- **Committed** (working file = HEAD blob, tracked, clean):
  - the lock `f5c3d4a17209e124c2edb7a94e6492bd16476152c0134d81d567c707f73cd8a8` (content `3ceb1b4e…`) and `preregistration.md` `0b28b771…`;
  - `confirmation-v1.json` `e17ffa98…ae82`, `calibration-p70.json` `5ca61816…26f1`, contract `4a9e7bf6…`, MD-1 `4f9f4283…`, discovery `080f13bd…`;
  - `run.py` `f222e73a…`, `read_transfer.py` `113cd961…`, `launch_102.py` `da4addb5…`. These equal the run record's digests and are unchanged since `2c79faf`.
- **Method.**
  - Python ran under `guard.py`: an audit hook refused writes inside the repository and any subprocess other than read-only git, and `boot_transformers` and `torch.nn.Module.__call__` were refused. The self-test passed, and nothing was refused during the review.
  - `run.py` was imported with importlib. Only `inputs`, `confirmation_frames`, `c_prompts`, `_plain_keys`, `_arm_keys` and `g7_sequences` were called. The measurement files were read with `torch.load(weights_only=True)`.
  - A snapshot taken before and after the review is identical: git status, plus the size, mtime and sha256 of every file in `experiments/102…` and `outputs/experiment-102`, and the size and mtime of every file in `src`.

## Checks
1. **Bindings: PASS.**
   - The table is canonical JSON. Its content digest verifies by `rc.content_digest` and by an independent sha256.
   - `lock_sha256` = the lock blob at `2c79faf` = the HEAD blob = the working file. Every file the lock binds still has its locked sha256.
   - No scientific path changed since `2c79faf`, or since `03c777d` (`git diff --name-only`, plus the working tree and untracked files). The only changes are the exploratory note (`fb2d02e`, evidence), the lock evidence, the table and its evidence.
   - The confirmation sha256 `e17ffa98…` is identical in the file, the HEAD blob, the table, the lock (`confirmation_sha256` and `files`), the state, the calibration, MD-1, the discovery record and the contract.
   - The table's design and plan pins, versions and configuration equal the lock's. Its `models` is `[p70]`.
2. **What ran: PASS** (the values of the logits digests are UNVERIFIED).
   - **The ledger.** The only stage-1 ledger is `stage1|p70`. Its 144 distinct keys, sorted, are the lock's S1 manifest. In order, they equal `_plain_keys(C, "S1:")` and an independent string construction (36 C frames × REF@two, PL@two, PL@three, PL@many). The schedule equals the lock's 119 arms, and the S2 keys (4,284) equal the manifest.
   - **The accounting.** planned = executed = 144, `void` is [], and the sha256 is `d6e3e69b…` = `manifest_sha256.S1` = sha256(sorted ledger).
   - **Nothing else ran.** The ledger holds only plain tags: no edit, no GRAD, no S2 key and no `S2:` tag. That holds across all 12 of 102's ledgers and the ledgers of 005–025, 101 and 101-calibration. There is no `confirm|` ledger, no confirm phase, no `confirm-result.json` and no `outputs/…/confirm/`.
   - **Reserve and C.** No reserve prompt is in any ledger (160 reserve sequences against 48,245 executed ones, and no reserve frame id in any key). C's 144 sequences occur only in `stage1|p70`, not among the other 48,101.
   - **Logits digests.** The `logits_digests` keys are exactly the 144 S1 keys.
   - **The rest of the state is unchanged.** Ten earlier ledgers match their committed records' accounting digests, and the contract's holds its 6 raw keys. The state minus {`stage1|p70`, `phases.stage1`} reproduces the lock-time state byte for byte (sha256 `e1509b38…`, as recorded in the lock review).
3. **Precondition: PASS** (the c̄ inputs are UNVERIFIED).
   - In every frame and cue, `full_<cue>` = `c[cue] − c[ref]` exactly.
   - The recount gives 36 of 36 frames with `full_two ≤ −1` nat (= `not md1.weak`), against the lock's 30, so the precondition is met. The range is max −2.600, median −4.516, min −6.599. No `three` or `many` frame is weak either.
4. **PT: PASS.**
   - **The table.** It has the 8 arms with 36 finite rows each, in C order.
   - **Independent recomputation** from `p70.pt` (`RESID_PRE.L3@p_c` of the ref and two runs) and the lock's frozen quantities:
     - the inputs: `w_c` (101's digest `253a4733…`); MD and GRAD (their digests are the lock's); the 36+36 D ladders (no weak D frame);
     - the pooled curves, recomputed by my own medians, equal the lock's exactly;
     - the OFF medians −0.0048928 and −0.0408738 equal the lock's, and also recompute from `calibrate-p70-r1.pt`;
     - result: ρ, λ, prediction and τ agree within 6.1e-16. From the table's own ρ and λ the difference is 0.
   - **The runner's own code path** (`pair_geometry`, `arm_edit`, `realized_rho`, `off_read_coefficient`, `pt_prediction` and the DX rule) reproduces the table bit for bit.
   - **READ.** ρ = 1.0 exactly and λ = 0.0 in all 72 rows. The prediction is one number per side, −0.035011 and 0.980499 (the pooled curve at ρ = 1). τ is 0.162 and 0.051.
   - **Informative, from τ alone.** The median τ over C is: READ 0.162/0.051, DX 0.116/0.137, MD 0.133/0.135, GRAD 0.182/0.057 (NEC/SUF). All are ≤ 0.20, so all 8 arms are informative, and every row's flag (True) matches. DX's largest per-frame τ is 0.145.
   - **MD and GRAD.** ρ is constant over C (spread ≤ 6.7e-16; Δr > 0 in every frame, the smallest 1.65), so these arms are frame-specific through λ only, as design §8.4 says. For DX, λ = √(1−ρ²) within 5.6e-16.
   - **The captures.** Each is exactly a plain capture set, float32 and finite. A frame's prompts agree before `p_c`. The cue embeddings at `L0@p_c` equal D's retrodiction captures for 581, 767, 1264 and 1142, so the runs used the tokens their keys name.
5. **The run: PASS** (G1 at run time is UNVERIFIED).
   - **The run record.** It shows `stage1` and argv [stage1], exit 0, 08:10:34.28–08:11:17.51Z, and `refused` [].
   - **Model loads.** `model_loads` = [[`EleutherAI/pythia-70m-deduped`, `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`]], which is rt.P70's pin. Its snapshot files re-hash to their pins.
   - **Writes.**
     - The run wrote only `.run.lock`, `results.json` ×3 (begin, ledger, end), `stage1/p70.pt`, and `stage1-table.json` through its `.part` file. Every `results.json` and `p70.pt` write went through a `.part` file and a rename.
     - No `.part` file or incident file is left. Git shows no tracked change; the only untracked files are the table and the 3 evidence files. Compared with the lock review's snapshot, the only new ignored file is `stage1/p70.pt`.
   - **The state.** Its digest verifies, and its `stage1` block is {complete, `fb2d02e…`} = the table's commit, with no running mark. The table's `at` (08:10:55Z) and the file mtimes fall inside the run window. The runtime equals the calibration's and 020's reference.

## Findings
- **NOTE-1 (UNVERIFIED: these need the weights).**
  - The table's c̄ and shift values, the 144 logits-digest values, and stage 1's run-time G1 are not checked here.
  - At the barrier, G6 re-runs the 144 plain prompts and requires every logits digest bit for bit, which also fixes the shifts and the precondition. The precondition has a margin of at least 1.6 nat in every frame.
  - A G1 failure would have been an incident; there is none (exit 0).
- **NOTE-2 (READ's removal prediction is 1 ulp off the pooled endpoint).** It is −0.03501110658189188 against −0.035011106581891875 (6.9e-18). The difference comes from `rt.interpolate`'s y0 + (y1−y0)·1 and does not matter.
- **NOTE-3 (G7 fails closed on the stage-1 ledger).** `g7_sequences(inputs, state)` raises because C's frames are in no frame source. The barrier passes `exclude=("stage1|",)` and no later call omits it, so nothing is affected. I computed the union directly.
- **NOTE-4 (the informativeness rules).** The runner applies the median rule to DX and the per-frame rule τ ≤ 0.20 to READ, MD and GRAD. Those three arms have constant ρ, and so constant τ, so the two rules agree (design §7).
- **NOTE-5 (what to commit).**
  - Commit `stage1-table.json` together with `evidence/stage1-2026-10-17/` (3 files).
  - `results.json` and `p70.pt` are git-ignored and not bound by the table, so the sha256s above are their only record. Confirm and report read the committed table, not `p70.pt`.
