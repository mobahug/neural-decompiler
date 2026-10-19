<!-- The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim. -->

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104: integrity review of `lock` (HEAD `093a841`)

## Verdict
- **Commit `preregistration-lock.json`, `preregistration.md` and `evidence/lock-2026-10-19/`: GO.**
- **Then run `confirm` once: GO,** on three conditions:
  - the commit carries exactly the bytes reviewed here (digests at the end);
  - it touches no scientific path (`src/` or the three runners);
  - it does not rewrite history (093a841 must stay an ancestor of HEAD).
- **Blocking defects: none.**
  - I re-derived every model independently, and the result equals the lock's `models` in full canonical form.
  - The six null digests equal design §4's pins.
  - Every one of confirm's preflight checks passes now, except the two that need the commit (the lock and its rendering tracked).
  - No recommendation below needs a runner change.

## What I ran
- **Where:** all scripts and outputs are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/verify104-lock/`.
- **The guard:** every script imported `guard.py` first. It is an audit hook that refuses:
  - any write, rename, removal, chmod or mkdir inside the repository;
  - any git subcommand other than read-only ones, and git without `--no-optional-locks`.
  - It recorded **0 refusals** in every run.
- **What I did not do:** load a model, run pytest, call `confirm()`, or run any phase other than `validate`.
- **The scripts:**
  - `v1_lockfile.py`: task 1, with only json, hashlib and `git show HEAD:` (no project code).
  - `v2_models.py`: tasks 2–3. My own re-derivation from 103's HEAD blobs: head labels, pools, top-k with canonical ties, enumeration and `torch.Generator` draws, the `plan_arms` order, the proxies, and manifest keys built as plain strings.
  - `v3_preflight.py`: tasks 2, 4, 5 and 6. Confirm's preflight imitated step by step with the runner's helpers: 31 steps, all PASS; peak memory 0.9 GB.
  - `v4_record_state.py`: task 5.
  - `v5_validate.py`: `validate` in-process, exit 0. Its log equals the earlier reviews': G7 48317; ledgers 102: 12 and 103: 11 authenticated; distinct sets {p70 60, p410 171, p160 164}; 7 flags; spare 188 withdrawn.
- **Before and after:** HEAD, `git status`, and the mtimes, sizes and sha256 of every 104 file and the state are identical.
  - My first command used a plain `git status`. It did not touch `.git/index`, whose mtime is 08:19:41Z, before my session started.

## 1. The lock file
- **`content_sha256` `beddecf4…` verifies,** by my own canonical JSON (run.py:368–372). The file is exactly canonical JSON plus a newline. It holds no `_nonfinite` marker and no null.
- **Provenance:**
  - `protocol_commit` is `093a8416…`, which is HEAD.
  - `design` is {path, revision 4, `70e7642`}. 70e7642 resolves uniquely and is an ancestor. The design file has not changed since (its blob is `b6c24711…`, sha256 `11bf73d4…`).
  - `scope` equals the design's string character for character.
  - `versions` (hub 1.31.0, python 3.12.13, torch 2.14.0, transformer-lens 3.9.0, transformers 5.17.0) equal reproduction's, C₄'s, and 103's discovery and MD-2 records'.
- **`files`:** `confirmation` `1f12f478…` and `reproduction` `2e509f81…` each equal both the HEAD blob and the working file.
- **`files_103`:** md2 `7cfc95a3…`, discovery `f46cecb4…`, confirmation `84f9908d…` and human_check `6e3f6fba…` each equal both the HEAD blob and the working file.
  - The first three equal design §3's pins and appear in 103's committed lock.
  - human_check equals C₄'s `human_check_103_sha256`.
- **`modules`:** 39 entries. They equal 103's discovery `code_sha256` (and the MD-2 record's), the current files and the HEAD blobs. All 37 `src/neural_decompiler/*.py` files are bound; there is no new module.
- **`runner_sha256` `d203b150…`** equals the committed run.py. The freeze, reproduce and lock run records all carry the same run.py, launcher and 103-runner digests.
- **`inputs_sha256` `0e830d6e…`** equals 103's MD-2 and discovery records, and equals `inputs_digest` recomputed from the production inputs.
- **`frames`** are C₄'s 36 ids in order: 186, 187, 190–196, 198–200, 202, 204–208, 210–218, 220–227 and 229.
- **`statistics`** are exactly α "1/40"; CARRIES 0.6, 0.5, 27 and 0.5; margin 0.1; precondition 30; percentile "19/20"; n 100/50; seeds 20261018/20261019; bootstrap 20261017 × 10000.
  - These match read_chain.py:317–324 and :393, and the design's §4–§5 text.

## 2. The models, re-derived independently

| | T | N-ALL pool / sets | N-CUE pool / sets | N-BEST (singleton; DLA) | selection | distinct sets / names | manifest |
|---|---|---|---|---|---|---|---|
| p70 | L03.H04 | 47 / 47, enumerated | 18 / 18, enumerated | {L05.H07}; same | B-DLA = B-TOP = T: COINCIDES | 60 / 87 | 4,392, `089a0339…` |
| p410 | L07.H02, L07.H10, L17.H04 | 381 / 100, sampled (all distinct) | 97 / 50, sampled (all distinct) | {L21.H02, L22.H11, L23.H13}; {L22.H11, L23.H11, L23.H13} | B-DLA {L07.H02, L17.H04, L23.H13}, B-TOP {L07.H02, L17.H04, L22.H11}: both tested | 171 / 177 | 12,384, `ff6a489c…` |
| p160 | L03.H01, L07.H07, L11.H00 | 141 / 100, sampled | 33 / 50, sampled | {L09.H03, L10.H09, L11.H07}; same | COINCIDES for both | 164 / 175 | 11,880, `35454cdb…` |

- **Null digests:** all six equal design §4's pins.
- **Selection:** B-DLA and B-TOP equal 103's own `comparison_sets` for every model.
- **Descriptive arms:**
  - GREEDY+k equals §2's path.
  - ALL-LAYERS, B-ATTN and T equal 103's lock.
  - U-CUE and U-OUT are the two pools.
  - DLA- and SINGLETON-TOP1–6 match my own top-k.
- **Repeats:** the count of shared keys accounts exactly for names − distinct (6 / 11 / 27).
- **Manifests:** each is 36 × (2 + 2·distinct). My string-built keys equal the lock's, and so do the runner's `arm_keys`. No key repeats.
- **The whole `models` block** equals the lock's in canonical JSON.
  - My first pass differed only in proxies, by ≤ 2.2e-16: run.py:279–280 uses Python 3.12's compensated `sum`.
  - The lock's proxies equal `math.fsum` exactly on all 395 sets.
- **Parity:** `canonical(lock["models"]) == canonical(Runner().lock_models(confirmation, records))` PASS, in plain canonical JSON too.
- **G7:**
  - The barrier `g7_sequences(inputs, state, exclude=("confirm|",))` has 48317 sequences. All 144 C₄ sequences are fresh.
  - None of the 72 token sequences behind each model's manifest is executed or in `guarded(c4=False)`.
  - C₄'s frame ids appear nowhere in the repository outside 104's folder.

## 3. The predictions

| | design §2 / §7 | from the lock's proxies (nearest rank) |
|---|---|---|
| N-ALL 95th (410M / 160M / 70M) | 0.002 / 0.011 / 0.013 | 0.001519 (95th of 100) / 0.010672 / 0.012871 (45th of 47) |
| N-CUE 95th | 0.051 / 0.073 / 0.119 | 0.050939 (48th of 50) / 0.072943 / 0.119326 (18th of 18 = L05.H07) |
| N-BEST | 0.150, 0.148 / 0.098 / 0.119 | 0.150406, 0.148297 / 0.098418 / 0.119326 |
| §7: null-set proxies at most 0.052 (410M) | 0.052 | max 0.037409 (N-ALL), 0.052101 (N-CUE) |

- **§2's C₃-based numbers** match 103's committed `confirm-result.json`:
  - T's medians are 0.850, 0.853 and 0.869;
  - LOO-L17 is 0.350;
  - 160M's LOO values are 0.407, 0.534 and 0.729, so L11.H00's difference is 0.124;
  - 70M's B-ATTN is 0.132;
  - 410M's ranking wins were 8 and 9.
- **§7's Holm counts and p values** are right: 26/26/25, 26/25 and 25 wins; p 0.0144, 0.0057 and 0.0020.
- **§4's "80 of them outside every stage layer"** holds for MD-2's five 410M stage layers {7, 17, 21, 22, 23}.
- **Judgement:**
  - What §8 promises is present: the reads, every null set and arm, the per-set proxies (§2's definition of the lock's prediction), the manifests and §5–6's constants.
  - §5–6's decision rules are bound by `runner_sha256`, which confirm enforces. The text predictions (T's medians, members, selection) live in the design at 70e7642, which is unchanged in the tree the full `protocol_commit` binds.
  - They are adequately preregistered, and **nothing missing blocks.**
  - **For the report:** the lock's member proxies are lower than §2's C₃-based expectations (410M T − L07.H10: proxy 0.629 vs. expected 0.73–0.77), as §2 warns. The report's "proxy" column is therefore not §2's member prediction.

## 4. `preregistration.md`
- It is byte-identical to `Runner.render_preregistration(lock)`: 2,332 chars, a single final newline, no trailing whitespace.
- Every line matches the lock and my derivation.
- Nothing in it is wrong. Notes:
  - **N1 (run.py:1075):** "bound by the lock's digest" is slightly loose. The digest binds the constants, the runner digest and the design reference. The design text itself is bound only through `protocol_commit`.
  - **N2 (run.py:1066):** the models appear in key order (p160, p410, p70), not run order, and 70M's members render as `{}` rather than `NONE`. Both are cosmetic.

## 5. The run record and the state
- **The run record:**
  - phase `lock`, exit 0;
  - `allowed_models` {} and `model_loads` [], `refused` [];
  - writes: only `.run.lock`, the lock, the rendering and `results.json`, through `.part` files and renames.
  - Its digests equal the HEAD blobs: launcher `361ee344…`, run.py `d203b150…`, 103's runner `83df4d78…`.
  - The lock's `at` and its mtime fall inside the launch window.
- **The state:**
  - `state_sha256` `8c33e4ee…` verifies, and the file is canonical JSON.
  - The phases are freeze (complete), reproduce (passed, 1 attempt, run `58703c35…` = reproduction's) and lock {written, `093a8416…`}.
  - Compared with your pre-lock backup (scratchpad `backup-exp104-20261019T111913`), the only change is the added lock block.

## 6. Confirm's preflight, dry run (31/31 PASS)
- `require_committed_code`, and `require_unchanged_since(lock)` (no scientific change).
- `load_state`, with nothing running, no confirm phase and no confirm result.
- `require_frozen`.
- The rendering's equality.
- The `files` and `files_103` digests.
- `records_103`, with its pins and module digests.
- The code binding and `runner_sha256`.
- The models' equality; the null pins.
- The inputs digest.
- `require_authenticated`: 102: 12 + its contract ledger allowed; 103: 11 + `contract|p410|a1` by its raw prompts.
- `check_c4`.
- Snapshots and `check_runtime` for all three models (cpu, float32, 4 threads, 020's versions).
- The barrier.
- `arm_keys` equal to each manifest.
- **Not yet true, as expected:** the lock and `preregistration.md` are untracked.
- **Nothing at commit time can alter their bytes:** there are no git attributes, filters, autocrlf or hooks, and none of the files is ignored. `__pycache__` is ignored, so it cannot trip `require_committed_code`.

## Required (blocking) fixes
None.

## Recommended (non-blocking)
1. **Commit exactly the reviewed bytes, and do not re-run `lock` first.** `lock` has no sentinel (launch_104.py:221), and an untracked lock is silently overwritten (run.py:1030–1031), with a new `at`, digest and rendering.
2. **Back up the post-lock state before confirm.** Back up `outputs/experiment-104/results.json` (sha256 `242f5d16…`) with `measurements/reproduce-a1.pt`. Git ignores the state, and confirm cannot start without it (run.py:388–391). The scratchpad backup holds the pre-lock state.
3. **In the lock commit's message, cite the design's blob `b6c24711…` and sha256 `11bf73d4…`.** This gives a readable binding for §2's text predictions. In future experiments, put the design file's sha256 in the lock and render the predictions.
4. **Launch confirm only through the launcher,** with HF_HUB_OFFLINE=1, PYTHONDONTWRITEBYTECODE=1, `.venv` and `caffeinate -i`, from the lock commit's HEAD.
   - A preflight refusal still uses up that HEAD's sentinel.
   - Free memory first: there are about 28,656 runs, and an interruption after the first ledger is an incident.
5. **N3 (design §10, lines 345–346):** "about 8 %" holds per drawn head (29/381). Per 3-head set it is 21 % (21/100 of 410M's N-ALL sets). No force.

## Digests of the reviewed bytes
- `preregistration-lock.json`: file `81a8d9d5806a9478bc701e9f83ddd5d97704558cb2c55e912239a45c7bf4ff4d` (content `beddecf4…`)
- `preregistration.md`: `126bcbb9edc5fa82652beff63944ca90eddd8d7b851155d28cbf23d129f46a7e`
- `evidence/lock-2026-10-19/run-lock-2026-10-19T081919.326408Z.json`: `a6be4cbef13e5793fc6eafa0634dfd7692b13f464cea6f1cae112f0e6719551f`
- The state (uncommitted): `242f5d16143b02e0e7818c902559415c6aac0e8ebc6ebd09aa80d8ee652765e6`

---

**What the assistant did with this review (2026-10-19).**
- Committed the three files with exactly the reviewed bytes. The sha256 values were re-checked before the commit and all four match.
- Backed up the post-lock state and the reproduction measurements outside the repository, into the session's scratchpad.
- The commit message cites the design's blob `b6c247117927c5779c25d7c62ad2360c7a3f3c0b` and sha256 `11bf73d41b011238c73d1b49ebcc75822e416456b4f20c4b5d38c438675a7ede`.
- Confirm then runs once, through the launcher, from that commit's HEAD.
- Notes N1–N3 are recorded here for the report and for later experiments.
