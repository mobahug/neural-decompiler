*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of the freeze record `confirmation-103.json` (HEAD `48c9593`), 2026-10-18

## What I checked and ran
- **Read:**
  - `confirmation-103.json` (uncommitted; sha256 `84f9908d…a1ccc0`);
  - the state `outputs/experiment-103/results.json`;
  - the freeze evidence folder `evidence/freeze-2026-10-18/` (the run record and the sentinel);
  - the `.gitignore` change;
  - the diffs `9c18253..4177a69` (the V-fixes) and `4177a69..48c9593` (the committed check).
- **Recomputed the freeze record** (script `f1`, read-only): its own copy of `Runner.freeze`'s payload, built with the production `Runner`'s helpers (`candidate_frames`, `reserve_frames`, `g7_sequences`, `select_c3`, `ledgers_102_authentication`, `provenance`). It used the pinned tokenizer and the production inputs, loaded no model, wrote nothing and did not call `freeze()`.
- **Also ran:**
  - the runtime reference check (`f2`);
  - the committed check through my earlier row-by-row script (`v1`);
  - the tier-B tests at `48c9593`: 59 passed, 1 skipped.
- **Afterwards:** `git status` is unchanged, and the record's and the state's bytes are unchanged.

## Verdict: GO
Every item verifies. Commit `confirmation-103.json`, `evidence/freeze-2026-10-18/` (the run record and the sentinel) and the `.gitignore` line.

## The eight checks
1. **Content digest:** it verifies (`content_sha256` equals `rc.content_digest`), and the file is exactly `canonical_json(record) + "\n"`.
2. **The frames:**
   - `selected` and the frames' numbers are, in this order: 101, 105, 110, 114, 115, 120, 122, 130, 133, 140, 141, 143, 152, 154, 155, 159, 160, 166–178, 180–185 (36 frames).
   - For every frame, the pinned tokenizer gives exactly `prefix_ids + cue + suffix_ids` for its text with "one" (581) and with "two" (767).
   - Every frame equals the frame the runner builds from the tokenizer, and `p_t = p_c + 1` (`p_t` 5–8).
   - `cue_ids` are {sg 581, pl 767}, the template is `coordinated-adjective`, and the texts are `RESERVE_TEXTS`/`CANDIDATES`.
   - Frame ids are `coordinated-adjective-103-<n>`. Reserve 101, 105 and 110 keep `coordinated-adjective-102-<n>`, and their entries equal 102's `confirmation-v1.json` reserve entries field for field.
   - `check_c3` passes.
3. **The human checks:**
   - `human_check_sha256` (`6e3f6fba…`) and `human_check_102_sha256` (`a1b77118…`) equal the files, which are committed and clean.
   - The committed 103 check differs from the version I verified only in "three answers" → "four answers" (V-3). Every row check is unchanged: 45 flags equal `AI_FLAGS`, 39 keeps, the texts and the rounds.
4. **Candidates, rejections and flag rounds:**
   - `candidates` has 77 entries, all eligible, with no reasons. Each `ai_flag` equals `AI_FLAGS.get(number, "")`, and the list equals the recomputed statuses.
   - `rejected` (44 entries) equals the recomputation: 4 reserve rows "not kept in both checks" and 40 candidates "flagged in the human check". The loop stops at 185, so 186–189 are absent.
   - `ai_flag_rounds` equals `FLAG_ROUNDS`, including the fifth round (113, 118, 125, 142, 158).
5. **G7 and 102's ledgers:**
   - `g7_executed_sequences` is 48,245, equal to the recomputation.
   - C₃'s 144 sequences (all four cues) include none of the executed sequences and none of D's.
   - `ledgers_102` equals the recomputation: 12 authenticated, `contract|p160|a1` unauthenticated.
6. **Provenance:**
   - `protocol_commit` is `48c9593412292e33112908657a56ba68020585c1`.
   - `design` is {revision 5, commit `5a313d9`, the design's path}, equal to `run.DESIGN`.
   - `scope` equals `md2.SCOPE`; `setup_name` is `production`; `experiment` is 103; `at` is 15:34:50Z, the launch's end.
   - `versions` (python 3.12.13, torch 2.14.0, transformer-lens 3.9.0, transformers 5.17.0, huggingface-hub 1.31.0) equal the current environment and 020's runtime reference. `check_runtime` passes for all three models with 4 threads, so `contract` and `retrodict` will not refuse on that ground.
   - **The rebuilt payload equals the file in every field but `at` and the digest.**
7. **The state:**
   - `state_sha256` verifies, and the setup is the production one.
   - `confirmation_sha256` (`84f9908d…`) equals the file's.
   - The freeze block is {status `complete`, commit `48c9593…`, the same sha}. There are no other phases, ledgers or raw frames.
   - There is no `.gitattributes` and no autocrlf, and the file holds no CR, so the committed bytes keep that sha and `require_frozen` will accept the committed file.
8. **The launcher's run record:**
   - `head` is `48c9593…`; exit 0; `allowed_models` {}; `model_loads` []; `refused` [].
   - The allowed writes are only: `outputs/experiment-103/.run.lock`; the record's `.part` file and its rename to `confirmation-103.json`; and the state's `.part` file and its rename to `results.json`.
   - `launcher_sha256`, `run_py_sha256` and `read_chain_sha256` equal HEAD's blobs (`13f7396a…`, `83df4d78…`, `c7b89d04…`), so the freeze ran the committed code.
   - One sentinel (`freeze-48c959341229.sentinel`, "launched … on 48c9593…") and one run record: the freeze ran once.

## Remarks (no action needed)
- **`.gitignore` line 36** (`outputs/experiment-103/*`) follows 102's pattern, and `git check-ignore` matches the state and the run lock. The state stays local and uncommitted, as in 102; the committed record binds C₃ by itself.
- **File mode:** the record was created by `mkstemp`, so it is mode 0600 on disk. Git stores it as 100644; this does not affect its bytes or its sha.
- **The V-fixes in `4177a69`:**
  - V-1: exact `Fraction`, so the bootstrap's lower index is 249.
  - V-2: §9 now gives 3 shared verbs.
  - V-4: the preregistration names the lock's design revision.
  - V-5: the DLA inputs are computed before discover's mark.
  - V-7: `lock` settles before it requires any record.

## GO / NO-GO
**GO:** commit `experiments/103-multi-stage-read-discovery/confirmation-103.json`, `experiments/103-multi-stage-read-discovery/evidence/freeze-2026-10-18/` (the run record and the sentinel) and the `.gitignore` line `outputs/experiment-103/*`.
