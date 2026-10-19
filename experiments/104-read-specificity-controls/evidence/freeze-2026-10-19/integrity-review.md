<!-- The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim. -->

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104: integrity review of the freeze (HEAD `591f194`) and of the re-check fixes (`41f39e7..2a09a3d`)

## Verdict

- **Commit `confirmation-104.json` together with `evidence/freeze-2026-10-19/`: GO.**
- **Run `reproduce` with the runner at `2a09a3d`: GO.** The runner at HEAD is byte-identical to `2a09a3d`, because `591f194` changed only the check file.
- **No blocking defects.** There are 8 non-blocking notes. Note 1 is a one-line hardening of R1. If you want it, it has to land, and be reviewed, before `reproduce`, because the reproduction binds the runner.

## What I checked and ran

**Read**
- Design revision 4: §3, §8, §9 and §14.
- 104's `run.py` in full, and `launch_104.py`.
- `git diff 41f39e7 2a09a3d`: `run.py`, the tests, the launcher and `.gitignore`.
- The helpers 104 uses from 102's runner (`_git_*`, `_replace_durably`, `load_production_inputs`) and from 103's runner (`all_cue_sequences`, `frame_from_entry`, `verify_snapshot`).
- The check file, the authorization record, and the re-check with what was done about it.

**Ran**
- **How:** every script ran under an audit hook that refuses any write inside the repository, with `PYTHONDONTWRITEBYTECODE=1` and `HF_HUB_OFFLINE=1`. No model was loaded.
- **Where:** scripts and logs are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/verify104-freeze/`.
- **The scripts:**
  - `v1_records.py`: digests, state, run record and sentinel.
  - `v2_frames_g7.py`: C₄ re-derived, G7, the guards, the selection loop and authentication.
  - `v3_ledger_paths.py`: where each ledger's digest sits in the records.
  - `v4_check_file.py`: the check file.
  - `v5_names.py`: descriptive checks of names and adjectives.
  - `v6_validate.py`: `run.py validate`.
- **`run.py validate`:** exit 0. Its log line: "candidates eligible 46/46; spares [186, 187, 188]; G7 48317 executed sequences; ledgers authenticated {'102': 12, '103': 11}, unauthenticated {'102': ['contract|p160|a1'], '103': []}; distinct sets per model {'p70': 60, 'p410': 171, 'p160': 164}; the 104 check (committed): 7 flags, spares withdrawn [188]".
- **`pytest tests/test_experiment_104_runner.py`:** 24 passed in 66 s.
- **Afterwards:** `git status` is unchanged, HEAD is unchanged, `.git/index` is untouched, and no file in the repository is newer than the freeze (10:34:49).
- **The one "FAIL" in `v2_frames_g7.log`** is a mistake in my own assertion, not a finding.
  - 103's contract ledger has 6 keys but 5 distinct sequences, because l0-a and neutral-1 are the same sentence.
  - The ledger matches `contract-410m.json`'s `raw_prompts` both as a set and name by name.

## 1. `confirmation-104.json`

**Digest and form**
- `content_sha256` `d3215cde…` verifies, both with my own canonical JSON and with `rc.content_digest`.
- `write_file` (run.py:368–372) computes `rc.content_digest` as the sha256 of `pm.canonical_json` of the payload without `content_sha256`, after `encode_nonfinite(jsonable(...))`.
- The file is exactly canonical JSON plus `\n`. Its file sha256 is `1f12f478…c32c6`.

**`selected`**
- It equals design §3: 186, 187, 190–196, 198–200, 202, 204–208, 210–218, 220–227 and 229, which is 36 frames.

**The frames, field by field**
- All 36 match on token ids, `p_c` and `p_t`, the cue ids {sg 581, pl 767}, the frame ids (`…-103-186` and `…-103-187`, then `…-104-NNN`), the template, the origin and the texts.
- I compared them against two sources:
  - (a) production `Runner().candidate_frames(tokenizer, inputs)`;
  - (b) my own tokenization with the `tokenizers` library on the pinned `tokenizer.json` (sha256 `c24618a1…` = `rt.TOKENIZER_SHA256`).
- For each text:
  - the cue words one, two, three and many give the same prefix and suffix;
  - the suffix is one token;
  - `p_c` is 5, 6 or 7;
  - the tokens decode back to the text.

**`rejected`**
- It holds: 188 "withdrawn in the 104 check", and 197, 201, 203, 209, 219 and 228 "flagged in the human check".
- This equals my re-implementation of §3's loop. The loop stops once 229 fills place 36, so 230–235 are not reached (233, which is flagged, among them).
- The spares come from 103's committed check: 186 and 187 are kept there and unused by C₃. 188 is kept there but withdrawn by 104's `spares` section.

**`candidates`**
- They equal the runner's statuses: 46 of 46 eligible, no reasons.
- `ai_flag` equals `AI_FLAGS` for the 7 flagged rows and is "" otherwise.

**The check digests**
- `human_check_sha256` `23296346…` equals the 104 check's blob at HEAD.
- `human_check_103_sha256` `6e3f6fba…` equals 103's blob at HEAD, and also the value 103's own confirmation bound.
- 103's three records equal the digests 103's lock bound.

**`ledgers`**
- The record equals a fresh `ledgers_authentication()`, and `require_authenticated` passes.

**Provenance**
- `protocol_commit` is `591f194…`, which is HEAD.
- The design entry is `{70e7642, revision 4, path}`. The design file is unchanged since `70e7642` and says revision 4. The scope string is the design's.
- Versions: python 3.12.13, torch 2.14.0, transformers 5.17.0, transformer-lens 3.9.0, huggingface-hub 1.31.0. These are identical to 103's confirmation.

## 2. G7 and the guards (counts)

**My own recomputation of G7**
- I parsed the keys myself and resolved frames from the sources, after checking that no frame id carries two different token contents.
- 005–025 and 101 (through the production inputs): 203,128 keys.
- 102's 13 ledgers: 26,106 keys. 103's 12 ledgers: 22,398 keys.
- 104's ledgers: 0.
- In all, 251,632 keys give **48,317 distinct sequences**.
- This set equals `g7_sequences(inputs, state)` and the record's `g7_executed_sequences`.
- Every key has at least three fields with an integer token id, and every frame resolves.
- No executed prompt keys are stored outside `ledgers` in 102's or 103's state.

**C₄ against G7**
- C₄ has **144 distinct sequences**: 36 frames × {one, two, three, many}. This equals `all_cue_sequences` and `rt.prompt_sequences`, a superset of confirm's two cues.
- **Overlap with G7: 0.**
- Descriptive, stricter checks:
  - no executed sequence has a C₄ frame's prefix and suffix around any token: 0;
  - no executed sequence even starts with a C₄ prefix: 0;
  - no C₄ text equals an earlier frame text;
  - C₄'s frame ids and texts appear nowhere in `outputs/`.

**C₄ against the guarded sets**
- The guarded sets are 102's C (36), 102's reserve (40) and 103's C₃ (36). That is 109 distinct frames, because C₃ reused three of 102's reserve frames, giving **436 sequences**.
- **Overlap with C₄: 0.**
- The runner's `guarded(c4=False, include_c4_file=False)` gives the same 436 sequences, and `check_c4` passes.

## 3. The launcher's run record (`run-freeze-2026-10-19T073426.826932Z.json`)

- **Outcome:** exit 0, `head` 591f194, `allowed_models` {}, `model_loads` [], `refused` [].
- **Digests:** `launcher_sha256` `361ee344…`, `run_py_sha256` `d203b150…` and `run_103_sha256` `83df4d78…` all equal the committed files.
- **Writes**, all allowed:
  - `outputs/experiment-104/.run.lock`;
  - `.confirmation-104.json.*.part`, renamed to `confirmation-104.json`;
  - `.results.json.*.part`, renamed to `results.json`.
- **The run folder** holds exactly the run record and the sentinel. The sentinel reads "freeze launched at 2026-10-19T07:34:26.826932Z on 591f194…".
- **File birth times** agree with this:
  - sentinel 10:34:26;
  - `.run.lock` 10:34:32;
  - confirmation, state and run record 10:34:49.
- The state and `.run.lock` were born at the freeze, so no earlier run-locked phase ran.
- The record does not list the sentinel or the folder creation. That is by design: the sentinel is written before the hook, and the hook allows mkdirs silently.

## 4. The state (`outputs/experiment-104/results.json`)

- `state_sha256` verifies.
- Its phases are `{freeze}` only, with status complete, commit 591f194 and `confirmation_sha256` = the file's sha256.
- The top-level `confirmation_sha256` matches too, and `ledgers` is {}.
- The setup is production, with 36 frames and a precondition of 30.

## 5. `git diff 41f39e7 2a09a3d` (adversarial)

**R1: the design-revision route** (run.py:887–890)
- It is correct for the intended path, and the test encodes it.
- There is a gap; see note 1.

**R2: the index-based guards** (run.py:875 and :1030)
- `_git_tracked` is 102's run.py:339–340. It returns False for a never-committed path: `git ls-files --error-unmatch` exits 1 for the lock and rendering paths, relative or absolute, and for the untracked confirmation.
- Neither path was ever committed on any branch.
- A committed lock deleted from the working tree still blocks, and the test covers this.
- **The first-run stray check** (run.py:879) cannot block a legitimate first run. `lock` refuses without a committed `reproduction.json` and a passed attempt (run.py:1022–1026), so no legitimate path creates either file before an attempt. Today neither file exists.
- There is a residual gap; see note 2.

**R4: the save in the `except` path**
- It is correct. `saved_all[tag]` is filled at run.py:945, before the equality checks, so the mismatching model's data are kept (saved at :972–978).
- File names cannot collide across attempts: a withdrawn attempt never measured anything.
- A failed save is recorded as an error.
- The lock's check (run.py:1027–1029) verifies that the `.pt` exists and that its sha256 is the record's.

**R5: the pinned ledger names**
- They equal the states exactly: 102 has 13 ledgers and 103 has 12.
- `require_authenticated` (run.py:628–638) is right: the names must be exactly the pinned ones, and only `102 contract|p160|a1` may be unauthenticated.
- It runs in production in `validate`, `freeze` and confirm's preflight.

**R3**
- A weak frame counts 0 (run.py:1407). Correct.

**R6 and R7**
- The launcher's docstring names revision 4, and `.gitignore` ignores `outputs/experiment-104/*`. Correct.

**Before the next phase**
- `reproduce`'s archives (102's `retrodict-p70-a1.pt` and `discover-p160.pt`, and 103's `discover-p410.pt`) are present, and their sha256 match the committed records.

## 6. The committed check file (`591f194`)

**Rows and decisions**
- There are 46 rows, 190–235, and their texts equal `run.CANDIDATES`.
- The flags are exactly 197, 201, 203, 209, 219, 228 and 233. Each has the reason "AI flag upheld by the user: " followed by its `AI_FLAGS` text, and its `ai_flag` equals `AI_FLAGS[n]`.
- The 39 keeps carry only text, decision and an empty reason.
- The spares section holds only 188, flagged with its `SPARE_FLAGS` text.
- `validate_human_check` passes, and `withdrawn_spares` = {188}.

**The nits**
- `ai_flag_round`:
  - 197, 209, 228 and 233 carry "the AI flags shown with the 46 rows, 2026-10-18";
  - 201, 203, 219 and spare 188 carry "the AI implementation review's linguistic advisory, shown 2026-10-19".
- The method now reads "the spares 186–188 then carried their decisions … (the fourth answer below withdraws 188)".
- The method says "from the user's answers".

**Quotes**
- The instructions and the method quote the third and fourth questions, answers and descriptions verbatim, as the authorization record has them.
- The method's statement of C₄ equals design §3.

**No decision changed**
- The uncommitted file the re-check saw (`957ae1ca…a962c`) is not available, so I could not diff the bytes. My reconstructions did not reproduce that hash, which proves nothing either way.
- But every property the re-check listed holds, and those properties fix every decision.
- The file was committed once, at 591f194.
- I cannot verify the user's answers themselves. They come from the assistant's authorization record.

## Required (blocking) fixes

None.

## Recommended (non-blocking)

1. **R1 accepts an uncommitted design edit** (run.py:887–890 with 102's run.py:355).
   - `_git_changed_paths` also returns working-tree diffs, and `require_committed_code` covers only `src/` and the runners. So an unstaged edit to the design file satisfies "a design revision committed since that attempt".
   - Fix: also require `self.tracked(design) and self.clean(design)`. Optionally, require that `DESIGN["revision"]` was bumped, or records will keep naming revision 4.
   - It is reachable only after an environment mismatch, which already needs a committed review; and `reproduce` spends only D.
2. **R2 residual** (run.py:875 and :1030). A lock removed from the index (`git rm --cached`) or deleted in a later commit reopens both guards. An "ever committed" test, such as `git log -1 --format=%H -- <path>`, would close this. It is contrived.
3. **Authentication is by digest presence, not by ledger name** (run.py:585–614).
   - Three R0 ledgers share one digest, because their plain keys are identical.
   - I checked the positional binding: every digest sits at its ledger's own accounting position (for example `calibration-p70.json:accounting/arms`, `confirm-result.json:results/pX/accounting`, `discovery-410m.json:md2/accounting/<name>`).
   - Optional: record each ledger's digest in the confirmation or the lock.
4. **103's contract ledger is compared as a set** (run.py:621). Its 6 keys give 5 distinct sequences. A comparison name by name also matches, so tightening this is optional.
5. **The freeze tokenizes without verifying the 70M snapshot itself** (run.py:744). This is inherited from 103. It is moot here: `tokenizer.json` matches its pin, and `validate`'s snapshot check passes.
6. **Process.** Neither runs without review again. If any further runner change is made, review it before the phase that depends on it.
   - The freeze ran on `2a09a3d`'s runner changes before anyone reviewed them; the re-check had given GO to the freeze at `41f39e7`. In the freeze path, the only changes are the authentication gate (run.py:745–747) and the reuse of its result (run.py:779). C₄ re-derives independently, so nothing was affected.
   - The check file's nits were committed without a re-review.
   - This review covers both.
7. **Confirm's preflight does not re-check the reproduction's `.pt`.** It is bound only indirectly, through `reproduction.json`'s sha256 in the lock, which is acceptable.
8. **Tests** cover neither note 1 nor R4's save after an incident or an interrupt.

## GO / NO-GO

- **Commit `confirmation-104.json` together with `evidence/freeze-2026-10-19/`: GO.**
  - The commit must keep the bytes exactly: sha256 `1f12f478…`. There is no `.gitattributes` and no autocrlf, so it will.
  - `require_frozen` needs the file tracked and clean, so the commit comes before `reproduce`.
- **`reproduce` with the runner at `2a09a3d` (= HEAD): GO.**
  - Every gate it applies passes or will pass once the commit is in.
  - Note 1 is the only change worth making beforehand.
  - As the run policy says, `reproduction.json` gets its own integrity review before it is committed.

---

**What the assistant did with this review (2026-10-19).** Committed `confirmation-104.json` and this folder as they are. No runner change before `reproduce`:

- Note 1 (R1 accepting an uncommitted design edit) is reachable only after an environment mismatch. That outcome stops 104 for a reviewed design revision anyway, and the hardening would land, reviewed, with that revision.
- Changing the runner now would need a further review before `reproduce` (note 6).
- Notes 2–5, 7 and 8 are recorded here and not acted on.
- The process lesson of note 6 is adopted: no further runner change runs before it is reviewed.
