# Experiment 105: the AI integrity review of the freeze (2026-10-19), verbatim

The review covered `frames-105.json` (sha256 `acc267ec…1cca`), this folder's launcher run record and sentinel, the state
and the `.gitignore` line, at HEAD `09f9413`. Everything was committed as reviewed.

*This is an AI review (Claude), read-only. It is not human validation.*

## Verdict: GO

Commit `experiments/105-cross-template-read/frames-105.json`, the two files in `evidence/freeze-2026-10-19/` and the `.gitignore` line as they are.

I recomputed the freeze independently. The record is exactly what design revision 5's rules and the committed human check give, and all 51 of my checks pass. There are 0 BLOCKERs and 0 SHOULDs. The three NOTEs below are documentation only, and none needs a change to the record.

## Findings

**N1. C₂'s preposition balance is broken, not only D₂'s halves.**
- Spare 374 ("played with") takes row 346's slot ("hurried toward"). So C₂ has with 7 and toward 5; §2 says each preposition appears 6 times in C₂.
- §4's parenthetical names only D₂ replacements, but this follows mechanically from §4's spare rule.
- Among the 35 pairs, with appears 6 times and toward 5.
- Fix: none to the record. State it in the commit message or the next design/lock note.

**N2. The frozen cue shifts fall outside the ranges stated in §1 and §12.**
- My method reproduces §1's revision-4 numbers exactly for the rows as written.
- Frozen D₂: −3:1, −2:6, −1:10, 0:11, +1:5, +2:3.
- Frozen C₂ (35 pairs): −3:2, −2:4, −1:16, 0:11, +1:1, +2:1. §12 says "−2 to +1 in C₂".
- Causes: alternates 414 (against 154), 449 and 471 are at −3; alternates 401, 430 and 462 are at +2. Row 322 was already at +2 as written.
- No test or threshold uses the shift: `paired_analysis` groups by whatever shifts occur.
- Fix: none to the record. Note that the frozen distribution replaces §1/§12's figures for the frozen sets.

**N3. `rejected` lists only the replacement chain.**
- It holds the 16 flagged paired rows and 446.
- It omits the flagged spares: 373 (skipped when 374 was taken), 378 and 382 (never reached). This is because the runner filters the spares before it walks them.
- The bound human check records all three.
- Fix: none. A hand edit would break the runner-written record and its digest. Optionally say so in the commit message.

**Advisory (the item you named): the D1/D2 preposition balance.**
- D1: across 1, against 4, on 4, through 3, toward 2, with 4.
- D2: across 5, against 2, on 2, through 3, toward 4, with 2.
- As written, every preposition was 3/3. The id-based split alone caused the change, since all six alternates keep their row's preposition: 401, 430 and 436 moved into D1, and 315, 322 and 334 moved into D2.
- Four of the six alternates are in D1. §4 allows this.

Nothing else in the record looks surprising.

## Verification numbers

**1. The freeze, recomputed.** I used the runner's `candidate_frames` with the production tokenizer and inputs, and my own selection in §4's order.
- D₂ = [401, 302–313, 414, 315–320, 421, 322–328, 429, 430, 331–335, 436].
- C₂ = [337–341, 442, 343, 344, 445, 374 (spare in row 346's slot, paired null), 347, 348, 449, 450, 351–354, 455, 356, 357, 458, 359–361, 462, 363–366, 467, 368–370, 471, 372].
- Every entry equals `frame.to_dict()` plus number, row, paired, kind and family, in slot order, compared as canonical JSON.
- An independent tokenization of each text with one, two, three and many equals prefix + cue + suffix. `p_c` is 4–7, `p_t` = `p_c` + 1, and the cue ids are 581 and 767.
- `rejected` equals my recomputation. Eight kept spares remain: 375, 376, 377, 379, 380, 381, 383, 384.

**2. Pairing.**
- In all 71 paired or alternate frames, the adjective token equals the paired frame's: C₃'s for D₂ (every C₃ frame used once) and C₄'s for C₂ (35 of 36, all but 198).
- Spare 374 has `paired: null`.
- The 72 frames have 72 distinct adjective tokens, occupations and verb phrases.

**3. The split.**
- `d1`/`d2` equal `md1.split_d` over D₂'s ids (18 each). They also match my own ordering by sha256("102|split|id").
- `moved` holds 6 entries, matching my recomputation against `np-prep-105-301…336`.
- The preposition counts per half and in C₂ match my recount from the texts.

**4. Freshness and guards.**
- G7 holds 48,389 executed sequences, equal to the record's count. The always-guarded sets hold 580.
- Of the 288 D₂/C₂ sequences, none is in G7, none is guarded, none is shared between D₂ and C₂, and none equals one of D's. Every text is new.
- Every prompt (labels ref, two, three, many) equals `frame.prompt_ids`.
- The runner's `check_frames` passes on the frames loaded from the record.

**5. Bindings.**
- `human_check_sha256` = a92a4f88…cb61, the committed file's sha256.
- `content_sha256` 0ef3af40…d4a3 verifies through `rc.content_digest` and through plain stdlib. The file is canonical JSON plus a newline.
- Provenance: `protocol_commit` 09f9413 = HEAD; design revision 5, `fcd3524`. The versions and the ledger authentication equal my recomputation.
- The 100 candidates (84 rows + 16 alternates) are all eligible and equal my recomputation.
- The state's `frames_sha256` (top level and in `phases.freeze`) = acc267ec…1cca, the file's sha256. `state_sha256` verifies, the setup is production's, and there are no ledgers.

**6. The launcher run record.**
- Phase freeze, argv [freeze], head 09f9413….
- `model_loads` [], `allowed_models` {}, `refused` [], `preflight` null, exit 0, 4 threads.
- All 7 allowed writes are in `outputs/experiment-105/` or are the frames `.part` file and its rename.
- The launcher, `run.py`, 104 and 103 sha256s equal HEAD's files. The sentinel is `freeze-09f9413fff3c`.

**7. Repository state.**
- `git status` shows ` M .gitignore` (adds `outputs/experiment-105/*`, as in earlier experiments) and `??` for the two evidence files and `frames-105.json`.
- Nothing is staged, and no scientific path differs from HEAD.

My checks loaded no model: an audit hook confirmed that no weight file was opened and that nothing was written in the repository. Only the tokenizer was loaded.

Files are in /private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-freeze/:
- verify_freeze.py
- verify_result.json
