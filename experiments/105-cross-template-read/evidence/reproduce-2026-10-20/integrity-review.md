# Experiment 105: the AI integrity review of the reproduction gate (2026-10-20), verbatim

The review covered `reproduction.json` (content sha256 `6fab936a…`), this folder's launcher run record and sentinel, the
git-ignored measurements `outputs/experiment-105/measurements/reproduce-a1.pt` (sha256 `cd3905c4…`) and the state, at
HEAD `522a487`. Everything was committed as reviewed.

*This is an AI review (Claude), read-only. It is not human validation.*

## Verdict: COMMIT (as is)

Commit `reproduction.json` together with the two files in `evidence/reproduce-2026-10-20/`. I recomputed every part of the gate on my own and every number in the record matched: (a), (b), (e), the ledgers, the launcher record and the git state. There are no blockers and nothing needs fixing. The four notes below need no change to the record.

## Findings (all notes)

- **N1: one claim could only be rebuilt in part.** The saved `e` in `reproduce-a1.pt` holds only `contrasts`, `joint`, `g3` and `accounting`. It has no plain slices and no `dla_inputs`, so `record_equal: true` cannot be recomputed from the file alone.
  - I rebuilt `analyse` from the new contrasts and joints, plus 102's archived plain slices, with 103's committed 70M DLA table put in place of the DLA step. The result equals `md2-record.json["models"]["p70"]` minus `EXCLUDED_70`.
  - The DLA table itself cannot be checked without the 70M weights, and I did not load the model.
  - This matches design §11, which says the reproduction's G0 is its in-run comparison against the archives. No fix.
- **N2: a latent weakness in the runner, not triggered here.** In (b) and (e), the G3 equality compares the archive's value with `.get`. A key missing from the archive whose own value is None would therefore pass. Here the key sets are identical (20 and 864 keys) and no value is None. No action for this record.
- **N3: the design binding.** `DESIGN` names revision 6 at `12c1d62`, but the text at HEAD is the corrected revision 6 from `522a487`. The diff between the two touches only the header, §13 and §19; §6 (the gate) is unchanged. The binding is accurate for this gate.
- **N4: how to commit.**
  - Commit in one commit with this review saved verbatim as `evidence/reproduce-2026-10-20/integrity-review.md`, as was done for 104 and for 105's freeze.
  - Touch no scientific path (`src/` or the four runners).
  - `discover`'s conditions then hold: the record is committed and its digest verifies; its run id equals the state's last attempt; the frames and inputs digests match; and no scientific path has changed since `522a487`.
  - Operational point: the memory check passed with only 78 MiB to spare (2.326 GiB against the 2.25 GiB floor). Close heavy applications before launching `discover`.

## Verification numbers

1. **The record**
   - `content_sha256` `6fab936a…` verifies with `rc.content_digest`. The file is canonical JSON and its keys are exactly the ones `write_file` writes.
   - `frames_sha256` `acc267ec…` equals the file and the HEAD copy.
   - `inputs_sha256` `0e830d6e…` equals `run102.inputs_digest` on the production inputs and 103's MD-2 record.
   - `archives`: the three paths and sha256s equal `ARCHIVE_PINS`, and the files hash to them (`3b135725…`, `c9ff9105…`, `04b7bca5…`).
   - `measurements` `cd3905c4…` equals the `.pt` file.
   - `protocol_commit` is `522a4876…` (HEAD). The design block is revision 6 at `12c1d62`, equal to `run.DESIGN`.
   - `tolerances` equal `contract-410m.json` (G3 1e-4; G5_output 0.04749…, G5_row 0.03858…). `results.e.tolerances` equals `rt.TOLERANCES_70M` (G5_output 1e-3, G5_row 1e-4).
2. **(a)**
   - The production `Runner().adapter().analyse` on `discover-p410.pt`, with `run.dla_shim` (dw 1×1024, scorable `(0,)`, gamma 1024, eps 1e-5) and D's 36 frames, equals `discovery-410m.json["md2"]` minus `EXCLUDED_410`.
   - It is equal in strict canonical JSON as well as by the runner's `canonical`.
   - The only keys missing from the recomputation are exactly the four excluded ones.
   - Read set {L07.H02, L07.H10, L17.H04}; stop null.
3. **(b)**
   - 36 of 36 contrasts are `torch.equal` to the archive (float64, length 79).
   - Each frame's tag set is the design's 18, written out by hand: 4 R0, 10 profile patches, 4 singletons.
   - The frames, `coordinated-adjective-2` and `coordinated-adjective-fresh-1`, are confirmed as D's first two D1 frames in pool order.
   - G3: 20 of 20 equal the archive; max 9.2806e-7 ≤ 1e-4.
   - Logits digests: 36 of 36 equal the archive.
   - L0 check: on both frames, the PROFc L00 INS digest equals plain `two`, and BLK equals plain `ref`.
4. **(e)**
   - Round contrasts: 2,736 of 2,736 are bit-equal to 102's archive (R0 144, profiles 864, D1 singletons 1,728). The archive holds 2,016 more.
   - G3: 864 of 864 equal, with identical key sets; max 1.0915e-6.
   - Joints: 288 of 288 equal 103's archive, with identical tag sets per frame. The J1 and JM ledger digests equal 103's.
   - The partial `analyse` rebuild (N1) gives the committed 70M record, read set {L03.H04}.
5. **The state**
   - `state_sha256` verifies and the setup is production.
   - There are exactly five ledgers: p410 36, R0 144, R1 2,592, J1 144, JM 144. Keys are unique, and each ledger's digest equals the record's accounting sha256.
   - planned = executed = ledger size, with `void` empty. Every ledger's keys map one-to-one onto the saved contrasts and joints.
   - All 3,060 keys had already been run, as exact tagged keys, in 102's or 103's ledgers. No template-2 (`np-prep-105`) key appears.
   - The `reproduce` block is `passed` with one attempt (1, `522a487…`, passed, `ca74f354…`), which is the record's run id. There is no running mark. The phases are freeze and reproduce only.
6. **The launcher record**
   - Phase `reproduce`, argv `[reproduce]`, HEAD `522a4876…`, exit 0, from 19:30:22Z to 19:32:39Z.
   - Memory check: 2,498,019,328 B (2.326 GiB) ≥ 2.25 GiB; the page counts add up. Disk: 22.69 GB ≥ 10 GB.
   - Model loads were exactly 410M @ `c4fc8d58…` and 70M @ `e93a9faa…`, the runner's pins.
   - Writes were only under `outputs/experiment-105/` and `reproduction.json` (and its `.part`). `refused` is empty.
   - The sha256s of the launcher, `run.py`, 104's runner and 103's runner equal the files at HEAD. The sentinel text matches.
7. **Git**
   - Only the three untracked files; no tracked or staged difference.
   - The runners at HEAD equal the working tree. `scientific_changes` since `522a487` is empty.
   - The 39 files bound by 103's discovery record are unchanged.

**Process.**
- No model was loaded and I wrote nothing in the repository: no repo file, and not `.git/index`, is newer than the start of the review.
- Peak memory was ≤ 0.48 GB for every step except the production-inputs load in check 1, which reached about 1.68 GB, above the 1.5 GB guideline. That loader reads the ledgers of experiments 005–025.
- Scripts and outputs are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-reproduce/`.
