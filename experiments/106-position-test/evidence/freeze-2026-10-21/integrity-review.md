# Experiment 106: the AI integrity review of the freeze (verbatim)

An AI review (a Claude subagent), not human validation. Its report follows unchanged; its four notes need no change before the commit (the gate's distance-2 forms were checked fresh by the review; design §2's count of the first batch's failures is incomplete: 46 of 601–654 fail, 26 on the new-adjective rule, an erratum for the report).

# Experiment 106: AI integrity review of the `freeze` phase's output (HEAD 1d250f4, 2026-10-22)

This is an AI review by an independent Claude agent. It is not human validation. I worked read-only: no edits, no commits, no model loads and no runner phase except `validate`, which writes nothing.

**Verdict:** PASS WITH NOTES

Nothing I found should stop the commit of the freeze's outputs: `frames-106.json`, `evidence/freeze-2026-10-21/` and the `.gitignore` line. The four notes are for information; none needs a change before the commit.

## Findings

1. **NOTE: the freeze does not check the gate's D distance-2 forms against the executed ledgers.**
   - Evidence: `freeze` checks C₆ and the spares (run.py:992, `usable`) and E₆ (run.py:1000, `stale`) against `spent.executed`. The gate's D frames only reach `check_frames` (run.py:1007), which tests the guarded sets. `gate` lifts their one/two prompts (run.py:1179–1180) and does not assert they are fresh.
   - Design §7 step 3 requires the mechanical freshness check for E₆, C₆ and the spares only, so the code matches the design.
   - This review ran the check: none of the 8 four-cue sequences of the two gate d2 forms is executed or guarded.
   - Fix: none required. The commit message can cite this review for the gate's freshness.

2. **NOTE: the design's §2 count of the first batch's failures is incomplete.**
   - Evidence: design lines 60–61 say the first batch "broke the design's own adjective rule in 26 rows" and that 19 later rows fail. That reads as 45 ineligible rows, but the record has 65.
   - In 601–654, 46 rows are ineligible: 26 fail the new-adjective rule (an earlier candidate's or a D frame's adjective), and 20 fail only 101's earlier-cue rule or 025's lists.
   - In 655–730, 19 rows are ineligible, and the design's 9/8/1/1 breakdown of them is exact.
   - The record is right: it was re-derived and traced to its sources (Verification A5).
   - Fix: optional erratum in the report or a later revision, for example "65 of 130 eligible; 46 of the first batch fail, 26 of them on the new-adjective rule". No effect on the freeze.

3. **NOTE: an untracked file, `evidence/user-check-material-2026-10-22.md`, appeared after the freeze.**
   - It was written at 01:43:15 +0300, outside the launcher (it is not in the run record's writes), and is not a freeze output.
   - Checked mechanically against `frames-106.json`, it matches:
     - its 36 C₆ rows: template, the "two" and "two very" sentences, and verdict "keep";
     - its 13 spares in frozen order: the sentences match, and each note begins with the check's note, plus the assistant's two additions on 637 and 671 that design §2 describes;
     - E₆'s 19 sentences.
   - Fix: if it is committed with the freeze, the message should say it is the assistant's material for the user's check (design §2), not a runner output. This review covers only its consistency with the frozen record, not the wording of its question.

4. **NOTE: `.gitignore` was edited after the freeze, outside the launcher.**
   - It was edited at 01:42:41 +0300, 16 s after the freeze finished, and adds `outputs/experiment-106/*`, as 102–105 did. The state file stays local, as 105's does.
   - Fix: none.

## Verification results

### A. The frames record

1. **Digests.**
   - The file's sha256 is `56bc4722…86e7`.
   - `content_sha256` `01510d84…ca5c` verifies when recomputed independently (stdlib only), and the file is exactly the canonical JSON plus a newline.
   - `check_sha256` `82f11e87…9719` equals the sha256 of the linguistic check record at HEAD (`git show HEAD:…/linguistic-check.json`); the working copy is identical.

2. **C₆ and the spares.** The order recomputed from the statuses and the committed check has 49 kept, eligible, fresh rows: 37 without a note, then 12 with one.
   - C₆ is 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728.
   - The spares are 729, 637, 665, 671, 681, 685, 689, 692, 694, 698, 720, 725, 730.
   - `order`, `chosen` and `c6` match this. Every note equals the check's note, no C₆ row carries a note, and every row in the order is "keep".

3. **Every C₆ and spare entry, both forms.** Each one equals an independent rebuild from the runner's candidate text (parsed from HEAD's run.py, and equal to the check's text) and the pinned tokenizer (Pythia-70M-deduped @ e93a9faa, offline):
   - template `coordinated-adjective` / `coordinated-adjective-gap`;
   - ids `pos-106-d1-n` / `pos-106-d2-n`;
   - prefix; suffix (adj) / (1077, adj);
   - `cue_ids` {sg 581, pl 767}; origin `extension`;
   - `p_c`, `p_m = p_c+1`, and `p_t` (p_c+1 at d1, p_c+2 at d2).

   Encodings:
   - Each d2 sentence encodes to prefix + cue + 1077 + adj with "one" and with "two", so each d2 form is the tokenizer's own encoding of its sentence. It also does so with "three" and "many".
   - Each d1 form encodes correctly with all four cues.
   - " very" is token 1077; " one", " two", " three" and " many" are 581, 767, 1264 and 1142.
   - The adjectives are single tokens and all distinct.

   Positions: C₆ has `p_c` in {6, 7}, with 27 rows at 7 (as design §9 says); spare 671 has `p_c` 5.

4. **E₆.** 19 entries, which are C₃'s "yes" frames in C₃ order (101 … 185).
   - Each equals a rebuild from 103's committed `confirmation-103.json`, whose sha256 `84f9908d…` is 104's and 105's pin. Each rebuild has the id `pos-106-e-n`, the gap template, C₃'s prefix, (1077, C₃'s adjective), the text with " very", and the tokenizer's own encoding with one and two.
   - The check's gradability adjectives match C₃'s adjectives, `e6_rejected` is empty, and `p_c` ranges over 4–7.

5. **The gate.**
   - `c3` is [120, 130]: C₃ frames outside E₆, and the first two such frames in C₃ order.
   - The D d2 forms are D's `coordinated-adjective-2` ("Lena and Omar displayed {cue} small") and `coordinated-adjective-fresh-1` ("Ravi and Elena sorted {cue} plain"). Each keeps D's prefix, has (1077, adj), positions 5/6/7, and the tokenizer's own encoding with one and two.

6. **The candidates' statuses.**
   - Re-running the runner's `candidate_rows` today reproduces all 130 statuses exactly: 65 eligible, all fresh.
   - I re-derived every rule for all 130 rows at its source, and the result agrees with every recorded reason:
     - The earlier-cue rule traces to 024's committed cue-exclusion list and 025's cues. For example, 606 narrow, 629 wide, 655 old and 705 ordinary come from 024; 620 vivid comes from 025's cues. The set rebuilt directly from 024's and 025's records equals the exclusion set.
     - 025's adjective reserve holds vivid, fuzzy, rigid and famous.
     - The earlier-candidate rule traces to earlier rows, for example 619 delicate (a 102 row) and 656 large (a 101 row).
     - D's 30 adjectives.
     - Row 696's prefix token " arch" is one of 020's prior nouns.
   - 37 of the check's kept rows are ineligible on these rules, and 16 eligible rows were flagged by the check.

7. **Provenance.** `protocol_commit` is 1d250f4, the design is revision 4 (8ccad6d), the setup is production, the insert is " very"/1077, and `at` (22:42:25Z) equals the run record's finish time.

### B. G7

- I used `Runner().spent()` (`production_external`). It reads:
  - 103's pinned records and 102's pinned contract;
  - the 005–025 and 101 ledgers, as in 102–105;
  - 102–104's ledgers, authenticated by 105's rule;
  - 105's ledgers, authenticated against its committed accounting digests.

  106 has no ledgers yet.
- The executed set holds 48,605 sequences, equal to the record's count; the guarded set holds 868.
- Four-cue sequences checked, with 0 hits in the executed set and 0 in the guarded set for every group:

  | group | sequences |
  |---|---|
  | C₆ d1 | 144 |
  | C₆ d2 | 144 |
  | spares d1 | 52 |
  | spares d2 | 52 |
  | E₆ d2 | 76 |
  | gate D d2 | 8 |

- The six groups are pairwise disjoint, and the runner's `check_frames` passes on the frozen file.
- Positive controls show the comparison works in the same encoding:
  - C₃'s d1 sequences: 144 of 144 are guarded.
  - E₆'s d1 forms (C₃'s frames): 38 of their 76 four-cue sequences are executed (19 frames × 2).
  - The gate's D d1 sequences: 8 of 8 are executed.

### C. The run record and the state file

- **Digests.** All of these equal both `git show HEAD:path | shasum -a 256` and the working tree:

  | file | sha256 |
  |---|---|
  | launcher | `574f05c5…` |
  | run.py | `f4591cc9…` |
  | position_test.py | `f6adc81d…` |
  | 105 run.py | `a713796b…` |
  | 104 run.py | `d203b150…` |
  | 103 run.py | `83df4d78…` |

- **The run.**
  - `head` is 1d250f4. It started at 22:41:53.39Z, 6 s after commit 1d250f4 (22:41:47Z), and finished at 22:42:25.23Z.
  - `exit_code` 0, `allowed_models` {}, `model_loads` [], `refused` [], `preflight` null.
  - The only allowed writes were the run lock, `frames-106.json` (temporary file, then rename) and `results.json` (temporary file, then rename).
  - The sentinel `freeze-1d250f43c8f4.sentinel` matches the run.
- **The state file.**
  - `state_sha256` verifies, and the file is canonical JSON.
  - `frames_sha256`, at the top level and in the phase block, equals the frames file's sha256.
  - `phases` holds only `freeze` (complete, commit 1d250f4), recorded once; `ledgers` is {}.
  - `setup` equals the production setup record.

### D. validate

- It exits 0 and logs: "candidates eligible 65/130, fresh 65; G7 48605 executed sequences; the check (committed): 44 flags, 49 kept, eligible and fresh (37 without a note); E₆ 19 frames (rejected none)".
- The tree was unchanged afterwards.

### E. Read-only conduct

- No repository file changed; `git status` was the same before and after.
- My scripts ran under an audit hook that refuses writes inside the repository. It logged two refused `os.remove` calls on `probe-source` and `probe-link`. These came from filelock's import-time hard-link probe in the system temp directory: its cleanup passes names relative to a directory descriptor, and my hook resolved them against the cwd. This was a false positive of my hook. There are no leftovers in the temp directory, the scratch directory or the repository.

## Files

- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/frames-106.json
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/evidence/freeze-2026-10-21/run-freeze-2026-10-21T224153.391981Z.json
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/evidence/freeze-2026-10-21/freeze-1d250f43c8f4.sentinel
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/outputs/experiment-106/results.json
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/evidence/user-check-material-2026-10-22.md (untracked; not a freeze output)
- Review scripts, in /private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/integrity106-freeze/:
  - indep_frames.py
  - g7_and_status.py
  - state_check.py
  - cue_sources.py
  - material_check.py
