# Experiment 106: the AI integrity review of the linguistic-check record (verbatim) and its disposition

An AI review (a Claude subagent), not human validation; it was read-only and ran only `validate`. Its report follows
unchanged.

# AI integrity review: Experiment 106's linguistic-check record (uncommitted, 2026-10-21)

This is an AI review by a Claude subagent, not human validation. It was read-only: nothing in the repository was edited or committed, and no model was loaded. The only command run in the repository was `run.py validate`. Afterwards git status was unchanged, and no file in the working tree had changed (git refreshed only its own index).

Files reviewed:
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/linguistic-check.json
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/evidence/linguistic-check-ai-reports-2026-10-21.md
- /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/evidence/linguistic-check-deviation-2026-10-21.md

They were checked against:
- the authorization record;
- `run.py` at 8f2a34f (CANDIDATES, validate_check, freeze_order, freeze);
- `confirmation-103.json`;
- design revision 2, §2;
- the two agents' transcripts: agent-a8de40c9378ed2ce4.jsonl and agent-ac38d40bff1a0175b.jsonl;
- the main session transcript, searched only for the user's quoted messages.

**Verdict:** PASS WITH NOTES

The transcription is faithful:
- All 130 rows' decision, reason and note match the agents' reports, and every row's text equals the runner's.
- All 36 gradability verdicts match agent A's section (c).
- The reports file is byte-identical to the transcripts.

Two header statements say more than happened (findings 1 and 2). Correct them before the commit. Neither changes a decision or C₆.

## Findings

**1. Should fix before commit: "neither agent was given … any model output" is too strong.**
- **Evidence.** The reports file's header (l.5–7) says neither agent "was given or opened any model output or per-frame result".
  - Both agents' first requests carry the same auto-loaded memory index (10,578 characters).
  - That index includes aggregate model results from 005–105, for example 103's "rec 0.850", 105's "0.822 vs 0.858", 011's "an predicted 0.18 measured 0.30 lowest", and 023's readout loss on "plural measure nouns".
  - Agent B said the index "prompted the non-binding measure-noun note on 699".
  - The substance holds:
    - nothing in the index concerns any 106 row;
    - agent B ran no tool;
    - agent A's 8 Bash calls read only candidates.json, design revision 1 (lines and grep hits), the authorization and the 102–105 check records; no decimal figure appears in any of their outputs;
    - no 106 model output existed.
  - The committed design §2 (l.75, "The agents saw no model output") has the same overstatement.
- **Fix.** Reword the header along these lines: "neither agent opened any model output or per-frame result. Both sessions auto-loaded the memory index, whose one-line summaries include aggregate results of 005–105 and nothing about any 106 row. Agent B reports that the index decided no verdict and prompted only its non-binding note on 699, which the record does not carry (699 is ineligible)."
  - Add one sentence to the same effect in the addendum, after "Both agents answered…".
  - Correct design §2 in its next revision, or let the addendum state the precise fact.

**2. Should fix before commit: the rules attributed to both agents include ones agent A was not given.**
- **Evidence.**
  - The addendum (l.18–22) says the rules "given to them" included 103's strict reciprocal rule ("figurative uses and particle idioms included") and "for the distance-2 form, a resultative or depictive reading that 'very' makes more natural".
  - The JSON's `instructions` field says the same ("invites a resultative or depictive reading").
  - Agent A's prompt (reports file l.18–23) has rules 1–5:
    - no resultative or depictive rule;
    - a reciprocal rule without figurative uses or particle idioms. Agent A adopted those on its own, "as the user's earlier flags did".
  - Agent B had resultative and colour-compound readings from round 1 (rule 3). It got the explicit "very makes more natural" rule in round 3 and re-checked 655–707 ("no verdict changes").
  - Agent A's follow-up asked only about model outputs, so rows 601–654 were never checked under the explicit distance-2 rule. Its rule 3 ("a reading other than verb + noun phrase") did catch 608, 614, 616, 617 and 627.
  - Agent A contributes two rows to C₆: 628 (glazed / shallow) and 630 (rented / comfortable).
- **Fix.** In the addendum and in `instructions`, state what each agent was given.
  - Optionally, have a separate AI agent apply the explicit distance-2 rule to 628 and 630 before the freeze, and record its answer verbatim. If one or both are flagged, the clean spares 727 and 728 move up.

**3. Note: comments on plain keeps are not carried, and the record's method does not say so.**
- **Evidence.**
  - Agent A wrote precedent references in the reason column of eight plain keeps (606, 623, 626, 629, 630, 636, 646), for example 630 "(verb kept in 103, rows 143, 160)".
  - Agent B kept 699 with "note: the target nouns will be measure nouns ("portions", "helpings" + "of")" and counted it among the 11 kept clean.
  - All eight have note "" in the record.
  - Dropping them is correct: any non-empty note orders a row after the rows without one (`freeze_order`), and these were clean keeps. Only 630 is in C₆, as a clean keep, consistent with agent A.
  - But `method` mentions only the mapping from "keep borderline" to a note.
- **Fix.** Add one sentence to `method` saying these comments are not carried, and why. Alternatively, put them in a separate field that validate_check ignores.

**4. Note: four gradability reasons are paraphrased.**
- **Evidence.** For 152, 154, 155 and 159 the report has one shared bullet, "participles that do not take degrees." The record has "a participle that does not take degrees" for each. The other 32 reasons are verbatim, without the final period.
- **Fix.** Keep the report's wording, or say in `method` that a shared reason was split per adjective.

**5. Note: the record does not say which transcripts or input file it comes from.**
- **Evidence.**
  - The reports file names neither the transcripts nor the times.
  - Agent A's input, scratchpad/c6/candidates.json, lies outside the repository. Its sha256 is c7ca645864cfcc6a8ba0f133fa4cc567af2663c236f978b40f9bb2f1ec0e4eef. It has not changed since agent A read it, and its 54 rows equal CANDIDATES 601–654 in both forms.
- **Fix.** Add the following to the reports file, with the sentence that this file's rows equal CANDIDATES 601–654:
  - the agent IDs (a8de40c9378ed2ce4, ac38d40bff1a0175b);
  - the UTC times: agent A 19:44:54–19:59:33 with its follow-up 20:24:30–20:24:56; agent B 20:05:42–20:29:11 over three rounds;
  - that sha256.

**6. Note: small wording points.**
- (a) The reports file's header (l.3) says "Every text below is an AI agent's (Claude subagents …)". The prompts are the coordinating assistant's. The wrapper lines "The coordinator sent a message while you were working:" and "Address this before completing your current task." are the harness's, reproduced as received. Suggested wording: "the assistant's prompts as received, and the subagents' reports; none is a human's".
- (b) "By the user's own account … 'Adopted the offered flags'" is the label of the option the user chose on the assistant-drafted sheet (research/paper-ii/author-answers-2026-10-21.md:77). Consider "the option the user chose".
  - The premise holds: no AI flag was overruled in 102–105. The two kept 105 rows with an ai_flag carry "(rewritten: clean)".
- (c) Optional: the addendum could mention that agent A's prompt said its flags "will be applied as the human linguistic check's decisions". The record correctly presents them as AI decisions.
- (d) The remedy (the sensitivity analysis) has no code path in `run.py` yet. `score_pairs` accepts any n, so it is computable, but it will need a reviewed addition.

**7. Out of scope (committed design §2, l.53–54).**
- "The later batches were written to every rule below" does not hold. `validate` finds 18 of rows 655–730 ineligible: 655, 656, 658, 659, 660, 661, 666, 667, 669, 672, 673, 674, 676, 677, 693, 699, 700, 705.
- The freeze excludes them mechanically, so C₆ is not affected. Correct this in the next design revision.

## The C₆ list I computed

- **Eligible rows:** 66 of 130, all fresh, per `validate`.
- **Kept, eligible and fresh:** 51 rows, 39 without a note and 12 with one.
- **C₆:** the first 36 rows kept without a note, in number order. No row with a note is reached.

**C₆ = 628, 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 696, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726**

- **By agent:** agent A 2; agent B 34 (12 from 655–688, 8 from 689–707, 14 from 708–730).
- **Clean spares:** 727, 728, 729.
- **Kept with a note, not reached:** 637, 665, 671, 681, 685, 689, 692, 694, 698, 720, 725, 730.
- **Eligible but flagged:** 631, 634, 635, 650, 651, 668, 678, 680, 682, 690, 702, 706, 710, 714, 715.
- **Caveat:** `validate` does not run `check_frames`. If a sequence collides, the freeze refuses rather than substituting another row.

## Verification results

- **Reports file.** All 10 fenced blocks are byte-identical to the transcripts. These are agent A's prompt, report, follow-up and answer, and agent B's prompt, two follow-ups and three reports (3,509 / 9,173 / 476 / 1,145 / 4,633 / 3,958 / 1,132 / 6,811 / 1,755 / 4,084 characters).
  - Omitted are only harness content: the 419-character SubagentHandback reminder, the memory index, the session context and the attribution reminder.
  - No other subagent of the session ran a linguistic check. The design reviewer's S1 lists reciprocal concerns on 601–654, all flagged by agent A anyway.
- **Rows.** 130 of 130 match on decision, reason and note under the stated mapping. A later report governs; agent B's round-2 repeat of 655–688 is identical to round 1.
  - Every row's text equals `run.py`'s CANDIDATES at 8f2a34f (the working tree is identical).
  - The texts both agents saw equal CANDIDATES, and the agents' verb/adjective columns are consistent.
  - No duplicate JSON keys.
- **Gradability.**
  - The record's keys equal C₃'s 36 frames, in C₃ order.
  - All adjectives match, and so do the verbs agent A gave in brackets.
  - The verdicts match: 19 yes, 6 borderline, 11 no.
  - E₆ = 19 frames, and GATE_C3 (120, 130) are the first two C₃ frames outside E₆.
- **Counts.**
  - Flags: 43 (agent A 28, agent B 15).
  - Keeps: 87 (agent A 26, agent B 61).
  - Borderline notes: 22 (agent A 9, agent B 13).
  - Agent B by round: flags 8 / 4 / 3; clean 20 / 11 / 17; borderline 6 / 4 / 3.
  - All equal the agents' own counts and the addendum.
- **validate.** Exit 0: "candidates eligible 66/130, fresh 66; G7 48605 executed sequences; the check (NOT committed): 43 flags, 51 kept, eligible and fresh (39 without a note); E₆ 19 frames (rejected none)".
- **Facts in the addendum and header.**
  - The two user messages, verbatim, from the main transcript:
    - "just start to do this:" followed by the paragraph, queued at 19:35:05Z;
    - "/goal work all night i go to sleep, lets have a breakthrough with this research when i wake up", queued at 19:37:00Z and set at 19:42:16Z.
  - The quoted condition "the user does the human linguistic check of any new sentences" matches authorization l.20.
  - Design review S7 is the source of the "pause before confirm" alternative.
  - No 106 model run existed while the agents judged (19:44–20:29Z):
    - `run.py` was committed at 20:38:45Z;
    - outputs/experiment-106 is empty;
    - the self-test (20:38:18Z) is a launcher write-permission test with no model.
  - Every C₆ answer carries "checked": "C₆ checked by an AI agent only" (`run.py` l.487–495), and so does the report's Labels heading.
  - The record's `checker`, `date` and `deviation` fields are accurate.

## Disposition (before the record's commit)

| finding | disposition |
|---|---|
| 1 | Fixed: the reports file's header, the addendum and the record's `method` say that neither agent opened any model output, that each session auto-loaded the memory index (aggregate results of 005–105, nothing about 106), and what agent B said of it. |
| 2 | Fixed: the addendum and the record's `instructions` state what each agent was given. The optional check was made: agent C judged rows 628 and 630 under the explicit rules (628 flagged, 630 kept; its prompt and report are in the reports file). |
| 3 | Fixed: `method` says that comments beside plain keeps are not carried, and why. |
| 4 | Fixed: `method` says that the shared reason of four participles is repeated per adjective. |
| 5 | Fixed: the reports file gives the agents' session ids, their UTC times and the sha256 of agent A's input file. |
| 6 | (a) Fixed in the reports file's header. (b) Fixed: "the option the user chose". (c) Not adopted: the record presents the decisions as AI decisions, which the user's check before the lock now confirms or overrules. (d) Moot: the sensitivity analysis is replaced by the user's check before the lock (the design re-check's B1). |
| 7 | Fixed in design revision 3 (§2). |

## Re-check of the revised record, 2026-10-22: PASS WITH NOTES (verbatim)

A separate agent (an AI review, not human validation); read-only, it ran only `validate`. Its report follows unchanged.

# AI integrity re-check: Experiment 106's revised linguistic-check record (uncommitted, 2026-10-22)

This is an AI review by a Claude subagent, not human validation. It was read-only: nothing in the repository was edited or committed, and no model was loaded. The only command run in the repository was `run.py validate`, which loads only the tokenizer. Three things were identical before and after it:
- `git status --ignored`;
- the sha256 of the four uncommitted evidence files;
- the set of recently changed files.

The transcripts were parsed with scripts and never printed whole.

**Files re-checked:**
- `linguistic-check.json` (sha256 2ccf8b2a…fc34);
- `evidence/linguistic-check-ai-reports-2026-10-21.md` (f9088109…6cf1);
- `evidence/linguistic-check-deviation-2026-10-21.md` (828cc79a…00d6);
- the first review with its disposition (73594e24…62da).

**Context used:**
- the authorization;
- design revision 3, §2 (4e1a9f0);
- `run.py` at c425dc7 (the working tree is identical);
- the transcripts of agents A, B and C;
- the main transcript, searched only for the user's own messages;
- 103's confirmation and check records;
- paper II's answer sheet;
- the 106 design-review record.

**Verdict:** PASS WITH NOTES

The record is faithful:
- 129 of the 130 rows are transcribed exactly. Row 628 follows agent C's flag.
- All 130 texts equal CANDIDATES.
- All 36 gradability verdicts match agent A's report.
- All 12 blocks in the reports file are byte-identical to the transcripts.
- Every finding of the first review is fixed as its disposition says, with small residues (listed under Verification results).

No finding changes a decision or C₆. Findings 1 and 2 are text fixes to the JSON and should be made before the commit. The freeze writes this file's sha256 into frames-106.json (run.py l.993) and the lock binds it (l.1443), so the file should not be edited after the freeze.

## Findings

**1. Should fix before commit: the record's `deviation` field predates revision 3.**
- **Evidence.**
  - The field (JSON l.6) says: "The authorization's condition that the user does the human linguistic check is not met; the user asked the assistant to work through the night".
  - Revision 3 now puts the user's own check of C₆ before the lock: see the addendum's title and l.41–48, and design §2 l.84–90.
  - The runner enforces this: `lock` refuses without a committed `user-check.json` (`final_c6`, l.903–923, called at l.1439).
  - Read alone, the field says 106 confirms on an AI check only. This understates rather than overclaims, but the record and its addendum now disagree.
- **Fix.** Reword it along these lines: "The linguistic check used for the freeze is an AI check, not the user's check that the authorization names; the user asked the assistant to work through the night ("work all night i go to sleep"). The user's own check of the frozen C₆ comes before the lock (design revision 3, §2; user-check.json). See evidence/linguistic-check-deviation-2026-10-21.md."

**2. Should fix before commit: row 628's reason condenses agent C's report and drops its caveat, and `method` does not say so.**
- **Evidence.**
  - The other 43 flag reasons are verbatim from the agents' report tables.
  - 628's reason (JSON l.173ff) is the assistant's condensation of block C.2, which has no table. The gloss drops "too much".
  - Agent C's own qualification is dropped too: "The flag rests only on this slang sense. Under the standard senses, all four forms are natural … so on those senses alone the row would be keep."
  - `method` says only that verdicts were transcribed "from the agents' report tables".
  - Flagged rows are never shown at the user's check: see design §2 l.85–88, and `validate_user_check` (l.894–895) accepts only C₆ rows and spares. So this reason is the record's only account of why 628 left C₆.
  - The decision itself (flag) is transcribed correctly.
- **Fix.** Either quote agent C's reason verbatim, or append "(agent C: the flag rests only on this slang sense; on the standard senses the row would be keep)". In either case, add one sentence to `method` saying that 628's reason condenses agent C's report (block C.2).

**3. Note: the user's check covers only the rows the AI check kept, and the addendum does not say what stays AI-only. The label "AI flags advisory" does not fit 106.**
- **Evidence.**
  - **What the user sees.** The user is shown the 36 frozen rows and the ordered spares (addendum l.43–44; design §2 l.85–88). All of them are rows the AI check kept.
  - **The flags are binding in 106.** The 44 AI flags are applied at the freeze (`freeze_order`, l.194–198) and are never shown to the user. In 102–105, by contrast, the user decided every row and the AI flags were advice; 103's record says "The ai_flag notes are an AI judgment, advisory only".
  - **The label says otherwise.** Every C₆ answer will still carry "C₆ checked by the user, AI flags advisory" (run.py l.511; design §2 l.89–90; addendum l.46).
  - **E₆ has no user check.**
    - Its 19 distance-2 forms are new strings. They run once in `explore`, and the lock records their predictions.
    - They have only agent A's gradability verdicts.
    - Revisions 1 and 2 said so ("no human check is made of E₆ (as of D in 102–103)"); revision 3 dropped that sentence.
    - The addendum's "The authorization's condition protects `confirm`, the only phase that spends C₆" (l.41–42) is the assistant's reading. It fits that precedent, but the addendum states it as fact.
  - **The first review's disposition 6(c)** says the user's check "confirms or overrules" the AI decisions. That holds only for the rows that reach C₆.
- **Fix.**
  - Add one sentence to the addendum: "The user's check covers the rows the AI check kept that reach C₆ (the 36 frozen rows and any spare used). The 44 rows the AI flagged are not shown and stay excluded. E₆'s distance-2 forms keep agent A's gradability check only, as D had no human check in 102–103."
  - Narrow disposition 6(c) the same way.
  - In the next design and runner revision (out of scope here), reword CHECKED["user"], for example: "C₆ checked by the user (from the rows an AI check kept)".

**4. Note: the first noted spare was never judged under the explicit distance-2 rule.**
- **Evidence.**
  - Two rows leave C₆: 628 (flagged by agent C) and 696 (revision 3's prefix-token rule). The clean spares 727 and 728 move in, so 729 is the only clean spare left.
  - The next spare is 637 ("Karin and Leif braised {cue} tender").
    - Only agent A judged it, and agent A's prompt had no resultative or depictive rule.
    - Its own note, "'tender' reads as braising's result", is exactly the concern that rule targets.
  - Two passages hold for the frozen 36 but not for this spare:
    - the addendum, l.27–28: "so that agent A's rows in C₆ were judged under the same rules as agent B's";
    - design §2, l.72–75.
  - If the user flags two or more frozen rows, 637 is drawn next.
- **Fix.** Nothing is needed for the freeze: every spare that is used needs the user's own decision (`final_c6`, l.917–918). When the spares are shown to the user, say that 637 had agent A's rules only. Optionally, note it in the addendum.

**5. Note: small wording and precision points.**
- (a) "Neither agent" (reports l.8; addendum l.32) now covers three agents. Use "No agent".
- (b) "agents B and C used no tool" (reports l.9) is not quite right. Each called SubagentHandback and nothing else: B three times, C once. Agent C itself wrote "ran no tools other than this hand-back". Use "no tool other than the hand-back".
- (c) The "session id" column holds agent ids. All three agents ran in session 1e9b7b17-f314-4497-8f93-aab17cd53f53, and their transcripts are subagents/agent-<id>.jsonl.
- (d) Agent B's end time is given as "20:29:13" (reports l.17).
  - Its last record is 20:29:12.876Z; its hand-back call was at 20:29:11.812Z.
  - Every other time in the table is truncated to the second, which would give 20:29:12.
- (e) "design revision 1" (reports l.9) is imprecise.
  - Agent A's first read (lines 25–62, at 19:45:07Z) was the uncommitted draft. It differs from d820782 (committed at 19:57:13Z) at lines 43–61, where the draft still said "The human linguistic check … with advisory AI flags".
  - Its second read (lines 50–70, at 19:57:39Z) equals d820782.
  - Neither read contains any result.
  - Use "a draft of design revision 1, then d820782".
- (f) Agent C's row in the table says "(agent A's two rows in C₆)" (reports l.18), but 628 is no longer in C₆. Use "the two rows of agent A's batch that the freeze would have taken", as the addendum and `checker` do.
- (g) Addendum l.21–23 presents a loose summary as "rules 1–5":
  - it leaves out agent A's rule 4 (names and the subject–verb combination) and rule 5 (the noun continuation is not obvious);
  - "either form unnatural" comes from the prompt's preamble, not from the numbered rules;
  - the reciprocal rule is part of rule 3, not a rule of its own.
  - Use "its prompt's rules 1–5 (block A.1), among them …".

**6. Out of scope (committed files).**
- (a) **The report heading.** In run.py l.1705, `render_result` hard-codes the heading "## Labels (design §6; C₆ checked by an AI agent only)". Whenever the user checks C₆, that contradicts CHECKED["user"] (l.511). The labels themselves get the right qualifier through `answer_of` (l.1394–1395 and l.1651). Fix the heading in the runner before `report`.
- (b) **Design §2, l.54–56 (the first review's finding 7).** It says "18 of their rows still fail them (most on 101's earlier-cue rule)".
  - Under the rules §2 lists, 19 rows of 655–730 fail, because 696 fails the prefix-token rule (l.63–64).
  - Only 9 of the 19 fail on the earlier-cue rule. Of the rest, 8 fail on an earlier candidate's adjective, 673 on 025's lists alone, and 696 on the prefix-token rule.
  - The freeze is unaffected.

## The C₆ the freeze would take (computed from `validate` and the record)

- **From `validate`:**
  - 65 of 130 rows are eligible, and all 65 are fresh.
  - 696 is newly ineligible: its prefix contains " arch", which revision 3's prefix-token rule excludes.
  - The check has 44 flags.
  - 49 rows are kept, eligible and fresh: 37 without a note and 12 with one.
- **C₆ = 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728.**
  - These are the first 36 of the 37 rows kept without a note, in number order. No row with a note is reached.
- **By agent:**
  - 630 is agent A's row, kept again by agent C.
  - The other 35 are agent B's: 12 from 655–688, 7 from 689–707 and 16 from 708–730.
- **Change from the first review's list:** 628 (agent C's flag) and 696 (the prefix-token rule) are out; 727 and 728 are in.
- **Spares, in frozen order (13):**
  - 729, the only clean spare;
  - then the rows with a note: 637, 665, 671, 681, 685, 689, 692, 694, 698, 720, 725, 730.
- **Eligible but flagged (16):** 628, 631, 634, 635, 650, 651, 668, 678, 680, 682, 690, 702, 706, 710, 714, 715.
- **Caveat:** `validate` does not run `check_frames`. If a sequence collides with a guarded set, the freeze refuses rather than substituting another row.

## Verification results

**(1) The first review's findings.**

| # | status |
|---|---|
| 1 | Fixed: the reports file's header (l.8–12), the addendum (l.32–35) and `method`. Design revision 3 §2 (l.75–77) is corrected too. |
| 2 | Fixed: the addendum (l.19–28) and `instructions` state what each agent was given; one summary is loose (5g). Agent C's check was made, is recorded verbatim (C.1, C.2) and is applied: 628 is flagged and C₆ changed accordingly. |
| 3 | Fixed in `method`. |
| 4 | Fixed in `method`. |
| 5 | Fixed: the ids, times, sha256 and the CANDIDATES sentence are in the reports file (residues 5c, 5d). |
| 6 | (a) fixed; (b) fixed; (c) not adopted, and its stated reason is imprecise (finding 3); (d) moot: revision 3 dropped the sensitivity analysis that a9b56d2 l.82–84 had. |
| 7 | Fixed in substance in revision 3 §2 (count residue, finding 6b). |

The first review is reproduced verbatim in the integrity-review file: it equals its hand-back up to the blank lines around it.

**(2) Rows.**
- **Matching.** 129 of 130 rows match the governing report on decision, reason and note under the stated mapping. Agent B's second report repeats round 1 exactly.
- **628 and 630.** 628 carries agent C's flag; 630 is kept by both A and C.
- **Comments on plain keeps** that are not carried: 606, 623, 626, 629, 630 and 636 (agent A), and 699 (agent B).
- **Texts.** All 130 texts equal CANDIDATES at c425dc7. The texts shown to agents B and C equal CANDIDATES, and the verb/adjective columns are consistent. There are no duplicate keys.
- **Counts** (flags / clean keeps / keeps with a note):
  - the record: 44 flags, 86 keeps, 22 of them with a note;
  - agent A: 28 / 17 / 9;
  - agent B: 8 / 20 / 6, then 4 / 11 / 4, then 3 / 17 / 3 by round;
  - agent C: 1 flag, 1 keep.
- **Gradability.**
  - The keys equal C₃'s 36 frames in C₃ order (confirmation-103.json). The adjectives and the verbs in brackets match.
  - The verdicts are 19 yes, 6 borderline and 11 no.
  - The reasons are verbatim except the disclosed split of the participle reason.
  - E₆ = 19 frames, and GATE_C3 (120, 130) are the first two C₃ frames outside E₆.

**(3) The reports file.**
- **Fidelity.** All 12 fenced blocks are byte-identical to the transcripts:
  - agent A: 3,509 / 9,173 / 476 / 1,145 characters;
  - agent B: 4,633 / 3,958 / 1,132 / 6,811 / 1,755 / 4,084;
  - agent C: 1,856 / 1,866.
- **Omitted content** is harness content only:
  - the system prompt and the tool list;
  - the memory index and the session context;
  - the attribution reminder;
  - the 419-character hand-back reminder.
- **Other checkers.** Since 19:00Z, A, B and C are the only subagents whose first prompt was a linguistic check.
- **Times** (UTC, first to last record):
  - A: 19:44:54.962–19:59:33.606, with the follow-up 20:24:30.678–20:24:57.065;
  - B: 20:05:42.785–20:29:12.876;
  - C: 20:54:01.663–20:56:24.410.
- **What the agents saw.**
  - Agent A made 8 Bash calls. It read candidates.json, the design draft and d820782, 102–105's human-linguistic-check.json and the authorization (unchanged since d820782). It also listed directories and ran one grep. No decimal figure appears in any of its tool outputs.
  - B and C used no tool besides the hand-back.
  - The memory index is identical in all three sessions (10,578 characters, same sha256) and contains no "106".
  - The session context holds only git status and commit subjects.
- **Input file.** candidates.json has sha256 c7ca645864cfcc6a8ba0f133fa4cc567af2663c236f978b40f9bb2f1ec0e4eef, and its content equals agent A's `cat` output. Its 54 rows equal CANDIDATES 601–654, and each text_d2 is the text with "{cue} very".

**(4) The addendum's facts.**
- **The user's messages** are verbatim from the main transcript:
  - "just start to do this:" with the paragraph, at 19:35:05Z;
  - "/goal work all night …", queued at 19:37:00Z and set at 19:42:16Z;
  - the user typed nothing after that.
- **The cited records** match: authorization l.20, answer sheet l.77, and B1 at design-reviews l.362 (accepted at l.552).
- **Revision 2's sensitivity analysis** is gone from revision 3.
- **The user's check gates only `lock` and `confirm`.** Only they read `user-check.json`; `freeze`, `reproduce` and `explore` do not depend on it.
- **No 106 phase has run:** outputs/experiment-106 is empty, and there is no results.json and no frames file. The self-test (20:38:18Z) checks write permissions only.

**(5) `validate`.** Exit 0: "candidates eligible 65/130, fresh 65; G7 48605 executed sequences; the check (NOT committed): 44 flags, 49 kept, eligible and fresh (37 without a note); E₆ 19 frames (rejected none)".

## Disposition (before the record's commit)

| finding | disposition |
|---|---|
| 1 | Fixed: the record's `deviation` field now says that the freeze's check is an AI check and that the user's own check of the frozen C₆ comes before the lock. |
| 2 | Fixed: row 628's reason quotes agent C verbatim with its caveat; `method` says so. |
| 3 | Fixed: the addendum's "What stays AI-only" paragraph; the qualifier now reads "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)" (design revision 4, the runner). Disposition 6(c) of the first review holds only for the rows that reach C₆, as this paragraph says. |
| 4 | Fixed: the addendum and design §2 say that spare 637 was judged under agent A's rules only and that its note names a resultative reading; the user is shown it with its note. |
| 5 | Fixed: (a) "No agent"; (b) "no tool other than the hand-back"; (c) the column names agent ids and the session; (d) 20:29:12; (e) "a draft of design revision 1 and then d820782"; (f) agent C's row; (g) the addendum's summary of agent A's rules. |
| 6 | (a) Fixed in the runner (the report's heading). (b) Fixed in design revision 4 (19 rows, by rule). |

## After the re-check

The final AI check before the model phases (recorded verbatim in
`docs/superpowers/specs/2026-10-22-experiment-106-implementation-reviews.md`) verified the revised record and the evidence
files (all 12 report blocks byte-identical to the transcripts; all 130 rows matching the governing reports). Its NOTE 6(b)
led to one last change before the commit: the record's `deviation` field now names the user's explicit waiver beside the
user's check.
