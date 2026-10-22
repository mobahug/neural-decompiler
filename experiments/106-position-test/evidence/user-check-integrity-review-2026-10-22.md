# Experiment 106: the AI integrity review of the user's check of C₆ (verbatim)

An AI review (a Claude subagent), not human validation. It reviewed `user-check.json` as first built and then re-checked the
amended record. Both reports follow unchanged (only the harness's two-space indentation is removed), each after a line of the
assistant's naming it; the assistant's dispositions follow them. The reports give no exploration result; the reviewer's scope
note says it saw one qualifier word while masking.

---

**The review** (report received 2026-10-22 08:59 EEST):

# AI integrity review: `experiments/106-position-test/user-check.json` (uncommitted)

This review is by an independent Claude agent. It is an AI review, not human validation. It was done on 2026-10-22, on branch c004-exp102-design at HEAD 05c2a50. The version reviewed is 13,010 bytes, sha256 `b984a991d20c630d015748c8960355585a1c293fc5817935166c0e9fb9f90354`.

**Verdict: PASS WITH NOTES.**
- The record quotes accurately and passes the runner's schema check.
- `exploration_results_shown: false` is supported.
- The user's check can be recorded as "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)", with the deviation disclosed. The user need not be re-asked.
- Before commit, the `deviation` text should be corrected (finding 5, SHOULD-FIX). Everything else is a note.

**Scope and exposure.**
- Everything was read-only. No repository file changed (git status and a snapshot of bytecode file times are unchanged). No phase ran and no model was loaded. Scripts were written only to the session scratchpad.
- I imported run.py with `-I -B` only to call `Runner.validate_user_check` and `Runner().final_c6(frames, require_committed=False)`.
- In the transcript, I read only lines 20166, 20353, 20367, 20368 and 20369 in full.
- I read the assistant text blocks from line 20000 on (about 22:57Z, after the freeze commit and before explore started at 23:14:57Z), with digits shown as # and label names masked.
- For all other lines I read only:
  - metadata (type, time, tool name, description);
  - the leading tag or first words of queue and harness lines;
  - masked context windows around label-name hits in two tool inputs from before the answer (lines 20109 and 20161).
- I read no other tool output. I did not open exploration-106.json, outputs/ or any scratchpad summary.
- Disclosure: in the masked window of line 20161, one outcome word (a qualifier) was not masked, so I saw part of one exploration result. It is not repeated here and bears on no finding. The row judgments in finding 5 are linguistic and rest on the committed AI-check records.

## Findings

**1. Schema: OK.**
- `validate_user_check` accepts the record: 36 decisions, not a waiver.
- `final_c6(frames, require_committed=False)` returns exactly the 36 frozen C₆ numbers, with the qualifier "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)".
- The field types match design §2 (spec lines 101–105):
  - `experiment` is "106" and `kind` is "user check of C6".
  - `checker` is a non-empty string.
  - `date` is "2026-10-22", the local date of the answer.
  - `instructions` is a non-empty string.
  - `exploration_results_shown` is boolean `false`.
  - `answer` is "Keep all 36".
  - `waiver` is null, which the runner reads as no waiver.
- The `decisions` keys are exactly frames-106.json's `c6` numbers, in frozen order. No spare is decided, and none is needed.
- Each entry is exactly {decision "keep", text}.
- Each `text` equals run.py's `ROWS[n]` and frames-106.json's `c6[n].d1.text_template`. Each `d2` template is the `d1` template with "very" inserted.
- The file is valid UTF-8 JSON with 1-space indent and a trailing newline. It has no `content_sha256` field, so the runner's digest check does not apply.

**2. `instructions`: OK.**
- It equals lines 8–17 of the material file with the "> " prefixes stripped and the lines joined by "\n": 1,175 characters, the same "…" and "₆", and no trailing spaces.
- The working copy of the material is byte-identical to `git show 4704bfb:<path>`, and no later commit touches it.

**3. Quotations, hash and commit: OK.** All comparisons are exact string equality.
- Line 20166 (2026-10-21T23:45:30.004Z) is a SendUserFile call that sends exactly the material's path. Its caption equals the quotation in `sent_to_user`.
- Line 20353 is "so whatsup ?" at 2026-10-22T04:15:35.584Z.
- Line 20367 is one text block. It equals `chat_message.text` and is timed 04:16:18.693Z.
- Line 20368's AskUserQuestion input equals `question_form.input`, key order included, and is timed 04:16:22.063Z.
- Line 20369's tool_result text equals `answer_received.tool_result` and is timed 05:33:50.785Z.
  - Its `tool_use_id` is that of line 20368.
  - `toolUseResult.answers` gives "Keep all 36" and "No", with no notes or annotations.
  - `answer`, `blindness.question` and `blindness.answer` match.
- The EEST conversions are correct.
- The material's sha256, 92b8c196…3d71, matches both the working copy and the 4704bfb blob.
- Commit times:
  - freeze 4704bfb at 01:55:51 EEST;
  - reproduce aaf5087 at 02:14:49 EEST;
  - explore 05c2a50 at 02:45:13 EEST.
- The sheet was sent 17 s after the explore commit.
- "before reproduce and explore ran" is consistent with the file times (reproduction.json 01:57, exploration-106.json 02:33) and with the explore launch at line 20050 (02:14:57 EEST).
- Also verified:
  - The chat's 36 sentences equal the frozen `d2` templates with "two", in frozen order.
  - "729 first (clean), then rows the AI marked borderline" matches the frozen spares: 729 has no note, and the other 12 have notes.
  - The only message typed by the user between the sheet and the answer is line 20353. The other user-role lines in that span are harness items: agent reports, task notifications, goal check-ins and Stop-hook feedback.

**4. `exploration_results_shown: false`: OK. `blindness.note`: NOTE (incomplete).**

The evidence supports `false`:
- None of the 24 assistant text blocks from line 20000 through the chat message (line 20367) gives a label, qualifier, recovery, attention value or per-frame outcome.
- Nor does the push notification at line 20288 (which line 20293 says was not delivered to the phone), the caption of the sent file, or the session title.
- After the exploration, the assistant's messages state only process facts:
  - line 20108: no stops, no identity failures, and the distance-1 runs equal 103's archive;
  - line 20172: the phase ran once with no incidents;
  - line 20226: the lock's dry check re-derived the exploration exactly and nothing stops the lock. It also gave the confirmation's run counts, which design §7 fixes at 792 / 1,440 / 1,440, so they carry no exploration information. The same message warned the user that "Some tool outputs higher up in this session show the exploration's results" and advised answering from the sheet;
  - line 20253: the numbers were not printed.
- The user answered "No" (line 20369).

The note is incomplete in three ways:
- It names tool *outputs* only, but tool *inputs* also carry results. Line 20161 (02:45:26 EEST, Bash "Record overnight status and next steps in memory") writes the exploration's labels, a qualifier, recovery medians and attention values into the assistant's memory file for 106, which sits outside the repository. I checked this with digits and labels masked.
- By their descriptions, lines 20086 and 20094 (02:33–02:34 EEST) read the explore log and summarized its key results. So results were already in collapsed tool calls before the sheet was sent. Further tool calls that handle the results (20185, 20218, 20239, by their descriptions) sit between the sheet and the question.
- The list after "reported only" leaves out "no identity failures" and "nothing stops the lock".

Fix: replace the note with:

> "No assistant message, push notification, file caption or session title showed an exploration result.
>
> After the exploration, the assistant's messages reported only that it ran once with no incidents, no stops and no identity failures; that its distance-1 runs equal 103's archive; and that the lock's dry check re-derived the exploration exactly, with nothing stopping the lock. The confirmation run counts it gave are fixed by the design.
>
> Tool calls in this session (inputs and outputs, shown collapsed in the app) contain exploration results from about 02:33 EEST on, that is, before the material was sent. One of them, the memory update at 02:45:26 EEST, also wrote the results into the assistant's memory file for 106, outside the repository; that file was not shown to the user.
>
> At 02:47 EEST (line 20226) the assistant told the user that tool outputs higher up show the results, and asked them to answer from the sheet. The user answered that they had not seen any. `exploration_results_shown` is false on that basis."

**5. `deviation`: SHOULD-FIX (incomplete and partly mis-characterized). The check can still be recorded with the deviation disclosed, and no re-ask is required.**

I compared material lines 8–17 against transcript lines 20367 and 20368.

(a) The deviation states these correctly:
- rule 1 (equivalent wording);
- the quotes of rules 3, 4 and 5;
- that only distance 2 was listed, without the AI verdicts, the spares or E₆;
- that the question was shortened and a fourth option, "Show results first", was added.

(b) The deviation leaves out:
- The committed sentence "the model must predict a plural noun after "two", a singular noun after "one"", which is in neither the chat nor the form. Rule 3's "so the next word need not be a noun" was also dropped, so the restatement never states that the next word must be a noun.
- The invitation to give a view of E₆.
- Option descriptions that the committed question does not have:
  - on "Keep all 36": "No flags. C₆ is the 36 frozen rows; lock and confirm run next (~30 min).";
  - on "Flag some": the example "(e.g. '713 rule 5')", which names a frozen row together with a rule.
- The added second question, on blindness.
- The chat's preface ("results are sealed", "Confirmation takes about 30 minutes after your answer").

(c) Rule 3 is mis-characterized. Its restatement drops "depictive" and the next-word criterion, so it is also narrower. The deviation calls only rules 4 and 5 narrower ("Under the narrower wording of rules 4 and 5 …").

(d) The practical effect of rule 4's narrowing is overstated; this is harmless.
- Every subject is a pair of personal names, so "one another" can only denote two people.
- "with a person as object" therefore picks out the same readings as "as an animate object".
- The narrower wording could miss only a reciprocal used of animals alone. 103's AI advisory cited "the puppies climbed one another" as borderline. None of the 33 distinct verbs in the 36 rows has such a use.

(e) "applied the committed rules" is loose. The agents applied rules that contain the committed wording:
- Agent C (block C.1, row 630) used near-verbatim rules. Its rule 5 adds "or the adjective most naturally describes people", and it adds "in doubt flag".
- Agent B (block B.1, the other 35 rows) used:
  - rule 3: "resultative or colour-compound";
  - rule 4: "with an animate object";
  - rule 5: "a plural (inanimate) object … or the adjective most naturally describes people".
  Its round 3 added an explicit resultative-or-depictive rule. Under that rule it re-checked rows 655–707, and no verdict changed.
- linguistic-check.json (commit 1d250f4) shows all 36 rows kept, with empty reason and note.

**Is the check fit to record?** The narrower wording can only turn a would-be flag into a keep. Rule by rule:
- **Rule 3:** no plausible case. All 36 adjectives describe properties and have no established depictive or adverbial use of the "bought one cheap" / "ironed one wet" kind. Agent B flagged row 659 on exactly that ground, and 659 is not in C₆.
- **Rule 4:** none (see d).
- **Rule 5:** the narrower wording misses only a verb that invites a plural animate object after "two". The rows with weak secondary animate readings are:
  - 707 "cataloged two very peculiar ___" (species, insects), the strongest case;
  - more weakly 722 "exhibited … bizarre", 670 "displayed … impressive" and 703 "exhibited … decorative" (show animals);
  - very weakly 697 "purchased … sensible" and 711 "imported … inexpensive" (livestock).
  In none of these does the verb invite the animate reading over the inanimate one. Agent B, whose rule 5 names inanimate objects, kept each of them without a note.
- **The missing task sentence:** low risk. The "___" slot and rule 5's "plural object after 'two'" both signal a noun slot, and the user did the human checks of 102–105 on this same sentence template.
- **The omitted AI verdicts, spares and E₆:** these cannot affect a keep-all answer. All 36 verdicts were "keep" with no notes, spares matter only after a flag, and E₆ changes nothing.

A re-ask with the committed wording is therefore not required; after "Keep all 36" it would also be anchored on that answer. If the user wants literal conformity anyway, a neutral re-ask is optional. It must quote the committed question verbatim and name no row.

Fix: replace the deviation from "The restatement differs" to the end with:

> "The user answered the restatement in the chat message (07:16 EEST) and the question form, both quoted verbatim in `how_asked`. The restatement differs from the committed wording:
>
> - It omits the sentence 'the model must predict a plural noun after "two", a singular noun after "one"'.
> - Rule 1 says '(with "one" or "two")' for 'with either cue'; this is the same rule.
> - Rule 3 says 'the frame suggests a result reading' where the committed rule says 'the frame invites a resultative or depictive reading (...), so the next word need not be a noun'. This is narrower: it has no depictive reading and no next-word criterion.
> - Rule 4 says 'with a person as object' where the committed rule says 'as an animate object (103's strict rule ...)'. This is narrower in wording, although in these frames 'one another' can only denote the two named people.
> - Rule 5 says 'anything other than a plural object' where the committed rule says 'a reading other than a plural inanimate object'. This is narrower: a plural animate object is not flagged.
> - The chat listed the 36 rows at distance 2 with 'two' only (distance 1 described as 'the same without "very"'). It gave no AI verdicts, spares or E6 sentences, and did not invite a view of E6; it pointed to the sheet sent earlier.
> - The question form shortened the question and added a fourth option, 'Show results first'. It added option descriptions that the committed question lacks: on 'Keep all 36', 'lock and confirm run next (~30 min)'; on 'Flag some', the example '713 rule 5', which names a frozen row. It also added a second question, on blindness.
>
> Under the narrower wording of rules 3, 4 and 5, a row could be kept that the committed wording would flag. This record's AI integrity review found no such row plausible under rules 3 and 4. Under rule 5 it found only weak secondary animate readings (707 most), all in rows the AI check kept without a note under a rule 5 that names inanimate objects. The user's answer is recorded as given.
>
> The AI check, which kept all 36 rows without a note, applied rules that contain the committed wording: agent C's near-verbatim rules for row 630, agent A's row; and agent B's rules 1–6, with round 3's explicit resultative-or-depictive rule, for the other 35."

**6. Other observations: NOTE.**

(a) `instructions` holds the planned wording, not the wording the user answered. Design §2 defines `instructions` as "the question, verbatim". The deviation discloses this, but a reader of `instructions` alone would be misled.
- Fix: add an `instructions_as_asked` field holding the chat's "The check" section and the form's first question, verbatim.
- Or open the deviation with the first sentence of the fix in finding 5.

(b) `read_by_user` says "the user was asleep when it was sent". That is an inference stated as fact.
- Fix: write "the user had said they were going to sleep; their next message came at 07:15 EEST".

(c) The 36 `keep` entries are expanded from a single option selection. There are no separate per-row decisions or notes, and the answer came 77 minutes after the question.
- Fix: add one sentence (for example a `decisions_note` field) saying that the per-row entries apply the single answer "Keep all 36" to each frozen row.

After these edits, re-run `validate_user_check` and `final_c6(frames, require_committed=False)`. In the commit message, say that `deviation`, `blindness.note` and any added note fields were amended following this review. The fields the runner validates do not change.

---

**The re-check of the amended record** (report received 2026-10-22 09:03 EEST):

## Re-check of the amended `user-check.json` (AI review, not human validation)

The amended file is 2f0fdc01ff6d6acb4725201b69ab3bc4811b59a37cdaebe02cbbd4b11f5ce6ae; the version I reviewed was b984a991…0354.

**Verdict: PASS WITH NOTES.** The amendments are accurate. One optional item remains (note 1).

I worked read-only under the same exposure rules as before. I compared the new text only against transcript lines 20367 and 20368, the metadata of other lines, and the repository files. The repository is unchanged: only the untracked record shows in git status, and no bytecode files changed.

**What I verified:**
- **Validated fields unchanged.** `experiment`, `kind`, `checker`, `date`, `instructions`, `exploration_results_shown`, `answer`, `waiver` and `decisions` are equal to the reviewed version. All of `how_asked` is unchanged except `material.read_by_user`. `final_c6(frames, require_committed=False)` still returns the 36 frozen rows with the user qualifier.
- **`instructions_as_asked`.** `chat_message_check_section` is exactly the text of line 20367 from "**The check.**" to its end. `question_form_first_question` has exactly the `question` and `options` of line 20368's first question; it leaves out `header` and `multiSelect`.
- **`deviation`.**
  - Every quoted fragment occurs verbatim in its source: the chat or form for the as-asked wording, and the 4704bfb material for the committed wording.
  - "07:16 EEST" is correct.
  - "rules 1-6 (block B.1)" and "(block C.1)" match the reports file; B.1's rule 6 is the names note.
  - The paragraph summarizing this review matches my findings.
- **`blindness.note`.** It matches my suggested text, plus subagent reports as a channel. Lines 20131 and 20134 are an agent-message enqueue and a meta line at 02:44:55 EEST, which fits a hand-back. I did not read their content, by rule. The addition widens what is disclosed, so it cannot understate exposure. Dropping "shown collapsed in the app" is fine.
- **`decisions_note`.** It is accurate: 07:16:22 to 08:33:50 EEST is 77 minutes, and line 20369 carries no notes or annotations.
- **`read_by_user`.** It is accurate. The goal message is line 17466 (2026-10-21T19:42:16Z), sent as a command; its prefix matches the committed deviation record. After it, the only user-typed message before the question is line 20353 ("so whatsup ?", 07:15 EEST). Line 17569 is a harness compaction summary.

**Notes:**
1. **(Optional; my omission.)** The text I suggested for `deviation` left out the chat's preface: the results "are sealed until you check the sentences, so your check stays blind" and "Confirmation takes about 30 minutes after your answer". It is quoted verbatim in `how_asked.chat_message`, and the "sealed" point is corrected in `blindness.note`. For completeness, the preface could be added as one more item in the deviation's list.
2. **(Wording nit.)** `instructions_as_asked.note` says "verbatim substrings of `how_asked`". The form part is a verbatim sub-object (question and options), not a substring. "verbatim parts of `how_asked`" would be exact.

---

## Dispositions (by the assistant)

| finding | severity | disposition |
|---|---|---|
| 1. Schema | OK | none needed |
| 2. `instructions` | OK | none needed |
| 3. Quotations, hash and commit | OK | none needed |
| 4. `exploration_results_shown: false`; `blindness.note` | OK; NOTE (incomplete) | applied: the note is the review's text, with one change: "Tool calls (inputs and outputs) and subagent reports in this session contain exploration results from about 02:33 EEST on" (the exploration integrity review's hand-back at 02:44:55 EEST also carries results); "shown collapsed in the app" is dropped, since the assistant cannot verify how the app shows hand-backs |
| 5. `deviation` | SHOULD-FIX | applied: the deviation keeps its first sentence, merged with the review's opening, then the review's list and paragraphs; the agents' rule blocks are named (agent C's block C.1, agent B's rules 1-6 of block B.1) |
| 6a. `instructions` holds the planned wording | NOTE | applied: new field `instructions_as_asked` (the chat message from "**The check.**" to its end and the form's first question with its options, verbatim) |
| 6b. `read_by_user` states an inference as fact | NOTE | applied: reworded ("the user had said they were going to sleep ...; their next message came at 07:15 EEST") |
| 6c. 36 entries from a single selection | NOTE | applied: new field `decisions_note` |
| Scope: the reviewer saw one qualifier word unmasked | disclosure | recorded; the reviewer is not the checker, and the record's fields the runner validates did not change |

The fields the runner validates (`experiment`, `kind`, `checker`, `date`, `instructions`, `exploration_results_shown`, `answer`,
`waiver`, `decisions`) are byte-identical before and after the amendments; `final_c6` returns the 36 frozen rows with the
qualifier "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)" for both versions.

After the re-check, both of its notes were applied: note 1 adds the chat's preface as one more item in the deviation's list
(both quotations checked against the chat message), and note 2 changes "verbatim substrings of `how_asked`" to "verbatim parts
of `how_asked`". The fields the runner validates did not change. The committed record's sha256 is
`0b34de95fc6691e3198a616799febbaabebcc6655d461629439b541a7a05df59` (the review saw `b984a991…0354`, the re-check
`2f0fdc01…e6ae`).
