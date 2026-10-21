# Review of research/paper-ii/ai-use-audit-2026-10-21.md (revision 1, uncommitted; HEAD = b7a5ebc)

The independent read-only review of the [audit](ai-use-audit-2026-10-21.md)'s revision 1, kept as returned. It is an
AI review (Claude), run as a subagent of the same Claude Code session, so its independence is limited, as it says. Its
line numbers refer to revision 1. What was done about each finding is in the audit's *Review* section.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** This reviews revision 1 of `research/paper-ii/ai-use-audit-2026-10-21.md` (uncommitted, 519 lines; the line numbers below are the audit's own) against the repository at `b7a5ebc`. The first paper's audit and its review served as the model. What I did:
- Recomputed the commit census with `git log a87e284~1..b7a5ebc`, `git log --all` and every ref.
- Opened every citation: 158 path@commit references and 11 commit-message citations.
- Recounted the sixteen recorded answers and the four human-check files with a scratch script.
- Verified each exception in §6 item 6, then searched 101–105 and paper II for others, using commit order, review files and commit messages.
- Ran the project checker.

Every git call used `--no-optional-locks`. No model was loaded, nothing was written in the repository (scratch files only), and nothing under `outputs/` and no session transcript was read. Independence is limited: this review also ran as a subagent of the same Claude Code session, whose scratchpad the records name for 101's launchers and for the audit's drafter.

## Verdict: FAIL

The census, the counts and the citations hold:
- 132 commits; 130 carry the Claude trailer, and the two the records give to the user carry none.
- Sixteen recorded answers, twelve of them marked *(Recommended)*.
- The four human-check tallies.
- The checker passes, and every cited line says what the audit says, apart from the notes below.

Most of §6's verdicts are right. But §8's replacement text claims a check and several acts that the record does not show:
- **B1:** it says Claude agents reviewed the designs and implementations "before their commits", and it covers its exceptions with an Appendix B whose source list (§6 item 6) is incomplete.
- **B2:** it says the authors authorized all of 101's phases, that no check of 101's frames "was made", and that the authors always chose a recommended option.

The SHOULDs concern evidence the audit missed or narrowed, and the alignment of brackets and questions. The evidence is 103's fixes, committed and used before review; the quoted form of the user's priority; the "do it!" given to "Approve 102 revision 4"; the "delegation" being the assistant's reading of "do your thing"; the first audit's answer; and the reviewer-set readiness questions.

## BLOCKER

**B1. §8, lines 439–441 (statement) and 468–470 (method text): review "before their commits" is claimed for records that the record shows reviewed after commit, or never.**
- **The audit says:** "Separate read-only Claude agents, launched by the operating session, reviewed the designs, the implementations and the experiments' records before their commits; … Appendix B lists the records committed before their review." The method text says the same of "each design and implementation and each experiment's records".
- **The record shows designs and implementations committed first and reviewed afterwards, as the normal flow:**
  - The message of `2e1a9bb` (103's design, revision 1) ends "Proposed; AI review next."
  - 103 design@b7a5ebc:4, 8: revision 1 (`2e1a9bb`) and "Revision 3's implementation (`50a5294`)" each "had an independent AI … review". The implementation review was committed in `5eefadf` the next day.
  - 104 design@b7a5ebc:4, 8 (`eb7d30c`, `a8a0944`) and 105 design@b7a5ebc:14–17 (`151a7a2`, `43643eb`) show the same.
  - 102 plan@b7a5ebc:9, 15–18: plan revision 1 (`b5bea0a`, "(draft, under review)"), and the implementation through `208f59f`, reviewed in `f6cfcf8`.
  - 101: `af06afb`, `439ac3c` and `aec5311`, then "fix: experiment 101 implementation review (READY WITH CHANGES)" (message of `4795f19`).
- **The record shows some records never reviewed as a whole, or not separately:**
  - "Revisions 4 and 5 have not been re-reviewed as a whole." (102 design@b7a5ebc:14).
  - 102's launcher, against its own plan's rule "each reviewed before its phase" (102 plan@b7a5ebc:958).
- **The record shows one experiment record with no review at all:** 102's human check, `30856c4` (the audit's own line 313). Neither "the operating session reviewed three records" nor "committed before their review" covers it.
- **The Appendix B on which the clause relies would be incomplete** as item 6 now stands (S1).
- **Fix (statement):** "Separate read-only Claude agents, briefed and launched by the operating session, reviewed the designs and the implementations revision by revision (usually after each revision was committed) and each experiment's phase records before their commits. Appendix B lists the exceptions: the operating session reviewed three records of Experiment 102 itself; Experiment 102's human linguistic check and its guarded launcher had no separate review, and revisions 4 and 5 of its design were not re-reviewed as a whole; and some code fixes and records were committed, or used by a phase, before their review."
- **Fix (method text):** the same, keeping "the operating session reviewed Experiment 102's freeze, contract and calibration records itself". Then complete item 6 and the Appendix B list (S1).

**B2. §8, lines 449, 452, 457 and 460–461: the authors' part and the 101 variants state acts and facts the record does not show. The same overstatement is at §2 lines 69–70, §5 line 273 and item 18 (line 378).**
- **(a) "authorized its phases."** This is in variants A and B. The same overstatement appears as "101's phase authorizations are the user's" (lines 69–70, 378) and "on the user's authorizations" (line 273).
  - The record shows the user authorizing stage 1, "run it after the re-check" (101 stage1-2026-10-14/README.md@b7a5ebc:3–5).
  - It shows the user authorizing confirm, "authorize confirm" (confirm-2026-10-14/README.md@b7a5ebc:3–4).
  - The closure says the user "authorized stage 1 and confirm" (closure-2026-10-14.md@b7a5ebc:4–5).
  - The freeze, calibration and lock runs name no authorizer (101 README@b7a5ebc:48–66; messages of `a857f9a`, `d502777`, `3621eec`, `249d8ce`).
  - The lock's record is headed "Why the lock ran before the user's decision." (lock-2026-10-14/README.md@b7a5ebc:20).
  - **Fix:** in variants A and B, write "authorized its stage 1 and its single confirmation run". At lines 69–70, write "and so are 101's stage-1 and confirmation authorizations and its lock and stage-1 commits; no record names who authorized its freeze, calibration and lock runs". Change line 273 and item 18 the same way. Add the point to §7 and as a question (S6).
- **(b) "no such check was made of Experiment 101's frames"** (line 452). The record, and the audit's own line 260, say only that none is recorded (draft-v2@3863fa9:53). **Fix:** "no human linguistic check of Experiment 101's frames is recorded".
- **(c) "They chose among the options Claude offered, in every recorded case the one it marked as recommended"** (line 449).
  - By the audit's own count (lines 236–239), 4 of the 16 chosen options carry no mark: 102 authorization@b7a5ebc:12; 103 human-linguistic-check.json@b7a5ebc:7, answers 1–2; and 104 authorization@b7a5ebc:42.
  - Ten answers have no recorded alternatives.
  - The draft's own wording, which item 10 finds supported, is exact.
  - **Fix:** "They chose among the options Claude offered; in every recorded case in which Claude marked an option as recommended, they chose it". Bracket this to question 6.

## SHOULD

**S1. §6 item 6 (lines 304–324) misses records that the record shows committed before review, or never reviewed. §8 depends on this list ("Appendix B lists …"; "What follows", step 3).**
- **103's V-fixes, `4177a69`.**
  - The commit changed `run.py` and `read_chain.py` and was committed at 18:34:24.
  - The freeze ran at `48c9593` about four seconds later (sentinel `freeze-48c959341229`; run record 15:34:28Z).
  - Only the freeze's integrity review then read "the diffs `9c18253..4177a69` (the V-fixes)" (103 freeze-2026-10-18/integrity-review.md@b7a5ebc:11, 62–67).
  - This has the same form as 104's recorded lapse (104 final-report@b7a5ebc:256–257). Yet 103's final report says each record was reviewed before its commit and records "No deviation" (103 final-report-2026-10-18.md@b7a5ebc:151, 154).
- **Paper records.**
  - Draft v1 with Figures 1–4 and their scripts: "v1 still awaits its own AI review." (message of `83606bc`). It was reviewed in `b09e841`.
  - `3863fa9`: "(before its AI review)".
  - The literature-search protocol, `418f676`, has no recorded review. Its header (protocol@b7a5ebc:3–8) plans a verification of the search, not of the protocol, and reviews.md@b7a5ebc:455 only notes the commit.
- **Records with no recorded review of their own.** These bear on the draft's "every committed record", not on phase records.
  - 101's closure (`a9b6b33`). The confirmation review asked for additions to it (confirmation-review-2026-10-14/REVIEW.md@b7a5ebc:305, 324), but no review of the closure itself is recorded.
  - 102's final report. 102's confirm review covers only `confirm-result.json` and `report.md` (confirm-2026-10-17/integrity-review.md@b7a5ebc:1, 11).
  - 102's two exploratory notes (messages of `fb2d02e`, `fc7acf9`).
  - 101's critical assessment, "an analysis, not a review" (exp101-critical-assessment@b7a5ebc:3–4); its post-hoc checks; and the 102 surveys, "not reviews" (exp102-surveys/README.md@b7a5ebc:5). All are in `b821773`.
- **The launcher item.**
  - Add the plan's own rule (102 plan@b7a5ebc:958).
  - Add that the three launcher fixes (`b002ba8`, `50ff09c`, `f96d969`) had only the operator's checks (102 freeze-2026-10-17/REVIEW.md@b7a5ebc:16–22; contract-2026-10-17/README.md@b7a5ebc:3–10).
- **Fix.**
  - Add all of these to item 6, grouped as phase records and their code, design and implementation revisions (B1), paper records, and unreviewed analyses.
  - In "What follows", step 3, add 103 to Appendix B as a process lapse. Its "No deviation from the design" can stay.

**S2. §4, lines 184–187, and item 7 (lines 325–329) say the priority is "recorded in the assistant's words". Revision 1 of 102's design quotes part of it as the user's.**
- **The record:** docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@1cf99b4:32–34 reads: "**The user's priority** (2026-10-14): "prioritize proving that our decompilation method generalizes, rather than continually improving the explanation of one grammatical behavior"; compare against simple baselines; make the method for finding the circuit explicit; assess individual predictions, not only aggregates."
- Revision 2 (`…@53b1458:31–33`) replaced the quotation with the paraphrase that revision 5 keeps.
- The first AI design review adds "The user asked for specificity controls." (2026-10-15-experiment-102-design-reviews.md@b7a5ebc:125; also :54).
- **Fix for §4:** state that revision 1 records the first part in quotation marks (`…@1cf99b4:32–33`) and the other three parts unquoted; that from revision 2 on the record is a paraphrase (`@b7a5ebc:39–41`); and add the review's line.
- **Fix for item 7:** "the record quotes the generalization part as the user's; the other parts are the assistant's account".
- **Fix for question 4:** ask whether the quoted words are the author's, whether the other three parts and the specificity controls were the author's, and whether any of them drew on the AI memo, assessment or surveys.

**S3. Item 17 (lines 374–375) and line 448: "No record shows the author approving a design of 102–105 as a whole: 102's *do it!* covered planning and implementation."**
- **The record:** "the user answered "do it!" to the operator's recommendation "Approve 102 revision 4 and authorize only planning and implementation now". The operator reads this as authorizing phase 2 … and nothing else" (102 plan@b7a5ebc:43–45). It adds that §14 is "not decided by the user" (line 46).
- The narrowing is the operator's reading. The answered text begins with an approval. §4 (lines 188–192) states this correctly; item 17 turns the reading into fact.
- **Fix for item 17:** "The only recorded answer to a recommendation to approve a design is 102's: "do it!" to "Approve 102 revision 4 and authorize only planning and implementation now", which the operator read as authorizing planning and implementation only, with §14 undecided (plan:43–47). No record shows an approval of 103's, 104's or 105's design."
- **Fix for question 5:** quote the recommendation, and ask whether "do it!" approved revision 4 and its §14. The bracket at line 448 depends on that answer.

**S4. The "delegation" is the assistant's reading of the session goal. This affects §5 line 269 ("delegated by the author"), item 11 (lines 347–352) and lines 432–433 ("the design choices that the authors delegated to it").**
- **The record:**
  - "Defaults taken under the user's delegation ("do your thing")" and "The user did not answer these individually; the assistant takes the plan's written defaults" (102 authorization@b7a5ebc:37–40). These cover "design §14 decisions D1–D13" (line 46), MD-1's rules among them (102 design@b7a5ebc:575–576).
  - "These are design choices made under "do your thing"" (103 design@b7a5ebc:423). They include MD-2's rules and the confirmation criteria (lines 424–426).
  - The goal itself is "do your thing and keep research ongoing until we get a breakthrough and answer to our question" (102 authorization@b7a5ebc:8–9).
- **Fix for item 11:** say this.
- **Fix for the statement:** "and it made the design choices that the designs and authorizations list as taken under the authors' general instruction to continue the research, which the authors did not decide individually [question 14]".
- **New question:** whether "do your thing" was meant to leave to the assistant the choices those lists name: 102's D1–D13 and operator defaults, 103 §10, 104 §11 and 105 §13, including MD-1's and MD-2's thresholds and the confirmation criteria. Also ask whether the author read those lists.

**S5. §2, lines 99–102, narrows the first audit's answer, and §5 line 267 leaves out the reviewer's part in 101's origin.**
- **The answer.**
  - The record is "On 2026-10-01 the author answered §4's questions. - **The project's reviewer** is ChatGPT." (first audit@b7a5ebc:279–280). It is in the present tense and names no period, so "the reviewer of the first project period" narrows it.
  - It was recorded in `4493745` (2026-10-01 14:12 +0300). That is the day 101's design had its three reviews (2026-10-01-experiment-101-design-reviews.md@b7a5ebc:3–4) and was committed as "A proposal for the reviewer's decision" (message of `a87e284`).
  - 101's records use *the reviewer* as the first period's records did (101 design@b7a5ebc:3, 423, 505; message of `516df20`).
- **101's origin.** The paper-readiness assessment from which 101's test comes answers "four questions the project's reviewer set" (research/synthesis/paper-readiness-2026-09-28.md@b7a5ebc:6). The fourth asks whether missing causal evidence justifies a new sequence (line 10), and the test is part of its answer (lines 333–349). The first audit already records this (first audit@b7a5ebc:91).
- **Fix:**
  - Quote the answer as given, with its date relative to 101's design.
  - Add the reviewer-set questions to §5 row 1 and to §7.
  - Question 1: does the answer of 2026-10-01 cover 101's reviewer decisions?
  - Question 3: who set the assessment's fourth question and chose its test as 101?
  - Keep the variants open, since the record still names no reviewer.

**S6. §8's brackets and §9's questions do not line up.**
- Line 426 says the brackets wait for §9. But "[, and on a targeted search that Claude performed and an AI pass checked]" (lines 437–438) waits for the search, not for an answer.
- Some sentences depend on answers but are not bracketed:
  - line 449 (question 6);
  - line 453, "Claude committed the records reserved for the authors in 102–105, on their authorization" (question 9, last part);
  - the variants' "committed its preregistration lock and prediction table" (question 9, first part);
  - lines 432–433 (S4).
- Questions are missing:
  - who authorized 101's freeze, calibration and lock runs (B2a);
  - the "do your thing" delegation (S4);
  - whether any person checked 101's frames (B2b). The AI-written candidate list was revised after AI review flags (101 design@b7a5ebc:500–501).
- Questions 1, 3, 4 and 5 need the additions in S2, S3 and S5.
- **Fix:** bracket each of these sentences with its question number, mark the search bracket as depending on the search, and add the questions as 13–15.

**S7. Lines 431–441 leave out two material points.**
- **Briefs.** The reviewers worked from briefs the operating session wrote (101 freeze-review-2026-10-14/PROMPT.md@b7a5ebc:1–3). One review record reads "The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim." (104 freeze-2026-10-19/integrity-review.md@b7a5ebc:1). §5 (line 275) says so, but the statement says only "launched by". **Fix:** "briefed and launched by the operating session".
- **The literature review's reading.**
  - The related work rests on a review whose agents "read the sources partly through a tool that summarizes pages" (first audit@b7a5ebc:90), and some works only from their abstracts (draft-v2@3863fa9:515–517).
  - The first paper's final statement says so (first audit@b7a5ebc:309–310).
  - **Fix:** "a literature review that AI agents performed, reading the sources partly through a page-summarizing tool, and that AI agents verified".

## NOTE

- **N1.** Line 115, "a minute apart": write "less than a minute apart". The two commits are `f7b8fbb` (03:48:43 against 03:49:11) and `3d79616` (09:22:11 against 09:23:00).
- **N2.** Line 132, "a guarded launcher (13)": this counts only 102–105's `evidence/launch_10x.py`. With 101's per-phase launchers (`8f65062`, `3621eec`, `249d8ce`, `f4e3a06`, `a9b6b33`) it is 18. All 18 carry the trailer.
- **N3.** Line 64, "ChatGPT appears twice": it appears three times. Add research/synthesis/checks/research-state-2026-10-14-verification.md@b7a5ebc:212 (in `283aa46`), the fact-check of the memo's line about the first paper.
- **N4.** A Codex checkpoint ref exists outside the range.
  - The non-branch ref `refs/codex/turn-diffs/checkpoints/…/1790612743850/…` points to tree `60c02ff`, which is the tree of `ee89a7d` (2026-09-28 18:58 +0300).
  - The timestamp in its name is 2026-09-28 16:25:43 UTC.
  - It holds no 101 content, so the census stands.
  - It does show a Codex tool on this repository after the first audit's Codex period (2026-09-14 to 09-16).
  - **Fix:** mention it in §1 and §2, and name Codex in question 2.
- **N5.** Line 282, the remote-tracking refs.
  - `origin/main` is also at `96f0cc8`, which holds `a87e284`, `516df20` and `96f0cc8`.
  - The records say `59d8ec4` was "committed and pushed" before confirm (closure@b7a5ebc:151–152; confirm README@b7a5ebc:3–4).
  - They say `a9b6b33` is "on `origin`" (C004 draft@b7a5ebc:24).
  - "Who pushed is not recorded" stands.
- **N6.** Line 276 cites the draft under audit (draft-v2@3863fa9:223) for "each report recomputed them". Cite the records instead: 102 final-report@b7a5ebc:5–6; 103 final-report@b7a5ebc:153; 104 final-report@b7a5ebc:253–254; 101 closure@b7a5ebc:9–10.
- **N7.** Line 280, "every draft had an AI review (reviews.md:3)": line 3 only says that every review there is an AI review. Cite the headings at reviews.md@b7a5ebc:5, 292 and 429.
- **N8.** Lines 88–90 call the 101 plan's re-check an AI plan review, but the plan never names its reviewer as an AI.
  - Its "both reviews reproduced" the tokenizer outcome (101 plan@b7a5ebc:139), which supports a repository agent.
  - 101's plan and implementation reviews are not in the repository; only their verdicts are (plan:648–650; messages of `96f0cc8`, `4795f19`, `40829d2`).
  - Its design reviews are "condensed" (design-reviews@b7a5ebc:5).
  - **Fix:** write "is, by its form, an AI plan review". Note that for 101, "Claude agents … reviewed … the implementations" rests on commit messages.
- **N9.** Item 15 and line 451: not all AI flags came from advisory reviews.
  - In 103, 22 of the 45 flags come from "the reciprocal rule applied to every row" by the assistant. Twelve come from revision 3's list and two from revision 4's candidates (the files' `ai_flag_round` values; 103 human-linguistic-check.json@b7a5ebc:7).
  - 102's flags come from its design's §15 and from plan review 3 (102 design@b7a5ebc:611–622; 102 README@b7a5ebc:110–119).
  - **Fix for line 451:** "flagging the rows Claude offered as flags (in its designs, its application of the check's rules and its advisory reviews)".
- **N10.** Lines 396–402: a third passage repeats item 15's claim, "in each of 102–105 the author flagged exactly the rows the advisory AI review flagged" (draft-v2@3863fa9:211–213). Add it, and add item 15 to "What follows", step 3.
- **N11.** Line 280: TMLR also appears in AI review notes (reviews.md@b7a5ebc:261, 534), not only in to-do lists.
- **N12.** Lines 260–261 and 270: 101's candidates were written in the AI-drafted design (101 design@b7a5ebc:385–419). Some were replaced after AI review flags: "the seven flagged picks and five noun-like or predicative backups are replaced" (lines 500–501). "Chosen by the tokenizer alone" concerns the selection among them. Add 101's and 102's candidate lists (102 design@b7a5ebc:598–656) to the candidate-sentences row.
- **N13.** Line 431, "the options put to the authors": for 101 the options were put to the reviewer ("## 12. Decisions for the reviewer", 101 design@b7a5ebc:423). Add "or, for Experiment 101, to the project's reviewer".
- **N14.** Line 446: the priority bracket omits "assess individual predictions, not only aggregates" (102 design@b7a5ebc:41).
- **N15.** Line 477: "The author's recorded part" omits 101's lock and prediction-table commits.
- **N16.** Optional, §3: `59d8ec4`'s subject is the only one in the range with a spaced hyphen ("stage 1 - reference states"); the others use dashes or colons. This weakly supports the record's account that the user wrote it.
- **N17.** Privacy: no e-mail address or personal path is reproduced. The repository's git user name appears twice (lines 71, 114), as in the first audit and its review. That is acceptable in this internal record, but the name must stay out of the anonymized build.

## Checks that passed

- **Census.**
  - The range has 132 commits, from `a87e284` (2026-10-01 22:58) to `b7a5ebc` (2026-10-21 03:10), all at +03:00, with no merges.
  - They fall on 11 days: 1/1/7/10/23/13/20/18/23/5/11.
  - 130 carry "Co-Authored-By: Claude Opus 5.5", and no other trailer key or value occurs. The two without a trailer are `961e814` and `59d8ec4`, both on 2026-10-14.
  - Author and committer have one name and one address throughout, with exactly two date mismatches.
  - No commit message in the range names ChatGPT, Codex, OpenAI or GPT.
- **Refs.**
  - Under `git log --all`, `a87e284` is the earliest commit touching any 101 file, and no earlier commit mentions Experiment 101.
  - Every commit on every ref is reachable from HEAD.
  - `exp101-phases` (`a9b6b33`), `main` (`40829d2`), `origin/main` (`96f0cc8`) and `origin/c004-exp102-design` (`c97b866`) are all ancestors of HEAD.
- **Code.** `src/` 25, `tests/` 37, `run.py` 23 and figure scripts 2. All carry the trailer.
- **The sixteen answers.**
  - 102 has 2, 103 has 2 + 4, 104 has 4 and 105 has 2 + 2. All were asked with AskUserQuestion, which appears in no other record.
  - 12 of the chosen options are marked; the four unmarked ones are exactly those the audit lists.
  - Alternatives are recorded for 6 answers, and none of them is marked. Ten answers have no recorded alternatives.
- **The human-check files.**
  - 102: 60 rows, 17 flagged, 43 kept.
  - 103: 84, 45 and 39. Its fourth answer flagged 1 likely and 4 borderline rows and kept 6 weak ones.
  - 104: 46, 7 and 39, plus spare 188 flagged; 5 "weaker" rows kept.
  - 105: 84, 19 and 65, plus 16 alternates (446 flagged; 15 kept, of them 9 borderline and 6 clean).
  - Every flag carries an `ai_flag` and the reason "AI flag upheld by the user". No AI-flagged row is kept, except 105's two "(rewritten: clean)" notes.
  - All four checker fields name the user.
- **Reserved records.**
  - 101 plan:344–347; README:5–6 and 93–96; DECISION:124, which matches `961e814`'s subject word for word; the stage-1 review's bare `git commit` at REVIEW:68–71.
  - 102 plan:313–318 and 342–346.
  - `2e270d7`, `c5de9b7`, `2c79faf` and `c06f96a` each say they were committed by the assistant on the user's authorization.
  - The 103–105 authorizations read as quoted.
- **The six exceptions in item 6.** All verified:
  - the operator named at 102 freeze and calibrate REVIEW:3 and contract README:15;
  - `30856c4` holding only the check and the authorization, with a message that names no review;
  - 104 final-report:256–257;
  - 102 design:14;
  - 102 implementation-reviews:312, with `b5703f1` showing a self-test only;
  - `e041ef7`.
- **Locks before confirmations.** 5 of 5: 101 confirm at `59d8ec4`; 102 at `c06f96a`; sentinels `confirm-ebcae3dd8264`, `confirm-d73568fe96c0` and `confirm-d67befe32e69`.
- **The statement.** It is identical at 3863fa9:41–57 and b7a5ebc:43–59. Its second half is reviews.md:120 verbatim, and its figure clause is reviews.md:412.
- **Roles.** "The reviewer" holds decisions only in 101's records (design:3 and 505; plan:10–11 and 733–742), plus 102's heading at design:572. This was checked by searching all of 102–105's records and paper II.
- **The checker.** It printed "checked 73 quotes, 150 citation groups, 32 commit hashes and 0 labels … PASS" and exited 0. The audit has no unversioned citation, so the checker's pin (`d7c5e62`) does not matter.
- **Citations.** All 158 path@commit references and 11 message citations were opened. Each supports its sentence apart from S2, S5 and N6–N8. All 32 hashes name the commits the audit says, and all quotes are verbatim at their cited lines.
- **§6 verdicts.** Items 1–5, 8–10, 12–14, 16 and 19–21 are right as given. Items 6, 7, 11, 15, 17 and 18 are right in kind but need S1, S2, S4, N9, S3 and B2.
- **Privacy.** No e-mail address or personal path appears in the audit.

# Re-check of research/paper-ii/ai-use-audit-2026-10-21.md, revision 2

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** I read revision 2 in full (767 lines; the line numbers below are its own) against the repository at `b7a5ebc`, which is still HEAD.
- I checked each finding of my review of revision 1 in the audit's text, not in its *Review* section.
- I opened every citation: 217 path@commit references and 19 commit-message citations (13 commits). I recomputed the new census facts and re-read the record around every changed claim.
- I read the header and the reading note of the uncommitted search record (`literature-review/review-2026-10-21.md`), the one uncommitted file the audit relies on, and checked that the verification file exists.
- I ran the project checker.

Every git call used `--no-optional-locks`. No model was loaded, nothing was written in the repository, and scratch files stayed in the scratchpad. Independence is limited: like the drafter, this re-check ran as a subagent of the same Claude Code session.

## Verdict: PASS WITH NOTES

Both blockers are resolved, and every SHOULD and note of revision 1's review is applied in substance. No sentence of §8 now turns a decision the record gives to the reviewer or to the assistant into the authors', and every question-labelled bracket names a question in §9. Three new SHOULDs remain, and they should be applied before the statement is written:
- **101's rendered report** is a phase record with no review of its own. It is missing from item 6 and from §8's exception clauses (S1).
- **The f96d969 clause.** Item 6's sentence, taken from my review's S1, that the 102 launcher's three fixes had only the operator's checks is wrong for `f96d969` (S2).
- **Missing brackets.** §8 has no placeholder for answers to questions 2, 3, 7 and 10, which could add sentences (S3).

## Resolved, per original finding

- **B1:** resolved. The statement (580–585) and the method text (616–622) give designs and implementations "revision by revision (usually after each revision was committed)" and "before their commits" only for phase records, and they name the exceptions. Item 6 (364–430) lists those exceptions. One phase record is still missing (new S1).
- **B2:** resolved.
  - (a) The user is given only 101's stage 1 and confirmation, and no authorizer is named for the freeze, calibration and lock runs (78–80, 197–206, 331, 500–504, 541). Both variants carry "[question 13: …]" (604–605, 609).
  - (b) "[question 15: No human linguistic check of Experiment 101's frames is recorded.]" (598–599).
  - (c) The draft's own wording is used, bracketed to question 6 (594–595).
- **S1:** resolved in substance. Item 6 is regrouped (367–430) and adds 103's V-fixes (377–386), the paper records (412–419), the unreviewed analyses (420–430) and the launcher's rule and fixes (390–398). "What follows", step 3, is extended (646–649). Two defects remain (new S1, S2).
- **S2:** resolved (213–229; item 7, 431–436; §7, 546–547; question 4, 667–670).
- **S3:** resolved (230–235; item 8, 442–444; item 17, 492–499; question 5, 671–675; the bracket at 593–594).
- **S4:** resolved (§5, 327 and 334; item 2, 349–351; item 11, 455–468; the bracket at 571–573; §7, 550–551; question 14, 693–696).
- **S5:** resolved (113–120; §5, 325; §7, 536–540; questions 1 and 3, 657–660 and 664–666).
- **S6:** resolved. Every bracket names its question or the search's record (563–565, 568–610, 623–624), and questions 13–15 are added (691–698). Placeholders for questions 2, 3, 7 and 10 are still missing (new S3).
- **S7:** resolved (577–578, 581, 617–618; §5, 333).
- **N1:** resolved (133–134).
- **N2:** resolved (152–154).
- **N3:** resolved (67–72).
- **N4:** resolved (26–27, 74–77, 544–545, 661–663).
- **N5:** resolved (340).
- **N6:** resolved (334).
- **N7:** resolved (338).
- **N8:** resolved (98–102, 333).
- **N9:** resolved (304–310, 480–481, 597–598).
- **N10:** resolved (521–525, 646–647).
- **N11:** resolved (338).
- **N12:** resolved (312–319, 328).
- **N13:** resolved (351–352, 569–570).
- **N14:** resolved (591–592).
- **N15:** resolved (638–639).
- **N16:** resolved (145–147).
- **N17:** resolved (50–51).

## Remaining and new findings

### BLOCKER

None.

### SHOULD

**S1. 101's rendered report is missing from the exceptions.** It is a phase record with no review of its own, but it appears neither in item 6 (lines 367–398, 420–430) nor in §8's exception clauses (583–585, 620–622) nor in "What follows", step 3 (647–649). Neither revision 1 nor my review listed it.
- **The record.**
  - 101's `report` phase rendered `report.md`, copied as `evidence/final-report-2026-10-14.md` (report-2026-10-14/README.md@b7a5ebc:8–10).
  - Its run record is stamped 18:22:22 UTC (`production_run_20261014T182222099807Z.json`). It was committed in `a9b6b33` at 18:25:29 UTC.
  - The closure's list of reviews names none for it: "freeze, calibration, lock, the stage-1 launcher (re-check), stage 1, the confirm launcher (and its v2 diff-check) and the confirmation" (closure-2026-10-14.md@b7a5ebc:154–155).
  - The confirmation review speaks of the report only prospectively: "`report.md` will show 36 of 36 for each" (confirmation-review-2026-10-14/REVIEW.md@b7a5ebc:335). It had recomputed the label bit for bit beforehand (closure@b7a5ebc:9–10).
  - For 102–105 the rendered report was reviewed before its commit: 102 confirm-2026-10-17/integrity-review.md@b7a5ebc:1, and the messages of `56ae875`, `999c84f` and `dfaa8bd`.
- **Fix in item 6, under *Phase records and their code*:** "101's rendered report (report.md, copied as final-report-2026-10-14.md) was rendered after the confirmation review, which describes it only prospectively (…REVIEW.md@b7a5ebc:335), and committed in `a9b6b33` without a review of its own; the closure lists none (closure-2026-10-14.md@b7a5ebc:154–155)."
- **Fix in §8**, in both the statement and the method text. Replace "Experiment 102's human linguistic check and its guarded launcher had no separate review" with "Experiment 102's human linguistic check and Experiment 101's rendered report had no recorded review, and Experiment 102's guarded launcher had none of its own before its first use".
- **Also:** add 101's report to "What follows", step 3, and correct "Item 6 now gives the complete list" (line 711).

**S2. Item 6, lines 395–398, is wrong for `f96d969`.** It says "the launcher's three fixes, `b002ba8`, `50ff09c` and `f96d969`, had only the operator's own checks". The claim came from my review's S1.
- **The record.**
  - The independent retrodiction integrity review read `f96d969`'s change: "The launcher changed between the two runs by one hunk, which adds `"verify": ()` to `MODELS`. … The code agrees" (retrodict-2026-10-17/integrity-review.md@b7a5ebc:65–67).
  - That was after the fix had been committed at 06:57:55Z and used by the verify run at 06:58:02–06:58:24Z (same file:55).
  - The lock's integrity review also read the launcher's model table (lock-2026-10-17/integrity-review.md@b7a5ebc:53, NOTE-4).
  - Only `b002ba8` and `50ff09c` rest on the operator's checks alone (freeze-2026-10-17/REVIEW.md@b7a5ebc:16–22; contract-2026-10-17/README.md@b7a5ebc:3–10).
- **Fix in item 6:** "`b002ba8` and `50ff09c` had only the operator's own checks (…); `f96d969` was committed and used by the verify run before the independent retrodiction integrity review read it (…retrodict-2026-10-17/integrity-review.md@b7a5ebc:55, 65–67); later integrity reviews read parts of the launcher (…lock-2026-10-17/integrity-review.md@b7a5ebc:53), but none reviewed it before its first use."
- **Fix in the Review section:** its "no finding was found wrong" (line 706) should say that this part of S1 was corrected on re-check.

**S3. §8 has no placeholder for answers that would add sentences: questions 2, 3, 7 and 10.**
- **Revision 2.** §8's intro (563–565) says each bracket names what it waits for. But:
  - the tools' bracket (568–569) names ChatGPT and Codex without giving them any role;
  - nothing in the statement or the authors' part (591–600) waits for question 3 (who set the second series' question and chose 101);
  - nothing waits for question 7 (whether each check went row by row or adopted the offered set);
  - nothing waits for question 10 (who decided to write the paper, its framing and its venue).
- **The model and the record.**
  - The first paper's final statement carries exactly such parts: "The authors chose the research problem and the main directions of the work", and ChatGPT's proposals, including "the decision to write this paper, its venue and the framing of its contributions" (research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:299–303).
  - 102's record says its check "is not an independent line-by-line human review" (102 authorization@b7a5ebc:32–33).
- **Fix.**
  - Add "[question 2: what any other AI tool contributed, and to what]" to the statement.
  - Add to the authors' part "[question 3: who set the second series' question and chose Experiment 101 as its first test]", "[question 7: whether each check judged the rows one by one or adopted the offered flags]" and "[question 10: who decided to write this paper, its framing and its venue]".
  - Say in §8's intro that these answers may add sentences to the AI part or to the authors' part.

### NOTE

- **N1. Line 399.** "These were reviewed after their commits, as the normal flow" is more absolute than §8's "usually after". 102's design revision 1 was committed together with its review (message of `1cf99b4`), and 101's revision 3 after its three reviews (message of `a87e284`). **Fix:** "These were usually reviewed after their commits".
- **N2. Lines 571–573.** The bracket for question 14 encloses a recorded AI act: the design choices the assistant made (102 authorization@b7a5ebc:37–46; 103 design@b7a5ebc:421–429). **Fix:** take the act out of the bracket, so that it stays whatever the answer, and bracket only how the authors' part in it is described.
- **N3. Question 9, last part (684–685).** "Should the paper say that the assistant committed … the records reserved for you?" invites the author to drop a recorded act, and the sentence at 599–600 would go with it. **Fix:** ask the author to confirm or correct it, as the first part of question 9 does, and keep the sentence as the record gives it.
- **N4. Lines 580–582 and 617–619.** For 101's plan and implementation, the record keeps only verdicts and names neither a Claude agent nor a read-only review (§5, line 333, says so). "Separate read-only Claude agents … reviewed … the implementations" therefore covers them only by inference. **Optional fix:** add "(for Experiment 101's plan and implementation, only the reviews' verdicts are recorded)".
- **N5. Lines 578–580 and 626–632.** The search bracket rests on two uncommitted files that another session was still editing during this re-check (verification-2026-10-21.md was last written at 04:19). As of now they match the audit: review-2026-10-21.md lines 3–7 and 186–189. The verification adds that the tool answers "with a small model". **Fix:** once the files are committed, cite them by path@commit, re-read the reading note, and consider "a tool that answers questions about a page with a small model".
- **N6. Line 593.** "authorized Experiments 102–105 to be designed, AI-reviewed, implemented and run": an authorization of AI review is recorded only for 103–105 (103 authorization@b7a5ebc:14; 104 authorization@b7a5ebc:7–9; 105 authorization@b7a5ebc:7–8). For 102 the record shows an authorization to design and preregister (102 design@b7a5ebc:4–6), the *do it!* to planning and implementation, and the autonomous phases. **Fix:** "to be designed, implemented and run (and, for 103–105, AI-reviewed)".

## Checks that passed

- **Checker.** It printed "checked 104 quotes, 214 citation groups, 54 commit hashes and 0 labels … PASS" and exited 0. No citation is unversioned: 185 are at `b7a5ebc`, 29 at `3863fa9`, 2 at `1cf99b4` and 1 at `53b1458`. The checker's pin therefore does not matter.
- **Citations.** All 217 path@commit references and 19 message citations exist. Each supports its sentence except as noted in S2 and N1. The checker found all 104 quotes verbatim, and I read the new ones in context.
- **New census facts.**
  - The two author/committer date mismatches and their times.
  - 18 launcher commits.
  - Every subject in the range has a colon, and only `59d8ec4`'s has a spaced hyphen.
  - The refs/codex checkpoint points to the tree of `ee89a7d`, and the timestamp in its name is 2026-09-28 16:25:43 UTC.
  - `a87e284` is the earliest 101 commit under every ref.
  - `4493745` was committed at 14:12 +0300.
- **New record facts, each checked at its lines:**
  - `1cf99b4`:32–34, the quoted sentence and the three unquoted parts;
  - `53b1458`:31–33;
  - 102 design-reviews:125;
  - 102 plan:43–47 and 956–958;
  - the first audit:280;
  - 101 design-reviews:3–4 and :5;
  - paper-readiness:6, 10 and 333–349;
  - 102 authorization:37 and 39;
  - 103 design:423;
  - 101 design:385–419, 423 and 500–501;
  - 102 design:598–656 and 611–614;
  - 102 README:110–119, with 6 flags from plan review 3 and 11 from design §15;
  - 103's `ai_flag_round` tally, 22/12/4/2/5;
  - 104 design:117–124;
  - 102 freeze REVIEW:10–12, which uses 13 of 101's candidates 37–60;
  - 101's stage-1 README:4–5, confirm README:4, closure:5, 9–10, 152 and 156, lock README:20 and README:48–66;
  - the messages of `a857f9a`, `d502777`, `3621eec` and `249d8ce`, none of which names an authorizer;
  - 103's V-fix timing: commit at 18:34:24 +0300, sentinel `freeze-48c959341229`, run record 15:34:28Z;
  - 103's freeze review:11 and 62–67, and 103's final report:151, 153 and 154;
  - the reports' recomputation lines: 102:5–6, 104:253–254 and 105:11–12;
  - reviews.md:5, 261, 290, 292, 429, 455 and 534;
  - the protocol:7–8;
  - 102's confirm review:1;
  - 101's confirmation review:305 and 324;
  - the critical assessment:4 and the surveys README:5;
  - 101 plan:139 and 648–650;
  - the research-state verification:212;
  - C004:24.
- **§8 as a whole.**
  - No sentence turns a decision the record gives to the reviewer or to the assistant into the authors'. The §14 and *do your thing* choices stay Claude's, and the 101 variants stay conditional on question 1.
  - Every act given to the authors is limited to what the records give the user; for 101 that is stage 1 and the confirmation.
  - The ten question labels (1, 2, 4, 5, 6, 8, 9, 13, 14, 15) all name questions in §9, and the search bracket names the search's record.
  - Each of §7's fourteen items has a question.
- **Unchanged parts still hold.** 132 commits, 130 of them with the trailer; the 16 answers, 12 of them marked; the four check tallies; the five locks committed before their confirmations; the statement identical at both pins.
- **Privacy.** No e-mail address or personal path appears. The git user name appears twice (lines 81 and 132), as §1's conventions now say.

# Final check of research/paper-ii/ai-use-audit-2026-10-21.md, revision 3, and of draft v3's statement and method text

The final read-only check of the audit's revision 3 (its step 2), and in part of the draft that took text from it (step 4), kept as returned. Revision 4 of the audit applies its findings on the audit (see the audit's *Review*, *Revision 4*); its findings on the draft were applied to draft v3 in the same commit series.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** This is the audit's step 2 (`ai-use-audit-2026-10-21.md@091d537:673`) and, in part, its step 4 (`:678`). It covers:
- **The audit, revision 3.** It has 837 lines. It entered the repository whole in `091d537`, whose parent is `b7a5ebc`, and it is unchanged at HEAD `7dfc213` on `c004-exp102-design`. I checked it against the record and against the re-check of revision 2 (`ai-use-audit-review-2026-10-21.md@091d537:226–374`).
- **Draft v3 at `bf5091d`,** unchanged at HEAD: its statement on AI tools (lines 47–71), §3 (240–288) and Appendix B (861–887).

Line numbers below are the files' own.

What I did:
- I read the audit in full and checked each of the re-check's findings in the text itself, not in its *Review* section.
- Revision 2 was never committed, so I located revision 3's changes from its *Review* section and from the counts. By my count it has 223 path@commit references and 21 message citations (14 commits); the re-check counted 217 and 19 (13). I opened every changed or added citation and the commits behind them.
- I re-derived the timing facts that the new text rests on.
- I tested item 6's list of exceptions for completeness against every review file in the evidence of 101–105, and against the last design and implementation revision of each of 102–105.
- I matched each of §8's 19 brackets against §9.
- I compared the draft's statement with §8 sentence by sentence, and its §3 and Appendix B with item 6, opening all 33 hidden traces in those parts.
- I read the search record and its verification as committed in `58b3417`.
- I ran the project checker on the audit and the paper II checker on the draft.

Every git call used `--no-optional-locks`, and no model was loaded. Nothing was written in the repository: the one scratch script is in the scratchpad's `audit-final/`, and the paper II checker ran with `-B`.

Not read:
- `outputs/`;
- any session transcript;
- the uncommitted files that other work created while this check ran: `research/paper-ii/author-answers-2026-10-21.md`, `research/paper-ii/expert-review-packet-2026-10-21.md`, and the changes under `research/paper-ii/tmlr-build/`.

So the author's answers (step 1) are not considered. Independence is limited: this check ran as a subagent of the same Claude Code session as the drafter and both earlier reviews.

## Verdict: PASS WITH NOTES

**The audit.**
- Revision 3 resolves every finding of the re-check (S1–S3, N1–N6) in its text.
- Every citation it adds holds at its lines, it adds no quotation, and the checker passes.
- §8 does not turn any decision that the record gives to the project's reviewer or to the assistant into the authors'.
- Every bracket labelled with a question names a question of §9 that asks for what the bracket waits for.
- One sentence of §8 that depends on the author still stands outside any bracket: the authors' declaration of responsibility (S1).

**Draft v3.** Its statement takes §8's text faithfully, and every bracket of §8 is now a pending marker. The exception is the search clause: the committed records now meet its condition, so it is no longer bracketed. §3 and Appendix B carry every exception that the audit's step 3 names. No unmarked sentence there claims an act, check or decision that the audit shows the record does not support, with two qualifications:
- §3's "Two committed records had no recorded review" is broader than the record (S3).
- Several unmarked sentences give *the authors* the user's acts. The audit makes those wait for question 11, and the statement itself marks that part pending (S2).

The notes concern wording, bracket labels, traces and one timing detail in Appendix B (N8).

## Findings

### BLOCKER

None.

### SHOULD

**S1. Audit §8, lines 608–609: the authors' declaration of responsibility is outside any bracket.**
- **The audit says:** "No human expert has reviewed the work. The authors take full responsibility for the manuscript."
- **The record:**
  - No record gives this declaration to the user.
  - §8's rule covers only acts that the records give to the user: "Every sentence that gives an act to the authors gives them what the records give to *the user*, and so also waits for question 11." (583–584).
  - Question 12 asks "do you adopt the replacement in §8, with the variant that fits, as yours?" (718–719), but no bracket in §8 names question 12.
  - Draft v3 already marks the sentence pending (draft-v3:70–71), after its review's S4 (`research/paper-ii/reviews.md@bf5091d:720–731`).
- **Fix:**
  - Lines 608–609 → "No human expert has reviewed the work. [question 12: The authors take full responsibility for the manuscript.]".
  - At the end of §8's introduction (line 585), add "The statement as a whole waits for question 12."

**S2. Draft v3, lines 51, 249, 251–252 and 885–886: the user's recorded acts are given to *the authors* without a pending mark, though the statement marks the same part pending.**
- **The draft says:**
  - "the options put to the authors" (51);
  - "The authors authorized 102–105 and decided the options put to them" (249);
  - "with the authors' keep-or-flag decisions (the human linguistic check): in each of 102–105 the authors flagged exactly the rows the assistant offered as flags" (251–252);
  - "revision 6 lowered the launcher's memory floor from 3 to 2.25 GiB with the authors' approval" (885–886).
- **The same draft elsewhere:**
  - The statement marks this part "[pending: the authors' part: their priority, authorizations, choices among the options offered, human linguistic checks and commits, and Experiment 101's reviewer.]" (68–69).
  - Appendix B's 101 entry keeps the records' term: "by the records' account, the user committed the lock and the stage-1 files" (864).
- **The record:**
  - Each of these acts is the user's: 102's authorization (`experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@fcb11c5:17–26`); the method fields of the four check files, which name the user; and "With the user's approval, revision 6 set it to 2.25 GiB." (`experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@ad5e7b1:251`).
  - The audit makes every such sentence wait for question 11 (583–584): "Is *the user* of the records the paper's only author, and did anyone else act as the user?" (717). Neither the draft's header (3–13) nor the statement's preamble (47–49) says so.
  - The same use of *the authors* occurs outside the parts checked here, for example at lines 229, 372 and 464.
  - Appendix B's 102 entry says "the assistant committed the five records reserved for the user" (870). Question 9's last part asks the author to confirm or correct exactly this account (audit:713–714). Unlike the 101 entry, it is not marked as the records' account.
- **Fix:**
  - In the statement's preamble after "frozen before then" (line 49), and in the header, add: "Throughout, *the authors* stands for *the user* of the records, and each act given to them waits for the audit's question 11."
  - Line 870 → "by the records' account (audit question 9), the assistant committed the five records reserved for the user: …".

**S3. Draft v3, line 270: "Two committed records had no recorded review" is broader than the record.**
- **The draft says:** "Two committed records had no recorded review, 102's human check and 101's rendered report; …".
- **The record:** the audit's item 6 lists other committed records that had no review:
  - 102's two exploratory notes (messages of `fb2d02e` and `fc7acf9`; audit:445);
  - 101's critical assessment, its post-hoc checks and the 102 surveys, all in `b821773` (446–448);
  - the literature-search protocol `418f676` (435–437).

  As written, the sentence implies that every other committed record was reviewed. That is the universal claim the audit found contradicted in v2 (544–547). The paragraph is about phase records (268).
- **Fix:** "Two committed phase records had no recorded review, 102's human check and 101's rendered report; …".

### NOTE

- **N1. Audit §8, lines 594–595: "after the lock" attaches to every phase.**
  - "ran every phase of every experiment, including each single confirmation run, after that experiment's preregistration lock had been committed" can be read as saying that every phase ran after the lock.
  - The freezes, calibrations, retrodictions, discoveries and the locks themselves ran before it (item 4, 357–360).
  - The v3 review raised this for the draft (`reviews.md@bf5091d:784`). The draft now reads "ran every phase of every experiment, each single confirmation run after that experiment's preregistration lock had been committed" (55–56).
  - **Fix:** take the draft's wording into §8.
- **N2. Audit 617 and 648–649, and draft 249: "decided the design questions put to them" and "decided the options put to them" can be read as covering 102's §14.**
  - 102's design put §14 to the user: "Nothing here runs until the user decides §14" (`docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:17`).
  - The user did not decide it: "its §14 items are not decided by the user" (102 plan@b7a5ebc:46), and "The user did not answer these individually" (102 authorization@b7a5ebc:39, covering "design §14 decisions D1–D13" at :46).
  - The AI part's "made the design choices that the designs and authorizations list" keeps these choices Claude's. So this is a question of wording, not of attribution.
  - **Fix:** "and answered the questions Claude asked them" at 617, at 648–649 and at draft line 249.
- **N3. Audit §8: some brackets do not name what they wait for, although the introduction says "Each bracket names what it waits for" (581).**
  - "[The authors' part, below.]" (608) and variant B's "[ChatGPT]" (630) name nothing.
  - The question-10 bracket (624) leaves out the title, which question 10 asks about ("its title and framing, and its venue", 715).
  - "[question 1: Experiment 101, variant A or B]" (649) has no place for variant C.
  - "or, for Experiment 101, to the project's reviewer" (590) reads as someone other than the authors; variant A (627) would make that wrong.
  - **Fix:**
    - "[the authors' part, below; each of its brackets names its question]";
    - "[question 1: ChatGPT, or the tool the author names]";
    - "[question 10: who decided to write this paper, its title and framing, and its venue.]";
    - "[question 1: Experiment 101, variant A or B; under C, to be settled first]";
    - "or, for Experiment 101, to the project's reviewer [question 1]".
- **N4. Audit lines 3–4, 678 and 733: the reviews are called "independent".**
  - Lines 3–4 and 733 say "an independent read-only review", and line 678 says "An independent read-only check".
  - §1 says of the drafter and the first review: "Neither is independent of the work it audits." (48–49).
  - **Fix:** "a separate read-only review" at 3–4 and 733, and "A separate read-only check" at 678. The draft's statement already says "separate".
- **N5. Audit *Review*, *Revision 2*, S1 (752–753): an outdated claim.**
  - It still reads "the three fixes with only the operator's checks", although the section's opening says that this part was found wrong (736–738).
  - **Fix:** append "(wrong for `f96d969`; corrected in revision 3, S2)".
- **N6. Draft 58–61: the search clause, no longer bracketed, carries only the audit's trace (71).**
  - Its condition holds: both records were committed in `58b3417`, before `bf5091d`, and they say what the clause says.
  - The audit asks that the records "should be cited by path and commit, and the reading note re-read" (659–660).
  - **Fix:** after "checked." add `<!-- (research/paper-ii/literature-review/review-2026-10-21.md@58b3417:3–10, 221–224) --><!-- (research/paper-ii/literature-review/verification-2026-10-21.md@58b3417:3–6, 12) -->`.
- **N7. Draft pending markers (50, 53–54, 68–69, 70–71) name no question.** The v3 review's fix had the form "[pending, question 14: …]".
  - The first marker no longer names ChatGPT and Codex (audit:588).
  - The list in the authors'-part marker leaves out the series' question (question 3), the decision to write the paper (question 10) and 101's frames (question 15).
  - §3's "with no human linguistic check recorded" (243) is the sentence that the audit brackets to question 15 (622–623).
  - **Fix:**
    - "[pending, questions 1–2: whether ChatGPT, Codex or any other AI tool contributed, and to what]";
    - "[pending, question 14: …]";
    - "[pending, questions 1, 3–11, 13 and 15: the authors' part: …, who set the series' question, … and who decided to write this paper]";
    - "[pending, question 12: …]";
    - at line 243, "with no human linguistic check recorded (audit question 15)".
- **N8. Draft 876–877: "three launcher defects were each refused before any model ran".**
  - The record says "All three were found before any model ran in the affected launch" (`experiments/102-blind-read-discovery-transfer/evidence/final-report-2026-10-17.md@fcb11c5:61`).
  - The third defect, the missing verify entry that `f96d969` fixed, came after the contract had loaded 160M (sentinel 06:52:37Z; contract README@b7a5ebc:12–13) and after the retrodiction had run 70M (06:54:01–06:57:32Z; retrodict integrity-review@b7a5ebc:55).
  - **Fix:** "three launcher defects were each found before any model ran in the affected launch".
- **N9. Draft 249–250 and Appendix B 863–865 leave out part of item 18.**
  - The draft says "101's authorization and design decisions are recorded as the project's reviewer's".
  - Item 18 adds that the records "name no authorizer for its freeze, calibration and lock runs" (520–521); question 13 asks about this (720–721).
  - Step 3 asks that §3 be brought into line with item 18 (674–675).
  - **Fix:** in Appendix B's 101 entry, after "and the confirmation", add "; no record names who authorized its freeze, calibration and lock runs (audit question 13)".
- **N10 (optional). Audit 604–608 and 645–648 (draft 64–68): the exception clause names no report.**
  - Item 6 lists 101's closure and 102's final report as having no review of their own (439–444). The draft's §3 (273) and Appendix B (866, 875) say so.
  - **Fix:** add "and Experiment 101's closure and Experiment 102's final report had no review of their own" to the exception clause of the statement and of the method text.
- **N11 (optional). Audit 601–603 (draft 61–64): "Separate read-only Claude agents … reviewed the designs".**
  - 101's design reviews name no model: "all by one independent agent. The harness blocked writing to the scratchpad, so each came back as a message." (`docs/superpowers/specs/2026-10-01-experiment-101-design-reviews.md@b7a5ebc:3–4`).
  - The attribution to Claude rests on that form, as §5 says for 101's plan and implementation (335).
  - **Fix:** "(…; for Experiment 101, the design reviews are kept condensed and name no model, and for its plan and implementation only the reviews' verdicts are recorded)".

## Checks that passed

- **The re-check's findings are resolved in revision 3's text:**
  - **S1.** Item 6 adds 101's rendered report under phase records, with the reports of 102–105 for contrast (392–400). The statement (605–606) and the method text (645–647) carry the re-check's replacement word for word. Step 3 adds the report (676–677). *Revision 2*, B1, no longer claims a complete list (743–744).
  - **S2.** Item 6 now says:
    - only `b002ba8` and `50ff09c` rested on the operator's own checks;
    - `f96d969` was read by the independent retrodiction integrity review only after its use;
    - later reviews read parts of the launcher, none of them before its first use (406–414).

    The *Revision 2* opening records the correction (736–738).
  - **S3.** Placeholders for questions 2 (589), 3 (614–615), 7 (621–622) and 10 (624), and the introduction's sentence (582–583).
  - **N1–N6:**
    - N1 at 415–417;
    - N2 at 592–593, with the recorded act outside the bracket;
    - N3 at 713–714;
    - N4 at 602–603 and 642–643;
    - N5 at 599–601 and 651–660, with §1 at 41–43;
    - N6 at 615–616.
- **Revision 3's citations hold.**
  - Six path@commit references are new:
    - report-2026-10-14/README.md@b7a5ebc:8–10;
    - confirmation-review-2026-10-14/REVIEW.md@b7a5ebc:335;
    - closure-2026-10-14.md@b7a5ebc:154–155;
    - 102 confirm-2026-10-17/integrity-review.md@b7a5ebc:1;
    - 102 retrodict-2026-10-17/integrity-review.md@b7a5ebc:55, 65–67;
    - 102 lock-2026-10-17/integrity-review.md@b7a5ebc:53.
  - Two message citations are new (`1cf99b4` and `a87e284`), and three messages are cited in the prose (`56ae875`, `999c84f`, `dfaa8bd`).
  - I opened each one, and each says what the audit says. Revision 3 adds no quotation.
- **The facts behind those citations hold:**
  - The confirmation review recomputed the state `1e3eaeb3…` (REVIEW.md:76). The report phase then moved the state to `c803fe97…` (report README:10; the production run started at 18:21:50Z). So the report was rendered after the review.
  - `56ae875`, `999c84f` and `dfaa8bd` each commit report.md together with its integrity review.
  - `f96d969` was committed at 06:57:55Z and verify ran 06:58:02–06:58:24Z. The retrodiction review's NOTE 3 reads the commit's one hunk.
  - No review read the changes of `b002ba8` or `50ff09c` before their use. Later reviews compare digests, and the lock review's NOTE-4 reads the model table, which predates `50ff09c`.
  - `1cf99b4` was committed as "revision 1 as reviewed", with "review 1 verbatim". `a87e284` follows "Three independent read-only reviews".
- **Item 6 is complete where §8 relies on it.**
  - Among all the review files in the evidence of 101–105, only three are the operator's: 102's freeze and calibration REVIEW.md (line 3) and its contract README (line 15).
  - The last revisions were reviewed:
    - 103: `5a313d9`, verified with `9c18253` (GO);
    - 104: the re-check of `41f39e7` (GO);
    - 105: `fcd3524` and `b710470` (READY), and revision 6's diff (GO);
    - 102's plan: revision 10's `e2b8d12`, by a focused check.

    Only 102's design revisions 4–5 were not, as item 6 says.
  - No 103 code changed between `4177a69` and `56ae875`, so "103's last code fixes" (draft 272) holds.
- **§8 as a whole.**
  - No sentence turns a decision that the record gives to the reviewer or to the assistant into the authors'.
  - The §14 choices, and those taken under *do your thing*, stay Claude's. 101's decisions stay the reviewer's or depend on question 1.
  - Every act given to the authors is one that the records give to the user.
  - Of the 19 brackets, 16 name questions (1–10 and 13–15). Each of those questions exists in §9 and asks for what its bracket waits for. One bracket names the search's records, and two are placeholders (N3). Question 11 is named in the introduction.
- **The search bracket's condition is met.**
  - The search record committed in `58b3417` says that it is an AI search run by the assistant, under the protocol committed at `418f676` before any result was read (review:3–7).
  - It says that the verification passed the search with corrections, all of them applied (review:7–10).
  - It says that pages were read through a tool that answers targeted questions about them (review:221–224).
  - The verification says that the tool "answers questions about a fetched page with a small model" (verification:12).
- **Nothing has changed since the pins.** The audit and the review file are identical at `091d537` and at HEAD; draft v3 is identical at `bf5091d` and at HEAD. The census still holds: 132 commits from `a87e284` to `b7a5ebc`, 130 of them with the Claude trailer, and the two without it are `961e814` and `59d8ec4`.
- **The draft.**
  - **Statement.** Every unmarked sentence is §8's text, except the intended rewording of "every phase" (N1) and the search clause, now resolved (N6). The sentence on responsibility is pending.
  - **Exceptions.** §3 and Appendix B carry every exception that step 3 names:
    - 102's operator reviews, its human check, its launcher with the plan's rule and the fixes, and its design revisions 4–5;
    - 101's rendered report;
    - 103's V-fixes as a lapse, with "No deviation" kept.

    They also carry 101's freeze, 104's fixes, 101's closure and 102's final report.
  - **Items 15, 18 and 20** are applied, apart from N9.
  - **Wording.** The singular *the author* survives only in the internal header and in the statement's draft preamble (audit:549–550).
  - **Traces.** I opened all 33 hidden traces in these parts. Each supports its sentence, apart from N8 and line 886 (S2).
  - **Other claims checked:**
    - "verbatim for 102–105": every review file of 102–105 that I opened marks its reviews verbatim;
    - "until no blocking finding remained": the last review of each design had no blocker;
    - 105's cue shifts run from −3 to +2.
- **Checkers.**
  - `check_source_map.py` on the audit printed "checked 104 quotes, 222 citation groups, 57 commit hashes and 0 labels in 1 file(s), against d7c5e62 unless a citation names another commit" and PASS, and exited 0. No citation is unversioned: 191 are at `b7a5ebc`, 29 at `3863fa9`, 2 at `1cf99b4` and 1 at `53b1458`.
  - `check_paper_ii.py --pin bf5091d` on draft v3, run with `-B`, printed "checked 7 quotes, 129 citation groups, 7 commit hashes and 26 labels" and PASS.
- **Privacy.** Neither the audit nor the checked parts of the draft reproduce an e-mail address or a personal path. The git user name appears twice in the audit (83, 134), as its conventions say (52–53), and not in the draft.
