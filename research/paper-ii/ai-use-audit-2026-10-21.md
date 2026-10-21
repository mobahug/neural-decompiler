# Audit of paper II's statement on AI tools, 2026-10-21

**Status:** revision 4, a read-only audit drafted by the assistant (Claude) from the records. Revision 1 failed a
separate read-only review on two blockers; revision 2 applied every finding, and revision 2 passed its re-check with
notes, which revision 3 applies; revision 3 passed the final check of *What follows*, step 2, with notes, which
revision 4 applies (see *Review*). The audit changes no record. It checks the statement on AI tools in
paper II's draft v2 against the records of Experiments 101–105 and of the paper, and proposes a replacement. The
replacement statement cannot be completed until the author answers the questions in §9, and the statement must not be
frozen before then.

## 1. Purpose and method

The statement under audit is the paragraph *Use of AI tools (a draft, to be audited …)* of draft v2
(research/paper-ii/draft-v2-2026-10-21.md@3863fa9:41–57). It is unchanged at `b7a5ebc`, where it stands at lines 43–59
(research/paper-ii/draft-v2-2026-10-21.md@b7a5ebc:43–59). Paper II's README asks for this audit before any submission
(research/paper-ii/README.md@b7a5ebc:16–18), and so does item 10 of the v0 review's list for v1
(research/paper-ii/reviews.md@b7a5ebc:289).

The method is the first paper's audit's (research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:11–34). Each role is classed
in one of four ways:
- **AI-performed:** done by an AI assistant;
- **verification:** checked by AI agents;
- **human act:** done by the author, where the record shows it;
- **open:** the record cannot settle it; §9 asks.

Sources read:
- **The git history** from `a87e284`, the first commit of Experiment 101, to `b7a5ebc`, HEAD when this audit was
  drafted: 132 commits, with their authors, committers, co-author trailers and full messages (§3), and every ref,
  including one outside the branches (§2). HEAD moved from `418f676` to `b7a5ebc` while revision 1 was drafted; the
  pins stay at `b7a5ebc`, and later commits are not covered.
- **The records of 101–105:** the designs, design reviews, plans and implementation reviews under docs/superpowers/;
  the READMEs of 101 and 102; the authorization files of 102–105; the human linguistic checks of 102–105; the final
  reports, 101's closure and its lock decision memo; and the phase evidence, with the review prompts, the reviews and
  the launchers' run records.
- **The records around them:** the paper-readiness assessment of 2026-09-28; the research-state memo and its
  fact-check, the critical assessment of 101 and the 102 method surveys of 2026-10-14; and the C004 draft.
- **Paper II:** drafts v0–v2, its README, its reviews, the figures' commits and the literature-search protocol.
- **The first paper's audit and its review,** whose findings about the project's reviewer and the tools §2 checks for
  101–105.

Not read: anything under outputs/; the Claude Code session in which the work was directed, which is not part of the
record; and any notes kept outside the repository. Files that other work left uncommitted while this audit was drafted
are not sources, except the headers and reading notes of the new literature search's record and its verification,
which §8 names.

**Independence.** This audit was drafted by a subagent of the same Claude Code session, in the same scratchpad directory
that the records name for 101's launchers and reviews
(experiments/101-read-component-intervention/evidence/confirm-2026-10-14/production_run_20261014T174234317359Z.json@b7a5ebc:8)
and for the v1 review of paper II (research/paper-ii/reviews.md@b7a5ebc:310). The review of revision 1 ran in the same
session. Neither is independent of the work it audits.

**Conventions.** Citations are (path@commit:lines); commit messages are cited as (message of `hash`). No e-mail address
is reproduced: the trailers' address and the human-check files' checker field are cited, not copied. The repository's
git user name appears here, as in the first audit and its review; it must stay out of the anonymized build.

## 2. The tools and roles in the record

- **Anthropic's Claude, through Claude Code.** 130 of the 132 commits carry the trailer *Co-Authored-By: Claude Opus
  5.5*, and no commit carries another trailer value. The records call the assistant the operator:
  “Prepared by the operator (Claude, Opus 5.5).”
  (experiments/101-read-component-intervention/evidence/lock-2026-10-14/DECISION.md@b7a5ebc:3–4), and
  “It was written by the operator (Claude, an AI) on the user's authorization of 2026-10-14 to design the next
  experiment” (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:4–5).
  The authorizations record the user's answers from the Claude Code session
  (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:3–4). The reviews were
  written by Claude agents, for example “A separate Claude agent (Opus 5.5) wrote this review”
  (experiments/101-read-component-intervention/evidence/stage1-review-2026-10-14/REVIEW.md@b7a5ebc:3) and
  “The reviewer (an AI subagent) returned its findings as text”
  (experiments/104-read-specificity-controls/evidence/freeze-2026-10-19/integrity-review.md@b7a5ebc:1).
- **No other tool is named for the period.** No record names Codex, ChatGPT or any other AI tool as used for 101–105 or
  paper II. ChatGPT appears three times, each about the first paper or this audit: in the research-state memo's account
  of the first paper's process (research/synthesis/research-state-2026-10-14.md@b7a5ebc:307), in the memo's fact-check
  of that line (research/synthesis/checks/research-state-2026-10-14-verification.md@b7a5ebc:212), and in the v0
  review's request that this audit check whether ChatGPT held 101's reviewer role
  (research/paper-ii/reviews.md@b7a5ebc:289). The first audit's trailer-less Codex-period commits have no counterpart in
  the range: the only commits without the trailer are the two that the records give to the user (§3).
- **A Codex checkpoint.** One ref lies outside the branches, under refs/codex/turn-diffs/checkpoints/. It points to the
  tree of `ee89a7d` (2026-09-28 18:58, UTC+3), and the timestamp in its name is 2026-09-28 16:25:43 UTC. By its name it
  is a checkpoint written by a Codex tool, after the first audit's Codex period (2026-09-14 to 2026-09-16) and before
  101. It holds no content of 101–105, so the census stands; §9, question 2, asks about it.
- **The user.** Apart from one heading in 102's design (next item), every decision that the records of 102–105 give to
  a person is *the user's*. For 101, so are the stage-1 and confirmation authorizations and the lock and stage-1
  commits; no record names who authorized 101's freeze, calibration and lock runs (§3, §4). The human-check files name
  the checker as the repository identity mobahug and *the user*
  (experiments/102-blind-read-discovery-transfer/human-linguistic-check.json@b7a5ebc:4); the field also holds an e-mail
  address, which is not reproduced. The statement calls this person *the author*. No record says that the user is the
  paper's only author (§9, question 11).
- **The project's reviewer.** Only 101's records give decisions to *the reviewer*:
  - the design was “decided by the reviewer on 2026-10-02”
    (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:3), and
    “The reviewer authorized Experiment 101 on 2026-10-02 and decided §12 as proposed”
    (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:505);
  - the reviewer approved the form of the integrity gate G4 on 2026-10-05
    (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:10–11, 733–742), and
    the plan records the decision with “The reasons given”
    (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:735).

  The same records keep the reviewer apart from the user, whose one named step in the design is
  “The user commits the lock.”
  (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:353). They also use
  *the reviewer* for review agents. The plan's “same reviewer's re-check”
  (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:9) is, by its form, an
  AI plan review: the plan never calls its reviewer an AI, but its frame picks are
  “the tokenizer outcome both reviews reproduced”
  (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:139). When the README
  says the freeze was installed “before the reviewer had handed back”
  (experiments/101-read-component-intervention/README.md@b7a5ebc:111–112), the reviewer is the AI freeze review. No
  record gives the reviewer a decision made after 2026-10-05. 102's design keeps the heading
  “Decisions for the reviewer”
  (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:572), but says that
  nothing runs “until the user decides §14”
  (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:17), and its plan
  says “its §14 items are not decided by the user”
  (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:46).

  No record says who or what 101's reviewer was. On 2026-10-01 the author answered the first audit:
  “The project's reviewer is ChatGPT. The author consulted it and relayed its text.”
  (research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:280). The answer is in the present tense and names no period. It
  was committed in `4493745` at 14:12 (UTC+3) on 2026-10-01. On the same day 101's design had its three reviews
  (docs/superpowers/specs/2026-10-01-experiment-101-design-reviews.md@b7a5ebc:3–4), and at 22:58 it was committed as
  “A proposal for the reviewer's decision” (message of `a87e284`). 101's records use *the reviewer* as the first
  period's records did. Whether the answer covers 101's reviewer decisions of 2026-10-02 and 2026-10-05 is not recorded
  (§9, question 1).
- **Agentic plans.** The plans of 101 and 102 open with an instruction for agentic workers to use a subagent-driven
  skill (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:3;
  docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:3). 103–105 have no
  plan document; their designs and implementation reviews take its place.

## 3. The commits

- **Range.** 132 commits from `a87e284` to `b7a5ebc`, with author dates from 2026-10-01 to 2026-10-21 (UTC+3), on
  eleven days: 2026-10-01 (1), 10-02 (1), 10-05 (7), 10-14 (10), 10-15 (23), 10-16 (13), 10-17 (20), 10-18 (18), 10-19
  (23), 10-20 (5) and 10-21 (11). None is a merge. 101's phase commits were made on the branch exp101-phases, which ends
  at `a9b6b33`, an ancestor of HEAD. Under every ref, `a87e284` is the earliest commit that touches a 101 file.
- **Identity.** All 132 have mobahug as author and committer name, with one e-mail address, the same for both (not
  reproduced). Author and committer dates agree, except in two commits committed less than a minute after they were
  authored: `f7b8fbb` (03:48:43 and 03:49:11) and `3d79616` (09:22:11 and 09:23:00). As in the first audit, the
  identity does not show who made a commit.
- **Trailers.** 130 commits carry *Co-Authored-By: Claude Opus 5.5*. Two carry none:
  - `961e814`, 101's lock (preregistration-lock.json and preregistration.md), on 2026-10-14;
  - `59d8ec4`, 101's stage-1 files (the reference states and the prediction table), the same day.

  101's README says that the user committed both (experiments/101-read-component-intervention/README.md@b7a5ebc:5–6,
  93–96), and so does the C004 draft (research/claims/drafts/C004-draft-2026-10-14.md@b7a5ebc:19). `961e814`'s subject
  is word for word the commit command that the operator prepared for the user
  (experiments/101-read-component-intervention/evidence/lock-2026-10-14/DECISION.md@b7a5ebc:124). For `59d8ec4`, the
  stage-1 review gave the git commands without a message
  (experiments/101-read-component-intervention/evidence/stage1-review-2026-10-14/REVIEW.md@b7a5ebc:68–71). Its subject
  is the only one in the range with a spaced hyphen (stage 1 - reference states); the others use dashes or colons. This
  weakly supports the record's account that the user wrote it.
- **No earlier 101 design commit.** No ref holds a commit of 101's design before `a87e284`, which adds it at revision 3.
  Revisions 1 and 2 and their reviews survive only as the design's status and the companion file describe them
  (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:3–8;
  docs/superpowers/specs/2026-10-01-experiment-101-design-reviews.md@b7a5ebc:3–5).
- **Code.** Every commit in the range that touches src/ (25), tests/ (37), an experiment's run.py (23), a guarded
  launcher (18: 101's five evidence commits with per-phase launchers, and thirteen of 102–105's) or the figure scripts
  (2) carries the trailer.

**The records reserved for the user, and who committed them.**
- **101.** The plan's phase table gives the user the commits of the freeze file, the calibration file, the lock and the
  stage-1 files (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:344–347).
  The design names only the lock
  (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:353). The README says
  that the operator committed the freeze and calibration files, and the user the lock and the stage-1 files
  (experiments/101-read-component-intervention/README.md@b7a5ebc:93–96). So:
  - `a857f9a` (the freeze) and `d502777` (the calibration) were reserved for the user by the plan and committed by the
    operator, with the trailer. The freeze's install came before its review's hand-back:
    “the freeze install commit preceded its reviewer's hand-back”
    (experiments/101-read-component-intervention/evidence/closure-2026-10-14.md@b7a5ebc:156);
  - `961e814` and `59d8ec4` were committed by the user, by the record's account.
- **102.** The plan reserves for the user the MD-1 record, the discovery record, the lock with its preregistration and
  the stage-1 table
  (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:342–346), and the
  human check (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:313–318).
  The assistant committed all five, with the trailer, under the user's authorization
  (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:27–31):
  - `30856c4`, the human check;
  - `2e270d7`, `c5de9b7`, `2c79faf` and `c06f96a`, whose messages each say so, for example
    “Committed by the assistant on the user's authorization of 2026-10-17 (the plan reserves this commit for the user).”
    (message of `2e270d7`)

  The answer that authorized this calls it a documented deviation
  (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:19–20), and the final
  report lists it (experiments/102-blind-read-discovery-transfer/evidence/final-report-2026-10-17.md@b7a5ebc:54–57).
- **103–105.** No plan reserves records for them. Each authorization says that the assistant commits the records
  reserved for the user after AI integrity reviews, without listing them
  (experiments/103-multi-stage-read-discovery/evidence/authorization-2026-10-17.md@b7a5ebc:14–17;
  experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md@b7a5ebc:18–20;
  experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:17–21). The assistant committed the
  three human checks (`48c9593`, `591f194`, `09f9413`) and every phase record, all with the trailer.

## 4. What the author decided, by the record

The assistant recorded all of these from the session. Short answers are quoted verbatim.

**Goals and free-text instructions.**
- **The session goal** of 102–105:
  “do your thing and keep research ongoing until we get a breakthrough and answer to our question”
  (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:8–9).
- **101.** The records give the user two of 101's run authorizations: stage 1, on “run it after the re-check”
  (experiments/101-read-component-intervention/evidence/stage1-2026-10-14/README.md@b7a5ebc:4–5), and the confirmation,
  on “authorize confirm” (experiments/101-read-component-intervention/evidence/confirm-2026-10-14/README.md@b7a5ebc:4).
  The closure says that the user “authorized stage 1 and confirm”
  (experiments/101-read-component-intervention/evidence/closure-2026-10-14.md@b7a5ebc:5). No record names who
  authorized the freeze, calibration and lock runs: neither the README's phase list
  (experiments/101-read-component-intervention/README.md@b7a5ebc:48–66) nor the messages of their commits, `a857f9a`,
  `d502777`, `3621eec` and `249d8ce`, name one, and the lock's record explains
  “Why the lock ran before the user's decision.”
  (experiments/101-read-component-intervention/evidence/lock-2026-10-14/README.md@b7a5ebc:20). The user committed the
  lock and the stage-1 files (§3). The operator's decision memo had recommended both the lock as it stood,
  “Recommendation: no amendment; keep G4 as frozen.”
  (experiments/101-read-component-intervention/evidence/lock-2026-10-14/DECISION.md@b7a5ebc:42), and the re-check,
  “A short re-check before stage 1 is recommended.”
  (experiments/101-read-component-intervention/evidence/lock-2026-10-14/DECISION.md@b7a5ebc:99–100), and asked the user
  to push (experiments/101-read-component-intervention/evidence/lock-2026-10-14/DECISION.md@b7a5ebc:92–93).
- **102: the priority.** The user's priority of 2026-10-14 is recorded in two forms. Revision 1 of 102's design quotes
  its first part as the user's words:
  “prioritize proving that our decompilation method generalizes, rather than continually improving the explanation of
  one grammatical behavior”
  (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@1cf99b4:32–33), and gives
  its other three parts unquoted: compare against simple baselines, make the method for finding the circuit explicit,
  and assess individual predictions, not only aggregates
  (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@1cf99b4:33–34). From
  revision 2 on, the record is a paraphrase
  (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@53b1458:31–33), which
  revision 5 keeps:
  “prove that the decompilation method generalizes rather than keep improving the explanation of one behavior; compare
  against simple baselines; make the method for finding the circuit explicit; assess individual predictions, not only
  aggregates” (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:39–41).
  The first AI design review adds “The user asked for specificity controls.”
  (docs/superpowers/specs/2026-10-15-experiment-102-design-reviews.md@b7a5ebc:125). The design was written on the
  user's authorization of that day (§2).
- **102: the design.** On 2026-10-15 the user answered “do it!”
  (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:43) to the operator's
  recommendation “Approve 102 revision 4 and authorize only planning and implementation now”
  (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:43–44). The operator
  read this as authorizing planning and implementation and nothing else, with §14 not decided by the user
  (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:44–47).
- **105.** The user answered “okey go ahead”
  (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:52) to the assistant's proposal of a
  lower memory floor (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:47–51). The user
  also let the assistant stop MCP servers: “you can stop mcp servers, i can restart them just name which project you
  stop” (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:45–46). Then the overnight
  instruction:
  “do it work all night until its done , i go to sleep so if there is a decision to make check carefully and review
  choose recommended one and lets have a break through to finish finally this project to have something paper to show
  up” (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:54–56).

**The questions the assistant asked.** Each was asked with the AskUserQuestion tool, and sixteen answers are recorded.
The chosen options are:
- **102:** the human check, “I uphold all 17 ⚑ flags”
  (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:12); how far to run the
  phases, “All phases, autonomously (Recommended)”
  (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:18).
- **103:** the download, “Yes, download 410M (Recommended)”
  (experiments/103-multi-stage-read-discovery/evidence/authorization-2026-10-17.md@b7a5ebc:11–12); how the phases run,
  “Same as 102: autonomous (Recommended)”
  (experiments/103-multi-stage-read-discovery/evidence/authorization-2026-10-17.md@b7a5ebc:14–15); the human check, in
  four answers, “I uphold all 12 ⚑ flags”
  (experiments/103-multi-stage-read-discovery/human-linguistic-check.json@b7a5ebc:7), “Flag all 4 too”
  (experiments/103-multi-stage-read-discovery/human-linguistic-check.json@b7a5ebc:7),
  “Strict: flag all, add 166–189 (Recommended)”
  (experiments/103-multi-stage-read-discovery/human-linguistic-check.json@b7a5ebc:7) and
  “Flag the 5 likely/borderline (Recommended)”
  (experiments/103-multi-stage-read-discovery/human-linguistic-check.json@b7a5ebc:7).
- **104:** the follow-up, “Strong controls on 410M (Recommended)”
  (experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md@b7a5ebc:11), against three listed
  alternatives; the ranking control, “Separate verdict (Recommended)”
  (experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md@b7a5ebc:29), against two; the human
  check, “I uphold all 4 ⚑ flags”
  (experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md@b7a5ebc:42); the fourth answer,
  “Flag 188, 201, 203, 219 (Recommended)”
  (experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md@b7a5ebc:52).
- **105:** the follow-up, “New template, blind (Recommended)”
  (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:10), against three listed
  alternatives; the frame, “Prepositional frame (Recommended)”
  (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:34), against two; the human check,
  “Flag all 19 ⚑ (Recommended)” (experiments/105-cross-template-read/human-linguistic-check.json@b7a5ebc:7), against
  three, and “Keep 15, decline 446 (Recommended)”
  (experiments/105-cross-template-read/human-linguistic-check.json@b7a5ebc:7), against two.

So 12 of the 16 chosen options carry the mark *(Recommended)*. The alternatives are recorded for six answers (104's
first two and 105's four), and none of the unchosen alternatives carries the mark. For the other ten answers only the
chosen option is recorded. Four chosen options carry no mark: 102's check, 103's first two check answers and 104's
first check answer. No record shows the user declining a recommendation or a proposal of the assistant's.

**The human linguistic checks.**

| check | rows | flagged | kept | how it was decided |
|---|---|---|---|---|
| Experiment 102 | 60 | 17 | 43 | one answer upholding all 17 AI flags |
| Experiment 103 | 84 | 45 | 39 | four answers; the last flagged the five kept rows that an AI re-check rated comparable to flagged ones and kept the six it rated weak |
| Experiment 104 | 46, and spare 188 | 7, and 188 | 39 | two answers: the 4 AI flags upheld, then the 3 kept rows and spare 188 that an AI review rated comparable flagged, and the 5 rows it rated weaker kept |
| Experiment 105 | 84, and 16 alternates | 19, and 1 | 65, and 15 | two rounds: the 19 AI-flagged rows flagged; of the assistant's 16 alternates, the 1 that an AI advisory rated a likely flag declined, and the 9 it rated borderline kept |

The records are the four files' method fields
(experiments/102-blind-read-discovery-transfer/human-linguistic-check.json@b7a5ebc:326;
experiments/103-multi-stage-read-discovery/human-linguistic-check.json@b7a5ebc:7;
experiments/104-read-specificity-controls/human-linguistic-check.json@b7a5ebc:7;
experiments/105-cross-template-read/human-linguistic-check.json@b7a5ebc:7) and 105's alternates
(experiments/105-cross-template-read/human-linguistic-check.json@b7a5ebc:472–585). In every file each flagged row
carries an AI flag, with the reason *AI flag upheld by the user*, and no row offered as an AI flag was kept; 105's two
notes *(rewritten: clean)* are not flags. 102's record adds:
“It is not an independent line-by-line human review, and the record says so.”
(experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:32–33).

The AI flags did not all come from advisory reviews:
- In 103, the decisions' rounds give 22 of the 45 flags to the assistant's application of the reciprocal rule to every
  row, 12 to revision 3's list, 4 to an implementation review, 2 to revision 4's new candidates and 5 to an AI
  re-check's advisory (experiments/103-multi-stage-read-discovery/human-linguistic-check.json@b7a5ebc:8–525).
- 102's came from its design's §15 and from plan review 3
  (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:611–614;
  experiments/102-blind-read-discovery-transfer/README.md@b7a5ebc:110–119).

No human linguistic check is recorded for 101's frames. Its candidates were written in the AI-drafted design
(docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:385–419), and some were
replaced after AI review flags:
“The eight candidates whose adjective is more than one token, the seven flagged picks and five noun-like or predicative
backups are replaced.”
(docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:500–501). The 36 frames
were then the first 36 eligible candidates, chosen by the tokenizer alone
(docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:533–536).

## 5. What AI did, activity by activity

| activity | what the record shows | class |
|---|---|---|
| the second series and Experiment 101 | 101's design states the series' question and takes 101's test from the paper-readiness assessment (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:22–37), an assistant-drafted document (research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:91). That assessment answers “four questions the project's reviewer set after the claim work” (research/synthesis/paper-readiness-2026-09-28.md@b7a5ebc:6); the fourth asks “Is any missing causal evidence important enough to justify a new experimental sequence before writing?” (research/synthesis/paper-readiness-2026-09-28.md@b7a5ebc:10), and the test is part of its answer (research/synthesis/paper-readiness-2026-09-28.md@b7a5ebc:333–349). 101's design was “A proposal for the reviewer's decision” (message of `a87e284`), and the reviewer authorized the experiment (§2). | AI-performed (the assessment, the test and the design); the questions and the decision: the reviewer's, open |
| priorities and follow-ups, 102–105 | The user's priority of 2026-10-14, its first part quoted as the user's words (§4). AI-written inputs of the same day proposed related questions: a head-to-head with generic, automatable approaches, the same motif in Pythia-160M, and automated rediscovery (research/synthesis/research-state-2026-10-14.md@b7a5ebc:433–444, 452–459, 474–478). The critical assessment of 101 was written “as input to the user's decisions on C004 and the next experiment” (research/synthesis/exp101-critical-assessment-2026-10-14.md@b7a5ebc:3–4). Each later follow-up was proposed by the assistant and chosen or approved by the user (§4). | human act (choices among AI proposals); the priority's origin: open |
| designs, discovery procedures and decision rules | Every design commit carries the trailer. MD-1 was first proposed by a Claude survey agent (research/synthesis/exp102-surveys/README.md@b7a5ebc:3–6; research/synthesis/exp102-surveys/survey-160m-discovery-2026-10-14.md@b7a5ebc:153–155). MD-2 followed 102's failure and the assistant's post-closure diagnostic (message of `2e1a9bb`). 102's §14 decisions, MD-1's rules among them (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:575–576), are among the “Defaults taken under the user's delegation” (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:37), of which the record says “The user did not answer these individually” (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:39). 103's design lists MD-2's rules and the confirmation criteria among the choices it says were made under the session goal's *do your thing* (docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md@b7a5ebc:421–429), and 104's and 105's designs list theirs (docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md@b7a5ebc:348–352; docs/superpowers/specs/2026-10-19-experiment-105-cross-template-read-design.md@b7a5ebc:656–667). The user decided the design questions put to them (§4). | AI-performed; taken under the assistant's reading of the session goal (question 14); 101's decisions: the reviewer's, open |
| candidate sentences | Written in the AI-drafted designs: 101's 60 (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:385–419), some replaced after AI review flags (§4), of which 102 used 13 (experiments/102-blind-read-discovery-transfer/evidence/freeze-2026-10-17/REVIEW.md@b7a5ebc:10–12); 102's (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:598–656); 103's (docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md@b7a5ebc:75–89); 104's (docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md@b7a5ebc:117–124); and 105's (docs/superpowers/specs/2026-10-19-experiment-105-cross-template-read-design.md@b7a5ebc:242–244, 649–650). 105's alternates were written by the assistant (experiments/105-cross-template-read/human-linguistic-check.json@b7a5ebc:7). | AI-performed |
| human linguistic checks | §4; none is recorded for 101. | human act, by choosing among AI-offered options |
| code, tests, launchers, figure scripts | Every such commit carries the trailer (§3). | AI-performed |
| running the phases | 102–105 ran autonomously under the user's authorizations (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:17–26; experiments/103-multi-stage-read-discovery/evidence/authorization-2026-10-17.md@b7a5ebc:14–17; experiments/104-read-specificity-controls/evidence/authorization-2026-10-18.md@b7a5ebc:18–20; experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:17–21). 101's production runs used launchers kept in the operating session's scratchpad (experiments/101-read-component-intervention/evidence/confirm-2026-10-14/production_run_20261014T174234317359Z.json@b7a5ebc:8); the records give the user its stage-1 and confirmation authorizations and name no authorizer for its freeze, calibration and lock runs (§4). | AI-performed; the authorizations of 102–105 and of 101's stage 1 and confirmation: human act; 101's other authorizations and the experiment's: open |
| preregistration locks | Each lock's content was written by its runner's lock phase from committed records; who committed each is in §3. | AI-performed; 101's lock commit: human act |
| verification | Separate Claude agents, briefed and launched by the operating session, reviewed the designs and implementations revision by revision, usually after each revision was committed, and the phase records before their commits (§6, item 6). The briefs are recorded for 101 (experiments/101-read-component-intervention/evidence/freeze-review-2026-10-14/PROMPT.md@b7a5ebc:1–3, 8). Later review records say “The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim.” (experiments/104-read-specificity-controls/evidence/freeze-2026-10-19/integrity-review.md@b7a5ebc:1). The reviewers worked in the session's scratchpad (experiments/101-read-component-intervention/evidence/freeze-review-2026-10-14/REVIEW.md@b7a5ebc:3–8; research/paper-ii/reviews.md@b7a5ebc:310). For 101's plan and implementation only the reviews' verdicts are in the repository, in the plan (docs/superpowers/plans/2026-10-05-experiment-101-read-component-intervention-plan.md@b7a5ebc:648–650) and in commit messages (message of `4795f19`), so for 101 the claim that Claude agents reviewed them rests on those messages and on the plan's form; its design reviews are condensed: “Each is condensed from that message” (docs/superpowers/specs/2026-10-01-experiment-101-design-reviews.md@b7a5ebc:5). The exceptions are in §6, item 6. | verification |
| analysis and outcome labels | The runners computed every score and label, and the reports recomputed them from the saved measurements (experiments/102-blind-read-discovery-transfer/evidence/final-report-2026-10-17.md@b7a5ebc:5–6; experiments/103-multi-stage-read-discovery/evidence/final-report-2026-10-18.md@b7a5ebc:153; experiments/104-read-specificity-controls/evidence/final-report-2026-10-19.md@b7a5ebc:253–254; experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@b7a5ebc:11–12); for 101, the confirmation review recomputed the label (experiments/101-read-component-intervention/evidence/closure-2026-10-14.md@b7a5ebc:9–10). The rules were drafted by the assistant. | AI-performed; the rules' adoption: under the assistant's reading of the session goal (102–105), by the reviewer (101, open) |
| diagnostics and surveys | 101's post-hoc checks, its critical assessment and the 102 surveys (message of `b821773`); the research-state memo (message of `283aa46`); 102's post hoc analysis (message of `fb2d02e`) and its post-closure diagnostic (message of `fc7acf9`). | AI-performed |
| interpretation | The final reports were written by the assistant, for example “This final report was written by the assistant (Claude).” (experiments/103-multi-stage-read-discovery/evidence/final-report-2026-10-18.md@b7a5ebc:10); so were 101's closure and the C004 draft, whose registration is the user's to decide (research/claims/drafts/C004-draft-2026-10-14.md@b7a5ebc:8–9) and has not been decided. | AI-performed; claim decisions: none made |
| literature | The related work follows the first paper's literature review (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:515–517), whose agents “read the sources partly through a tool that summarizes pages” (research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:90), and which AI agents verified; some works were read only from their abstracts (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:515–517). Paper II's targeted search was not done at `b7a5ebc`; its protocol gives it to the assistant and an AI verification pass (research/paper-ii/literature-review/protocol-2026-10-21.md@b7a5ebc:7–8). It has since run (§8). | AI-performed |
| the manuscript and figures | Drafts v0–v2 were written by the assistant (research/paper-ii/README.md@b7a5ebc:6–7) after the overnight instruction, between `95f93c8` and `b7a5ebc`; each draft had an AI review (research/paper-ii/reviews.md@b7a5ebc:5, 292, 429); the title follows two AI reviews (research/paper-ii/reviews.md@b7a5ebc:124–125, 415). TMLR appears only in AI-written text: review notes and to-do lists (research/paper-ii/reviews.md@b7a5ebc:261, 290, 534; research/paper-ii/draft-v2-2026-10-21.md@b7a5ebc:5–9). The figures are drawn by scripts the assistant wrote and ran (message of `83606bc`). | AI-performed; the decision to write the paper, its framing and venue: open |
| the statement on AI tools | Written by the assistant. Its second half is the v0 review's replacement text (research/paper-ii/reviews.md@b7a5ebc:120), and its figure clause the v1 review's (research/paper-ii/reviews.md@b7a5ebc:412). | AI-performed |
| the repository | Every commit is under the repository identity. The records give pushing to the user (experiments/101-read-component-intervention/evidence/freeze-2026-10-14/README.md@b7a5ebc:15; experiments/101-read-component-intervention/evidence/lock-2026-10-14/DECISION.md@b7a5ebc:92–93), and 105's overnight rules exclude pushes (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:59–60). The local remote-tracking refs show origin/main at `96f0cc8`, which holds `a87e284`, `516df20` and `96f0cc8`; exp101-phases at `a9b6b33`; and c004-exp102-design at `c97b866`. The records say that `59d8ec4` was “committed and pushed” (experiments/101-read-component-intervention/evidence/closure-2026-10-14.md@b7a5ebc:152) before the confirmation's ledger was written, and that `a9b6b33` is on origin (research/claims/drafts/C004-draft-2026-10-14.md@b7a5ebc:24). Who pushed is not recorded. | open |

## 6. The statement against the record, claim by claim

1. “Generative AI tools were used extensively. Anthropic's Claude, through the Claude Code agent,”
   (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:42–43) **Supported** (§2). The records name the model throughout
   as Claude Opus 5.5. Whether another AI tool contributed, for example as 101's reviewer, is open (§9, questions 1–2).
2. “proposed the experimental designs and the options among them”
   (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:43) **Supported, and understated.** Claude drafted the designs,
   including both discovery procedures, which are the paper's subject, and their thresholds, and the preregistrations
   and decision rules; and it made the design choices that the records list as taken under the session goal (§5 and
   item 11). For 101 the options were put to the project's reviewer
   (docs/superpowers/specs/2026-10-01-experiment-101-read-component-intervention-design.md@b7a5ebc:423).
3. “wrote the analysis code and tests” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:43) **Supported** (§3).
4. “ran every phase of every experiment (including each single confirmation run, under protocols frozen before the
   run)” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:43–44) **Supported** (§5). Each lock was committed before
   its confirmation ran once: 101's `961e814` (confirm at `59d8ec4`), 102's `2c79faf` (stage 2 at `c06f96a`), 103's
   `ebcae3d` (result `1a19d0c`), 104's `d73568f` (confirm at `d73568f`, result `ab10ec0`) and 105's `d67befe` (result
   `24b0b46`). The deviations and lapses are in the draft's Appendix B
   (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:652–667).
5. “drafted the reports and this manuscript, and wrote and ran the scripts that draw its figures from the committed
   records” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:44–45) **Supported** (§5). It leaves out the exploratory
   diagnostics and surveys that preceded the designs, the literature review the related work rests on, the paper's
   title, which follows two AI reviews, and this statement itself (§5).
6. “as separate read-only instances, reviewed the designs, implementations and every committed record”
   (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:45–47) **Contradicted in part.** Most reviews were by separate
   Claude agents, briefed and launched by the operating session (§5). The exceptions, by kind:
   - **Phase records and their code.**
     - 102's freeze, contract and calibration records were reviewed by the operator itself:
       “An AI review (Claude, the operator), not human validation.”
       (experiments/102-blind-read-discovery-transfer/evidence/freeze-2026-10-17/REVIEW.md@b7a5ebc:3;
       experiments/102-blind-read-discovery-transfer/evidence/calibrate-2026-10-17/REVIEW.md@b7a5ebc:3), and
       “an AI review by the operator, not human validation”
       (experiments/102-blind-read-discovery-transfer/evidence/contract-2026-10-17/README.md@b7a5ebc:15).
     - 102's human check has no recorded review: `30856c4` holds only the check file and the authorization, and its
       message names no review (message of `30856c4`).
     - 101's freeze was installed before its review's hand-back (§3).
     - 103's V-fixes, `4177a69`, changed run.py and read_chain.py and were committed at 18:34:24 (UTC+3) on
       2026-10-18. The freeze ran at `48c9593` four seconds later (its run record is stamped 15:34:28 UTC), and only the
       freeze's integrity review then read the V-fix diffs
       (experiments/103-multi-stage-read-discovery/evidence/freeze-2026-10-18/integrity-review.md@b7a5ebc:11, 62–67).
       103's final report says
       “an independent AI integrity review recomputed every record before its commit”
       (experiments/103-multi-stage-read-discovery/evidence/final-report-2026-10-18.md@b7a5ebc:151) and
       “No deviation from the design occurred in any phase.”
       (experiments/103-multi-stage-read-discovery/evidence/final-report-2026-10-18.md@b7a5ebc:154); the first holds
       for records, not for this code, and the second for the design.
     - 104's runner fixes and check-file wording fixes
       “were committed and used by the freeze before an independent review had seen them”
       (experiments/104-read-specificity-controls/evidence/final-report-2026-10-19.md@b7a5ebc:256–257).
     - 101's rendered report, report.md, copied as final-report-2026-10-14.md
       (experiments/101-read-component-intervention/evidence/report-2026-10-14/README.md@b7a5ebc:8–10), was rendered
       after the confirmation review, which describes it only prospectively
       (experiments/101-read-component-intervention/evidence/confirmation-review-2026-10-14/REVIEW.md@b7a5ebc:335), and
       committed in `a9b6b33` without a review of its own; the closure lists none
       (experiments/101-read-component-intervention/evidence/closure-2026-10-14.md@b7a5ebc:154–155). For 102–105 the
       rendered report was reviewed before its commit
       (experiments/102-blind-read-discovery-transfer/evidence/confirm-2026-10-17/integrity-review.md@b7a5ebc:1), as
       the messages of `56ae875`, `999c84f` and `dfaa8bd` record.
     - 102's guarded launcher: its plan says the launchers are written with their phases,
       “each reviewed before its phase”
       (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:956–958), and an
       AI implementation review said “Each needs its own review before its phase.”
       (docs/superpowers/plans/2026-10-15-experiment-102-implementation-reviews.md@b7a5ebc:312). The record shows a
       self-test (message of `b5703f1`) and no separate review before its first use. Of its three fixes, `b002ba8` and
       `50ff09c` had only the operator's own checks
       (experiments/102-blind-read-discovery-transfer/evidence/freeze-2026-10-17/REVIEW.md@b7a5ebc:16–22;
       experiments/102-blind-read-discovery-transfer/evidence/contract-2026-10-17/README.md@b7a5ebc:3–10); `f96d969`
       was committed and used by the verify run before the independent retrodiction integrity review read it
       (experiments/102-blind-read-discovery-transfer/evidence/retrodict-2026-10-17/integrity-review.md@b7a5ebc:55,
       65–67). Later integrity reviews read parts of the launcher
       (experiments/102-blind-read-discovery-transfer/evidence/lock-2026-10-17/integrity-review.md@b7a5ebc:53), but none
       reviewed it before its first use.
   - **Design and implementation revisions.** These were usually reviewed after their commits; 102's design revision 1
     was committed together with its review (message of `1cf99b4`), and 101's design entered at revision 3, after its
     three reviews (message of `a87e284`). For example:
     - 103's design revision 1 ends “Proposed; AI review next.” (message of `2e1a9bb`); its revision 1 and its
       implementation `50a5294` each had a review afterwards
       (docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md@b7a5ebc:4–10), the
       implementation's committed the next day in `5eefadf`;
     - so did 104's (docs/superpowers/specs/2026-10-18-experiment-104-read-specificity-design.md@b7a5ebc:4–10), 105's
       (docs/superpowers/specs/2026-10-19-experiment-105-cross-template-read-design.md@b7a5ebc:14–17), 102's plan and
       implementation
       (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:9–18), and 101's
       implementation, reviewed after `af06afb`, `439ac3c` and `aec5311` (message of `4795f19`);
     - 102's design: “Revisions 4 and 5 have not been re-reviewed as a whole.”
       (docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md@b7a5ebc:14);
     - for 101's plan and implementation only the reviews' verdicts are in the repository (§5).
   - **Paper records.**
     - Draft v1, with Figures 1–4 and their scripts, was committed before its review:
       “v1 still awaits its own AI review.” (message of `83606bc`); the review followed in `b09e841`.
     - Draft v2 was committed before its review (message of `e041ef7`), and its second commit says so:
       “before its AI review” (message of `3863fa9`); the review followed in `b7a5ebc`.
     - The literature-search protocol, `418f676`, has no recorded review: it plans a verification of the search, not of
       itself (research/paper-ii/literature-review/protocol-2026-10-21.md@b7a5ebc:7–8), and the v2 review only notes
       its commit (research/paper-ii/reviews.md@b7a5ebc:455).
   - **Analyses and reports with no review of their own.**
     - 101's closure, `a9b6b33`: the confirmation review asked for additions to it
       (experiments/101-read-component-intervention/evidence/confirmation-review-2026-10-14/REVIEW.md@b7a5ebc:305, 324),
       but no review of the closure itself is recorded.
     - 102's final report: the confirmation's review covers its result and rendered report only, as its header says:
       “The independent AI integrity review of confirm-result.json and report.md”
       (experiments/102-blind-read-discovery-transfer/evidence/confirm-2026-10-17/integrity-review.md@b7a5ebc:1).
     - 102's two exploratory notes (message of `fb2d02e`) and (message of `fc7acf9`).
     - 101's critical assessment, “an analysis, not a review”
       (research/synthesis/exp101-critical-assessment-2026-10-14.md@b7a5ebc:4), its post-hoc checks, and the 102
       surveys, which are “not reviews” (research/synthesis/exp102-surveys/README.md@b7a5ebc:5), all in `b821773`.
7. “The author set the research priority (that the method of finding the mechanism be made explicit and shown to
   generalize)” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:47–48) **Supported as the record's attribution; its
   origin is open.** The record quotes the generalization part as the user's words; the other parts, including the two
   the statement leaves out (simple baselines and individual predictions), are the assistant's account; and from 102's
   design revision 2 on the whole is a paraphrase (§4). AI-written inputs of the same day proposed related questions
   (§5). §9, question 4.
8. “chose each follow-up and each option put to them among options the assistant proposed”
   (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:48) **Partly supported.**
   - 104 and 105: chosen among four listed options (§4).
   - 103: a yes to the assistant's proposal of a multi-stage procedure on Pythia-410M, asked as a download question;
     the alternatives are not recorded (§4).
   - 102: the record shows an authorization to design the next experiment and a *do it!* to the operator's
     recommendation to approve design revision 4 and authorize only planning and implementation, not a choice among
     recorded options (§4).
   - 101: the experiment was authorized by the reviewer (§2).
9. “recorded verbatim in each experiment's authorization file”
   (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:48–49) **Partly supported.** 102–105 have authorization files with
   verbatim answers. 101 has none: its authorizations are in its evidence READMEs. 102's *do it!* is in its plan, and
   the human-check answers of 103 and 105 are in their check files (§4).
10. “in every recorded case where the assistant marked an option as recommended, the author chose it”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:49–50) **Supported, within what is recorded.** 12 of the 16
    chosen options carry the mark, and where alternatives are recorded none of them does; for ten answers they are not
    recorded. The recommendations outside the questions were followed too: 101's lock and re-check, 102's *do it!*,
    105's memory floor. No record shows a declined recommendation (§4).
11. “delegated the remaining design choices to the assistant (listed in each design)”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:50) **Partly supported; understated.**
    - The lists exist for 103–105 in their designs (§5). 102's design lists its choices as decisions for the reviewer;
      its authorization records them, with the plan's operator defaults, as defaults the assistant took under the
      user's delegation, which the user did not answer individually
      (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:37–46). 101 had no
      delegation (§2).
    - The delegation is the assistant's reading of the session goal, *do your thing and keep research ongoing* (§4),
      not a recorded grant of these choices: the 102 authorization names its defaults after it
      (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:37), and 103's design
      calls its list design choices made under it
      (docs/superpowers/specs/2026-10-17-experiment-103-multi-stage-read-discovery-design.md@b7a5ebc:423).
    - The choices include both procedures' rules and thresholds and the confirmation criteria, that is, the
      preregistered decision rules (§5). §9, question 14.
12. “for 105's last phases delegated each decision to the reviewed, recommended option”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:50–51) **Supported** (§4), and the authorization says how the
    assistant applied it (experiments/105-cross-template-read/evidence/authorization-2026-10-19.md@b7a5ebc:58–60).
    Paper II's drafts were written after the same instruction (§5).
13. “The author made the keep-or-flag decisions of the human linguistic checks of 102–105”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:51–52) **Supported**, as choices among options the assistant
    offered; 102's record says its check was not a line-by-line review (§4).
14. “on sentences the assistant wrote” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:52) **Supported** (§5).
15. “each time flagging exactly the rows the advisory AI review flagged”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:52–53) **Supported for the rows offered as flags; it needs two
    qualifications.**
    - Not all the AI flags came from advisory reviews: in 103, 22 of the 45 came from the assistant's application of
      the reciprocal rule to every row, and 102's came from its design and a plan review (§4).
    - In three later rounds the AI advisories also rated rows weak, weaker or borderline, and the user kept those, as
      the recommended option proposed: six rows in 103, five in 104 and nine alternates in 105 (§4). In 103 the user
      flagged four rows rated borderline; in 105 kept nine rated borderline. What each answer followed was the option
      offered, not a rating threshold.
16. “no human linguistic check is recorded for 101's frames”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:53) **Supported** (§4).
17. “The author authorized 102–105” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:53–54) **Supported, with what
    the authorizations covered.** 102's phases were authorized together, changing the design's rule that each be
    authorized separately
    (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:24–26). 103–105 were
    authorized before their designs existed, to be designed, AI-reviewed, implemented and run autonomously (§4). The
    only recorded answer to a recommendation to approve a design is 102's: “do it!”
    (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:43) to
    “Approve 102 revision 4 and authorize only planning and implementation now”
    (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:43–44), which the
    operator read as authorizing planning and implementation only, with §14 undecided
    (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:43–47). No record
    shows an approval of 103's, 104's or 105's design.
18. “101's design and authorization are recorded as the project's reviewer's (its design, §14)”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:54) **Partly supported.** The design decision, the experiment's
    authorization and G4's form are the reviewer's (§2). The records give the user 101's stage-1 and confirmation
    authorizations, name no authorizer for its freeze, calibration and lock runs, and say that the user committed its
    lock and stage-1 files (§3, §4).
19. “and who held that role, and whether another AI tool proposed its decisions as the first paper's audit found for
    that role, is for the audit to confirm” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:54–56) **Not settled by
    the record.** No record names the reviewer (§2). Only the author can answer (§9, question 1).
20. “The assistant also committed the records the plans reserved for the author, each after an AI integrity review”
    (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:56–57) **Contradicted for 101; partly supported for 102–105.**
    - 101: the user, not the assistant, committed the lock and the stage-1 files; the operator committed the freeze and
      calibration files that the plan's table reserved for the user, the freeze before its review's hand-back (§3).
    - 102: the four reserved records were each committed after an independent AI integrity review
      (experiments/102-blind-read-discovery-transfer/evidence/final-report-2026-10-17.md@b7a5ebc:56); the human check,
      also reserved for the user, has no recorded review (item 6).
    - 103–105: no plan reserves records (§3); 104's check-file wording fixes were committed before any independent
      review (item 6).
21. “No human expert has reviewed the work.” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:57) **Supported**
    (experiments/102-blind-read-discovery-transfer/evidence/authorization-2026-10-17.md@b7a5ebc:34–35;
    experiments/105-cross-template-read/evidence/final-report-2026-10-21.md@b7a5ebc:9–10).

**The rest of the draft.** Three passages of the method text in §3 make the same claims:
- “the author authorized each experiment and decided the options put to them”
  (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:210): for 101 the record gives these to the reviewer (item 18).
- “in each of 102–105 the author flagged exactly the rows the advisory AI review flagged”
  (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:211–213): it needs item 15's qualifications.
- “Every committed record had an independent AI integrity review”
  (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:225), with
  “the records note two exceptions to review-before-commit” (research/paper-ii/draft-v2-2026-10-21.md@3863fa9:226):
  item 6 lists the further exceptions.

The draft's *the author* is singular. In an anonymous submission it reveals a single author, as the first audit found
for the first paper (research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:206–207).

## 7. What the record cannot settle

- **101's reviewer:** who or what authorized 101 and decided its design on 2026-10-02 and G4's form on 2026-10-05;
  whether the author's answer of 2026-10-01 to the first audit covers those decisions; and whether the rulings and
  reasons were relayed from another AI tool.
- **101's origin:** the record gives the paper-readiness assessment's four questions to the project's reviewer; it does
  not show who chose the assessment's test as Experiment 101, or who set the second series' question.
- **101's freeze, calibration and lock runs:** no record names who authorized them.
- **101's frames:** whether any person checked the candidate sentences, which were revised after AI review flags, or the
  36 frames, which the tokenizer selected.
- **Other AI tools:** none is named for the period; a Codex checkpoint of 2026-09-28 exists; the record cannot show
  whether the user consulted another tool before answering.
- **The priority:** whether the words that 102's first design revision quotes as the user's are the author's, and
  whether the other parts and the request for specificity controls were.
- **102's do it!:** whether it approved revision 4 and its §14, or only planning and implementation, as the operator
  read it.
- **The delegation:** whether *do your thing* was meant to leave to the assistant the choices that the designs and
  authorizations list under it, and whether the author read those lists.
- **The unrecorded alternatives** of ten answers, and whether any was marked *(Recommended)*.
- **How the human checks were made:** row by row, or by adopting the offered set, beyond 102's own note.
- **What the author read or checked:** the record shows the questions and the frame tables put to the user, not whether
  the user read the designs, the reviews, the results or the drafts.
- **Who pushed** the branches.
- **The paper:** who decided to write paper II, its framing and its venue; the record shows only the overnight
  instruction and the AI reviews' suggestions (§5).
- **The authors:** whether the user is the paper's only author, and whether anyone else acted as the user.

## 8. A proposed statement, and what follows

This follows the record. Each bracket names what it waits for: a question of §9 or, for the targeted search, that
search's records. The answers to questions 2, 3, 7 and 10 may add sentences to the AI part or to the authors' part, and
their placeholder brackets mark where. Every sentence that gives an act to the authors gives them what the records give
to *the user*, and so also waits for question 11. None of the variants for 101 is the record's account until the
author answers question 1. The statement as a whole waits for question 12.

> **Use of AI tools.** Generative AI tools were used extensively in this work: Anthropic's Claude (Claude Opus 5.5),
> through the Claude Code agent[questions 1–2: , and OpenAI's ChatGPT and Codex, if the author's answers confirm
> them]. [question 2: what any other AI tool contributed, and to what.] Claude proposed each experiment's design and
> the options put to the authors or, for Experiment 101, to the project's reviewer [question 1]. It drafted the designs, including
> the two discovery procedures tested here and their thresholds, the preregistrations and the decision rules, and it
> made the design choices that the designs and authorizations list[question 14: as taken under the authors' general
> instruction to continue the research, which the authors did not decide individually]. It wrote the candidate
> sentences, the analysis code, the tests and the guarded launchers; ran every phase of every experiment, each single
> confirmation run after that experiment's preregistration lock had been committed; ran the exploratory
> diagnostics and surveys that preceded later designs; drafted the experiment reports, this manuscript and this
> statement; and wrote and ran the scripts that draw the figures from the committed records. The related-work summaries
> rest on a literature review that AI agents performed, reading the sources partly through a page-summarizing tool, and
> that AI agents verified[the search's records: , and on a targeted search that Claude performed, under a protocol
> committed before any result was read, reading the pages through a tool that answers questions about them with a small
> model, and that an AI verification pass checks]. Separate read-only Claude agents, briefed and launched by the
> operating session, reviewed the designs and the implementations revision by revision (usually after each revision was
> committed; for Experiment 101, the design reviews are kept condensed and name no model, and for its plan and
> implementation only the reviews' verdicts are recorded) and each experiment's phase records before their commits.
> Appendix B lists the exceptions: the operating session reviewed three records of Experiment 102 itself; Experiment
> 102's human linguistic check and Experiment 101's rendered report had no recorded review, and Experiment 102's guarded
> launcher had none of its own before its first use; revisions 4 and 5 of Experiment 102's design were not re-reviewed
> as a whole; Experiment 101's closure and Experiment 102's final report had no review of their own; and some code
> fixes and records were committed, or used by a phase, before their review. [the authors' part, below; each of its
> brackets names its question] No human expert has reviewed the work. [question 12: The authors take full
> responsibility for the manuscript.]

The authors' part for 102–105, as the records give it:

> [question 4: The authors set the priority that the discovery method be made explicit, compared with simple baselines
> and shown to generalize, and that individual predictions be assessed, not only aggregates.] [question 3: who set the
> second series' question and chose Experiment 101 as its first test.] The authors authorized Experiments 102–105 to be
> designed, implemented and run (and, for 103–105, AI-reviewed), each phase when its gate passed[questions 5 and 8: ;
> no design was approved as a whole], and answered the questions Claude asked them. [question 6: They chose among the
> options Claude offered; in every recorded case in which Claude marked an option as recommended, they chose it.] For
> the last phases of Experiment 105 they delegated each decision to the reviewed, recommended option. They made the
> keep-or-flag decisions of the human linguistic checks of Experiments 102–105, each time flagging the rows Claude
> offered as flags (in its designs, its application of the check's rules and its advisory reviews)[question 7: whether
> each check judged the rows one by one or adopted the offered flags]. [question 15: No human linguistic check of
> Experiment 101's frames is recorded.] [question 9: Claude committed the records reserved for the authors in 102–105,
> on their authorization.] [question 10: who decided to write this paper, its title and framing, and its venue.]

The variants for 101 (question 1):
- **A. If 101's reviewer is the author.** *The authors also authorized Experiment 101, decided its design questions and
  the form of its integrity gate, authorized its stage 1 and its single confirmation run [question 13: and its freeze,
  calibration and lock runs], and [question 9: committed its preregistration lock and prediction table].*
- **B. If 101's reviewer is an AI assistant the author consulted.** *For Experiment 101, [question 1: ChatGPT, or the tool the author names], which the authors
  consulted as a reviewer, proposed the decisions that the records give to the project's reviewer (authorizing the
  experiment, its design decisions and the form of its integrity gate), and the authors adopted them; the authors
  authorized its stage 1 and its single confirmation run [question 13: and its freeze, calibration and lock runs], and
  [question 9: committed its preregistration lock and prediction table].*
- **C. If 101's reviewer is another person.** Authorship or acknowledgment under the venue's criteria must be settled
  first.

The method text, for the draft's §3:

> The project used AI assistants throughout (see the statement on AI tools). Claude, through Claude Code, drafted each
> design, implemented it and ran every phase. Separate read-only Claude agents, briefed and launched by the operating
> session, reviewed the designs and the implementations revision by revision (usually after each revision was
> committed; for Experiment 101, the design reviews are kept condensed and name no model, and for its plan and
> implementation only the reviews' verdicts are recorded) and each experiment's phase records before their commits; the
> operating session reviewed Experiment 102's freeze, contract and calibration records itself. Appendix B lists the
> other exceptions: Experiment 102's human linguistic check and Experiment 101's rendered report had no recorded review,
> and Experiment 102's guarded launcher had none of its own before its first use; revisions 4 and 5 of Experiment 102's
> design were not re-reviewed as a whole; Experiment 101's closure and Experiment 102's final report had no review of
> their own; and some code fixes and records were committed, or used by a phase, before their review. The authors
> authorized Experiments 102–105 and answered the questions Claude asked them; [question 1: Experiment 101, variant A
> or B; under C, to be settled first].

**The search's records.** The targeted search has run since the pin. Its record,
research/paper-ii/literature-review/review-2026-10-21.md, and the AI verification pass run on it,
research/paper-ii/literature-review/verification-2026-10-21.md, were both uncommitted when this revision was drafted,
and other work was still revising them. Only their headers and reading notes were read for this audit. The search's
header says it is an AI search run by the assistant under the protocol committed at `418f676` before any result was
read, and that the verification returned *pass with corrections*, which the search's record applies. Its reading note
records that pages were read through a tool that answers targeted questions about them, so that its paraphrases rest
partly on summaries; the verification adds that the tool answers questions about a fetched page with a small model.
The bracket waits for both records to be committed; then they should be cited by path and commit, and the reading note
re-read.

**The venue.** If paper II goes to TMLR, the first audit's account of TMLR's rules as of 2026-10-01 applies
(research/paper/ai-use-audit-2026-10-01.md@b7a5ebc:246–267); it was not re-checked for this audit. The statement will
be read against TMLR's expectation that the ideas, claims and results are human-sourced. The record shows AI proposing
and drafting every design, including the procedures the paper is about, writing the code that computed every result,
running it, and drafting the interpretations and the manuscript. The author's recorded part is the priority, the
authorizations, the choices among the options offered, the human checks, and 101's lock and prediction-table commits.
Whether that meets the expectation depends on §9's answers, and only the author can judge it. *The authors* is the
usual double-blind form; the de-anonymized version should give the true number.

**What follows.**
1. The author answers §9.
2. A final read-only check of this revision, as separate as the session allows (§1).
3. The statement is written from this section and the answers, and replaces draft v2's. The method text of §3 and the
   other passages §6 lists are brought into line with items 6, 15, 18 and 20 of §6. Appendix B adds item 6's
   exceptions: 102's operator reviews, its human check, its launcher and its design's revisions 4 and 5; 101's rendered
   report; and 103's V-fixes, as a process lapse (103's statement that no phase deviated from the design can stay).
4. A separate read-only check compares the final statement and method text with this audit.
5. The de-anonymized version gives the true number of authors.

## 9. Questions for the author

Only the author can answer these. The statement must not be frozen before they are answered.

1. **101's reviewer.** Who or what is *the reviewer* who authorized Experiment 101 and decided its design on
   2026-10-02, and decided G4's form on 2026-10-05: you; an AI assistant you consulted, whose text you relayed; or
   another person? Does your answer of 2026-10-01 to the first audit, that the project's reviewer is ChatGPT, cover
   these decisions? If an AI assistant, which of 101's rulings and recorded reasons came from it?
2. **Other AI tools.** Apart from Claude, did any AI tool, such as ChatGPT or Codex, contribute to 101–105 or to paper
   II: to the priority of 2026-10-14, to your answers to the assistant's questions, to the human checks, to your
   instructions, or to any text? What is the Codex checkpoint of 2026-09-28 in the repository?
3. **The second series.** The paper-readiness assessment answers four questions the record says the project's reviewer
   set. Who set them, and in particular the fourth, on missing causal evidence? Who chose the assessment's primary test
   as Experiment 101, and who set the second series' question?
4. **The priority.** Are the words that revision 1 of 102's design quotes as yours, *prioritize proving that our
   decompilation method generalizes, rather than continually improving the explanation of one grammatical behavior*,
   your own? Were the other three parts (simple baselines, an explicit method, individual predictions) and the request
   for specificity controls yours? Did any of them draw on the AI-written memo, assessment or surveys of 2026-10-14?
5. **102's design.** The record shows your *do it!* to the operator's recommendation
   “Approve 102 revision 4 and authorize only planning and implementation now”
   (docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md@b7a5ebc:43–44). Did it
   approve revision 4 and its §14 decisions, or only planning and implementation, as the operator read it? What else
   were you shown before you authorized the design of 102, and were there alternatives?
6. **The unrecorded alternatives.** In the ten answers whose alternatives the record omits (102's two, 103's six, and
   104's check and fourth answer), was any unchosen option marked *(Recommended)*? Did you ever decline a
   recommendation that the record does not show?
7. **The human checks.** In each check, did you judge each row yourself, or adopt the flagged set as offered, as 102's
   record says of its check?
8. **What you read and checked.** Beyond the questions and the frame tables shown in the session, did you read or check
   the designs, the preregistrations, the AI reviews, the results or the drafts of this paper? Did you approve any
   design of 102–105 as a whole? The statement can claim no approval or check that you do not confirm.
9. **Commits and pushes.** Do you confirm that you made `961e814` and `59d8ec4`, as the records say? Who pushed the
   branches? The records say that the assistant committed, on your authorization, the records reserved for you in
   102–105: do you confirm this, or correct it?
10. **The paper.** Who decided to write paper II, its title and framing, and its venue? The record shows only your
    overnight instruction and the AI reviews' suggestions.
11. **The authors.** Is *the user* of the records the paper's only author, and did anyone else act as the user?
12. **The statement.** The current statement is the assistant's text. After your answers, do you adopt the replacement
    in §8, with the variant that fits, as yours?
13. **101's earlier runs.** Who authorized 101's freeze, calibration and lock runs? No record names an authorizer, and
    the lock's record explains why the lock ran before your decision.
14. **The delegation.** Was *do your thing and keep research ongoing* meant to leave to the assistant the choices that
    the records list as taken under it: 102's design decisions D1–D13 and the plan's operator defaults, 103's §10,
    104's §11 and 105's §13, including MD-1's and MD-2's thresholds and the confirmation criteria? Did you read those
    lists?
15. **101's frames.** Did any person check 101's candidate sentences or its 36 frames? The AI-written candidate list was
    revised after AI review flags, and the frames were selected by the tokenizer.

## Review

### Revision 2

Revision 1 had a separate read-only review on 2026-10-21, kept as returned in
[ai-use-audit-review-2026-10-21.md](ai-use-audit-review-2026-10-21.md), uncommitted when this audit was drafted. It
ran as a subagent of the same session, so its independence is limited, as it says. Its verdict was FAIL, on two
blockers, B1 and B2; it also raised seven SHOULDs and seventeen notes. Every cited record was re-read for revision 2,
and all findings were applied. Revision 2 found none of them wrong; the re-check of revision 2 then found one part of
S1 wrong, the claim that `f96d969` had only the operator's checks, and revision 3 corrects it (*Revision 3*, S2).
- **B1** (review before commit). The statement and the method text in §8 now say that the designs and implementations
  were reviewed revision by revision, usually after each revision was committed, and the phase records before their
  commits, and they name the exceptions: the operating session's three reviews of 102's records, 102's unreviewed human
  check and launcher, its design's revisions 4 and 5, and the code fixes and records committed or used before their
  review. Item 6 gave the exceptions as the review listed them (S1); the re-check added 101's rendered report, which
  revision 3 adds (*Revision 3*, S1).
- **B2** (the authors' part and the 101 variants). (a) 101's phase authorizations are now stage 1 and the confirmation
  only, in §2, §4, §5, item 18, the variants, §7 and question 13; no record names who authorized the freeze,
  calibration and lock runs. (b) The 101 sentence now says that no check of its frames is recorded, bracketed to
  question 15. (c) The recommended-option sentence now takes the draft's own wording, bracketed to question 6.
- **S1** (item 6). Item 6 is regrouped into phase records and their code, design and implementation revisions, paper
  records, and analyses with no review of their own. It adds 103's V-fixes (`4177a69`), used by the freeze before
  review; drafts v1 and v2 and the search protocol; 101's closure, 102's final report and exploratory notes, and the
  critical assessment, post-hoc checks and surveys; and, for 102's launcher, the plan's rule and the three fixes with
  only the operator's checks (wrong for `f96d969`; corrected in revision 3, S2). *What follows*, step 3, adds 103 to Appendix B as a process lapse.
- **S2** (the priority). §4 now gives both forms of the record: revision 1's quotation of the first part
  (`1cf99b4`) and the paraphrase from revision 2 on (`53b1458`), and the review's line on specificity controls. Item 7
  and question 4 follow.
- **S3** (102's *do it!*). Item 17 now quotes the recommendation and gives the narrowing as the operator's reading;
  question 5 quotes it too and asks whether *do it!* approved revision 4 and its §14, on which the bracket about design
  approval depends.
- **S4** (the delegation). §5, item 11 and the statement now give the delegation as the assistant's reading of the
  session goal, which the user did not answer item by item; the statement's sentence is bracketed to the new question
  14.
- **S5** (the first audit's answer and 101's origin). §2 quotes the answer as given, in the present tense, with its
  time relative to 101's design. §5's first row and §7 add the four questions that the record gives to the reviewer
  behind the readiness assessment. Questions 1 and 3 ask about both; the variants stay open.
- **S6** (brackets and questions). Each bracket in §8 now names its question, the search bracket names the search's
  record, and questions 13 (101's earlier runs), 14 (the delegation) and 15 (101's frames) are added. Questions 1, 3, 4
  and 5 carry the additions of S2, S3 and S5.
- **S7** (briefs and the summarizing tool). The statement and the method text now say *briefed and launched by the
  operating session*; §5 notes that the briefs are recorded for 101. The literature sentence now says that the agents
  read the sources partly through a page-summarizing tool, as the first paper's statement does.
- **N1.** The two date mismatches are now named, with their times: less than a minute.
- **N2.** The launcher count is now 18, with 101's five evidence commits.
- **N3.** ChatGPT now appears three times, with the memo's fact-check.
- **N4.** The Codex checkpoint ref is described in §1 and §2, and question 2 names Codex.
- **N5.** The repository row adds origin/main and the records' statements that `59d8ec4` was pushed and `a9b6b33` is on
  origin.
- **N6.** The analysis row now cites the reports and 101's closure, not the draft under audit.
- **N7.** The draft-review claim now cites the three review headings.
- **N8.** 101's plan re-check is now called an AI plan review by its form, with the plan's own line; §5 notes that for
  101's plan and implementation only verdicts are in the repository, so that the claim of Claude agents' review rests
  on commit messages there, and that its design reviews are condensed.
- **N9.** Item 15, §4 and the authors' part now say where the flags came from: designs, the assistant's application of
  the check's rules, and advisory reviews.
- **N10.** The third draft passage, from §3's item 2, is added to *The rest of the draft*, and item 15 to *What
  follows*, step 3.
- **N11.** TMLR is now said to appear in AI review notes as well as to-do lists.
- **N12.** §4 and the candidate-sentences row now say that 101's candidates were written in its AI-drafted design and
  partly replaced after AI review flags, and add 101's, 102's and 104's candidate lists.
- **N13.** The statement now says *or, for Experiment 101, to the project's reviewer*, and item 2 cites the design's
  heading.
- **N14.** The priority bracket now includes individual predictions.
- **N15.** *The author's recorded part* now includes 101's lock and prediction-table commits.
- **N16** (optional). Applied in §3, as weak support only.
- **N17.** The conventions now say that the git user name appears here and must stay out of the anonymized build.

Two further changes were made with revision 2. The pins stay at `b7a5ebc`. The search bracket now reflects that the
targeted search has run, under a protocol committed before any result was read, with its record and its verification
uncommitted (§8); the wording about reading pages through a question-answering tool comes from that record, not from
the review.

### Revision 3

The same reviewer re-checked revision 2, in a read-only pass recorded after the first review in the same file. Its
verdict was PASS WITH NOTES, with no blocker: both blockers and every finding of the first review were resolved in
substance. It raised three new SHOULDs and six notes. Each was checked against the record before it was applied, and
none was found wrong:
- **S1** (101's rendered report). 101's report phase rendered report.md after the confirmation review, which speaks of
  it only prospectively, and `a9b6b33` committed it without a review of its own; the closure's list of reviews names
  none. Item 6 adds it under *Phase records and their code*, with the 102–105 reports for contrast; §8's statement and
  method text take the re-check's exact replacement (102's check and 101's report had no recorded review, and 102's
  launcher had none of its own before its first use); *What follows*, step 3, adds it; and *Revision 2*, B1, no longer
  says that item 6 gave the complete list.
- **S2** (`f96d969`). Item 6 now says that only `b002ba8` and `50ff09c` had the operator's checks alone, that
  `f96d969` was committed and used by the verify run before the independent retrodiction integrity review read it, and
  that later integrity reviews read parts of the launcher, though none before its first use. *Revision 2* now says
  that this part of the first review's S1 was found wrong on re-check.
- **S3** (placeholders). The statement gains a bracket for question 2, and the authors' part brackets for questions 3,
  7 and 10. §8's introduction says that these answers may add sentences to the AI part or the authors' part.
- **N1.** Item 6 now says that design and implementation revisions were usually reviewed after their commits, with
  102's design revision 1 (committed with its review) and 101's design (committed after its three reviews) as the
  exceptions.
- **N2.** The statement keeps the recorded act, that Claude made the design choices the designs and authorizations
  list, outside the bracket; only the description of the authors' part in them is bracketed to question 14.
- **N3.** Question 9's last part now asks the author to confirm or correct the record that the assistant committed the
  reserved records; the sentence in the authors' part stays as the record gives it.
- **N4** (optional, applied). The statement and the method text now add that, for 101's plan and implementation, only
  the reviews' verdicts are recorded.
- **N5.** The two literature files are still uncommitted and were still being revised, so the search bracket still
  waits for their commit. The verification says that the fetch tool answers questions about a fetched page with a small
  model, so the bracket now says *with a small model*. The search's header now also says that its verification returned
  *pass with corrections*, which the search's record applies; §8 says so, and §1 now names these two files' headers and
  reading notes as the only uncommitted sources read.
- **N6.** The authors' part now says that 102–105 were authorized to be designed, implemented and run, and, for
  103–105, AI-reviewed.

The pins stay at `b7a5ebc`, which is still HEAD.

### Revision 4

Revision 3 had the final read-only check that *What follows*, step 2, calls for, on 2026-10-21, kept as returned in
[ai-use-audit-review-2026-10-21.md](ai-use-audit-review-2026-10-21.md). It ran as a subagent of the same session, so
its independence is limited, as it says. Its verdict was PASS WITH NOTES, with no blocker. It also checked, in part
(step 4), the statement and method text that draft v3 took from this audit; its findings on the draft were applied to
the draft. Here:
- **S1** (the declaration). *The authors take full responsibility for the manuscript* is now bracketed to question 12,
  and §8's introduction says that the statement as a whole waits for question 12.
- **N1.** "ran every phase of every experiment, each single confirmation run after that experiment's preregistration lock
  had been committed", as the draft words it.
- **N2.** The authors' part and the method text now say that the authors answered the questions Claude asked them, not
  that they decided the design questions or options put to them, since 102's §14 was put to the user and not decided by
  the user.
- **N3.** Every bracket names what it waits for: the authors'-part placeholder, variant B's tool (question 1), question
  10's title, variant C in the method text, and the project's reviewer (question 1).
- **N4.** The reviews and checks are called separate, not independent.
- **N5.** *Revision 2*, S1, now notes that its account of `f96d969` was corrected in revision 3.
- **N10** and **N11** (optional, applied). The exception clause of the statement and of the method text names 101's
  closure and 102's final report, and says that 101's design reviews are kept condensed and name no model.
