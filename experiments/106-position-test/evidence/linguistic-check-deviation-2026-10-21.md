# Experiment 106: the linguistic check before the freeze is an AI check; the user's own check comes before the lock (recorded 2026-10-21)

Written by the assistant (Claude). It is an addendum to the user's authorization
([authorization-2026-10-21.md](authorization-2026-10-21.md)), whose terms include: "the user does the human linguistic
check of any new sentences".

**What the user wrote.** Right after authorizing 106 ("just start to do this:", quoted in the authorization record), the
user set the session's goal, verbatim: **"work all night i go to sleep, lets have a breakthrough with this research when
i wake up"**. The message does not mention the linguistic check and does not waive it. The assistant read it as a request
to carry 106 through the night without stopping to ask; the user was asleep and could not be asked.

**What was done before the freeze.** Independent AI agents (separate Claude subagents, not the assistant that writes and
runs 106) judged every candidate row in both forms ("{cue} <adjective>" and "{cue} very <adjective>") and with both cues:
- agent A, rows 601–654 (28 flagged, 26 kept, 9 of them with a borderline note), and the gradability of C₃'s 36 adjectives
  for E₆ (19 "yes", 6 "borderline", 11 "no");
- agent B, rows 655–730, in three rounds (655–688, 689–707, 708–730);
- agent C, rows 628 and 630 again, the two rows of agent A's batch that the freeze would have taken (628 flagged, 630 kept).

**What each agent was given** (their prompts are in the reports file,
[linguistic-check-ai-reports-2026-10-21.md](linguistic-check-ai-reports-2026-10-21.md)):
- agent A: its prompt's rules 1–5 (block A.1), among them "very" not fitting the adjective, a noun or adverb reading of
  the adjective, and the reciprocal rule phrased as "animate objects come readily"; its preamble asked for both forms to be
  natural. Its prompt had no explicit rule on resultative or depictive readings; it reports applying the user's strict
  reciprocal rule on its own;
- agent B: the strict reciprocal rule (figurative uses and particle idioms included), resultative and colour readings,
  and in round 3 the explicit rule that flags a resultative or depictive reading that "very" makes more natural, under
  which it re-checked 655–707 (no verdict changed);
- agent C: the strict reciprocal rule and the explicit "very" rule, so that agent A's rows in C₆ were judged under the
  same rules as agent B's.

A borderline note does not flag a row; the freeze orders kept rows with a note after kept rows without one.

**What the agents saw.** No agent opened any model output or per-frame result (their answers are in the reports
file). Each session auto-loaded the project's memory index, whose one-line summaries include aggregate results of
Experiments 005–105 and nothing about any 106 row; agent B reports that the index decided no verdict. No 106 model run
existed when they judged.

**Why the AI check was used for the freeze.** In 102–105 the user checked the rows with advisory AI flags; on the author
answers sheet the user chose the option "Adopted the offered flags" (paper II's author answers, question 7). The AI
check lets the night's work go on: `freeze`, `reproduce` and `explore` do not depend on the user's check.

**The user's own check comes before the lock (revision 3, after the AI design re-check's B1; revision 4).** In the
assistant's reading, the authorization's condition must be met before `confirm`, the only phase that spends C₆; the
night's exploration does not wait for it, and the cost of waiting before the lock is small. So the lock waits for the
user's check (design §2 gives the procedure and the record's schema): before any exploration result is shown, the user is
shown the 36 frozen C₆ rows with the AI verdicts and notes, the frozen, ordered spares with their notes (spare 637 was
judged under agent A's rules only, and its note names a resultative reading), and E₆'s 19 distance-2 sentences; the user
decides keep or flag for each C₆ row and any spare needed (a flag citing a rule), "judging the sentences only, without
consulting the exploration's results", or waives the check in words quoted verbatim. The question, the answer and whether
any exploration result had been shown are recorded in `user-check.json`, committed before the lock. The lock takes C₆ as
the frozen rows the user keeps, filled from the spares in their frozen order. Every C₆ label then carries "C₆ checked by
the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)", or, after a waiver, "C₆ checked by
an AI agent only (the user waived the check)". The sensitivity analysis that revision 2 planned in place of this check is
dropped.

**What stays AI-only.** The user's check covers the rows the AI check kept that reach C₆ (the 36 frozen rows and any
spare used). The 44 rows the AI check flagged are not shown and stay excluded. E₆'s distance-2 sentences keep agent A's
gradability check only (as D had no human check in 102–103); the user's view of them is recorded and changes nothing. The
gate's two rehearsal sentences had no check; they matter only for the code path.
