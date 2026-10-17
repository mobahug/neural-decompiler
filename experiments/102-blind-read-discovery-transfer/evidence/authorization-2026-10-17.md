# Experiment 102: the user's authorization and decisions (2026-10-17)

Recorded by the assistant (Claude) from the user's own messages in the Claude Code session; nothing here is inferred
beyond what is marked as a default.

## The user's instruction

The user set the session goal, verbatim: "do your thing and keep research ongoing until we get a breakthrough and answer
to our question". The assistant then asked two questions (AskUserQuestion); the user's answers, verbatim:

1. **"How should Experiment 102's human linguistic check be done? It must be recorded before the freeze, and C takes the
   first 36 kept frames in order."** The user chose **"I uphold all 17 ⚑ flags"**, whose stated meaning was: "You've
   read the list: every ⚑ frame is flagged with its noted reason, the other 43 are kept. Recorded as your human decision
   under your name and today's date." The 60 candidates and the 17 AI flags were shown in full in the session before the
   question. The file `human-linguistic-check.json` records exactly this answer (its `method` field says how it was
   made).
2. **"Once the freeze is committed, how far may I run Experiment 102's model phases without asking you again?"** The
   user chose **"All phases, autonomously (Recommended)"**, whose stated meaning was: "contract → retrodict → discover →
   calibrate → lock → stage 1 → confirm, each when its gate passes. I stop and report on any stop, incident or failure.
   I commit the records the plan reserves for you, each after an AI integrity review (a documented deviation)."

## What this authorizes, and the deviations it creates

- **Authorizations 0–5** (contract, retrodiction, discovery, calibration, stage 1, stage 2) are given together, each to
  be used only when its phase's gate passes. Any stop for review, incident or failure ends the autonomous run, and the
  assistant reports it before anything else runs. The design's D14 (each authorized separately) is changed by the user.
- **The four user commits** (the MD-1 record, the discovery record, the lock with its preregistration, the stage-1
  table), and the human check, are committed by the assistant on the user's instruction, each after an AI integrity
  review that is labelled as an AI review. The runner's checks ("committed, unchanged, verifies, no scientific path
  changed since") are unchanged; what changes is who commits (plan § Phases; operator default O7 already noted that
  the checks cannot prove authorship).
- **The human check** is the user's decision as recorded above; its per-candidate reasons are the AI flags the user
  upheld. It is not an independent line-by-line human review, and the record says so.
- **No human expert review** took place before the freeze (the plan recommended one). Every review cited in 102 is an AI
  review, not human validation.

## Defaults taken under the user's delegation ("do your thing")

The user did not answer these individually; the assistant takes the plan's written defaults, which the user may still
change before the phase each affects:
- operator defaults O1–O10 as written (plan revision 10), including O8 (terminal calibration stops; reviewed fixes only)
  and O10 (the durability helpers pinned with the discovery path);
- plan question 5: an interrupted retrodiction re-runs only as design §4.4 allows (a reviewed defect fix or the one
  revision);
- O7: unsigned commits;
- design §14 decisions D1–D13 as proposed in design revision 5 (D12: no third model in 102).
