# Experiment 106: the user's authorization (2026-10-21)

Recorded by the assistant (Claude) from the user's message in the Claude Code session, after Experiment 105 closed
(`ad5e7b1`) and paper II's draft v3 and its builds were committed (`b0609f4`).

The user had asked: "sum what you did last night...did we had a breakthrough ?". The assistant's answer ended,
verbatim: **"If you want a real breakthrough, the next experiment would be a position test: put extra words between the
number and the target. If the heads still carry the effect, they read number, which is a mechanism claim. If not, they
are previous-token heads and the paper's limit becomes its finding. That would be Experiment 106, which needs your
go-ahead."**

The user then wrote, verbatim: **"just start to do this:"** followed by that paragraph, quoted.

So 106 is authorized, and it runs as 102–105 did:
- the assistant writes the design, has it reviewed by separate AI agents, and revises it until no blocking finding
  remains;
- it builds the runner and its tests, has them reviewed, and runs each phase once when its gate passes;
- it stops and reports on any stop, incident or failure;
- it commits the records after AI integrity reviews by separate agents;
- the user does the human linguistic check of any new sentences.

No model is downloaded: 106 uses the pinned Pythia-70M, -160M and -410M-deduped models of 101–105. No claim is
registered or upgraded, and nothing is pushed. Every review is an AI review, not human validation.

**A refinement the assistant made before the design (recorded here because it changes what the quoted paragraph
promised).** The quoted paragraph says that if the heads still carry the effect at a distance, "they read number". That
does not follow on its own: a head that attends to the previous token could still carry the cue's effect if the
inserted word's own representation has taken up the number from the cue (a relay). The design therefore separates,
for each read head, the part of its output that comes from the cue position from the part that comes from the inserted
word, and measures where the heads attend. Only the first part can show reading of the cue itself.
