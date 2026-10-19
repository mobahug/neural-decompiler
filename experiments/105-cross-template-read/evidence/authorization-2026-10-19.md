# Experiment 105: the user's authorization (2026-10-19)

Recorded by the assistant (Claude) from the user's answer in the Claude Code session, after Experiment 104 closed
(`999c84f`). The session goal, verbatim: "do your thing and keep research ongoing until we get a breakthrough and answer
to our question".

The assistant asked (AskUserQuestion), verbatim: **"Which follow-up should Experiment 105 be? I'd design it, get it
AI-reviewed, build it and run it the same way as 103–104: autonomous, with your human check of any new sentences."**

The user chose **"New template, blind (Recommended)"**, described as: "Run the frozen MD-2 blind on a second sentence
template of the same behavior in 410M. Tests whether the recipe works beyond one template, and whether it finds the
same two heads (which would point to a general number read). No download. Needs a human check of about 80 new
sentences; about 2–3 h of model runs."

The other options were "Second blind model: Pythia-1B", "Pin down L07.H10 (Q2)" and "Stop for human review".

So 105 runs as 103 and 104 did:
- each phase runs when its gate passes;
- the assistant stops and reports on any stop, incident or failure;
- the assistant commits the records reserved for the user after independent AI integrity reviews;
- the user does the human linguistic check of the new sentences.

No model is downloaded.

## A second answer (2026-10-19, after the AI design review of revision 1)

The review (S5) found that 105 cannot test a "general number read" as the first option described it. The frozen code
forces the cue to sit directly before the adjective in any template. The assistant asked (AskUserQuestion), verbatim:
**"The AI design review found that 105 cannot test a 'general number read' as I described it. The frozen code forces
the number word to sit right before the adjective in any template, so the same heads could simply copy the previous
word. What 105 can test is whether the read survives a different sentence frame, and a bigger frame change makes 'same
heads' mean more. Which frame should 105 use?"**

The user chose **"Prepositional frame (Recommended)"**, described as: "\"The <occupation> <verb> <preposition> {cue}
<adjective>\", e.g. \"The florist worked with two lovely …\". The noun phrase becomes the object of a preposition, a bigger
change than the subject alone. I'd rewrite the sentences (keeping the paired adjectives) and get them re-reviewed before
your check."

The other options were "Keep the current frame" and "Stop 105 here".
