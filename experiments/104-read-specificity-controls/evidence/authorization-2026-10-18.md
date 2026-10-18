# Experiment 104: the user's authorization (2026-10-18)

Recorded by the assistant (Claude) from the user's answer in the Claude Code session, after Experiment 103 closed
(`56ae875`). The session goal, verbatim: "do your thing and keep research ongoing until we get a breakthrough and answer
to our question".

The assistant asked (AskUserQuestion), verbatim: **"103 found and confirmed a read blind in 410M, with qualifications.
Which follow-up should Experiment 104 be? I'd design it, get it AI-reviewed, build it, then run it the same way as 103:
autonomous, with your human check of any new frames."**

The user chose **"Strong controls on 410M (Recommended)"**, described as: "Same frozen MD-2 and 410M read, tested once on
new fresh frames against proper controls: about 100 random 3-head sets from all layers, attention-matched heads from
other layers, and DLA/singleton rankings. This turns 103's qualified 'specific' into a real one, or refutes it. No
download. About 30 min of 410M runs, plus a human check of about 33 new sentences."

The other options were "Blind transfer to Pythia-1B", "Both, controls first" and "Stop here".

So 104 runs as 103 did: each phase when its gate passes; stop and report on any stop, incident or failure; the
assistant commits the records reserved for the user after independent AI integrity reviews; the user does the human
linguistic check of the new frames. No model is downloaded.

## A second answer (2026-10-18, after the AI design review of revision 1)

The assistant asked (AskUserQuestion), verbatim: **"In 104, how should the DLA/singleton ranking control count? Those
ranking sets share T's two main heads, so T vs them asks whether MD-2 picks better heads (selection), not whether the
heads are specific. On 103's frames T beat them on only 8–9 of 36 frames, so 'not better' is the expected 410M result.
Note: the stronger design makes confirm about 75 min in total (410M about 50 min), not 30."**

The user chose **"Separate verdict (Recommended)"**, described as: "Two preregistered answers: specificity (vs random
heads, cue-attending heads and the best other heads, plus whether each head of T is needed) and, beside it, selection
(vs the DLA and singleton rankings). A ranking tie doesn't erase specificity, and vice versa."

The other options were "Rankings decide the answer" and "Rankings descriptive only".
