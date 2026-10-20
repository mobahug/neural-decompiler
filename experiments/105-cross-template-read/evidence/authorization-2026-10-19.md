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

## A third answer (2026-10-20, the memory floor) and the overnight delegation

The launcher's memory floor (3 GiB of free, inactive and speculative pages; design §10) was never met: the measure
stayed between 1.26 and 1.8 GiB for about 13 hours. At the user's request the assistant quit Chrome and Kap, stopped
two leftover `tail` processes from earlier sessions, and stopped every godot-ai MCP server (the user: "you can stop mcp
servers, i can restart them just name which project you stop"). Free memory then reached 2.52 GiB. The assistant
proposed, verbatim: "My proposal: lower the floor from 3 GiB to **2.25 GiB**. The 410M run needs about 2 GB at peak:
1.5 GiB of weights plus the libraries. That means a design revision 6 (§10), a one-line launcher change, a quick AI
review and a commit, about 15 minutes. Then `reproduce` starts." and asked "Shall I do that, or would you rather keep
3 GiB and wait?"

The user answered, verbatim: **"okey go ahead"**.

The user then set the session goal, verbatim: **"do it work all night until its done , i go to sleep so if there is a
decision to make check carefully and review choose recommended one and lets have a break through to finish finally
this project to have something paper to show up"**.

So 105's remaining phases run overnight as before. At each decision the assistant checks carefully, gets an independent
AI review, and takes the recommended option, recording each decision. The standing rules still hold: no push; no
claim registered or upgraded; every committed record reviewed first.
