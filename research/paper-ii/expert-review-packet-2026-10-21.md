# Paper II: a packet for a human expert review

**Status:** prepared by the assistant (Claude) for the author, to make a human expert review quick to request and to
do. No human expert has reviewed this work; every review so far is an AI review (`reviews.md`). The draft says that a
human expert review is recommended before anything in it is presented as a finding.

## What to send

- The anonymous PDF, built from the draft by `tmlr-build/build.sh` (23 pages; about 17 of main text).
- Optionally, the supplement (`tmlr-build/supplement.py`, an anonymized copy of the repository) for checking records.
- This page's questions.

## The paper in four sentences

A read-discovery procedure (MD-2), written and frozen with knowledge of Pythia-70M and -160M, was run once on
Pythia-410M, which had run no task prompt, and chose three of 384 attention heads (L07.H02, L07.H10, L17.H04). On two
sets of frames no model had run, patching those heads' outputs at the target position carried a median 0.850 and 0.858
of the one→two shift of a numeral cue on the noun's number, two of the three heads were each needed, and the set beat
random, cue-attending and best-ranked disjoint head sets. In a second sentence frame the same heads carried a median
0.822, and the frozen procedure, rerun blind, chose them again with an inert fourth head. The heads cannot be told from
previous-token heads, and the procedure did not select better heads than a single-head ranking.

## Questions where an expert's judgment matters most

1. **Is the test blind enough to mean something?** The procedure was designed by an AI assistant after it had seen
   160M's data; 410M ran nothing task-related before the procedure was frozen. Does that make the 410M result a
   prospective test of the procedure, or mainly of the ranking it reduces to (§6–§8)?
2. **The previous-token confound.** The cue is always the token before the target, so the read heads may be
   previous-token heads. How serious is this for the claim as stated (a localization, not a number-reading mechanism),
   and is the position test sketched in §11 and §12 the right next experiment?
3. **The measure.** The recovery `rec` averages a sufficiency share (install the heads' outputs from the `two` run) and
   a necessity share (block them), on a log-odds contrast averaged over 79 nouns (§2). Is this a sound effect measure,
   and are the weak-frame rule and the 0.60/0.50 thresholds reasonable?
4. **Specificity.** The random and cue-attending nulls were nearly implied by the set carrying the effect; the
   best-ranked disjoint heads come from ranks about 3–6; MD-2 did not beat the DLA or single-head rankings (§7). What
   would a convincing specificity test look like here?
5. **The second frame.** Only the material before the cue changed; the cue, its adjacency and the adjective were held
   fixed, and the effect was smaller (§8). How much invariance does this show?
6. **101's residual edit.** Removing and installing the read coordinate follows partly from how the coordinate was
   defined (§4). Is the off-read control enough?
7. **Statistics.** Frames are the unit (36 per set), with margin sign tests, exact binomial tails and Holm corrections
   (§2, §4). Is this adequate, and is anything reported selectively?
8. **Process and provenance.** An AI assistant designed, ran and reported every experiment, and AI agents of the same
   session reviewed them; Appendix B lists the review exceptions and lapses. Does the record (locks committed before
   once-only confirmations, recomputation from saved measurements) make the results trustworthy, and what would you
   want verified by a person?
9. **Related work.** Is any closer prior work missing from §11 (a targeted search found related work for each
   contribution, none doing the same)?

## Where the answers are in the record

- Each experiment's final report: `experiments/10x-*/evidence/final-report-*.md` (Appendix A of the draft lists them).
- The preregistration locks and confirmation records beside them.
- The draft's hidden traces (`<!-- (path@commit:lines) -->`) point each statement to its record.
