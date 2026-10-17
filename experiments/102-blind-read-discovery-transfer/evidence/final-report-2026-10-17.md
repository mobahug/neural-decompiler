# Experiment 102: final report (2026-10-17)

**Status: closed.** Every phase ran once, under the user's authorization of 2026-10-17
(`evidence/authorization-2026-10-17.md`). Every review cited here is an AI review (Claude), not human validation; no
human expert review took place. The rendered report is `report.md`, with every label recomputed from the saved
measurements (G6).

## The question and its answer

**H1.** Does MD-1, a fixed procedure that finds a model's read of the number cue from spent data alone, transfer blind
to Pythia-160M?

**Answer: no, for MD-1 as frozen.** The 160M verdict is `MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`. On 160M's D, the
behavior is strong (36 of 36 frames; one→two shifts of −4.1 to −7.3 nats), but the cue-position consumption profile has
no single concentrated layer. Its largest drop is Δ₃ = 0.420, under MD-1's preregistered 0.5, so MD-1 stops before
choosing a read. By the design, nothing is said about any 160M read on C.

## What held

- **The retrodiction.** On 70M's spent D, MD-1 rediscovered the known read blind:
  - L* = 3 and T = {L03.H04} (Δ₃ = 0.844; joint recovery 0.83);
  - the read check passed in 36 of 36 frames;
  - the cosine with 011's read is 0.95.
- **The independent AI integrity reviews.** One per committed record (MD-1, discovery, lock, stage 1, the confirmation
  and the report). Each recomputed the record from the saved measurements; all said COMMIT.
- **The 70M battery on 36 fresh frames (C)**, with the precondition met in 36 of 36:
  - PRIMARY `READ_EFFECTS_ESTABLISHED`: removal median 0.989 and installation median 1.002, 36 of 36 each;
  - MAGNITUDE `READ_CARRIES_HALF_OR_MORE`: median F_ins 0.976, F_rem 0.004;
  - `POSITION_SPECIFIC`;
  - `REVERSAL_DIRECTIONAL`;
  - B `PER_LENGTH_ADVANTAGE`: median 0.49 over the baselines;
  - H `HELD_OUT_AXIS_NONINFERIOR`: median 0.94;
  - PC `PC_PASSED`;
  - PER_ITEM `PER_ITEM_COMPLETE`.

## What did not hold

- **PS `PROJECTION_SUFFICIENCY_NOT_SUPPORTED`.** The read's projection did not predict the effects of the DX, MD and
  GRAD edits within the band: agreement in 14, 10 and 0 frames of 36, against 27.
- **PT `FRAMES_NOT_WITHIN_SPREAD`.** The per-frame transfer predictions held for NEC-READ (30), NEC-DX (33) and NEC-MD
  (34), and for SUF-MD at the threshold (27). They failed for SUF-READ (23), SUF-DX (25) and both GRAD arms (0 and 18).

## What the failure teaches (exploratory, post hoc; no force)

On 160M's D, the profile falls in steps (L3 0.420, L7 0.291, L10 0.071, L11 0.148). At each step, one head attending
to the cue carries nearly the whole drop: L03.H01, L07.H07, L10.H09 and L11.H00, whose singleton recoveries sum to
0.76–0.81 of the 0.85 total (`evidence/exploratory-160m-transport-2026-10-17.md`, committed before any C outcome). This
suggests that 160M runs 70M's single-head transport as a serial chain across depth. MD-1's one-layer rule excludes such
a chain by design. This is a hypothesis for a new, preregistered experiment on fresh data, not a finding of 102.

## Scope and deviations

- **Scope.** One behavior, coordinated one/two number agreement, on one template, with two models.
- **Deviations** (`evidence/authorization-2026-10-17.md`):
  - the user upheld all 17 AI flags as the human check;
  - the assistant committed the four records reserved for the user, each after an independent AI integrity review;
  - one generic guarded launcher replaced the per-phase launchers.
- **The bootstrap seed.** The report's eight intervals were drawn with 101's seed (20261001), not the locked 20261015,
  because `run.py` did not pass the seed. This was found by the confirm integrity review and verified by recomputation.
  No label or verdict changes; the locked-seed intervals are in `evidence/report-2026-10-17/DEVIATION-bootstrap-seed.md`.
- **Launcher defects, fixed with evidence.** All three were found before any model ran in the affected launch:
  - a directory-descriptor path bug, which refused a filelock probe and was harmless;
  - a wrong model id, which refused the first contract launch before any load;
  - a missing `verify` entry, refused before anything ran.
