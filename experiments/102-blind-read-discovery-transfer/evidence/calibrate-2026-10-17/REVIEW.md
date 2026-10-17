# Experiment 102 calibration (2026-10-17): review

*An AI review (Claude, the operator), not human validation.*

`calibrate` (authorization 3) ran once through `evidence/launch_102.py` at `c5de9b7`, from 07:49:02 to 07:52:27Z, and exited 0.
The 160M discovery stopped, so the battery is 70M only (plan § Phases; O3). Only the pinned 70M (`e93a9faa…`) loaded,
nothing was refused, and torch ran on 4 threads.

`calibration-p70.json` (revision 1, `first`):
- **Status:** `calibrated`; triggers `[]`; gate failures `{}`; voids empty in all 36 frames.
- **Accounting:** plain 144, GRAD 72, arms 4,140; planned = executed in each, with no void.
- **Cross-digests:** `md1_record_sha256` and `discovery_sha256` equal the committed records (`4f9f4283…`, `080f13bd…`);
  the confirmation's sha256 is `e17ffa98…`; the content digest verifies.
- **Calibration quantities:**
  - ε_noun 0.1 (e90 0.133; 2,843 cells; informative);
  - position evaluable (median ‖R_⊥‖/‖R‖ 0.98 ≥ 0.5);
  - the principal cosine of the read and held-out spaces 0.94 (not near-redundant);
  - collinearity not collinear (median 0.377);
  - the tolerances are 70M's.
- **Pooled curves (descriptive):** installation reaches 0.98 of the effect at full strength, and removal reaches −0.035,
  consistent with 101's read.
