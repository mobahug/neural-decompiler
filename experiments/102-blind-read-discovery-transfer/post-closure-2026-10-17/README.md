# Experiment 102, post-closure diagnostic (2026-10-17): 160M's cross-layer chain

**Exploratory, post hoc, spent data only; no force.** 102 closed at `fcb11c5` with the 160M verdict
`MD1_DISCOVERY_STOPPED_NOT_CONCENTRATED`. This diagnostic was run afterwards, to find what the failure teaches. It
changes nothing in 102's records or verdicts.

**What ran.** `chain_diagnostic.py` (`HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python …`) loaded the
pinned 160M through the runner's own `load`. It ran 432 joint patches on 160M's D frames only: 36 frames × 6 head sets ×
install and block, at the target position, with MD-1's recovery measure. The runner's `Executor` refused C and the
reserve by token sequence, and every key outside the plan, and it accounted every run exactly once (432 = 432, none
void). The patch sources are the committed discovery measurements, whose sha256 (`a8648020…`) was checked against the
record. The output is `chain_diagnostic.json`.

**Result.** Joint recovery, as the median over frames:

| heads patched at p_t | D1 | D2 | D |
|---|---|---|---|
| L03.H01 | 0.339 | 0.345 | 0.345 |
| L03.H01 + L07.H07 | 0.696 | 0.657 | 0.684 |
| L03.H01 + L07.H07 + L11.H00 | 0.814 | 0.811 | 0.811 |
| **L03.H01 + L07.H07 + L10.H09 + L11.H00** | **0.890** | **0.879** | **0.884** |
| L07.H07 + L10.H09 + L11.H00 (no layer-3 head) | 0.419 | 0.463 | 0.443 |
| all 48 heads of layers 3, 7, 10, 11 | 0.914 | 0.916 | 0.914 |

L03.H01 alone reproduces MD-1's committed singleton (0.339/0.345), a consistency check. The four-head chain recovers
0.88 of the effect, 97 % of what all heads of its four layers recover, and as much as 70M's single head L03.H04 (0.83).
Without its layer-3 head it recovers 0.44.

**Reading (a hypothesis, not a finding).** 160M seems to have a compact read of the number cue, but spread across depth
as a chain of single cue-reading heads. MD-1 v1, which requires one concentrated layer, excludes it by design. The
chain was chosen on these same frames, so its recovery here is optimistic. It needs a preregistered test on frames that
neither model has executed, and a multi-stage discovery procedure frozen in advance, if the procedure itself is to be
tested.
