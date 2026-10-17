# Deviation: the report's bootstrap intervals used 101's seed (found by the confirm integrity review)

**What.** The eight 95 % bootstrap intervals in `confirm-result.json` and `report.md` were drawn with seed 20261001,
`read_intervention`'s default, not the locked seed 20261015 (`preregistration-lock.json` → `statistics.seed`; design §8;
plan revision 10). `run.py` calls `ri.bootstrap_index(len(ids))` in `_reported`, and `ri.bootstrap_index(len(f_ins))` for
PER_ITEM's noun medians, without passing `seed=`. Found by the independent AI integrity review of the confirmation
(SHOULD-1); the operator verified it by recomputing the intervals under both seeds from the recorded per-frame values.
Under 20261001 they reproduce the report exactly; under 20261015 they equal the reviewer's values.

**Effect: none on any label or verdict.** The intervals carry no decision force. PER_ITEM's exception rule first needs a
noun whose median F_ins is below 0.8; no noun has one, under either seed. The medians are unchanged.

**The locked-seed intervals** (seed 20261015; `intervals-seed-20261015.json`):

| statistic | median | reported interval (seed 20261001) | locked-seed interval (seed 20261015) |
|---|---|---|---|
| N | 0.988926 | [0.9543, 1.0667] | [0.9515, 1.0637] |
| S | 1.001539 | [0.9827, 1.0224] | [0.9857, 1.0224] |
| Z′ | 0.373934 | [0.2780, 0.4846] | [0.2780, 0.4889] |
| A_neg | 0.982118 | [0.7297, 1.3184] | [0.7297, 1.3073] |
| B | 0.491393 | [0.4224, 0.5395] | [0.4208, 0.5395] |
| H | 0.936989 | [0.9046, 0.9673] | [0.9046, 0.9701] |
| F_rem | 0.003957 | [−0.0755, 0.0455] | [−0.0755, 0.0455] |
| F_ins | 0.976187 | [0.9588, 1.0013] | [0.9589, 1.0013] |

**Why it is not re-rendered.** The code is bound by the lock (the scientific-path rule), so the recorded result stands
as run, and this note records the locked-seed values beside it. Before `run.py`'s statistics are reused, the seed must
be passed explicitly, with a test.
