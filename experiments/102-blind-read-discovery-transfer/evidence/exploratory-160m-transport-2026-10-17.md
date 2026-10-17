# Experiment 102, post hoc: what the 160M discovery stop shows (exploratory)

**Status: exploratory, post hoc, on spent data. No force; not a 102 result.** These notes read the committed 160M
discovery record (`discovery-160m.json`, `c5de9b7`), whose measurements MD-1's round 1 took for every head (the
profile patches, the single-head patches and the attention). They come after the 160M verdict was fixed by MD-1's
preregistered rule (`CONSUMPTION_NOT_CONCENTRATED`), and they change nothing in it. Their only role is to state a
hypothesis for a new, preregistered test.

## The observation

The cue-position consumption profile `R_c(l)` measures how much of the one→two effect is still carried by the cue
position's residual entering layer l. On 160M it falls in steps, not in one layer, and at each step one head that
attends from the target to the cue carries nearly all of the step:

| layer l | R_c(l) | drop Δ_l | the layer's best head | singleton recovery D1 / D2 | attention to the cue |
|---|---|---|---|---|---|
| 3 | 0.977 | **0.420** | L03.H01 | 0.339 / 0.345 | 0.862 |
| 7 | 0.538 | **0.291** | L07.H07 | 0.205 / 0.248 | 0.792 |
| 10 | 0.219 | 0.071 | L10.H09 | 0.071 / 0.067 | 0.850 |
| 11 | 0.148 | 0.148 | L11.H00 | 0.146 / 0.151 | 0.999 |

Every other layer drops by at most 0.026. The four heads' singleton recoveries sum to 0.760 (D1) and 0.811 (D2), against
a total consumption of 1 − R_c(11) = 0.852. 70M runs the same task with one head (L03.H04; drop 0.844, singleton 0.83):
160M's first step is again a single layer-3 head.

## What it suggests (a hypothesis, untested)

**H-chain:** in Pythia-160M, the one/two number signal is transported from the cue to the target by a *serial chain of
single attention heads at several depths* (L03.H01 → L07.H07 → L10.H09 → L11.H00). Each reads a share of the cue's number
signal at the cue position; the shares add up to most of the effect. MD-1 v1 can only report one layer (it requires one
drop ≥ 0.5), so this structure is outside what it can find by design. The 102 stop is the preregistered consequence of
that design choice, and not evidence that 160M lacks a compact mechanism.

## What would test it (not run)

- **The joint recovery of the four heads** across layers has not been measured (MD-1 measured joints only within
  layer 3). Joint patching would show whether the shares are additive, redundant or interacting.
- **A preregistered multi-stage procedure (MD-2):** one stage per profile drop above a threshold, each with its own
  compact head set. It would be frozen before any new data; retrodict on 70M, where it must still return {L03.H04}
  alone; then run blind on frames that neither model has executed.
- **The causal battery of 102,** applied to the chain's read on fresh frames.

These need new data, since D is now spent for both models, and a new protocol version. Per the project's rules, that
is a new experiment, designed and reviewed before any run.
