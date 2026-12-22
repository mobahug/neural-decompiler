# Can we compute the edit from one sentence?

Final stress test, fixed after seeing the matched results. That study showed
a small advantage for a gradient direction against two equal-rank projections,
but it still **copied** values from the opposite-number sentence. A second
concern is amplitude. A simpler direction might catch up if rescaled. Keep
the original tests closed. This follow-up uses no measured matched row
for fitting, threshold calibration or selection of coefficients.

## Fresh test

Use all 144 human nouns in the earlier agreement vocabulary in 48 new
triples, sorted by a fixed digest, with all eight number masks. These words
were used in prior research, but are disjoint from every development and test
noun in this transport study. Use three previously unrun frames and two
different two-word endings ("probably still" and "quite possibly"), 2,304
prefixes. Vary subject position and the type of clause.

* The A whom the B met near the C … (A)
* After the A left, the B near the C … (B)
* After the A met the B, the C … (C)

Give every method the same candidate noun position and its number. This test
concerns the change when a specified subject flips. It gives no credit for
identifying the subject. Measure every subject change in both directions.
No test trimming. Apply the original behavior gate per frame and ending.

## Predict a new activation, then run the remaining blocks

Use the same L10.H1 target, live downstream score and three unit directions
as the [matched experiment](matched-plan.md). Let s be +1 for singular,
−1 for plural. Let a and b denote this head's ordinary final query attention
to the specified noun and the token immediately following it.

From C1/C2 only, fit by least squares through zero:

    −s × (u · q) ≈ A a + B b

Here q is the two-position donor value difference weighted by ordinary
attention in the earlier design. At test time the proposed edit **adds**
−s (A a + B b) u to the mixed head output. This rule gets no donor,
donor activation, edited score, test outcome, noun identity or template.
Freeze the directions and all coefficients before any fresh prompt.
Record every proposed scalar before actual edits. Downstream execution
remains necessary to produce the numerical logit effect.

Compare against these one-sentence edits at the same head:

* Supplying a single constant, noun attention alone or summed attention
  a+b instead of the two separate terms, fitted against the identical target.
* Using the logit or mean direction with both coefficients fitted to
  the corresponding target for that direction.
* Leaving the head untouched. Also report the full K/V effect as reference.

## Stronger controls for the copied-value result

On these same unseen prefixes replicate the three physical projections with
paired values. Additionally multiply each by one fixed development gain:
mean actual whole-head effect divided by mean actual projected effect in
C1/C2. This changes the amplitude of the injected vector. Apply no gain
to the outcomes. For a demanding comparison allow each method (including
the proposed one) either the unscaled edit or its scaled version. Compare
the better **global** version with the best of the four simple versions,
selecting anew within every bootstrap sample. Report unscaled results
separately. No test-dependent choice goes back into any parameter.

## Decisions

The target remains the effect of replacing all earlier keys and values
for this head. For the one-sentence rule require relative MAE ≤25% pooled,
≤35% per subject position, signed recovery between 80% and 120%, and mean
absolute target ≥0.5 nat per position. Score its advantage separately.
Require a pooled error reduction ≥10%, a positive 95% lower paired bound
against the best alternative, and lower point MAE than the best alternative
per position. Use the same advantage test for unscaled and scale-adjusted
paired projections separately. A failure limits the interpretation of a
previous win and cannot recast the old decision.

Use MAE in nats, relative to mean absolute target where indicated. Take
10,000 paired whole-triple PCG64 draws (20261222) across the same frames,
numbers and methods. Check finite quantities, ordinary and zero-edit replay,
and dense NumPy verification of every arm on the first eight rows of each
frame. Use a maximum discrepancy of 0.005 nat. Keep all outcomes.
