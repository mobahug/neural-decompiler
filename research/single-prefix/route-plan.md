# A second holdout for the subject-to-successor mechanism

Written after development and while blind predictions were running.
The original design and decisions stand. The motivation for this
additional test is a potential ambiguity. A useful scalar change can
result from running nearly the whole network, with little knowledge of
which operations actually build the next token's signal. Can we predict
a small group of attention heads that perform this transfer and verify
their role in a real number change?

## Data and information boundary

Keep the existing fit and tuning division. Use the same signed direction
and the already locked responsive gain. Freeze all choices below before
running any model on the 20% lexical reserve. Use one available recipient
per stem and number there under the identical natural prefix criteria,
first by the original deterministic hash ordering. Reject collisions
with the first experiment, including either version of every pair.
Give every procedure the actual position S. The only task here is
generating the change at J = S+1. No test donor is available to fit or
predict. Save predictions for all masks before judging. At judging time
repeat the masks with the exact input difference. This last measurement
is causal verification with an actual pair and cannot count as a
single-prefix forecast.

## Gates and ranking

Use all native layers and recompute attention locally. Supply a gate for
each of 24 × 16 attention heads. When J attends to S, interpolate S's key
and value from the ordinary to the shifted state by that head's gate.
The shifted S evolves normally. J has a live query, keys, values, self
edge, residual and MLP. No other earlier token can change in J's past.
At the final token T supply only J's generated K/V displacement. Also
record the result with both S and J available at T. T stays live.
Opening every gate must reproduce the unrestricted local recalculation.
Closing all gates must eliminate the J response. This intervention
targets one specific directed connection per head. It does not remove a
head globally.

For each of the 278 fit stems use its first recipient in the saved
order. Rank edges by the mean signed contribution to the J-only verb
effect. Integrate the derivative of that effect with respect to each
gate along the diagonal from all closed to all open, using eight
midpoints. The shift at S always uses D. Check the numerical quadrature
against each fit example's total effect. This score selects candidates.
Actual masked interventions, independently measured on the lexical
reserve, determine the conclusions.

## Comparisons and decisions

* The primary budget is **16 of 384** S → J edges, equal to one layer.
  Keep only the 16 selected edges or disable exactly those edges. For
  context report the same ranking at 1, 4, 8, 32 and 64. No test-dependent
  budget selection. Also open only the value channel or only the key
  channel at all S → J connections. In both cases J's state evolves.
* Simpler 16-edge alternatives use the largest mean ordinary attention
  A(J,S), the largest mean A(J,S) times the norm of the generated change
  in S's value, the first layer, the last layer, or the average loss of
  eight uniform random subsets without replacement, seed 20261225.
  Train ranks on the same fit rows. Measure the strongest alternative
  again within each bootstrap draw and number.
* Require mean true isolated J effect above 0.5 nat. For sufficiency
  require the retained 16 to give 80–120% of that mean, relative MAE
  ≤35% pooled and ≤50% in each number. For necessity require that
  removing the 16 leaves mean absolute J effect ≤35% of the true mean
  absolute J effect. Apply both tests separately to forecasts and to
  actual counterfactuals. A circuit claim requires both tests in each
  setting for both checkpoints.
* For better selection than the simpler rules require ≥10% lower MAE,
  positive lower bound for the paired advantage in nats and lower MAE in
  each number. Use the original 10,000 paired stem bootstrap draws.
  Distinguish compact causal recovery from superiority in identifying
  which edges to keep. Report failures as well as successes.
* Keep the same 0.005-nat tolerances. Audit selected cases with
  independent full-sequence Transformers hooks. Neither success nor
  failure in this extension changes the original experiment's verdict.
