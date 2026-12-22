# Which other token helps when the subject is known?

This is a follow-up to the previous [two-position test](../number-transport/window-plan.md).
We have seen the main role, head and all-layer S, J, S+J and full effects in
[the primary results](results.json), including the strong S+J averages.
We have counted the available alternatives in the index. The comparisons
below have not run. We have not inspected any effects on the attested pairs.
Keep these analyses separate from the primary decisions.

## Full-network test

Use the same donor, recipient, final prediction, K/V intervention, weights
and signed contrast as in the main study. Give every method the correct
subject S. J is the immediate following token. The live final token is
ineligible. Positions before S have identical K/V in both sentences.

* Exchange S plus each possible later, earlier-than-query token in turn.
  Test the **same immediate successor rule** against S alone, S plus the
  second successor, S plus the last earlier token, S plus the highest
  ordinary mean-attention token after S (all 384 heads, earliest on ties,
  possibly J), and S plus a uniformly random later token. The last control
  uses the exact expectation of absolute error, averaging losses within
  row before averaging rows. Report the lowest error per row in hindsight
  as a diagnostic bound. No test information enters deployable choices.
* Only compare when at least two such partners are available in **both**
  models. This keeps 129 UD and 981 Wikipedia rows, plus 352 additional
  attested directions. Report a restriction to at least three. Keep the
  cohorts separate. As the last noun is usually the query here, add the
  older last-noun comparison on rows with an eligible common noun beyond
  J in both models. Report how many such rows exist.
* Also exchange every earlier position except the pair, and every position
  except J. These are tests of what remains outside the pair and what is
  lost by withholding J when all other earlier inputs are supplied. For
  the pair separately exchange only K or only V and assign half of their
  interaction to each. Neither isolated effect is an additive share by
  default. Keep the query, self K/V and all downstream states live.
* Check the original two-position and single-position measurements, full
  and zero replays on every row. Use native full-sequence Transformers
  for independent checks of the new arms and every eligible partner on
  the first two rows per number per primary source and the first four
  complete attested pairs. Apply the same 0.005-nat tolerance.

## Criteria

Use full F as the reference. On each nontrivial cohort and model, check
80–120% recovery of mean F, MAE ≤25% of mean |F| and complementary mean
absolute effect ≤20% of mean |F|. Require 10% lower MAE than the best
control above, a positive 95% lower bound for the paired improvement,
and lower MAE in singular and plural separately. Reselect the best control
at each comparison. Use the same per-document or per-lemma bootstrap
(10,000 draws, seed 20261223). Also report the paired improvement against
position-only controls, excluding attention. Only a pass across both
models and both main corpora supports a cross-model claim in these samples.
Use the matched, naturally occurring forms as their own check. Report
descriptive results on all eligible pairs, even when J is the only possible
choice. Any win here depends on the donor and a supplied subject and tests
a distributed pathway, with all layers and heads participating. It cannot
establish an autonomous parser, a one-head rule, or a full decompilation.
