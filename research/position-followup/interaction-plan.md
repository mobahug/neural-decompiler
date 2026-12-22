# Follow-up question about two layer-7 senders

**2026-12-22, written after the first-stage results in `f73e392` and before collecting new arms.**
A is L07.H02, B is L07.H10, and the receiver C is L17.H04's self contribution at the adjective.
The single-sender screen failed and stays failed. On the 36 C₆ rows at distance 2, transmitting
A and B together through C beat A on every frame. The median of the per-frame excess over
the two separate effects was 0.01157 of the full shift. The paired distance-1 forms and 19 E₆
rows also gave positive median excesses. The pair vs. A comparison was in the original plan.
The excess and its explanation are **post hoc**.

## A test on other previously used prompts

Before seeing the outcomes of these interventions on either set, predict the following separately on
C₄ (104, coordinated) and C₂ (105, prepositional object). Use each complete 36-row set as archived,
with one/two adjacent to the adjective. Require agreement with 104's and 105's three-head whole
patch on every frame to within 0.002 on both directional shares and recovery, derived from the exact
set in the lock. Keep all frames and the 79 nouns, and stop on a weak or invalid row as before.
Both sets have past task results. Neither is a fresh holdout. They share 35 adjective tokens by
design, so never pool as 72 independent pairs.

Let f(S) be recovery via C when only the layer-7 heads in S are changed in a separate hybrid.
Use the same signed metric, isolation and two directions as stage one. For each set:

1. Predict f(A+B) − f(A) has median ≥ 0.005 and is positive in ≥ 27/36 rows.
2. Predict I = f(A+B) − f(A) − f(B) has median ≥ 0.003 and is positive in ≥ 27/36 rows.
3. Predict a specific partner. B's conditional gain beside A exceeds each of the 14 other
   candidates' gains by a paired median of ≥ 0.003. Compare each other head in layer 7, with A fixed.
   Also show all corresponding singleton effects and interactions to avoid mistaking strength for
   selectivity.
4. Predict f(A+B) > half the full C self swap in paired median, with both directions reported.

The margins describe detectable changes of interest in the original shift, above the observed
numerical discrepancies. These are exploratory predictions. Report each separately, including failures.
Show the same quantities on the three motivating sets and the result of excluding the unmatched
adjectives in C₄ and C₂. Give absolute logit changes alongside fractions. Keep the two directions
separate as well as their average. Do not equate an installation effect with necessity.

## Where does the interaction arise?

Per recipient, let z₀, zA, zB and zAB be the four contributions read from the adjective at C.
Install z+ = zA + zB − z₀ in an otherwise plain recipient. This gives an exact decomposition on
each example (up to floating point), independent of how nonlinear the rest of the model is.

- Downstream interaction = f(z+) − f(A) − f(B). Both individual changes reach the head output
  additively. All remaining non-additivity here arises in the mapping from that output to the score.
- Interaction already present at C = f(A+B) − f(z+). The downstream model converts that input
  difference to the score. This term includes everything up to and including C.

Prediction, lower confidence: the first term is larger in paired median on the two additional sets.
If the opposite holds, report it. Even equal signs do not prove an invariant pathway.

For a diagnostic split write z = a v for the self attention weight and its value. Decompose
zAB − z+ into a₀(vAB − vA − vB + v₀), v₀(aAB − aA − aB + a₀) and the remaining product term.
For each direction replay all eight subsets of these additions starting at z+. Allocate their
effect by averaging marginal score changes over all six orders. Check the per-row sum against the
interaction already present at C within 0.001 recovery. These synthetic combinations need not be
natural model states. The decomposition depends on this baseline. No separate substantive prediction
for the three subterms.

Check that direct intervention on the whole layer-7 pair, without isolating the relay, can produce
a different interaction. Run A, B and A+B at the target, with all downstream heads responding.
Report the raw measurements, 10,000 paired frame bootstrap draws as in stage one, and numerical checks.
Reuse the motivating results only after verifying overlap within 0.002 for all corresponding shares.
These tests do not alter any earlier experiment, record, or claim.
