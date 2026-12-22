# Frozen comparison before discovery

**Stage 2 · 2026-12-22.** The [D behavior result](development.json) from commit
`4eaba81` cleared [stage 1](design.md). No agreement edits or L/P/R forwards
precede this specification. Three different claims are at stake. The earlier project
supplies a set of three sites and a search procedure. The two-head predictor below
is a new, falsifiable extension of the earlier [interaction observation](../position-followup/README.md).
It does not inherit the status of MD-2.

## Measurements and costs

Write c for the is-minus-are logit contrast. Compare plain prefixes differing at
the subject alone. At each selected head, replace its output at the **last prefix
token** with the corresponding ordinary donor value. Clamp all selected sites even
when a previous edit has changed their inputs. Recompute all other downstream
operations. This isolates what crosses these sites and lets other paths react.

In the singular recipient (install) the predicted direction is down, in the plural
recipient (block) it is up. Let y be that direction (−1 or +1) times edited c minus
plain c, with the multiplication applied to the difference. One plain model
preference is “is” for a singular subject and “are” for a plural one, including
conflicts. The compact hypothesis is that individual sites carry graded information
about the subject and their contributions can reinforce or suppress each other
in proportion to the strength of the two signals. The actual forecasts may have
either sign. The subject is always first, so position is a competing explanation.

One unit of search cost is one recipient under one nonempty intervention, regardless
of cache reuse within a forward. A pair costs one unit per recipient. Count failed
candidates and both directions. The 144 D ordinary runs are shared. Cap each
selector at 17,000 D edits, the union including predictor fitting and numerical
checks at 25,000. Reuse identical rows, keep their raw scores and a cost ledger.
No extra search if a method stops. All predictors have the same development
measurements and access to the same unedited states. No predictor can run any of the
model's layers on an altered state. Comparing information and intervention budgets
does not imply equal FLOPs or equal parameter counts.

## Can we find a set? Can we carry over the previous set?

1. Use the existing [MD-2 v1 decisions](../../src/neural_decompiler/read_chain.py)
   and [MD-1 measurements](../../src/neural_decompiler/read_discovery.py).
   For the 36 D anchor pairs, recover the full shift F = c(sg) − c(pl).
   For each edit, rec = (y_install + y_block)/(2F). Use medians with F ≥ 1.
   The profile swaps the residual at subject index 1 **entering** each of 24
   layers, both directions, on all anchors. At the final prefix token measure
   all 384 singletons on D1's 18 anchors. Use D1 median attention to the subject,
   averaging the two ordinary rows first. Use the original first and filled paths,
   including all failed prefixes, D1 ≥ .70 and D2 ≥ .60. Score both paths on both
   halves for the record. The original decision function alone chooses or stops.
2. If found, compare at exactly its k. Otherwise keep the stop and use k = 3
   for controls only. Use D1 top k by singleton recovery, attention, and direct
   logit attribution (DLA), plus greedy search. For DLA project the centered
   plural-minus-singular head write through the final norm gain and is-minus-are
   row at the singular residual scale, dividing by −F. For greedy, start with
   the strongest singleton at k = 1. At k = 2 search all 28 pairs among the top
   eight singletons. From there add the best remaining head from the top ten
   singletons at each step through eight, maximizing D1 median rec. Break all
   ties by canonical head tuple. Show the top and greedy curves for 1–8.
   Keep the original three heads L07.H02, L07.H10, L17.H04 unchanged as an
   additional three-head transfer control, independent of discovery.
3. For each template separately, apply the D behavior gate proportionally. To
   declare a set carries the effect also require ≥ 100/120 flips with F ≥ 1,
   guarded median rec ≥ .60, ≥ 90/120 with rec ≥ .50, and both guarded
   direction medians ≥ .50. Weak flips count as losses and as minus infinity
   for these medians. These proportionally rescale the 103 carry criteria.
   For transfer require both P and R. For superiority also require a paired
   95% lower bound above zero on MD-2 minus the best matched baseline, measured
   by mean **absolute error to the donor** saved (baseline error minus MD-2
   error, nats), using all rows, with positive savings on conflicts.
   Overshooting cannot improve this endpoint. A coincident set gives no win.

## Can we forecast the interventions?

The panel is all 15 unordered pairs and six constituent singles among the top
six D1 singleton heads. This is independent of success or failure of MD-2.
Use **all** 36 D families and all four cells for fitting once selection is final.
These exact sites are seen on D. Every L/P/R forecast is made on new sentences,
conditional on ordinary donor and recipient runs. The task is transfer across
inputs and structures, with no claim of predicting unseen combinations of sites.

For each head h, use the 64 pre-output-projection coordinates z at the target.
Let d = z(pl) − z(sg), and m be its mean over the 72 D flips. Define the signed
strength x = (d · m)/(m · m), zero if m vanishes. It is the same in both
directions. Fit each of the four recipient cells separately. For a scalar feature
v and target u, fit slope b = Σvu/Σv² on D, using zero for a zero denominator.

* **Primary, product.** First fit each singleton y_h ≈ b_h x_h. For pair i,j
  predict y_ij = b_i x_i + b_j x_j + g_ij x_i x_j. Fit g to the joint result
  minus the two fitted terms. The final term predicts the extra beyond addition.
  This predicts exactly zero extra when either signal vanishes and permits a
  negative extra. No test-time tuning or clipping.
* **Controls.** Zero change. DLA summed at recipient scale. Sum of D singleton
  medians. Sum of the very same fitted singleton terms without the product.
  D pair median. D median pair recovery fraction (y/F on strong flips) times
  test F. Fitted sum plus the median D residual as a constant offset. Per-pair
  ridge on x_i, x_j, the two donor-oriented DLA contributions, the two recipient
  attention weights on the subject, c(recipient) and c(donor), with intercept.
  Center inputs and divide by D population standard deviations (use 1 for
  constants), squared-error **sum** plus 10 times squared slopes, free intercept.
  For singles use the analogous one-head inputs. Repeated controls can coincide.
* Separately report true interaction I = y_ij − y_i − y_j, error of the product
  term against I, zero-extra error and the error of the D cell median I.
  Also report the error of adding **measured test singles** as a diagnostic only.
  It consumes held-out edits. No such input is available to the competitors.

## Fixed analysis and exit

For each method, average absolute errors equally within each of 60 lexical families
over P and R, both N numbers, both directions, all 15 pairs. No exclusions. Then
average families. Report L and each syntax separately, both directions and
conflicts (cells 1 and 2, counting from 0). Use PCG64 seed 20261222 for 10,000
paired resamples of 60 whole families, keeping P and R together, with linear
2.5/97.5 percentiles. Use the lowest-error baseline afresh for every comparison,
including each resample. Break reporting ties lexically. A tie cannot win.

A predictive win needs both P and R to pass the behavior gate, mean |y_ij| ≥ .50
nat in **each**, and pooled mean |I| ≥ .10 nat. Require primary MAE at least 20%
below the strongest eligible control, the paired lower bound on absolute error
saved above zero and strictly positive savings on conflicts. Require lower MAE
for the product term than zero-extra to credit interaction. A miss ends this
version. No substitute winner or second attempt on these examples. Sign accuracy
for |y| ≥ .10 and |I| ≥ .10 (ties wrong), cellwise diagnostics and the old trio
are descriptive. The interval quantifies lexical variation for these fixed
constructions and this model.

Lock code, sites, parameters and budgets in local Git before any ordinary test
run. Commit predictions and ordinary scores before any test intervention. Keep
the raw D ledger, test scores, signed predictions and analysis. Before test,
require full-sequence vs target-only D checks, a null check and layer-zero
subject swap to agree within .005 nat. Cross-check a prespecified sample
(first two families of D, L, P, R, both directions and both intervening noun
numbers, all panel singles and pairs plus all selected sets where measured)
in an independent dense NumPy forward within .005 nat. A failed numerical
check invalidates the corresponding inference pending investigation.
