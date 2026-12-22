# Generating a number intervention from one prefix

Prospective follow-up to the [two-position finding](../natural-transfer/README.md).
The previous studies, including results for specific sentences, are known.
The current input construction, eligibility counts and token IDs have been
inspected. No forward pass on a new prefix or new intervention has run.
This plan precedes fitting. Keep the primary rule fixed and retain failures.
Any other learned procedure identified in development must be frozen and
described separately before seeing a fresh result.

## Information boundary

For each checkpoint independently, fit only on previous Wikipedia examples.
A training pair may supply the number difference. At prediction use only
the recipient's ordinary tokens, activations, derivatives, the fitted
parameters, and the checkpoint's block and readout weights. Give the
conditional experiment one additional integer, the subject token index S.
The end-to-end attempt must infer S. In both, read grammatical number from
the selected surface token ending in s. Use its immediate successor J = S+1.
Require S and J to precede the last token T.

At inference, never construct alternate text, look up the opposite token
or its embedding, run an alternate prompt, or read an alternate state,
verb label, donor score or evaluation annotation. Raw position selection
must have no noun list, syntactic labels or additional sentence. The
calculation may run the model's frozen blocks locally on modified hidden
vectors. Every row must be independent of other rows in its batch.

Store only the token sequences in the recipient file. Use a separate
address file for the conditional comparison, and keep the replacement
IDs in a separate scoring file. Commit the predictions and checksums of
the generated value changes before opening that scoring file in a model
run. Direct comparisons with the true counterfactual come afterwards.
An implementation that just rebuilds the alternative input is ineligible.

## Samples

[Constructor](inputs.py) · [Fingerprints and sizes](inputs.json)

Use the same tokenizers, checkpoints, contrast and text sources as before.
Remove from development every subject stem used in the treebank check.
Split the remaining old Wikipedia data by stem into fit (278 stems, 1,152
recipient rows) and tuning (92 stems, 314 rows). The balanced sentences
and naturally attested pairs are included only in their assigned split.

Use the original lowercased Wikipedia prefixes in the Linzen release with
NN/NNS before is/are, a compatible article or possessive, no intervening
coordination, present finite verb, was or were, at most 32 alphabetic
words and at least two words after the subject. Allow intervening modifiers
before the noun. Require a regular one-token subject in each vocabulary
with exactly a one-token change to its opposite form. Drop all previously
paired subject stems, all old contexts including donors, and keep a
deterministic 20% stem reserve outside this test. All donor text is used
only at construction and judging. Different roles can share vocabulary.

* Fresh balanced test, 960 rows in 480 new stems. One natural prefix per
  stem and number by fixed hash ordering. Both versions of either prefix
  are barred from being selected again.
* Stress test, 771 additional prefixes in 635 stems. The subject has a
  preceding common noun or is followed by something other than the listed
  IN prepositions. Some stems recur from the first group. Analyze separately.
* UD check, 163 earlier EWT/GUM prefixes in 120 document clusters. These
  are previously exposed examples with new interventions. Neither their
  labels nor their subject stems enter training. Never call them fresh.

This is conditional on regular morphology and the prefix eligibility
rules. No filtering by behavior, intervention result or estimated
confidence. The suffix heuristic is valid at the intended subject by
construction. It can fail on another choice.

## Primary computation

Let D be the equal-stem mean of plural minus singular input embeddings in
fit. Use a single 1,024-vector per model, with the same direction for
every word. Let s = +1 on a singular recipient, −1 on a plural recipient.
At the input put δS = s g D, δJ = 0. For every layer use the original
source residuals and the checkpoint's own normalized value map to compute

    ΔVi = V(Xi + δi) − V(Xi)                   for i in {S, J}
    ΔZS = A(S,S) ΔVS
    ΔZJ = A(J,S) ΔVS + A(J,J) ΔVJ

Per-head multiplication uses the recipient's ordinary attention. Update
each δ by subtracting the original block result from the result with
Xi + δi and Zi + ΔZi. This includes the actual residual, projection,
normalization and MLP in each native ordering. For the final query supply
only the predicted V changes from S and J. Keep the earlier keys ordinary
and recompute the final position, including query and self, through every
block. Call this the frozen-attention rule. Freezing concerns two local
source rows. The final row remains live.

## Comparisons

* Tune a common gain per method and model on the tuning set by minimum
  MAE to the true two-position K/V intervention. The grid is 0, 0.5,
  0.75, 1, 1.25, 1.5, 2 and 3. Break ties toward the smaller gain.
  Keep the fitted direction and all reference templates fit-only.
* Same-information physical alternatives are no change, the same procedure
  applied at the subject alone, a constant fit-set mean change to the two
  value vectors at each layer and head, and the subject alone combined with
  the mean successor change. Allow them their own gain. Include a local
  recalculation using the same single-vector shift and fully responsive
  source attention and keys as a more expensive comparison. The main
  claim concerns the frozen-attention rule.
* At the primary gain remove the S to J edge, isolate J's outgoing changes,
  replace A(J,S) by its fit mean, omit local MLP changes, or replace D by
  an orthogonal norm-matched control. Report the true subject-only and
  successor-only effects too. Isolate the consequences of replacing keys
  and of using the second position. Keep the same true target throughout
  each comparison.
* Include score-only alternatives. Fit a constant, an affine function of
  the ordinary signed verb margin and source distance, and a calibrated
  first derivative along D on fit. Also try reflection of the ordinary
  margin, which reverses its sign by construction. Fit separately for P
  and F. These scores do not change a model state. Report this comparison
  separately from physical recovery.
* Raw subject selection considers alphabetic token pieces that leave two
  earlier positions for intervention. Compare a linear selector trained
  on fit using the final attention and number sensitivity with an unfitted
  derivative, ordinary attention, the original one-head window, first and
  last eligible tokens and first and last after "the". Freeze the exact
  selector and any development-only choices before fresh collection. Count
  every failure in both role and end-to-end comparisons.

## Judging

Define c as logit(" is") minus logit(" are"). The effect of an edit is
s_true (c_original − c_edit) using the true number even for a wrong guess.
P is the effect of replacing all earlier inputs to the last position from
S and J alone, using the true donor K/V across the network. F uses the
whole changed input. Judge the conditional and raw predictions separately
to P and to F. Include both absolute error in nats and MAE divided by mean
absolute target. Recovery is a ratio of signed means. Report sign agreement
with edited verb preference and actual switches, including missed switches.

Require baseline balanced accuracy ≥70%, mean F >1 nat and F positive
in ≥75% of rows. For recovery require a target above 1 nat on average,
80–120% mean recovery, relative MAE ≤25% pooled and ≤35% per number,
and ≥85% agreement with the edited verb preference. For an advantage
require ≥10% lower MAE than the best specified control, a positive lower
95% bound for the paired improvement in nats, and lower MAE within each
number. Reselect the best control on every comparison and resample.
For raw localization require ≥90% accuracy and a positive lower bound
versus the strongest simple location control. Claim robust transfer only
when each model passes on both new samples. Keep UD separate.

For a specific successor computation require a true isolated J effect
above 0.5 nat on average, ≤35% relative MAE on J and ≥10% lower error
than a mean successor template with positive lower 95% bound. Compare
the predicted and actual value displacement arrays for S and J directly.
Report relative Euclidean error (square root of total squared error over
total target energy) and rowwise cosine. Also weight the head vectors by
the ordinary final attention from the recipient. Require ≤50% relative
Euclidean error for a claim of vector reconstruction, independently for
each position and weighting. No verbal switch can establish that claim.

Use 10,000 paired PCG64 draws, seed 20261224. Resample whole subject
stems for Wikipedia and documents for UD. Analyze the three samples
separately. Report conditional percentile intervals without a family-wide
significance claim. Require finite values and ≤0.005 nat discrepancy on
ordinary replays, zero interventions, all-prefix exchange and independent
checks. Verify a stratified sample via full-sequence native Transformers.
Log engineering incidents and preserve every frozen decision.
