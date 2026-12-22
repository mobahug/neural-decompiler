# Can a fixed rule follow the noun that controls the verb?

**Precommitment before any model call for this study · 2026-12-22.** The
[previous experiment](../agreement-transfer/README.md) found an effective set of
three sites by greedy search on subject–verb agreement. It left the subject first.
Here we keep those sites and the checkpoint fixed. This is a new rule and new
test. The earlier product rule remains closed. There is no head search and no
change to the project's numbered experiments.

## Predictions at risk

A head may read a graded singular/plural signal at each noun and route it to the
verb with a strength given by its current attention. Learn one number direction
and one causal coefficient per site using **only two-noun sentences and single-site
edits**. Ask three questions on new three-noun sentences.

1. Does this weighted attention point to the grammatical controller when word
   order and syntax disagree with fixed positions?
2. Can its scalar number signal predict the model's is-versus-are score?
3. Can it predict the change in that score under an unmeasured **joint** edit
   restricted to one noun's values in the three selected heads?

The third question distinguishes recognizing agreement from forecasting the
response to an internal intervention. This is a conditional explanation given
the unedited network's attention and values. It cannot explain how attention
itself was computed. Background on controlled agreement and intervention tests
comes from [Linzen et al.](https://aclanthology.org/Q16-1037/) and
[Finlayson et al.](https://aclanthology.org/2021.acl-long.144/).

## Frozen materials

[Manifest](manifest.json) · [generator](protocol.py). Token checks only. The first
draft contained D, C and F. A delimiter shortcut solved all labels on paper, so
we added X **before any forward**. No outcome-based filtering. The number in each
code is the controlling noun's slot, counted from one. The final token shown
predicts the verb. Lowercase articles are literal.

| Set | Prefix | Noun token indices from zero |
|---|---|---|
| D1 | The A near the B probably | 1, 4 |
| D2 | Near the A, the B probably | 2, 5 |
| C1 | The A who saw the B beside the C probably | 1, 5, 8 |
| C2 | The A said that the B beside the C probably | 1, 5, 8 |
| C3 | The A just told the B that the C probably | 1, 5, 8 |
| X1 | The A that saw the B beside the C probably | 1, 5, 8 |
| X2 | The A just said the B beside the C probably | 1, 5, 8 |
| X3 | The A just told the B the C probably | 1, 5, 7 |
| F1 | The A in front of the B behind the C apparently | 1, 6, 9 |
| F2 | In front of the A, the B behind the C apparently | 4, 7, 10 |
| F3 | In front of the A behind the B, the C apparently | 4, 7, 10 |

D has 48 pairs of previously exposed nouns, two orders, four number combinations
and two patterns. C and X together form the primary test. F is a separate check
with fronting, longer prefixes and another adverb. All three groups use **the
same 36 disjoint triples** of 108 human nouns absent from the previous study's
entire vocabulary. Each triple appears in three cyclic orders, so each word
fills every slot. All eight singular/plural combinations are crossed in each
pattern. One sentence and its donor differ at exactly one single-token noun.
All comparisons use the designated parse. Especially in X3, the prefix may
allow alternative continuations. Test the model's actual preference separately.
These are constructed sentences with no human linguistic review.

Rows are in family, rotation, mask order. Bit j (from the low end, starting at
zero) pluralizes noun j. A donor index is the recipient index XOR (1 << j).
All forecasts know noun locations and token identities. Methods may infer
regular number from the surface forms. No fitting uses the test role label,
test scores, test edits or a test template identifier.

## Pinned operations and timing

Use the same Pythia-410M-deduped CPU checkpoint, contrast c = logit(“ is”) minus
logit(“ are”), and tokenizer pins as in the previous study. Larger c favors
“is”. Sites are L13.H10, L16.H12 and L22.H11 at the final prefix token. All
sites are zero indexed. At each edited site replace **only** the value vector
read from noun j by the value for that noun in its flipped donor, leaving keys
and queries on the recipient path. This adds a_live(h,j) × (V_donor − V_recipient)
to the head's pre-projection output. Earlier edited heads can change later
attention. The prefix values are causally upstream of the edited position.
Every other path remains live. This differs from replacing an entire head.

D must reach 60% grammatical preference on disagreements in **each** order,
at least 50% in both directions, a median controller flip of at least one nat,
and a positive controller flip on at least 75% of comparisons per order. A tie
loses. Keep a failure and stop before test. Use 768 ordinary D runs. Measure
each of three single sites for each of two nouns in every D row, 4,608 edits.
No joint D edits. No development budget extensions, model choice, tuning or
restarts on outcomes. Share every measurement with all competitors.

Before test, commit scoring code, fitted constants and gates. Prepare unedited
features only through layer 22, excluding final scores. Save all predictions
and commit them before scoring even the ordinary test answers or any joint
interventions. Replay ordinary computations as necessary to collect targets,
verify features and disclose the cost. There are 7,776 test prefixes and
23,328 unique joint interventions. Report every row. Independently validate
the first family, first rotation and every mask of every pattern with the
earlier NumPy reader, using full-sequence attention and literal value
substitution. Require max absolute error ≤ .005 nat. Include null and dense
controls on D. Numerical controls are counted separately from search.

## Exact candidate

For each head h, average the 64-D noun values V separately by number over
both development patterns, slots and rows. Let m be half the singular-minus-plural
mean difference and o the midpoint. The local number reading is
q(V) = (V − o) · m / (m · m), or zero at zero norm. It averages +1 and −1
on the two D classes. Let a be ordinary attention from the final token to the noun.

* At each head fit one through-origin least-squares slope b_h to the **signed**
  effect c(edited) − c(plain) of the D singleton, using feature
  a(h,j) × [q(V_donor) − q(V_recipient)]. Pool all nouns, orders and directions.
* The rule points to argmax_j Σ_h b_h a(h,j). It uses no donor to select a
  noun. Predict plain c with a single affine calibration, fitted on D, of
  Σ_h b_h Σ_j a(h,j) q(V_hj).
* Predict the joint edit by adding the three signed singleton forecasts,
  Σ_h b_h a(h,j) [q(V_donor) − q(V_recipient)]. No calibration on joint data.
  This deliberately risks failure when downstream responses interact or the
  attention weights move substantially. No role, order or template parameters.

## Frozen competitors

All ordinary scalar features use their own D affine regression (intercept plus
least-squares slope). Other linear models use ridge with D column means and
population standard deviations (1 for constants), summed squared error plus
10 times squared standardized coefficients and a free intercept. A zero
denominator gives zero slope. No test normalization. Compare every eligible
method separately, with the strongest error baseline selected anew in each
resample. A baseline gains no credit for access to a held-out final score.

**Noun choice.** First, last, middle (lower middle on D), the delimiter heuristic
and each single head's maximum attention, plus the sum of the three heads'
attention. Delimiter chooses the first noun following the last comma or
standalone “that”, defaulting to the first noun. This intentionally strong
surface rule was specified with knowledge of the templates. It is not given
test labels. Tied maximum scores count as wrong.

**Ordinary c.** Use D mean alone, and separately the number (+1 singular, −1
plural) of the first, last, middle or delimiter noun, the sign of the sum
of noun numbers (zero on a tie), each single head's attention-weighted sum of
noun numbers, the equal-head sum of those three features, and a three-slope
ridge on the same features. Also fit a three-slope ridge on the three per-head
sums of a × q. Include a direct linear readout of the ordinary head outputs z,
using an affine fit of the sum of direct contributions, and a higher-capacity
ridge on the concatenated 192 z coordinates. Here and below a head's direct
direction is its block of the attention output matrix transposed times the
centered final norm gain-weighted is-minus-are unembedding. Constant biases and
scales are absorbed by the fit. No final residual statistics enter a predictor.

**Joint effect.** Zero and the following sums of D singleton fits. The first
features use the change in surface number (±2). Fit one slope per site on
number change alone, then separate slopes for a chosen vs unchosen noun for
each of first, middle, last and delimiter. Fit one slope per site on attention
times number change. Another control replaces the number change by the value
change projected onto the direct direction. A compact ridge per site uses
attention times each of number change, q change and direct change. A larger
ridge per site uses all 64 coordinates of attention times value change.
No control sees the outcome of an edited test run at prediction time.

All controls except the two full-vector ridges are the **simple comparison**.
Also report the strongest of the entire budget-matched field. Different
parameter counts and input requirements remain a limitation.

## Decisions fixed before D

Aggregate within each lexical triple, weighting patterns, orders, masks and
(for causal error) edited slots equally. Use all observations including weak
effects and model errors. Average triples. For uncertainty use 10,000 paired
resamples of 36 triples with replacement, NumPy PCG64 seed 20261223, linear
2.5/97.5 percentiles. Keep all repeats together. A positive difference means
the rule saves error. Best baseline means one method for the relevant sample,
not a new choice for each sentence. Break reporting ties alphabetically.

* **Task gate.** In each pattern apply the D behavior thresholds on mixed
  number cases (both numbers present), using controller flips averaged over
  all number combinations for the flip statistics. Also report the hard cases,
  where both distractors agree against the controller. Under the primary
  designation require every C and X pattern to pass. F is checked separately.
* **Transfer.** Require the task gate, at least 80% correct controller choices
  for each controller slot, at least 80% sign agreement with the model on mixed
  cases and 70% sign agreement on hard cases for each slot, plus all of the
  following causal criteria. On controller edits, require mean absolute effect
  ≥ .50 nat per slot. Require the average effect oriented toward the donor's
  number to exceed every other slot's mean in the same role group and reach
  ≥ 25% of the corresponding mean full controller flip. Require joint MAE
  over all edits ≤ 50% of mean absolute effect, guarding against tiny signals.
  Apply the same rules separately to F. No pooled rescue of a failing panel.
* **Superiority.** For each of ordinary c and causal change, require ≥ 20%
  lower mean absolute error than the strongest simple competitor, the paired
  lower interval endpoint for absolute savings above zero, and positive gain
  on hard cases. For causal error also require positive gain on controller
  edits alone. A combined win needs transfer and both superiority tests.
  Report the stronger comparison against all controls as well. A tie is a miss.
  Report the rate of getting all three controllers right on the same ordered
  words as a diagnostic. Report C and X separately, without changing the primary.
* A miss closes this rule version. Preserve any success on narrower questions
  and do not refit on these examples. No cross-model or general grammar claim.
