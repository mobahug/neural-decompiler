# How one attention head carries subject number

**A compact intervention transferred across grammar and word order. Its
accuracy advantage over simpler methods did not transfer consistently.**
In a new set of 1,536 matched prefixes, changing one scalar reproduced
99.3% of the mean effect of exchanging all earlier inputs to one attention
head. This head carried 36.2% of the whole subject-number effect. The
difference matters. The scalar still relies on the rest of the model to
turn its change into a new verb preference.

[Executable rule](compact.py) · [Verification and data](reproduce.md) ·
[Primary study](design.md) · [Two-word test](window-plan.md) ·
[Matched orders](matched-plan.md) · [Single-sentence test](solo-plan.md)

To inspect individual predictions, open the [11,520-row CSV](examples.csv)
or run `python -B inspect_prefix.py M2a 58` from this folder. The latter
reconstructs the second example below from stored measurements.

This is local research on one deduplicated Pythia-410M checkpoint.
It extends [the preceding-token test](../controller-transfer/ending-note.md).
Earlier claims and experiments remain unchanged. The primary study and the
three follow-ups have separate decisions. We chose the follow-ups in sequence
as results became available. All prospective freezes are local Git records.

## The most informative comparison

The nouns stay in place. Only *that*, *heard* and *from* move. The bold noun
controls the intended next verb. Each row uses the same eleven tokens.

| Prefix | Preferred verb | Flip the subject | Swap inputs of L10.H1 | Change one scalar |
|---|---|---:|---:|---:|
| The **club** that heard the comics from the studio almost certainly | is | −9.09 | −5.08 | −5.02 |
| The club heard that the **comics** from the studio almost certainly | are | +9.97 | +3.85 | +3.61 |
| The club heard from the comics that the **studio** almost certainly | is | −9.53 | −5.00 | −5.46 |

These are changes in logit(" is") minus logit(" are"), in nats. Positive
moves the prediction toward *is*. The example is triple eight, mask two,
from [the matched set](matched.json). Aggregates below orient changes in the
direction of the donor's grammatical number and use ratios of means.
All tests retain incorrect predictions.

For each candidate noun, add the final attention weight on the noun and
the weight on the following word in layer 10, head 1 (zero-based). Choose
the largest sum. The rule uses noun boundaries, with no supplied controller.
It chose the intended noun **1,531 times out of 1,536** (99.7%) and got
all three orders right in **507 of 512** matched sets. Noun-only attention
got all three right in 496 sets. A hand-coded grammar test using the position
of *that* got all 512 by construction.

Accurate parsing can hide a poor model of the network. The rule agreed with
Pythia's verb choice on 1,522 rows but tracked only two of its twelve
departures from the intended grammar. Some cases involve a collective reading
of *youth*. The rule's calibrated score had mean absolute error (MAE) 1.176
nats versus 1.125 for the template rule. The gap was inconclusive and the
prespecified advantage failed. [Matched results](matched-results.json)

## A physical test inside the head

Consider two ordinary sentences differing only in number at a specified
noun. At the final token, exchange all earlier keys and values of L10.H1.
Keep the query and self input from the recipient. Recompute the downstream
network. This gives a causal reference for **one head**. To approximate
it, take the changes in the two value vectors at the noun and its successor,
weight them by the recipient's attention and project their sum onto one
fixed direction. Add that vector to the head before its output projection.

The direction is the normalized mean gradient of the verb contrast with
respect to that head's mixed output on 576 older sentences. It has 64
coordinates. Only a single scalar changes from example to example. All
three candidate nouns were evaluated. The following scores use subject
flips, with the other two nouns reported separately in the raw results.

| Change at the head | Mean effect in nats | Share of head target | MAE to head target |
|---|---:|---:|---:|
| Whole earlier K/V reference | 3.254 | 100% | 0 |
| Both value vectors, all 64 coordinates | 3.286 | 101.0% | 0.129 |
| Learned scalar | 3.231 | **99.3%** | **0.224** |
| Direct logit direction, one scalar | 3.094 | 95.1% | 0.285 |
| Singular–plural mean direction, one scalar | 2.474 | 76.1% | 0.846 |
| Remaining 63 dimensions of the two-value change | 0.010 | 0.3% | 3.243 |

The learned scalar had **21.5% lower MAE** than the best equally sized
comparison. The paired 95% interval for the difference was 0.041–0.082
nats, reselecting the better competitor in each draw. Relative MAE was
8.3%, 8.0% and 4.7% for first, middle and last controllers. The overall
6.9% relative MAE and mean share [98.3%, 100.3%] met the thresholds.
Averaging can hide individual errors. The 63-dimensional share concerns
only the residual from this particular two-position value edit.

The whole model moved 8.983 nats on average. L10.H1 accounted for
36.2% [34.6%, 37.7%] on this set. A forecast that skipped the downstream
computation had MAE 1.488 versus 1.143 for a development fraction times
the ordinary paired change. This limits the result to the intervention.

## Remove the opposite-number sentence

The [stress test](solo-results.json) used 2,304 additional prefixes in
relative and temporal clauses, with 48 triples of human nouns disjoint
from the rest of this study. These nouns had appeared in earlier repository
research. Each edit was given the candidate subject's position and number.
No opposite-number input is needed for the following practical rule.

1. Read two weights from the final query in L10.H1. Call attention on the
   subject *a* and on its immediate successor *b*. Both precede the query.
2. Multiply their sum by 3.07496. Use a negative sign for an originally
   singular subject and a positive sign for a plural one.
3. Add that scalar times the same fixed unit vector to the head's
   64-dimensional mixed output. Continue the ordinary forward computation.

[compact.py](compact.py) and [solo-lock.json](solo-lock.json) implement this
small rule. The original comparison supplied the intended subject to all
methods. We later combined the locator with the edit in the audit below.

| One-sentence edit | MAE to the head effect |
|---|---:|
| Equal weighting of the two attention weights | **0.580** |
| Two coefficients with the mean direction | 0.634 |
| Constant amplitude on the learned direction | 0.728 |
| Two coefficients with the direct logit direction | 0.757 |
| Proposed separate coefficients on the learned direction | 0.798 |
| Noun attention alone | 1.317 |

The two-coefficient proposal recovered 90.2% of the average head effect and
passed its recovery criterion. The simpler sum beat it by 0.219 nats
[0.144, 0.293] and overshot the mean by 4.6%, with 13.9% relative MAE.
Both use the same gradient direction. The sum was a prespecified comparison
and is the **post-test choice** for the executable example.

Repeating the paired scalar transfer on these new frames yielded MAE 0.376
versus 0.414 for the direct direction, a 9.3% reduction. The gap favored the
gradient [0.029, 0.049] nats but missed the 10% criterion and reversed for
first subjects. Giving each direction an extra development scale factor left
the best comparison unchanged. The earlier 21.5% win is specific to its test.

## Running the pieces together

The [integration audit](integration-results.json) revisited every test row
after selecting the simple sum. It used the original token pieces and the
attention row at one head. The code looked for three nouns immediately
following *the*, selected one with the two-token attention sum and used a
final *s* as the plural indicator. It then applied the proposed edit with
no donor, supplied subject or number label. The actual subject swap remained
the reference, including when the code chose the wrong noun.

| Reused evaluation | Correct subject | Matched verb choice | Sum MAE | Constant MAE | Two-coefficient MAE |
|---|---:|---:|---:|---:|---:|
| Initial routing test | 7,680 / 7,680 | 7,680 / 7,680 | 0.651 | **0.580** | 0.881 |
| Matched word orders | 1,531 / 1,536 | 1,521 / 1,536 | **0.526** | 0.589 | 0.652 |
| Single-sentence stress test | 2,291 / 2,304 | 2,294 / 2,304 | **0.595** | 0.739 | 0.812 |

These errors are relative to the whole-head **intervention** in nats.
All rows were editable. On the second example above, the noun *comics*
received 0.516 attention and the word *from* received 0.459. The rule
added 2.998 along the learned direction, changing the verb margin by
+3.830 nats. The whole head moved it +3.847. The separate paired-value
experiment in the first table used a different scalar (+3.605 nats of
downstream change). The automated verb choice uses the selected word's
number. The earlier observational test used a weighted sum over all three.

This is a [post-test check](integration-plan.md) with no new sample. The
surface assumptions break on irregular plurals, intervening adjectives
and numerous other natural constructions. The locator still needs model
attention and the resulting change still runs through the remaining blocks.

## Where the signal entered the final token

The [primary study](results.json) used 7,680 prefixes from forty triples of
new nouns. All eight number masks, three rotations, four frames and both
endings stayed in the sample. This is a separate set from the matched
and single-sentence tests. Pythia preferred the intended verb in every case.
We exchanged subsets of earlier K/V inputs into the last token at all 24
layers and 16 heads per layer. Its self input and downstream state could
respond at every layer. Averaging the contribution of each group over all
orders of replacement gives this partition of the mean 8.290-nat change.

| Last crossing into the final token | Share | 95% interval |
|---|---:|---:|
| Subject itself | 58.5% | 57.3–59.8% |
| Between subject and final noun | 35.6% | 34.2–37.0% |
| Last distractor noun | 4.3% | 3.9–4.6% |
| Inserted *almost*, empty in half the frames | 1.6% | 1.5–1.7% |

Inserting *almost* before *certainly* reduced the direct share by 2.09
percentage points [1.43, 2.73], far below the predicted ten. A separate
two-factor split assigned 97.6% to changing values and 2.4% to changing
keys. This concerns changes in a paired comparison with live attention.
The ordinary attention pattern still determines where information is read.
A depth-order decomposition assigned 49.0% to layer 10 and 16.6% to layer
22. Order-dependent layer shares and token shares are different views of
the same change and cannot be added.

The [two-word test](window-results.json) swapped the subject and immediate
successor together. It recovered **86.3%** [85.8%, 86.8%] and had MAE 1.138,
compared with 3.019 for the subject and second successor and 3.105 for the
subject and last noun. L10.H1 alone reading the pair recovered 43.0%.
The immediate successor alone recovered 26.4% overall, but only 6.7% in
*The A next to the B behind the C*. The subject plus *to* recovered 84.6%
there versus 74.5% for the subject plus *next*. The across-frame relay
criterion failed. The two-word rule's strength forecast also lost, 1.082
versus 0.853 nats for a direct projection of the same head.

The original three heads recovered 33.2% under these earlier K/V edits.
The new 12-head list recovered 97.0% but selecting the 12 largest individual
interventions recovered 97.8%, with lower MAE (0.341 versus 0.380).
Forecasting 16 intervention effects from ordinary activations also lost
to a simple arm-and-slot fraction (0.965 versus 0.766 nats). The simple
fraction gets both ordinary sentence scores. It is a conditional baseline.

## Decision

Keep the two-position signal and the tested one-dimensional intervention
as a compact local explanation. Use the simple sum as the working rule for
the one-sentence test and keep the constant comparison. These results do not
establish a general parser, a complete decompilation or a consistent gain
from a more complicated estimator. All intervals resample complete noun
triples, preserving repeated forms and methods. They describe variation over
words within these templates. Only one checkpoint, one target contrast and
synthetic English prefixes were tested.
