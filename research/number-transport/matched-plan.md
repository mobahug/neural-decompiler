# Matched word order and a one-dimensional intervention

Separate prospective stress test motivated by the ceiling on the first
7,680 prefixes and L10.H1's top rank on C1/C2. The earlier forecasts and
decisions are closed to revision. At this freeze the primary and two-word
test edits are still running. No forward on these new prefixes has occurred.

## Change the grammar by swapping the same tokens

Thirty-two fresh triples (96 new single-token nouns) in two verb strata,
eight number masks, three controller slots and two endings. Within each
set of three prefixes, only positions 2, 3 and 6 can differ. The exact
multiset of token IDs, positions of all nouns, length and readout word
stay fixed. No punctuation. The deterministic intended readings are:

* The A **that heard** the B **from** the C almost certainly … (A)
* The A **heard that** the B **from** the C almost certainly … (B)
* The A **heard from** the B **that** the C almost certainly … (C)

Also use "read" and "most likely". See [constructor](matched.py).
Every last noun now has a distinct successor before the prediction.
Some scenes are artificial. "read" allows a past tense interpretation
and the written prefixes need not uniquely license our intended parses.
Keep every row, separately reporting both verbs, endings and all slots.
Reapply the original behavior gates by slot × ending and report both verbs.

Reuse **all** [two-word forecasts](window-plan.md), frozen on C1/C2, with
no parameter changes. Also show a deliberately template-aware ceiling:
if "that" immediately follows A choose A, otherwise choose the next noun
after "that". It predicts the intended slot perfectly by construction.
Use the same subject-number calibration as the comma baseline. The word
order criterion requires ≥90% role accuracy in each slot and at least
80% of matched triples of predictions correct in all three orders. Report
the fraction tracking all orders of Pythia's verb choice when numbers
conflict. For a continuous forecast win require ≥10% lower overall MAE
than the best comparison, positive lower paired advantage and lower MAE
for each slot. Report verb and role even if the strength criterion fails.

## Can one scalar replace this head's causal response?

Target the whole earlier K/V edit into the final token at **L10.H1**
(layer and head numbered from zero), keeping all other heads' incoming
edges fixed and computing downstream blocks live. This is a local target.
Report its share of the model's full subject flip. A perfect result on
this target alone cannot explain the whole model.

For each of three candidate nouns separately pair ordinary runs by flipping
only its number. The same algorithm is applied without access to controller
identity, which is used only for stratified scoring. Let a be the ordinary
recipient's attention row at L10.H1 and V the values. Define

    q = a[n] (V'[n] − V[n]) + a[n+1] (V'[n+1] − V[n+1]).

The primary direction u is the normalized mean development derivative of
the verb contrast with respect to the mixed head output, already fixed
in development.npz. Add **u (u · q)** to just this head's output. No keys,
attention weights, other values or orthogonal components are transferred.
Use the same direction in every sentence. Compare physically against:

1. All 64 components of q, and separately the 63 orthogonal components.
2. The same rank-one edit along the direct final logit direction projected
   through this head's output matrix (centered LayerNorm gain × unembedding).
3. The same rank-one edit along the ordinary development mean head-output
   difference between singular and plural subjects.
4. The full value changes at each of the two positions separately, the joint
   K/V edit on those positions, and no edit.

Test whether the scalar **recovers the head effect** on subject flips:
mean absolute distance to the head target divided by mean absolute target
≤25% pooled and ≤35% per slot, pooled signed recovery 80–120%, residual
orthogonal share within ±20% of target, and target magnitude ≥0.5 nat
per slot. Separately require ≥10% distance improvement and positive lower
paired bound versus the better of the two equal-rank simple controls,
reselecting in each draw. Also report the mean absolute error on the two
other nouns. The 64-coordinate response is a size comparison.

As a stricter computational test, use one fitted gain times the signed
scalar change to forecast the whole head effect without downstream
computation. Fit that gain through zero on the previously measured C1/C2
subject edits for this head. Compare identically calibrated direct and
mean directions, zero, constant development mean, ordinary full change
times development ratio, summed attention at the two positions, and a
direct projection of the two ordinary mixed head outputs' difference.
For this forecast require ≥10% lower subject MAE pooled than the best
simple comparison, positive lower paired advantage and lower MAE than
the best simple method in each slot. No fitted gains in the physical test.

Use 10,000 paired PCG64 draws (seed 20261222) over 32 whole triples,
retaining 16 triples per verb. Keep both flip directions and all number
patterns. Intervals address lexical variation only. The physical response,
forecast and order checks are distinct decisions. Report all failures.

Commit code and development parameters before new ordinary runs. Seal
forecasts before matched test edits. A separate dense NumPy reader must
match all edits for the first eight masks of each verb in each frame within
0.005 nat. Require finite values, exact pairing, ordinary replay and the
same tolerance on zero and development-head identities. No new claim
levels or retrospective replacement of outcomes.
