# Is moving the edit enough?

**Final diagnostic on already used sentences.** After the large matched ending
difference at `4e3554b`, a possible explanation is that the same heads still
matter at the preceding noun, even when the prediction is now at the adverb.
The other possibility is that the strong read at the preceding noun is local
to predicting the very next token. The shortening comparison cannot distinguish
them. No model selection, refitting or new primary test here.

Retain the six original **long** patterns in the [ending check](ending-plan.md)
and all 1,728 of its recipients with the same controller donors. Keep the final
logit readout at the adverb in all conditions. Define p as the preceding noun's
position and t as the adverb's. Copy the full outputs of the same three sites
from ordinary donors at p only, or at p and t. At later layers recompute all
positions causally downstream of the first edited position, including keys
and values at p. The t-only scores already exist. Include a t-only numerical
replay on the first family to check comparability.

Predict that the p-only effect reaches 25% of the mean controller change and
that adding p to t increases the recovered share by at least 10 percentage
points in pooled C1/C2/X1/X2. Require a positive paired lower endpoint on
the latter gain and positive gains with first and middle controllers separately.
Also report whether combining both restores 75% or more. Compute interaction
as joint minus t-only minus p-only in donor-oriented nats. Report F1/F2
separately. Use the same paired 10,000 triple draws and first-family dense
NumPy validation to .005 nat. This adds 3,456 new edits. All inferences are
exploratory. Whatever the outcome, close the diagnostic without a wider search.
