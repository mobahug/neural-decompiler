# End-to-end audit on the three closed evaluations

This is a post-test integration check. We selected the equal-weight
one-sentence comparison after seeing the last test. All interpretations,
including that choice and the calibrated parameters, must stay fixed.
Do not treat any result here as an independent test of model selection.

Apply the same procedure to **every** evaluation prefix in the study, once.
The only inputs to the rule are decoded token pieces of that prefix and the
ordinary final attention row of L10.H1. Take the word immediately following
each standalone "the" (case insensitive). Pick the noun with the largest
attention total over itself and its immediate successor. Classify a terminal
"s" as plural. These conveniences fit the controlled tokens and will fail
in unrestricted English. No parse labels, template code, donor activations,
other prompts or logits enter this procedure. Count invalid or uneditable
cases as failures with a zero change. Inferring the subject and noun number
from the chosen word gives a separate prediction of the preferred verb.

Calculate the simple sum edit and run the live downstream network. Include
the constant-amplitude and two-coefficient comparisons with the same
automatically inferred noun and number, plus a no-op for numerical replay.
The reference intervention flips the **intended** subject and replaces
all earlier K/V at L10.H1. A wrong choice remains scored against that
original target. Report role and number, model agreement, and raw and
relative MAE against that target for each study. Also report the count of
failures. Never pool the different tests as independent replications.

On the final 2,304 compare every correct choice with the earlier supplied-
subject edit. Verify a separate dense NumPy sample on the first 8 masks of
every frame, covering both verbs in matched orders, with tolerance 0.005
nat. This evaluates the practical cost of composing two parts. It creates
no new decision threshold or upgrade to a claim.
