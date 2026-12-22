# Transfer to two untrained verb contrasts

This is a secondary generalization test. It was designed after observing
the main subject choices and the development results. No example from
these new contrast sets has been scored. The original targets, decisions
and lexical reserve remain separate.

## Rationale

A rule learned on *is / are* might exploit the scores of those two words.
Test an irregular pair (*has / have*) and a regular pair (*includes /
include*) on original Wikipedia sentences with those continuations.
These two pairs have ample coverage in both numbers after the token
screens. We inspected only eligibility counts to choose the contrasts.
This is transfer within subject–verb agreement, across verbs in one corpus.

## Inputs

Use the pinned Linzen Wikipedia source, the same grammatical and length
screens, and require the target verb tag VBZ for singular, VBP for plural.
Require a one-token verb in both models and verify both continuations.
Exclude every fit and tuning subject stem. No earlier prefix or its
constructed opposite may recur. Evaluation stems from the previous tests
can recur. Record how many stems are entirely new. The two verb samples
can share vocabulary and are assessed separately.

Select up to 128 prefixes per number per contrast, at most one per stem
and number. Prioritize entirely unseen stems then use fixed hash order,
without access to any model response. Balance the counts at the smaller
number if needed. Never provide the observed continuation, POS tags,
other number or donor to the predictor. Only the two possible readout
tokens are specified.

## Tests

1. Replace the two rows of the output readout. Use all previous parameters
   as saved, including the direction, gains, role reader and direct score
   coefficients. The ordinary derivative is now with respect to the new
   contrast. Retain all original controls. As before, commit raw predictions
   before using positions. Then commit position-assisted predictions
   before evaluating real noun changes. Apply the same model behavior,
   localization, recovery and advantage thresholds to both samples.
2. As a secondary check fix even the targeting of the raw subject finder
   to *is / are*. This exact original choice does not know which verb
   family will be scored. Score the frozen and responsive interventions
   and the unrestricted shift on the actual verb pair at that location.
3. At the supplied subject test the same first 16 incoming connections
   learned for *is / are*. Keep only those 16, remove them, open all or
   close all, or allow only changes of values or keys. Compare the
   attention and value norm selections. Repeat with the actual change
   after predictions are committed. Assess the original sufficiency and
   necessity limits. This is an external check of the selected masks,
   without a new ranking or budget search.
4. Use 10,000 paired stem draws per sample under the original seed and
   scoring convention. Require all numerical identities within 0.005 nat.
   Check the new readouts, role and original methods on a stratified
   sample with the independent native model implementation.

No training, vocabulary filter tuned on predictions, per-verb amplitude
correction or additional task-specific model is allowed. Report the
unrestricted shift as an alternative even if it wins.
