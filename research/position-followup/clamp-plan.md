# Does the whole-model interaction require L17.H04?

**2026-12-22, written after `1652e64`.** In the second analysis the unrestricted pair patch
showed a much larger interaction than the patch isolated through the adjective term of C = L17.H04.
An isolated path's gain does not measure the effect of deleting that path from the running system.
The following test addresses the difference. It does not change the earlier screens.

## Scope and predictions

Use only the already executed one/two prompts, paired logits and recovery metric of the two analyses.
Add C₃ (36 adjacent coordinated frames in 103) as the primary prediction set. It has a published
joint A+B result and 19 adjectives in the E₆ gap subset, but the new interaction and clamp have
not yet been measured here. Check 103's T and leave-one-layer arms against the record before the
analysis, tolerance 0.002 on all individual shares. Repeat separately on C₄, C₂, C₆ at both
distances and E₆ for sensitivity. Never pool. All sets have previous exposures.

Let A and B be the target outputs of L07.H02 and L07.H10. Measure A, B and AB swaps at
the target allowing all later components to respond. Let J = rec(AB) − rec(A) − rec(B).
For each of those same three swaps, restore C's entire output at the target to its value
in the plain **recipient**. This removes C's response, retaining its original contribution.
Compute J_clamp by the same contrast. Also clamp just the self source (recipient contribution,
other sources left running), just the cue source, each of the 15 other layer-17 heads, and
all 16 together. Include the otherwise unchanged recipient baseline throughout. Compare the
unrestricted results to the overlap with stage two within 0.002 in each direction.

On C₃ predict:

1. J has median ≥ 0.05, positive in at least 27 frames.
2. J_clamp retains more than half of J, median of J_clamp − J/2 > 0. Also count positive rows.
3. The self-only clamp changes J by a median absolute amount < 0.02.
4. The whole-AB patch remains positive with C clamped in at least 27 frames, median ≥ 0.15.

Report the two signed directions, their average and raw logit differences, including failures.
Compare C with every same-layer clamp descriptively. A large change under clamping does not
isolate a unique pathway. A small change does not establish dispensability under other interventions.

## Secondary localization by layer

For each boundary l from input 8 through final residual 24 form the target state
x_l(A) + x_l(B) − x_l(plain). Evaluate the remaining network on this state with unchanged prefix.
Call the resulting recovery minus rec(A) and rec(B) the remaining interaction D_l.
D_8 should equal J by the linear addition of the two head outputs. D_24 is the final normalization
and linear readout's interaction. Adjacent differences D_l − D_(l+1) telescope to J − D_24.
Check D_8 against J to 0.002 per directional effect. This is a sequence of defined counterfactuals,
not unique component attribution. Negative or cancelling terms are allowed. The additive hybrid
need not be a naturally reached hidden state. Predict D_24 has median absolute value < 0.02 on C₃.
No prediction about which block contributes most. Report the full curve and 10,000 paired frame
bootstrap draws under the earlier conventions. No new held-out labels or claim decisions.
