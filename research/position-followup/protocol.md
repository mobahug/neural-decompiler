# Does the 410M read act in two steps?

**Plan written by Codex before computing the new interventions, 2026-12-22.** Exploratory follow-up to
[Experiment 106](../../experiments/106-position-test/evidence/final-report-2026-10-22.md) at
`1b9f3ebd727eacc0d36fa98c409e1d780d4e2a30`. The inputs, aggregate self effect and several per-head
effects are already public. The new interventions are prospective only with respect to the missing measurements.
No new sentences, numbered experiment, change to Paper II, or claim decision. No independent review.

## Question

For a fixed prefix ending in “one very comfortable” or “two very comfortable”, the target is the adjective.
Experiment 106 replaced the output that three heads read from the target itself. In Pythia-410M-deduped
that recovered a median 0.100 of the shift in preference for singular versus plural nouns. It measured
no head separately on that source. The difference between the whole and cue effects cannot answer this
question because the outcome is nonlinear.

Do L07.H02 and L17.H04 form a relay through the adjective? L07.H02 carries a large cue effect, L07.H10
a small one, and L17.H04 has a large gap between its whole and cue effects. This motivates three predictions
that could fail independently. Fix these rules now on C₆ at distance 2, using frame medians of the signed
recovery fractions below. These are practical screens, with no error-rate or population claim.

1. **Receiver.** L17.H04's self patch has median recovery ≥ 0.05, beats each early self patch by ≥ 0.03
   (paired median) and the two early heads together recover less than 0.03 in absolute median. Require the
   late effect to be positive in ≥ 27/36 frames.
2. **Value.** With L17.H04's recipient attention held fixed, the self value swap retains at least half the
   joint self recovery (median of value − 0.5 × joint ≥ 0), and beats the attention-weight-only swap
   (paired median > 0). Check the complete 2 × 2 and its interaction. The weight-only swap is an edit to
   the source contribution with no renormalization of other sources.
3. **Sender.** Swapping L07.H02's output at the adjective and transmitting only the resulting L17.H04
   self contribution retains at least half the late self effect. Clamping L07.H02 back to the recipient
   in the donor removes at least half. Require both paired half-effect margins ≥ 0 and a positive transmitted
   effect in ≥ 27/36 frames. Require the installation of this path (both directions averaged) to beat each
   of the other 15 single layer-7 senders by ≥ 0.01 in paired median, including L07.H10. Report all senders.
   Call the full relay prediction supported only if all three screens pass.

## Boundaries and method

- Use the exact Pythia-410M-deduped checkpoint and checksum in [103's runner](../../experiments/103-multi-stage-read-discovery/run.py).
  Use the 36 C₆ rows in [106's freeze](../../experiments/106-position-test/frames-106.json) at both distances
  and the 19 spent E₆ rows at distance 2. Report C₆ distance 1 and E₆ separately as robustness checks, never
  as fresh tests. Preserve every row. No spares or additional prompts. Use the same 79 single-token pairs
  in the screening manifest, selected by 020's ordered list, and the same no-BOS tokens.
- Let c be mean singular minus plural logit, Δ = c(two) − c(one). Compute install =
  (c(edited one) − c(one))/Δ, block = (c(two) − c(edited two))/Δ and recovery = (install + block)/2.
  Retain both directions, the raw contrasts and Δ. No clipping. Stop for nonfinite outputs or |Δ| < 0.1.
  Give descriptive 95% percentile intervals over 10,000 frame resamples (NumPy PCG64 seed 106410,
  paired indices for contrasts), with signs and individual values available. Never infer a component's
  effect by subtracting medians.
- For each head use z(s) = A[target,s] v(s), before its linear output projection. Replace a selected
  source in the recipient by adding z_donor(s) − z_recipient(s) to that head's plain result in head space.
  When selected, replace the whole head output including its unedited sources as in 106. Unselected
  heads respond normally. Compute the seven nonempty subsets of the three heads for self swaps, plus
  the two marginal edits (value and weight) for L17.H04. Report non-additivity.
- For each sender, form a hybrid by swapping only that head's target output between plain prompts. Compute
  through layers 8–16 normally. At 17 extract z(self) of H04. In a separate, otherwise plain recipient,
  replace **only** that source contribution with the hybrid's, leaving all direct sender paths out of the
  readout. For removal, use the opposite hybrid (donor with recipient sender) as the source for that
  same recipient. For direction j, removal effect = full late self swap − this residual swap. A normal
  forward through the downstream blocks follows each edit. This allows paths through intervening blocks.
  It does not isolate a direct edge. Also test L07.H02's cue contribution alone and its complement,
  both early heads together, and the value-only transfer through H04 for H02. Use the same procedure
  for the prefix value as a negative control (causal masking leaves prefix values unchanged).
- For a mechanistic control, repeat H02's transmission using the straight residual addition only. At the
  receiver insert the projected H02 output change directly into its otherwise plain layer-17 input at the
  adjective, leaving the intervening writes unchanged. Separate a direct residual route from the broader
  rerun. Also replace L17.H04's complete output and cue part from the H02 hybrid to check selectivity.
  These comparisons are descriptive.
- Use an independent NumPy CPU implementation with float32 hidden states and parallel residuals. Before
  new measurement, compare plain shifts, available cue and adjacent/offset attention, and **every**
  original T and individual T-head arm (install, block, recovery) against the committed per-frame results
  for all three sets. Require worst absolute error ≤ 0.005 nat on shifts, ≤ 0.001 on attention and
  ≤ 0.002 on shares. Require a no-change replay and all-source vs whole check within 0.001 nat.
  Stop and document failures before using new results. These are equivalence checks for this analysis,
  not bitwise reproduction or a rerun of an official phase. Save machine-readable checks and code pins.

A self-source edit can change the score through a change in attention, a changed value, or both. Patch
effects can depend on the receiving state. The relay test concerns this readout on these inputs only.
The metric choice and the distinction between an output patch and a path intervention follow the issues
discussed by [Zhang and Nanda](https://arxiv.org/abs/2309.16042) and
[Wang et al.](https://arxiv.org/abs/2211.00593). The arm definitions and screens here are our own.
