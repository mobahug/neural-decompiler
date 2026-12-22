# Additional comparisons fixed after development

The original tests and thresholds stand. After inspecting only the fit
and tuning sets we add the following secondary comparisons. Each sees the
same single prefix. The primary method is still the frozen rule.

* **Unrestricted shift.** Apply the same signed direction at the subject,
  then let the ordinary blocks propagate that continuous change everywhere.
  This is conceptually simpler and more expensive in token updates. Tune
  the scalar gain on the same grid separately for the pair and whole
  sentence targets. The two-source methods retain their original common
  tuning target P. Also evaluate both with the unrestricted method's gain
  for F if it differs. This isolates tuning from route selection.
* **Successor under live attention.** At the selected live gain send only
  the successor K/V, only its values, or only the subject K/V. These
  measurements help locate the difference between the two procedures.
* **Small selectors.** In addition to the predeclared position controls
  choose the best subject-only single attention head on fit, the best
  subject-plus-successor head on fit, a two-feature conditional logit on
  number sensitivity and the article cue, and one with those cues and
  the two best heads. Use the same penalty and fit labels as the primary
  reader. Also include the earliest eligible token immediately before a
  frequent preposition, falling back to the first token. Test the primary
  reader against this larger set of controls too.
* In addition to the prescribed score comparisons include a small
  quadratic regression fit to the original signed margin, log distance
  and first derivative. Include all linear, square and product terms with
  an intercept. No outputs from the other interventions enter regression.
* For value-vector diagnostics report each method's S and J separately,
  together with the fraction of true squared length explained by projection
  on the prediction direction. The Euclidean threshold is unchanged.
  A proposed mechanism may give useful verb scores and still fail that test.

Keep the main and extended comparator sets identifiable. Do not select
an alternative using a test result. The selection of additional diagnostics
after seeing development results rules out treating them as original tests.
