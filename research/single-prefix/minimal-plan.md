# Direct three-position calculation and a simpler search control

The previous experiments used a general engine capable of dozens of
interventions. Here we write the responsive rule directly in terms of
three live positions. At every layer the subject, its neighbor and the
last token exchange their current keys and values against the unchanged
prefix. There is no alternate sentence at prediction. This implementation
is for use on an individual prefix.

In the 407 difficult cases we have already seen the results of several
candidate rankings. The best single-direction variant chose the largest
oriented two-position response among the reader's three candidates.
This selection is exploratory. Check whether it even needs the learned
selector. Test the largest oriented response among *all* eligible original
pieces, without training or using a role score. Also test the largest
symmetric response. A piece still requires at least two subsequent tokens.
Keep the same number direction, fixed gains and suffix rule in both.
Because more candidates may allow the model to react to irrelevant words,
record both the chosen subject and the error on the real two-position
intervention. Test the competing derivative-based rule by restricting to
the three candidates with the highest ordinary number sensitivity.

Use the 407 difficult examples and the 771 original stress cases. Add the
two new verb samples to check transfer within the agreement task. All
these examples have been scored by other procedures. No fresh-confirmation
claim is made. Store choices before recomputing metrics. For the 407
examples check both directions at all three original shortlisted
positions against the earlier implementation to 0.005 nat. Elsewhere
verify the original winner's contrast. Compare paired changes in accuracy
and MAE with the same 10,000 stem draws. Report the full search even if
a cheaper strategy outperforms it. This diagnostic tests how much the
prior shortlist matters. It cannot retroactively alter the main tests.
