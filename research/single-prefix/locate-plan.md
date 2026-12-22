# Can we resolve a doubtful subject by testing a continuous intervention?

A prospective follow-up to the observed localization errors. The earlier
test scores and the numbers of remaining contexts are known. This test
has new contexts from the same corpus. It reuses evaluation vocabulary,
with all earlier fit, tuning and exposed pre-study stems excluded under
the main construction.

## Sample

Start with the unselected main Wikipedia pool. Exclude every original
and constructed prefix used by the earlier studies, all the current
main samples, the 20% lexical reserve and the two new verb samples.
Use only difficult cases, with an earlier common noun or a successor
outside the specified preposition list. Select the first remaining
eligible case per stem and number using the original deterministic hash
order. Keep all eligible subjects even when absent from the shortlist.
Report singular and plural results separately and resample whole stems.

## Frozen procedures

The original subject finder gives a score in log odds up to an additive
constant at each eligible token. Take its best three, breaking ties by
the earlier token. If necessary pad the list by repeating its top choice.
For each candidate, infer number from its surface form. Apply the same
locked responsive pair intervention with the candidate in the subject
role. Also run the same intervention in the opposite direction and the
unrestricted continuous shift in the inferred direction. No alternative
word, noun list, syntactic label or additional sentence is available.

The **primary proposal** adds the candidate's oriented change in verb log
odds under the responsive pair intervention to the reader score. The
intuition is that a plausible subject should causally affect agreement.
There is no new fitting. Compare with the original reader and with

* adding the original signed verb margin to the reader score,
* adding the reader's existing uncalibrated asinh derivative feature,
* using only the signed pair effect on the shortlist,
* using half the difference between the two opposite shift responses,
* adding that symmetric response to the reader score,
* adding the candidate's unrestricted effect instead of its pair effect.

Report the original twelve comparison selectors too. Keep each candidate's
own interventions for end-to-end testing against both the actual pair
effect and the full change. Select using only the ordinary prefix. Commit
the choices before opening either the address or scoring file.

## Decision

Require ≥90% accuracy and a positive lower bound for the gain versus
the original reader. Also require a positive gain versus the best option
that needs no intervention to pick a token. For practical benefit require
at least 10% lower pair MAE than the original reader with positive lower
95% bound and improvement in both numbers. Compare full effects using
the unrestricted shift separately. Count every miss, even when it happens
to give the right verb. Use the same 10,000 paired stem draws and 0.005
nat identity threshold. Recheck a sample with native model hooks. Different
candidates are independent calculations on the same prefix. Any gain
comes at extra computational cost. This follow-up cannot change the
conclusion about the original locator on the original samples.
