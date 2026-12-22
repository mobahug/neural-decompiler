# End-to-end test without subject annotations

This final test follows the exploratory [all-token comparison](minimal.md).
It asks whether the calculated route through the token after the subject
still predicts that token's isolated verb effect when we must also find
the subject. A supplied subject position in the earlier causal test left
a gap. Freeze the following choices before seeing any new model results.
No further tuning, new candidate rules or follow-on samples in this test.

## Data

Use 160 singular and 160 plural natural Wikipedia prefixes ending before
*is / are*. Use the original eligibility and non-reserve stem pool, with
no previously paired development or treebank stem. Exclude every original
and edited context previously used, including the diagnostic samples.
Require that the word immediately before the subject is **not the**.
This removes a feature the reader explicitly uses as a positive location
cue. It allows possessives and intervening modifiers. It also narrows the
sample. No conclusion about all English follows.

Use different subject stems in all 320 rows. First draw plurals, then
singulars. Prefer previously unseen stems, then stems with the stress
characteristic as in the main study, then order by hash. Take a hard row
first where available. Prior data inspection counted 183 potentially
eligible plural and 534 singular stems before tokenization and deduplication.
Only a minority of stems can be entirely new. The confirmation concerns
fresh contexts with the preceding cue removed. Label prior exposure.

## Blind prediction

Run the [small program](rule.py) with the all-token setting. On the
original prefix try the signed learned number shift at every eligible
alphabetic piece. Choose the largest oriented two-position response.
Calculate the successor effect and the 16-connection masks at this
guessed position. This route uses neither reader scores nor gradients.
Use the same original model-specific shifts, gains, ranking and masks.
Check the training-mean successor forecast, fixed attention including
the key variant and the unrestricted shift at the chosen position.

As an additional challenger let an unrestricted shift choose its own
position by maximizing the corresponding signed whole change over all
eligible candidates. Compare localization, two-position MAE and whole
MAE to this variant, the original reader and its three-candidate
strongest-effect variant. Keep the final unrestricted prediction at gain
1.5 for every choice. Compare to the differently tuned whole shift on
the pair endpoint too. No scores on the new examples inform these choices.

Save predictions before opening the indices, positions or scoring tokens
for model evaluation. Use the annotated position and true noun change to
judge all examples, including missed subjects, in a later stage. Re-run
the masks with the learned shift at the supplied position, and with
the actual noun change. Use both signed mean retention and relative MAE.
A wrong guess may affect an entirely different token. It stays in the
prediction loss. Only the real-change intervention at the correct
position gives causal evidence about the intended connection.

## Decisions

* A positive end-to-end finding on a model requires at least 90% exact
  subject locations and passing the original [16-connection criteria](route-plan.md)
  for both the unassisted forecasts and actual causal checks. Require
  this on **both** checkpoints to claim joint success. The supplied
  location is a diagnostic. Report failures.
* Keep the original ranking controls and 10% paired advantage rule for
  J. Also compare the 16 with the static successor prediction. For the
  pair compare responsive against fixed, fixed with keys and an unrestricted
  shift tuned on the pair. For the whole response compare the unrestricted
  shift at the pair-selected location to the responsive rule and the
  unrestricted shift with its own choice. Report the closest competitor
  and preserve per-number effects.
* Use 10,000 paired stem draws and 95% pointwise intervals as before.
  Keep all 320 rows. Check all-closed, all-open, exact alternative and
  empty changes within 0.005 nat. Use independent full-sequence native
  hooks on at least two rows per number per model. The same tolerance
  applies. This test extends the evidence without changing earlier
  decisions.
