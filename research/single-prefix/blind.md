# Finding the subject and predicting the effect from one prefix

[Study](README.md) · [Frozen test](blind-plan.md) · [Program](QUICKSTART.md) ·
[Row-level evidence](blind.csv) · [Results](blind-score.json)

**Both models passed the planned end-to-end test.** When we changed the
noun in the model, 16 connections accounted for most of the neighboring
token's isolated influence. A simpler selection of 16 connections gave
better forecasts in Pythia. Allowing all tokens to respond gave better
predictions of the whole change in both models.

The earlier 16-connection test supplied the subject position. Here we
withheld it. The program had only one natural English prefix and the
parameters fitted before these contexts were selected. We recorded
[all guesses](blind-predictions.json) before opening the positions or
opposite noun tokens for model evaluation.

## New contexts

The 320 new Wikipedia prefixes cover 320 different subject stems, 160
singular and 160 plural. None has *the* immediately before the subject,
removing a cue available to the original learned reader. This permits
possessives and modifiers. In 248 examples there is more than one common
noun. Of these 320 prefixes, 147 meet the earlier stress criteria. No
subject stem occurs in fitting or tuning. Sixty stems are new to all the
preceding evaluations. The remainder occurred in other contexts. This
sample tests transfer to new contexts within the same data source.

## Which token is the subject?

The **two-position search** tries a number shift at each eligible token
and keeps the largest signed change when updating that token, its
neighbor and the last token. The **unrestricted search** chooses the
largest change with all positions updated. Each can run directly from
the original model and its learned number direction without gradients
or a trained subject reader. They chose the same position in 318 of 320
Pythia cases and 316 of 320 GPT-2 cases. Their paired 95% intervals for
the difference in location accuracy both include zero.

| Model | Two-position search | Unrestricted search | Reader only | Largest effect among reader's first three |
|---|---:|---:|---:|---:|
| Pythia | 310 / 320 | 312 / 320 | 293 / 320 | 311 / 320 |
| GPT-2 | 314 / 320 | 315 / 320 | 273 / 320 | 312 / 320 |

The two-position search improved accuracy over the original reader by
5.3 percentage points in Pythia and 12.8 in GPT-2. The paired 95% intervals
were [2.5, 8.4] and [9.1, 16.6] points. The reader alone fell below 90%
in GPT-2. The reader's three candidates plus a second selection by
largest effect performed similarly to the exhaustive search.

```sh
python -B trace_edges.py --model pythia --method all --prefix "our pilot near the cars"
```

On this illustrative example Pythia picks *pilot*. Its two-position
forecast takes the log odds of *is* versus *are* from +1.08 to −3.21.
The estimated isolated contribution at *near* is 0.88 nat across all
connections. It is 0.85 with the 16 selected connections and 0.17 with
those 16 disabled. This trace only needs the original prefix. The
example is separate from the scored sample.

## Can we predict the contribution of the next token?

We measured the change in logit(*is*) minus logit(*are*) when the last
token receives only the change in the token after the annotated subject.
Under a real noun change that effect averaged 0.808 nat in Pythia and
1.439 nats in GPT-2, oriented towards the new grammatical number. We
tried opening only the 16 connections chosen during training or blocking
the same 16. There are 384 possible connections from the subject to
its neighbor, one per layer and head.

| Input | Model | Mean retained with 16 [95% interval] | Relative MAE with 16 [95% interval] | Absolute effect left without 16 [95% interval] |
|---|---|---:|---:|---:|
| Unassisted forecast | Pythia | 103.8% [101.0, 106.7] | 16.3% [14.3, 18.7] | 6.1% [5.2, 7.2] |
| Unassisted forecast | GPT-2 | 85.8% [84.0, 87.6] | 16.9% [15.3, 18.4] | 11.0% [9.6, 12.8] |
| Supplied position | Pythia | 104.4% [102.0, 106.8] | 14.8% [13.2, 16.6] | 5.7% [4.9, 6.8] |
| Supplied position | GPT-2 | 85.5% [83.8, 87.2] | 16.5% [15.0, 18.0] | 10.8% [9.5, 12.5] |
| Real noun change | Pythia | 97.1% [95.4, 98.8] | 10.2% [9.0, 11.5] | 8.7% [7.7, 9.9] |
| Real noun change | GPT-2 | 87.1% [85.6, 88.5] | 14.1% [12.9, 15.4] | 11.1% [9.6, 12.8] |

The forecast uses a single learned direction. It is judged on every row,
including instances in which it changed the wrong word. The last two
rows are the independent causal question. There we used the correct
position and actual noun change. Retention uses signed means and can
exceed 100%. The last column is a ratio of mean absolute sizes. It
measures a separate intervention. Intervals use 10,000 paired stem
resamples and are pointwise. [All connection budgets](blind-budgets.csv)
uses a common absolute-effect scale for both interventions.

For both checkpoints the unassisted forecast kept at least 80% of the
mean effect with relative MAE under 35%. Errors were under 19% for each
number. Blocking those connections left less than 12% of the absolute
effect. Both real-change checks also passed. As in the original sample,
transmitting changed values alone from the actual subject to its neighbor
was enough for low relative error (4.6% and 5.3%). Transmitting changed
keys alone gave 99.1% and 98.5% error.

**Do the 16 selected connections beat simpler methods?** Their unassisted
forecasts reduced error by 56.9% in Pythia and 46.5% in GPT-2 relative
to the fixed mean successor prediction. Against the best equal-budget
control, ordinary attention times the size of the predicted value change,
our ranking increased error by 8.5% in Pythia and cut it by 22.0% in
GPT-2. With real noun changes it cut errors by 6.7% and 24.5%. Only GPT-2
met the full 10% advantage requirement. Keeping all 384 connections for
the unassisted forecast yielded relative errors of 14.1% and 8.4%.

## Predicting the verb

The first four columns of errors concern what the final token reads from
the two selected sources. The last three concern a full noun substitution.
All values are mean absolute errors in nats. The two-position search
chooses the location throughout, except in the final column where the
unrestricted shift chooses its own location.

| Model | Pair, fixed | Pair, fixed + keys | Pair, unrestricted | Pair, responsive | Whole, responsive | Whole, unrestricted | Whole, unrestricted with own choice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia | 0.367 | 0.289 | 0.364 | 0.271 | 0.361 | 0.295 | 0.290 |
| GPT-2 | 0.430 | 0.308 | 0.683 | 0.273 | 0.647 | 0.267 | 0.263 |

The responsive calculation beat the closest pair alternative by 6.0% in
Pythia and 11.3% in GPT-2. Only GPT-2 met the full comparison criterion.
With identical selected locations, unrestricted propagation cut whole
error by 18.3% [10.6, 25.9] in Pythia and 58.7% [50.3, 66.7] in GPT-2.
The unrestricted search choosing its own location did slightly better
still. The paired intervals for this last difference include zero.

The result supports a compact account of a particular information
transfer. The agreement task, regular morphology and two pretrained
English checkpoints define its scope. The same procedure uses separate
parameters in each checkpoint. The sample tests model behavior even
when that behavior is grammatically incorrect. It cannot establish how
all hidden activity is generated or that a compressed standalone program
can replace the transformer.

## Checks

The [independent full-sequence implementation](blind-native.json)
verified ten rows per model, including two incorrect subject locations
per checkpoint. Its largest discrepancy was 0.000578 nat in Pythia and
0.000031 nat or less in GPT-2. The tolerance was 0.005 nat. The
[offline verifier](blind_verify.py) independently recomputes subject
choices, checks the frozen input history when requested, reruns the
statistics and regenerates the [640 model–prefix rows](blind.csv).
An isolated [clean replay](blind-receipt.json) recreated all 329,200
array entries and the ledger exactly.
