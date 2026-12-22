# Finding the subject and predicting the effect from one prefix

[Study](README.md) · [Frozen test](blind-plan.md) · [Program](QUICKSTART.md) ·
[Row-level evidence](blind.csv) · [Results](blind-score.json)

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
