# How far does the recovered mechanism go?

[Main study](README.md) · [Verification](reproduce.md) · [Small program](rule.py)

Three additional tests address different uncertainties in the primary
result. They were specified at different points in the study. They do
not revise its original pass criteria. The 1,894 original examples, 353
reserved examples, 512 new-verb examples and 407 further difficult
examples make 3,166 distinct natural prefixes before the
[unassisted test](blind-plan.md). That test adds 320 distinct contexts,
bringing the total to 3,486. Repeating an evaluation on an existing
sentence never increases the count.

## 1. Change the verb without fitting a new rule

We chose two verb pairs with enough examples in both numbers. The 512
new Wikipedia contexts exclude every training and tuning subject stem.
There are 52 entirely new subject stems on 53 *has / have* rows and
26 on 27 *includes / include* rows. Other subject stems occurred in
earlier evaluations. Each contrast has 128 singular and 128 plural
prefixes. The two samples can share stems.

We changed the readout tokens and kept the directions, subject selectors,
scales, controls and 16 connections learned for *is / are*. Pair and full
errors are relative MAE from a single prefix with the subject inferred.
The last two columns concern the next token's **isolated** contribution
with the correct position supplied, verified using real noun changes.

| Contrast | Model | Original verb accuracy | Found S | Pair error, responsive | Whole error, unrestricted | Mean retained with 16 | Absolute effect left without 16 |
|---|---|---:|---:|---:|---:|---:|---:|
| has / have | Pythia | 98.4% | 93.4% | 9.6% | 9.6% | 97.8% | 8.2% |
| has / have | GPT-2 | 97.7% | 93.8% | 8.3% | 7.5% | 89.3% | 6.9% |
| includes / include | Pythia | 96.1% | 94.5% | 9.7% | 9.7% | 96.9% | 9.4% |
| includes / include | GPT-2 | 97.3% | 93.0% | 8.4% | 8.2% | 89.4% | 9.3% |

The responsive rule beat the planned simpler controls on pair prediction
by 25.1–44.5%. The fixed-attention variant that also sends changed keys
was again a much closer competitor. The margin over it was 4.9–10.1%
and only GPT-2 on *has / have* cleared the full advantage test. For
the entire noun change the unrestricted shift beat the strongest other
method by 24.6–59.6%. Both the forecasts and actual causal tests of the
16 connections passed the same retention and removal criteria as before.

We also kept the original *is / are* derivative when locating the subject.
This chose the same word in 1,022 of 1,024 model–prefix cases. The
ordinary attention features are unchanged by switching the readout. The
result concerns this selector and these three contrasts. They all test
grammatical number within the same English agreement behavior.

[Plan](verbs-plan.md) · [Observations](verbs.csv) ·
[Scores](verbs-score.json) · [Harder controls](verbs-challenge.json) ·
[Independent audit](verbs-native.json)

## 2. Can testing a few candidates fix the location problem?

After observing the original location failures we froze a new experiment
on 407 additional difficult Wikipedia contexts in 348 stems. These use
new sentences from the same data source. There are 318 singular and
89 plural examples. The subject had an earlier noun, an atypical successor,
or both. The true token occurred in the original reader's first three
choices in 98.5% and 98.8% of examples.

We applied the continuous shift separately at each candidate. The planned
rule adds the signed change in the model's verb log odds to the reader's
score. A simpler variant chooses whichever shortlisted candidate most
strongly changes the verb preference in the predicted direction. Both
use only the original prefix. They require more computation than one
location decision.

| Model | Choice rule | Found subject | Pair MAE, nats | Whole MAE, nats |
|---|---|---:|---:|---:|
| Pythia | Original reader | 339 / 407 (83.3%) | 0.545 | 0.595 |
| Pythia | Reader plus effect | 374 / 407 (91.9%) | 0.338 | 0.374 |
| Pythia | Largest effect of three | 387 / 407 (95.1%) | 0.325 | 0.356 |
| GPT-2 | Original reader | 332 / 407 (81.6%) | 0.650 | 0.720 |
| GPT-2 | Reader plus effect | 379 / 407 (93.1%) | 0.318 | 0.336 |
| GPT-2 | Largest effect of three | 387 / 407 (95.1%) | 0.299 | 0.309 |

The planned rule corrected 37 and 48 mistakes while introducing 2 and 1.
Its location gain over the original reader was 8.6 percentage points
[5.8, 11.6] and 11.5 points [8.4, 14.9]. Its gain also cleared the
strongest rule requiring no intervention. It cut pair MAE by 38.0%
[27.9, 47.3] and 51.1% [41.1, 59.4], with improvement in each number.
The whole-effect comparison uses the unrestricted shift at each chosen
location. The simpler largest-effect procedure was a planned comparison,
and its use as a practical recommendation follows inspection of these
results. Picking the largest change can favor overly strong edits. A
correct subject annotation is an independent criterion here.

[Plan](locate-plan.md) · [Observations](difficult.csv) ·
[All choices](located-score.json) · [Independent audit](located-native.json) ·
[Direct implementation and search controls](minimal.md)

## 3. What is missing from the hidden vectors?

This is a post-hoc intervention using the known answer. The predicted
direction accounted for only 48–67% of total squared displacement at
the subject and 61–78% at the next token on new Wikipedia samples.
We split the **actual** value displacement at each position into its
projection onto the predicted direction and the orthogonal remainder.
Each position gets one scalar over all layers, heads and coordinates.
We gave the last token either the aligned part or the remainder, leaving
all keys ordinary. The reference was the real values-only exchange at
the same two positions.

| Sample | Model | Mean retained by projection | Relative MAE | Absolute effect of remainder | Relative MAE using fixed mean direction |
|---|---|---:|---:|---:|---:|
| Fresh | Pythia | 90.3% | 11.8% | 12.1% | 14.9% |
| Fresh | GPT-2 | 99.5% | 5.9% | 4.8% | 14.3% |
| Stress | Pythia | 91.9% | 10.6% | 11.7% | 17.0% |
| Stress | GPT-2 | 100.3% | 5.7% | 4.5% | 17.4% |
| Earlier UD | Pythia | 92.7% | 9.5% | 10.0% | 22.3% |
| Earlier UD | GPT-2 | 102.5% | 4.6% | 4.2% | 19.6% |

Much of the omitted activity had a small isolated effect on this verb
contrast. Projecting onto a constant training mean also met the exploratory
retention criterion on both new samples, though the responsive direction
reduced its prediction error by 20.9–67.4%. This establishes neither a
unique direction nor that the remaining activity is unimportant for
other tasks. The nonlinear readout permits interactions between the
components. These projections use the actual vector to determine their
length. They cannot be counted as one-prefix forecasts.

[Plan](projection-plan.md) · [Observations](projections.csv) ·
[Disaggregated results](projection-results.json) · [Independent audit](projection-audit.json)
