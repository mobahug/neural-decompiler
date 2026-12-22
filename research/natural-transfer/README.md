# What survived the move to real English?

**The one-head rule failed. The subject and the following token remained
useful across the network.** Both Pythia-410M and GPT-2 Medium picked the
recorded form of *is* or *are* on more than 98% of the main examples. Our
rule often picked the wrong noun. Even with the correct noun supplied, the
one-dimensional edit fell short of the recovery and comparison criteria.

The strongest result concerns **where information passes**. Given a known
subject and its opposite-number counterpart, exchanging inputs from the
subject and the next token into the final prediction across all layers beat
every tested positional alternative. It cut mean absolute error by 44–62%
versus the strongest control across the four main comparisons. The harder
matched grammar test exposed a limit. The two positions captured only
76.0% of GPT-2's mean response when a participle came next.

[Comparison table](comparisons.csv) · [4,202 observations](observations.csv) ·
[How to verify](reproduce.md) · [Original rule](../number-transport/compact.py) ·
[Main design](design.md) · [Run notes](run-notes.md)

A [clean repeat of all 17 stages](replay-receipt.json) reproduced the
numerical archives and both CSVs byte for byte. An independent full-sequence
implementation checked every intervention type on a fixed sample.

## Two questions with different targets

1. **Can one scalar reproduce one head?** The frozen rule adds the attention
   on a noun to the attention on the following token. It chooses the noun
   with the largest sum. For the edit it multiplies the sum by the gain,
   changes sign according to number and moves the head output along a
   learned direction. Its target **H** is what happens when we exchange
   all earlier keys and values at that head alone.
2. **Can two positions reproduce the whole change?** We supply the real
   subject and an opposite-number version of the prefix. At all layers
   and heads, the final token reads those two positions from the alternate
   sentence. Its own state and downstream computation stay live. The
   target **F** is the model's response to changing the subject in the
   input. This intervention needs the donor's internal states.

We measure changes in logit(*is*) minus logit(*are*), in nats, oriented so a
positive change favors the donor's number. Recovery is the ratio of signed
means. Relative error is mean absolute error (MAE) divided by the mean
absolute target. A good mean can conceal large individual errors. Every
comparison retains the model's own mistakes.

## 1. Can the rule find the subject?

The original three-article parser returned an answer on **55 of 3,398**
Pythia prefixes. It got both subject and number right 14 times. On GPT-2
at the original site these counts were 63 and 15. The controlled templates
had supplied a strong grammatical shortcut.

We gave the role rule and each comparator the same list of tagged common
nouns. The right half of this table uses only rows with at least two such
nouns. The verb columns compare just the two possible completions on all
rows. UD pools the English Web Treebank (EWT) and GUM.

| Text | All | Majority | Pythia verb | GPT-2 verb | ≥2 nouns | Pythia role | GPT-2 local role |
|---|---:|---:|---:|---:|---:|---:|---:|
| EWT | 1,204 | 71.2% | 98.7% | 98.5% | 671 | 57.4% | 50.1% |
| GUM | 1,088 | 65.6% | 98.8% | 99.4% | 666 | 56.6% | 57.7% |
| UD | 2,292 | 68.5% | 98.7% | 98.9% | 1,337 | 57.0% | 53.9% |
| Wikipedia | 1,106 | 50.0% | 98.4% | 99.2% | 1,106 | 44.2% | 78.7% |

On UD, picking the last noun reached 69.2%. On Wikipedia, picking the first
reached 92.7%, helped by the sample construction. GPT-2 at the literal
Pythia head scored 21.4% and 26.9% on role choice. In the 180 UD cases
with an opposite-number noun after the subject, Pythia's rule scored 40.6%
and GPT-2's local rule 71.7%. A later check kept only editable candidates
and required two or more of them. The scores were 60.1% and 66.7% on 333
UD prefixes, 41.2% and 64.6% on 277 Wikipedia prefixes. Neither cleared
90% or beat the best control. [All choices](ordinary.json) ·
[Eligibility check](sensitivity.json)

## 2. Does the scalar work if we supply the subject?

[Calibration](development.json) used only the old synthetic development
sentences. Pythia reproduced its previous top head, L10.H1, and gain
3.074964. We tested the literal Pythia vector at GPT-2 L10.H1, refitted
the parameters at that site, and separately selected and fitted GPT-2's
L17.H11. All indices start at zero. The first two GPT-2 variants target
the same almost inactive site. Its mean absolute effect was below 0.001
nat on both main corpora. Neither passed.

For the other sites the results below include the largest comparison set.
A positive gain would favor the scalar. The confidence interval is for
the difference in MAE, strongest control minus scalar, measured in nats.

| Text and model | F | H | H/F | Scalar MAE | Relative error | Best control MAE | 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| UD · Pythia | 7.055 | 0.263 | 3.7% | 0.1168 | 44.1% | 0.1081, two gains | [−0.0329, +0.0006] |
| UD · GPT-2 local | 7.316 | 0.723 | 9.9% | 0.3132 | 43.3% | 0.3004, two gains | [−0.0300, −0.0025] |
| Wikipedia · Pythia | 4.748 | 0.114 | 2.4% | 0.0323 | 28.1% | 0.0319, logit direction | [−0.00113, −0.00004] |
| Wikipedia · GPT-2 local | 6.031 | 0.534 | 8.9% | 0.2009 | 37.6% | 0.1762, mean direction | [−0.0299, −0.0195] |

**The choice of baseline matters.** Among doing nothing, a constant,
noun-only and successor-only, noun-only was strongest throughout these
four tests. Pythia's sum reduced error by 36.3% on UD and 38.6% on
Wikipedia. Its head was too weak to clear the 0.5-nat gate. GPT-2's local
sum increased error by 2.5% on UD and reduced it by 6.8% on Wikipedia,
short of the 10% requirement. Adding two separate gains, the direct logit
direction and a direction from mean activations removed both Pythia wins.

Even on GPT-2's stronger head, singular/plural relative errors were
47.1%/26.9% on UD and 37.4%/37.9% on Wikipedia. Using a donor for a
rank-one projection gave MAE 0.275 and 0.188, versus 0.263 and 0.178
with the simpler logit direction. No projection passed both criteria in
both corpora. [All methods and number splits](results.json)

## 3. Which positions actually carry the effect?

The primary paired samples contain 163 eligible UD prefixes and 1,106
Wikipedia prefixes. Swapping the two positions at all heads and layers
recovered 96.5% and 94.3% respectively for Pythia, 91.0% and 87.1% for GPT-2.
These averages include cases where only one possible partner exists.

We then [specified a more demanding comparison](route-plan.md). The rows
below require **at least two possible partners after the subject and before
the final query in both models**. We tried every position. Each alternative
gets the same donor and subject. The random baseline uses the exact mean
of the losses over all partner choices. The attention baseline chooses the
largest mean attention over all 384 heads. The final row of each model's
computation is always recomputed.

| Text and model | Rows | Mean recovery [95% interval] | Two-token MAE | Subject alone | Second successor | Last earlier | Best alternative | Error reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UD · Pythia | 129 | 95.4% [92.9, 98.3] | 0.652 | 1.787 | 1.572 | 1.677 | 1.266 random | 48.5% |
| UD · GPT-2 | 129 | 88.3% [85.6, 91.3] | 0.921 | 2.631 | 2.049 | 2.244 | 1.722 random | 46.5% |
| Wikipedia · Pythia | 981 | 93.5% [92.8, 94.2] | 0.324 | 1.362 | 1.186 | 1.244 | 0.859 attention | 62.2% |
| Wikipedia · GPT-2 | 981 | 85.3% [84.3, 86.3] | 0.879 | 2.643 | 1.927 | 2.077 | 1.563 random | 43.8% |

All four passed the recovery and comparative tests, including the
singular/plural safeguards. The immediate successor was the best possible
partner in 73–91% of cases. The result also held when at least three
partners were available. On the rows where a later common noun was eligible
beyond the next token, both models had lower error using the next token
(56 UD and 299 Wikipedia examples).

Exchanging everything **except** those two positions produced mean absolute
changes of 7.7–14.5% of mean |F|. Separately swapping keys and values, then
splitting their interaction equally, assigned 96.8–97.5% of the pair's
mean contribution to values. Attention still determines what the model
reads. These comparisons concern how a *change* reaches the prediction.
[Position results](route-results.json)

### When does the preferred verb actually switch?

This descriptive readout was added after the decisions. Each entry counts
prefixes where the original model preferred the recorded verb and an edit
made it prefer the opposite verb. Every row with competing partners stays
in the denominator. The scalar gets the true subject. The last column
counts the intersection of full-input and two-position switches.

| Sample | Rows | Change input | Scalar | Whole head | Subject alone | Two positions | Shared switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| UD · Pythia | 129 | 118 | 0 | 0 | 101 | 116 | 110 |
| UD · GPT-2 local | 129 | 115 | 0 | 0 | 76 | 101 | 100 |
| Wikipedia · Pythia | 981 | 926 | 1 | 0 | 766 | 894 | 893 |
| Wikipedia · GPT-2 local | 981 | 948 | 6 | 6 | 532 | 855 | 854 |

A physical effect can be real yet too small to change the preferred verb.
For example, even swapping the *entire* selected GPT-2 head produced only
six switches on these Wikipedia rows. This helps explain why improving a
local approximation alone has limited value here.
[Counts for all groups](switches.json) · [Calculation](switches.py)

## 4. Two checks on the interpretation

**Both forms attested.** In [256 additional Wikipedia pairs](sensitivity-plan.md),
both versions of the prefix occurred in the source with their respective verbs.
Testing both directions gave 512 rows in 98 stem clusters. The scalar still
failed. In the 352 directions with competing partner positions, the two-token
exchange recovered 97.4% for Pythia and 92.4% for GPT-2. MAE fell by 77.0%
and 53.8% versus the strongest control. The phrases are short and 440 of
the 512 rows reuse a main Wikipedia stem. [Results](sensitivity.json)

**A participle before a preposition.** The main Wikipedia set always put a
preposition immediately after the subject. To separate word type from
proximity we [froze another 292 prefixes](challenge-plan.md), matched by
stem and number. Each of 73 stems occurs four times. In 134 of 146 matches
the wording through the subject is identical. In 71 of 73 cases the stem
appeared in earlier samples.

| Following word | Model | Recovery [95% interval] | Two-token MAE | First preposition MAE | Best distinct MAE | Error reduction |
|---|---|---:|---:|---:|---:|---:|
| Participle | Pythia | 85.2% [83.7, 86.5] | 0.681 | 1.159 | 1.155 | 41.0% |
| Participle | GPT-2 | 76.0% [73.8, 78.2] | 1.446 | 2.432 | 2.430 | 40.5% |
| Preposition | Pythia | 91.2% [89.4, 92.9] | 0.392 | same rule | 0.829 | 52.7% |
| Preposition | GPT-2 | 79.8% [77.2, 82.3] | 1.209 | same rule | 1.927 | 37.2% |

The next token beat the later preposition. The best comparator was the
second successor for Pythia's participles and random selection otherwise.
Both models passed the advantage criterion. GPT-2 missed the 80% point
threshold in both constructions, narrowly in the preposition control. With
a participle, even the upper interval was below 80%, and positions outside
the pair carried 21.9% of mean |F|, above the 20% limit. **The stronger
across-construction claim failed.** [Matched results](challenge-results.json)

## Scope of the evidence

This local study covers a binary next-word contrast in two fixed English
checkpoints. The follow-ups were chosen in sequence after earlier results
were available. Each has a separate design and decision. The main
[protocol](design.md) preceded all new model calls. All intervals resample
documents for UD or whole subject stems for Wikipedia, 10,000 paired draws,
reselecting the best control on each draw. They condition on these models
and fits. They do not correct for all comparisons or pretraining overlap.

The [English Web Treebank](https://universaldependencies.org/treebanks/en_ewt/index.html)
and [GUM](https://universaldependencies.org/treebanks/en_gum/index.html)
preserve original text. The [Linzen, Dupoux and Goldberg data](https://github.com/TalLinzen/rnn_agreement)
contain segmented, lowercased Wikipedia text and automatic annotations.
Only the prefix before the verb enters a model. Except for the attested
pairs, donors are constructed by changing one token and may introduce
semantic or grammatical clashes. Full model accuracy, source coverage and
the quality of an intervention are different quantities.

**Research decision.** Retire the claim that the scalar at one fixed head
is the general agreement rule. Retain the two positions as a useful
causal localization. A stronger account would have to infer the subject
and predict what those positions write without reading a second sentence.
No existing claim or experiment status is changed.
