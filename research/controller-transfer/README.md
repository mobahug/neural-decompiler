# Which noun controls the verb?

**A short rule tracked the controller through changes in grammar and word order.
It did not earn a win over simpler methods or explain enough of the effect.**
On 5,184 three-noun clause prefixes it selected the intended noun 97.3% of the
time. Simply adding attention reached 96.0%. The rule often predicted which
verb Pythia would prefer, yet its error in predicting the *strength* of that
preference was 69% greater than a direct readout of the same three heads.

**Decision · close this version.** Retain the finding that the heads expose
information about grammatical role. The proposed computation accounts for only
a small share of the response when the subject comes early. High agreement
with a binary choice would have concealed this failure.

[Design and gates](design.md) · [Frozen parameters](lock.json) · [Scores](results.json) ·
[Family table](families.csv) · [Verification and replay](reproduce.md) ·
[Follow-up on prediction position](ending-note.md)

## Hold the noun order fixed and change the grammar

In each sentence below the three nouns are at token indices 1, 5 and 8. Only the
middle noun is plural. The model's score is logit(“ is”) minus logit(“ are”)
in nats. A positive score favors *is*. Bold marks the grammatical controller.

| Prefix | Preferred verb | Model score | Rule forecast |
|---|---|---:|---:|
| The **detective** who saw the suppliers beside the adviser probably … | is | +4.96 | +1.82 |
| The detective said that the **suppliers** beside the adviser probably … | are | −4.74 | −8.62 |
| The detective just told the suppliers that the **adviser** probably … | is | +6.56 | +6.67 |

The rule selected the right noun each time. The first two magnitudes were
several nats off. This illustration uses family 7, rotation 0, number mask 2,
row 146 in C1–C3. It is not a separate confirmation.

The main test also changed *who* to *that* or omitted the complementizer
(X1–X3). A shortcut taking the first noun after “that” or a comma, otherwise
the first noun, solves all C labels and misses every X label. We rotated the
same three words through every slot and crossed all eight number assignments.
The 36 triples use 108 human nouns absent from the previous study. A further
2,592 prefixes move phrases to the front and replace *probably* with
*apparently*. They reuse these triples and are assessed separately.

## The recovered rule

The [earlier comparison](../agreement-transfer/README.md) selected three sites by
greedy search. There was no new site search. Using Pythia-410M-deduped, fit on
two-noun prefixes with the subject either first or last. At each head, learn a
number direction from the mean difference between singular and plural noun
values. Learn a weight from interventions changing one noun's value in that
head alone. All three weights were positive.

For each noun, multiply its attention from the final token by the weights
**3.096** at L13.H10, **0.456** at L16.H12 and **2.187** at L22.H11. Add the three
products. The largest sum picks the controller. To predict the verb score, also
multiply each term by the noun's signed number reading at that head, sum over
all nouns and use one learned scale and offset. To predict a three-head edit,
add the three weighted changes in the edited noun's number readings without
the ordinary score calibration. The [code](rule.py) implements the exact rule.

Every method had the same development data. Predictions use ordinary model
activations. The rule has noun positions but no grammatical role
labels at inference. It neither parses raw text independently nor computes
the attention patterns. The verb forecasts were committed before obtaining
test logits, and no joint edit was measured during training.

## Where it worked

| Test on the six main patterns | Rule | Comparator |
|---|---:|---:|
| Controller, all prefixes | 5,042/5,184 (97.3%) | 96.0% summed attention |
| Controller in the middle, unseen in training | 1,605/1,728 (92.9%) | 93.3% summed attention |
| All three controllers on matched words | 1,589/1,728 (92.0%) | 88.3% summed attention |
| Pythia's verb choice when noun numbers differ | 3,878/3,888 (99.7%) | 3,883/3,888 direct readout |

Every fixed position scores 33.3% over the balanced main set. The descriptive
paired 95% interval for the rule's 1.22 percentage point advantage over the
best simple selector is −0.39 to +1.83 points. The held-out model itself
followed the intended grammar on 5,183/5,184 prefixes, making binary choices
an easy target for a rule with the right information. In the fronted set,
the rule chose 94.1% of controllers correctly. One head alone (L13.H10)
reached 99.8%, and the delimiter shortcut scored 100%.

## Where it failed

The ordinary target is the actual logit gap. The intervention target is the
signed change in that gap when one noun in the recipient sends its opposite
number value to all three heads at the final token. All errors below are mean
absolute errors in nats. The best comparator is selected separately within
each comparison. The direct readout projects head writes onto the model's
is-minus-are direction. The compact ridge control fits three features per site.

| Main comparison | Rule | Best simple control | Error saved by rule, paired 95% interval |
|---|---:|---|---:|
| Ordinary gap | 2.416 | 1.427 direct readout | −0.990 [−1.061, −0.918] |
| Joint edit, any noun | 0.0803 | 0.0818 compact ridge | +0.0015 [−0.0048, +0.0059] |
| Joint edit, controlling noun only | 0.1683 | 0.1461 compact ridge | −0.0222 [−0.0367, −0.0079] |

The rule reduced average edit error by **1.8%**, below the precommitted 20%.
Its error was higher on both controller edits and hard cases where both
distractors disagreed with the subject. For ordinary scores the direct readout
won in every lexical triple. Including larger regressions did not change the
winners. On fronted patterns the rule's ordinary and edit errors were 2.472
and 0.0789, versus 1.018 for the delimiter control and 0.0573 for direct
projection, respectively. [Full results](results.json) · [Sensitivity](audit.json)

### How much did the proposed path carry?

Changing the grammatical noun in the text has a larger effect than replacing
its value in the selected heads. Each entry below averages the shift toward
the donor's grammatical number and divides by the average full change.
The frozen floor was 25% **in each slot**. Only the last slot cleared it.

| Controller slot | Whole text flip in nats | Noun value swap in nats | Share | Fronted share |
|---|---:|---:|---:|---:|
| First | 10.309 | 0.666 | 6.5% | 12.6% |
| Middle | 8.640 | 1.684 | 19.5% | 22.5% |
| Last | 11.190 | 2.816 | 25.2% | 27.0% |

A [separate control](channel-control.md), specified after development and
before test, used the first rotation only. On the same 1,728 main prefixes,
copying the controller's values recovered 17.1%, copying **all tokens' values**
at the same heads recovered 31.8%, and replacing the heads' complete outputs
recovered 32.5%. The second intervention added 1.488 nats [1.436, 1.541] and
the third added 0.068 [0.048, 0.089]. The large increase from including
other positions is consistent with the number information also being present
elsewhere. It does not identify a unique path, assign the remainder to other
heads, or establish that attention has no causal role. [Channel data](channels.json)

## Scope and next decision

The result supports a narrow claim. A weighted reading of these three heads
usually locates the controlling noun even when it moves. The same calculation
has limited coverage of the model's response. For predicting the original
gap keep the direct readout as a reference. For joint edits the regression
is competitive and more reliable on controller-only cases.

The primary comparison changed several things together relative to the
earlier experiment. In particular every new prefix ends in an adverb.
The transfer scores alone cannot isolate the effect of this change.
These examples have been used and should not serve as another confirmation set.

**After closure**, a [matched diagnostic](ending-note.md) found that swapping
the whole trio recovered 92.7% when predicting immediately after the final
noun, versus 33.0% one word later in the same clause prefixes. Keeping the
adverb and moving the edit to that preceding noun recovered just 2.9% of
the later effect. This exploratory finding distinguishes a strong immediate
readout from information that carries forward to a later decision.

The paired intervals resample 36 lexical triples, preserving templates, rotations,
number assignments and edits. The selector interval and leave-one-out checks
are descriptive. No inference to other model families or all English syntax
is warranted. Codex local study, 2026-12-22, without independent human review.
The numbered experiments and claim registry are unchanged.
