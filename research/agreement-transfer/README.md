# Subject–verb agreement with an intervening noun

**The search transferred. Simpler searches did better.** In Pythia-410M-deduped,
the repository's MD-2 found three attention heads that carried most of the effect of
changing a subject from singular to plural. Ranking individual heads found two that
did nearly the same job. A greedy search with three heads did better on every
held-out noun pair, averaged over the two new sentence patterns. A new rule for
predicting joint edits also lost to a regression.

**Decision · stop this version.** Keep greedy search as the three-head reference
and the top two as the compact alternative on this task. Use the regression as the
prediction benchmark. The result gives no reason to expand this particular head
map or promote the interaction rule to another model. The useful open question is
whether a proposed explanation can predict a change of behavior when the obvious
position cue changes too.

[Protocol](design.md) · [Frozen competition](competition.md) · [Results](results.json) ·
[Family data](families.csv) · [Checks and reproduction](reproduce.md)

## A concrete example

Given *The book that the engineers saw …*, the model favored **is**. With *books*
it favored **are**. The is-minus-are logit gap moved from +4.275 to −3.832 nats.
We copied selected attention-head outputs from the plural run into the singular run
at the word *saw*. Everything else downstream was free to respond.

| What was copied | New gap | Preferred verb |
|---|---:|---|
| Original three heads from the noun-selection study | +3.871 | is |
| MD-2's newly selected three | −2.199 | are |
| Two highest-ranked individual heads | −2.199 | are |
| Greedy three | −2.826 | are |

This illustration is one conflict case in family `test-02`, chosen after analysis.
The experiment used both directions and all four number combinations.
[Plain scores](predictions.json) · [Edited scores](edits.json)

## Does the procedure transfer?

We kept the checkpoint from [Paper II](../paper-ii/draft-v4-2026-10-22.md).
The earlier behavior used *one/two* to select a noun form. Here the subject
controls the verb, even when the intervening noun suggests the opposite number.
All methods used the same 36 development families with *near*. The same 60 new
noun pairs were tested under each of three patterns. On conflicts the unedited
model chose correctly in 114/120 with *near*, 117/120 with *next to*, and
118/120 with the relative clause.

**Median share of the subject change recovered by a swap** averages the two
directions within a flip, then takes a guarded median over 120 flips per pattern.
The last column reports the primary comparison across the two new patterns.
It is the mean absolute distance between the edited and donor verb scores.
Closer to zero is better. The original trio is a separate transfer control.

| Method | Heads | Near · new nouns | Next to | Relative clause | Distance in nats |
|---|---:|---:|---:|---:|---:|
| Original trio | 3 | 0.8% | 1.9% | 3.4% | 6.656 |
| Attention to subject | 3 | 65.9% | 64.7% | 57.8% | 2.638 |
| **MD-2** | **3** | **92.9%** | **89.4%** | **76.5%** | **1.177** |
| Direct logit attribution | 3 | 93.7% | 90.4% | 78.9% | 1.086 |
| Individual ranking | 3 | 93.9% | 91.1% | 79.5% | 1.012 |
| **Greedy** | **3** | **94.2%** | **91.8%** | **85.1%** | **0.809** |
| Individual ranking | 2 | 92.8% | 89.4% | 76.5% | 1.176 |

MD-2 cleared all carry gates in both new patterns. Greedy reduced donor error
by **0.368 nats** (paired 95% interval 0.324–0.413), including a 0.391 reduction
on conflicts. Both greedy and individual ranking improved on MD-2 in 60/60
families. The difference mostly affects how strongly the model favors a verb.
Of 474 initially correct cases, greedy flipped the preference on 465, MD-2 and
the two-head set on 463 each, and the original trio on one. The flip counts and
leave-one-family-out comparisons are descriptive.
[Sensitivity](sensitivity.json) · [Choice flips](followup.json)

### Where the difference comes from

All three searches picked L13.H10 and L22.H11. The MD-2 profile dropped by 12.2
percentage points at layer 4, so it added L04.H02 from that layer. The layer
measurement swaps the subject's full residual state. The head edit changes one
output at a different token. A large layer effect proved a poor guide to that
site. Adding it to the common pair changed the verb gap by only **0.0046 nats**
on average (95% interval 0.0041–0.0051, maximum 0.0288). This cleared the small
impact criterion [set after development](diagnostics.md).

Greedy instead added L16.H12. In relative clauses it moved the score toward the
donor by 0.588 nats on average alongside the common pair and 0.626 on its own.
This exploratory comparison suggests a mostly individual contribution. It leaves
open which information the head uses. [Third-head comparison](followup.json)

## Can we predict how pairs act together?

The [earlier observation](../position-followup/README.md) motivated a new product
rule. Estimate how strongly each head signals subject number in ordinary runs.
Add their predicted effects, then add a correction proportional to the product
of their signal strengths. Fit on development edits only. Every method could use
the same ordinary donor and recipient states and the same development edits.
We committed individual [forecasts](predictions.json) before any test intervention.

| Forecast | Mean absolute error in nats | Conflicts only |
|---|---:|---:|
| Add the two fitted signals | 0.430 | 0.346 |
| **Add the product correction** | **0.385** | **0.350** |
| Scale the ordinary shift by a development fraction | 0.367 | 0.349 |
| **Linear ridge regression** | **0.289** | **0.292** |

The product rule cut additive error by 10.5% overall. Its error was **33.1%
higher** than ridge, missing the required 20% reduction. The excess was 0.096
nats (95% interval 0.075–0.118). Ridge uses more inputs and coefficients.
Even the simple fraction had slightly lower average error, though its interval
for the difference includes zero. [All eight controls](results.json)

True nonadditivity averaged **0.067 nats in magnitude**, below the 0.10 floor.
The correction reduced error on that quantity by just 0.0013 nats (interval
−0.0026 to 0.0051). On the dominant pair alone it helped more, cutting error
on the extra effect from 0.451 to 0.299. Even there the full prediction lost
to ridge. That single pair cannot rescue the panel result.

## What this establishes

The 7,200 primary joint edits are repeated measurements of **60 lexical
families**. Intervals resample those families, keeping patterns, sites and
directions together. They describe lexical variation with the model, templates
and sites fixed. Pair identities were seen during fitting. Each forecast depends
on ordinary model runs. The test changes the behavior within grammatical number,
and the subject remains the first noun throughout. Position or vocabulary cues
could account for some of the effect. These data cannot establish a general
grammar algorithm, a unique circuit or transfer to another checkpoint.

Local study by Codex, 2026-12-22. No independent human review. The numbered
experiments, manuscripts and claim registry remain unchanged.
