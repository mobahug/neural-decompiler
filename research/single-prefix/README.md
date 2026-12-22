# Can one sentence reveal how a model changes grammatical number?

**Yes for a specific transfer of information.** The subject passes number
information to the token immediately after it. A small, model-specific set
of connections accounts for most of that token's contribution to the verb.
We identified the connections without access to the test sentences' opposite
forms, and verified their effects with real noun changes.

**The simpler method wins on the whole sentence.** A single learned shift
at the subject, propagated through the ordinary network, predicted the full
change in verb preference more accurately than our two-position rule. The
rule's main value is explaining an internal step. It still uses the model's
own nonlinear blocks, and its predictions miss substantial parts of the
hidden vectors.

**Final test with no supplied subject.** On [320 new prefixes](blind.md)
without *the* directly before the subject, the program found the subject
in 310 Pythia cases and 314 GPT-2 cases. Restricting the transfer to 16
connections predicted the following token's isolated verb effect with
16.3% and 16.9% relative error, respectively. All 320 errors count.
The [new causal test](blind-score.json) confirmed the effect of keeping
and removing those connections with real noun changes. Across every
stage we evaluated 3,486 distinct natural prefixes.

[Try one prefix](QUICKSTART.md) · [Trace the 16 connections](trace_edges.py) ·
[Small program and search controls](minimal.md) · [Reproduce the study](reproduce.md) ·
[Paired comparisons](comparisons.csv) · [All observations](observations.csv) ·
[Incoming connections](connections.csv) · [Additional tests](follow-up.md)

## What we recovered

Consider *the pilot near the cars*. Both models prefer *is*. Given just
these words, the trained selector chooses *pilot*. It reads the singular
form and adds a learned plural displacement to that token's input. The
model's blocks transform the change at *pilot* and pass part of it to
*near*. Letting the final token read the resulting keys and values from
these two positions changes both models' preference to *are*.

This is an illustrative CLI example. We use held-out sentences for the
estimates below. The [earlier study](../natural-transfer/README.md)
needed the opposite sentence to supply those internal states.

The learned displacement is the mean plural-minus-singular input embedding
difference over 278 training stems. A single scale was selected per method
and checkpoint on 92 other stems. Both Pythia-410M deduplicated and GPT-2
Medium selected 1.5 for the responsive rule and the full-input prediction.
They have distinct directions, selectors and connection rankings.

1. Choose a subject token S from the original prefix, or take its supplied
   position in the diagnostic condition. J is the next model token. Read
   number from a final *s* on S. This heuristic relies on the regular
   one-token morphology in the sample.
2. Add the signed displacement to S. In the **fixed-attention rule**,
   use the original attention weights at S and J, propagate their value
   changes and run the actual output projections, normalizations and
   MLPs. At the final token change only the values read from S and J.
3. In the **responsive rule**, recalculate attention at S and J and pass
   both their keys and values to the final token. All other earlier tokens
   remain at the original state. The final token's own query, self
   attention and subsequent computation stay live in both versions.
4. The **unrestricted shift** gives the model the same kind of continuous
   change at S and allows every later token to respond normally. It is
   easier to describe and uses more token updates.

No method reads the alternative token embedding at prediction. The
[original plan](design.md) specified fixed attention as primary and
responsive attention as an alternative. We added the
[unrestricted comparison](extensions.md) during development. We froze
the [raw guesses](raw.json) before supplying the position, then froze
[assisted guesses and value fingerprints](given.json) before evaluating
the [true noun changes](judge.json).

## The strongest causal evidence

On a separate reserve of **353 natural prefixes with 231 new subject
stems**, we gave every method S. We intervened only where J reads S. There
are 384 such connections, one per layer and head. We ranked them on the
fit set by integrating how sensitive J's verb effect was to opening each
connection. We kept the first 16, or disabled exactly those 16. The budget
and per-model choices were frozen before the reserve run.

To isolate J at the output, the last token reads only J's change. Its
ordinary input from S stays fixed. Under a real noun change, J's isolated
mean contribution was 0.977 nat in Pythia and 1.515 nats in GPT-2.

| Input to S | Model | Mean retained with 16 [95% interval] | Relative error | Absolute effect left without 16 [95% interval] |
|---|---|---:|---:|---:|
| One learned shift | Pythia | 107.3% [104.5, 110.2] | 17.4% | 5.3% [4.5, 6.2] |
| One learned shift | GPT-2 | 87.0% [85.2, 88.8] | 16.4% | 8.8% [7.8, 9.9] |
| Real noun change | Pythia | 97.2% [95.4, 99.1] | 11.0% | 8.3% [7.2, 9.4] |
| Real noun change | GPT-2 | 87.6% [86.0, 89.2] | 14.3% | 9.7% [8.6, 10.9] |

Retention divides signed means. The last column divides mean absolute
effects. These are different interventions and need not sum to 100%.
All four passed the [planned tests](route-plan.md) for sufficiency and
necessity. The result is specific to the tested set of connections, their
joint removal and J's isolated contribution. It does not imply that each
head is necessary or that 16 heads implement the entire behavior.

The same model-specific selections also transferred to *has / have* and
*includes / include* without further training. On 512 new contexts,
keeping the 16 preserved 89.3–97.8% of J's mean contribution under real
noun changes. Removing them left 6.9–9.4% of its mean absolute size.
The [follow-up analysis](follow-up.md) reports all four comparisons.

**What travels along these connections?** With real noun changes, allowing
only changed values from S into J gave 5.8% and 5.6% relative error in
Pythia and GPT-2. Allowing only changed keys gave 99.2% in each. J still
updates its own attention and MLPs. This is a distinction between the
information available to be read and the change in how much is read.

**Does our ranking help?** For actual changes it cut error by 17.4% and
28.2% against the best equal-budget alternative, ordinary attention times
the size of the predicted value change. On one-prefix forecasts the same
comparison improved GPT-2 by 25.5% and worsened Pythia by 10.6%. That
failure prevents a general ranking-superiority claim. Keeping only the
top single connection on real changes gave 74.6% and 97.0% relative
error. The earlier candidate heads L10.H1 and L17.H11 ranked fourth and
thirteenth in their respective models.

[All masks and rows](reserve.csv) · [Budget sweep and uncertainty](sparse.json) ·
[Full-sequence check](directed.json)

## Which method wins depends on the target

We measured logit(*is*) minus logit(*are*). The **pair target** is the
effect of letting the final token read the real alternative keys and
values from S and J alone. The **whole target** is the effect of replacing
the subject noun in the input. All entries below are mean absolute errors
in nats. Lower is better. The method had to infer S in every row.

| Sample | Model | Pair, fixed | Pair, fixed + keys | Pair, responsive | Pair, unrestricted | Whole, responsive | Whole, unrestricted |
|---|---|---:|---:|---:|---:|---:|---:|
| Fresh, 960 | Pythia | 0.449 | 0.350 | **0.324** | 0.485 | 0.482 | **0.360** |
| Fresh, 960 | GPT-2 | 0.598 | 0.451 | **0.418** | 0.935 | 0.967 | **0.459** |
| Stress, 771 | Pythia | 0.640 | 0.558 | **0.531** | 0.669 | 0.678 | **0.559** |
| Stress, 771 | GPT-2 | 0.854 | 0.662 | **0.620** | 1.038 | 1.165 | **0.686** |
| Earlier UD, 163 | Pythia | 0.973 | 0.733 | **0.675** | 0.944 | 1.050 | **0.687** |
| Earlier UD, 163 | GPT-2 | 1.144 | 0.833 | **0.775** | 1.237 | 1.363 | **0.805** |

On the four new comparisons the **original fixed-attention rule** passed
pair recovery. Against the original physical baselines it passed the
advantage test on Pythia only. GPT-2 lost within the singular group on
both samples and had slightly worse pooled error on the stress sample.
Giving the rule the subject position made all four comparisons pass.

The **responsive rule** reduced pair error by 20.7–42.3% against the
strongest of the physical, score-only and unrestricted controls, with
positive paired lower bounds throughout. Its relative error was 8.1–12.7%
and it agreed with the edited verb preference on 90.7–95.4% of rows.
It missed 26, 54, 46 and 55 of the actual pair switches in table order.

A stricter [post-hoc comparison](challenge.json) also allowed all the
ablations to compete. The closest competitor kept source attention fixed
while sending both keys and values to the final token. The responsive rule
still improved each new comparison, but only by **5.0–7.4%**, below the
10% requirement. With S supplied that gap was 10.0–17.0%. The smaller
difference suggests that part of the improvement comes from sending
changed keys at the final read. This is a different connection from the
S-to-J test above.

The **unrestricted shift** won every new whole-target comparison by
17.5–52.6% against the strongest other procedure. Its relative errors were
8.4%, 8.2%, 12.6% and 12.3% in table order. Even the true pair intervention
accounted for only 87–88% of GPT-2's mean whole effect on these samples.
A procedure confined to two positions leaves real downstream changes out.

## Where the explanation still fails

| Sample | Model | Found S | Best small locator | Pair error given S | Pair error inferring S | Error on missed positions |
|---|---|---:|---:|---:|---:|---:|
| Fresh | Pythia | 94.4% | 83.5% | 6.4% | 8.1% | 26.2% |
| Fresh | GPT-2 | 90.3% | 78.6% | 4.5% | 8.6% | 51.5% |
| Stress | Pythia | 85.1% | 73.7% | 6.6% | 12.7% | 55.2% |
| Stress | GPT-2 | 82.7% | 71.2% | 5.0% | 12.6% | 67.5% |

The error columns use the responsive rule. The final column is the share
of total absolute error on rows with an incorrect location. The reader
beat all 12 simpler locators but fell below 90% on the harder sample.
On 62 of 115 Pythia misses and 68 of 133 GPT-2 misses there, it picked
the token immediately before S. These [subgroups](strata.json) were
examined after seeing the results.

**A successful verb prediction does not reconstruct the hidden states.**
Relative Euclidean errors on the new samples were 71–73% at S and
61–64% at J in Pythia, 58–59% at S and 48–50% at J in GPT-2 for the
responsive rule. Weighting by ordinary final attention improved GPT-2's
J estimates to 45–48%. Neither checkpoint met the 50% criterion across
both positions and both weightings. The fixed rule also failed. Replacing
the source attention edge by its training mean barely affected the fixed
rule, while suppressing local MLP changes raised its pair MAE to 3.80–4.89
nats with the correct position supplied.

## Scope of the evidence

The balanced Wikipedia sample has one singular and one plural original
per new stem. The harder sample has an earlier common noun or a successor
outside the specified prepositions. Some stems recur across those two
samples. The 163 English Web Treebank and GUM cases are the previously
exposed subset with new interventions. No fit or tuning stem occurs in
any of these evaluations. A natural prefix has an attested verb
continuation. Its opposite form is a controlled one-token edit, and is
not guaranteed to be an attested sentence.

The original models' balanced verb accuracy was 94.5–96.9% across the new
Wikipedia samples. Scores keep all model mistakes and all missed positions.
Relative MAE divides mean absolute error by mean absolute target. Intervals
use 10,000 paired resamples of subject stems, or documents for UD, and
reselect the best control on every draw. They are conditional on the fitted
systems and samples, with no family-wide significance claim. Each
checkpoint received its own fitted parameters. The evidence supports a
shared procedure across these two models.

[All endpoints](score.json) · [Independent model checks](native.json) ·
[Run history and limitations](notes.md) · [Reproduction and replay receipts](reproduce.md)
