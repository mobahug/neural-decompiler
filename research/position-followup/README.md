# What a weak head adds to a stronger one

**Recommendation · Stop mapping this example. Test whether the method predicts joint effects on another behavior.**
[Decision and proposed stopping rule](decision.md) · [Per-sentence data](frames.csv) · [Reproduction](reproduce.md)

Two attention heads in Pythia-410M-deduped have a larger effect together than their individual effects
suggest. A late head reads some of that information back from the adjective. Holding it fixed leaves
most of the interaction intact. This is a useful counterexample to a simple chain through one receiver.

This is an exploratory follow-up by Codex on 2026-12-22, based on the [Paper II v4 checkout](../paper-ii/draft-v4-2026-10-22.md)
at `1b9f3eb`. Every sentence was used before. Each plan preceded its new measurements, but later questions
were motivated by earlier answers. There is no fresh confirmation, independent human review or claim upgrade.

## One sentence makes the distinction clear

In [frame 140](../../experiments/103-multi-stage-read-discovery/confirmation-103.json), the model saw
*Kevin and Lorna toured one humid …* or *Kevin and Lorna toured two humid …*. We measured how
the cue changed the model's preference for singular over plural forms, averaged across 79 noun pairs.
We then exchanged attention-head outputs at *humid* between the two runs, in both directions.

| Patch on frame 140 | Share of the original shift recovered |
|---|---:|
| A, layer 7 head 2 alone | 6.87% |
| B, layer 7 head 10 alone | 2.26% |
| Sum of those two individual effects | 9.13% |
| A and B changed together | 20.36% |
| Extra effect of acting together | **11.23 percentage points** |

This example was chosen after analysis, closest to the median interaction on C₃.
Across all 36 C₃ sentences, that extra effect was positive in every row. The median was **11.45
percentage points** with a descriptive 95% frame bootstrap interval of 8.87–15.26.

## Does the interaction depend on a single late head?

Let C be layer 17 head 4. We repeated each early-head intervention while forcing C to keep its
unmodified output for the recipient sentence. This cuts C's response while the other heads remain free
to react. In C₃ the median extra effect was still **8.67 points** [5.93, 11.48]. More than half the
interaction remained in 36 of 36 sentences. The median paired reduction was 2.89 points. The next
largest median absolute change from individually fixing any other layer-17 head was 0.04 points.

| Previously used set | Rows | A alone | B alone | A + B together | Interaction | Interaction with C fixed |
|---|---:|---:|---:|---:|---:|---:|
| C₃ · coordinated, adjacent | 36 | 19.42% | 1.49% | 35.00% | 11.45 pp | 8.67 pp |
| C₄ · coordinated, adjacent | 36 | 20.22% | 1.27% | 34.18% | 10.97 pp | 8.20 pp |
| C₂ · prepositional object | 36 | 16.82% | 1.97% | 31.90% | 11.69 pp | 8.93 pp |
| C₆ · adjacent | 36 | 23.48% | 1.98% | 43.38% | 14.58 pp | 11.22 pp |
| C₆ · with *very* | 36 | 34.39% | 1.78% | 47.88% | 8.31 pp | 6.20 pp |
| E₆ · with *very* | 19 | 30.58% | 1.90% | 40.46% | 6.39 pp | 4.19 pp |

Each column is a median. Compute interaction **within a sentence** as joint minus A minus B, then take
the median. Subtracting table entries gives a different result. These rows overlap across sets.
C₆ reuses its 36 frames at two distances, E₆ uses 19 of C₃ with a gap, and C₂ and C₄ share 35
adjectives. The CSV's 199 rows should never be treated as 199 independent samples.

**A failed prediction matters here.** Fixing only the part that C reads from the adjective changed
the interaction by a median absolute 2.32 points on C₃, exceeding the predicted limit of 2.00.
The median absolute interaction left at the final normalization boundary was just 0.14 points.
The [layer trace](clamp-summary.json) includes every boundary from layer 8 onward. Large changes
appeared at blocks 9, 15 and 18 across the sets. This descriptive comparison uses synthetic additive
states and cannot establish a unique circuit. [Plan](clamp-plan.md) · [Raw scores](clamp-contrasts.json)

## How we got here

**1. Identify the receiver.** [Experiment 106](../../experiments/106-position-test/evidence/final-report-2026-10-22.md)
measured the three heads' combined read from the adjective after *very*. On C₆ changing that source
in C alone recovered 10.00% of the shift [8.26, 11.46], close to the full group at 10.01%.
Changing the adjective's value with attention fixed recovered 8.48%. Changing its weight alone
gave −0.54%. The value carries useful information.

To isolate a path, we changed A upstream, calculated what C would then read from the adjective, and
transplanted **only that contribution** into an otherwise plain run. The median was 4.92%.
It beat all 15 other single layer-7 senders, but **failed** the planned half-effect test. The median
of path minus half the receiver effect was −0.22 points [−0.85, +0.88]. The reverse removal criterion
passed. The two-head follow-up does not rescue the original prediction.
[Plan](protocol.md) · [Noun sources](data-note.md) · [Results](summary.json)

**2. Test the partner.** B had little effect on this path by itself. Adding B to A improved recovery
in all 36 C₆ gap sentences. We then fixed the comparisons for two other sets before measuring
these path patches on them. The joint gain over A was positive on 33/36 rows of C₄ and 33/36 of
C₂, with medians of 0.64 and 1.02 points. B beat every other possible layer-7 partner for A
by the planned paired margin. The joint effect exceeded the sum of individual effects in 36/36
rows of each set. Restricting to 35 matched adjectives kept the same direction.

We expected most of this isolated interaction to arise downstream of C. **That prediction failed
on both sets.** The part already present at C was 0.60 and 0.82 points. The downstream part
was 0.07 and 0.09 points. This comparison concerns the isolated path. The table above measures
the much larger effect with all paths open. [Plan](interaction-plan.md) · [Results](interaction-summary.json)

## Interpretation limits

- Recovery averages two interventions. On C₃, the joint install median was 53.79% and blocking
  gave 13.44%. The model is much easier to move in one direction. Recovery alone cannot establish
  necessity. The units are changes in a logit contrast, not accuracy or a fraction of all grammar.
- The controlled edits answer questions about these model states. Real sentences need not produce
  the hybrid states. The path can traverse intervening layers. The data do not identify a unique
  algorithm or establish that a head recognizes a number as such.
- Previous work had already selected A, B and C. These measurements cannot establish that an
  interaction-aware search would find them blindly, beat a simple baseline or transfer to a new task.
  That is the [next decision](decision.md).
