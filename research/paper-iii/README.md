# Paper III. How subject number reaches the next token

[Read the paper](paper.md) · [Download the PDF](output/pdf/number-transfer.pdf) · [Claim C005](../claims/C005-subject-to-successor-number-transfer.md) · [Trial results](../single-prefix/blind.md) · [Row-level evidence](../single-prefix/blind.csv)

**Phase closed on 23 December 2026.** This report covers the English agreement study following [Paper II](../paper-ii/README.md). It records a bounded result in the longer Neural Decompiler project. The project attribution is provisional pending human review. The report has not been submitted to a venue.

## What we learned

In *our pilot near the cars*, how does information about *pilot* get to *near*, and how much does that change the preference for *is* or *are*? We can predict and test this particular transfer in two models. We selected 16 connections per model before the final test and used one original prefix per forecast. Every prediction was scored, including incorrect subject locations.

| Final test on 320 contexts | Pythia-410M deduplicated | GPT-2 Medium |
|---|---:|---:|
| Subjects located correctly | 310 | 314 |
| Relative mean absolute forecast error with 16 connections | 16.3% | 16.9% |
| Mean isolated effect retained with 16 during a real noun edit | 97.1% | 87.1% |
| Absolute isolated effect left after blocking those 16 | 8.7% | 11.1% |
| Change in forecast error against best simple 16-connection rule | 8.5% higher | 22.0% lower |
| Reduction in whole-response error from unrestricted propagation | 18.3% | 58.7% |

The middle two rows refer to separate interventions on the token immediately after the subject. Neither gives a share of the whole verb decision. A real substitution flipped that decision on 271 and 281 prefixes. Giving the final token the neighbor's change alone flipped it on only 19 and 47. See Section 6 for the descriptive comparison.

**Decision.** Retain the directed transfer result. Use attention times value-change norm as a strong small-set baseline and the unrestricted shift as the whole-response benchmark. Close work on this version of the rule. A stronger algorithmic claim would need to explain more of the complete behavior while replacing some of the native computation. The [claim record](../claims/C005-subject-to-successor-number-transfer.md) is authoritative for the evidence gates and limitations.

## How the evidence developed

| Stage | What changed the direction of the work |
|---|---|
| [Position follow-up](../position-followup/README.md) | Fixing one proposed receiver left much of a two-head interaction intact. |
| [Agreement transfer](../agreement-transfer/README.md) | A greedy search beat the original search under a matched head budget. |
| [Controller transfer](../controller-transfer/README.md) | Locating the right noun across word orders did not guarantee accurate effect sizes. |
| [Number transport](../number-transport/README.md) | A scalar recovered nearly all of a head-specific effect, which covered only part of the full response. |
| [Natural transfer](../natural-transfer/README.md) | The one-head rule failed on natural English. The subject and successor together were informative with a paired donor. |
| [Single-prefix study](../single-prefix/README.md) | A learned displacement removed the need for a test donor. The [final trial](../single-prefix/blind-plan.md) also withheld the subject location. |

The 3,486 unique evaluation prefixes in the paper refer to the final study alone. Subsequent checks on the same prefixes are repeated measurements. Section 1 uses the earlier studies as motivation. This phase neither revises the registered claims from the earlier work nor registers the [C004 draft](../claims/drafts/C004-draft-2026-10-14.md).

## Inspect or reproduce

The [evidence snapshot](https://github.com/mobahug/neural-decompiler/tree/44bfe59c961729afb6bda275c98f709cc16df5df/research) predates the manuscript. This directory contains the editable [Markdown](paper.md), three vector [figures](figures/), a [worked example](example.json), [offline audit](audit.py), [PDF builder](build.py) and [figure source](figures.py). Model weights and original corpus files are external. The [study guide](../single-prefix/reproduce.md) documents source hashes, environment and full replay. The [quick start](../single-prefix/QUICKSTART.md) gives the lighter one-prefix setup.

From this directory, using Python 3.12 and NumPy 2.3.5, run the following in a full Git checkout with LF line endings. Omit `--history` for source archives.

```sh
python -B audit.py --history
```

The audit reconstructs the final paired comparisons and intervals from the rounded public rows independently of the original scoring code. It checks all four primary intervention decisions, the comparison failures, the exposure split and preference flips added during writing, the table entries and the links to the claim record. In `blind.csv`, effects are already signed using the annotated number. The column `subject` contains an effect. Obtain annotated token positions from `blind-index.json` using the model's `pos` field.

To rebuild the figures and PDF with ReportLab 4.4.10, or verify them without overwriting the release, use the commands below. The optional PDF text and link check uses pypdf 6.21.4. The builder uses standard PDF fonts and fonts included with ReportLab.

```sh
python -B build.py
python -B build.py --check
python -B audit.py --history --pdf
```

With the study's model files installed, reproduce the illustration from this directory. The constructed example is outside every scored sample.

```sh
python -B ../single-prefix/trace_edges.py --model pythia --method all --prefix "our pilot near the cars"
python -B ../single-prefix/trace_edges.py --model gpt2 --method all --prefix "our pilot near the cars"
```

The [connection protocol](../single-prefix/route-plan.md) and [final protocol](../single-prefix/blind-plan.md) fix the thresholds. The example, manuscript figures and subsequent descriptive checks make no changes to those decisions.
