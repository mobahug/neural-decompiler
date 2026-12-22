# Evidence and reproduction

[Report](README.md) · [Primary design](design.md) · [Window plan](window-plan.md) ·
[Matched plan](matched-plan.md) · [One-sentence plan](solo-plan.md)

## Check the evidence offline

From `research/number-transport`, use Python 3.12 and NumPy 2.3.5. Keep
the directory hierarchy and LF line endings. These commands do not execute
the checkpoint, contact a network, require Git or write new measurements.

```sh
python -B -m unittest -v test_score test_compact
python -B verify.py
python -B matched_verify.py
python -B solo_verify.py
python -B integration_verify.py
python -B crosscheck.py
python -B examples.py --check
python -B inspect_prefix.py M2a 58
```

The first four verification scripts accept a final optional path to the
pinned tokenizer JSON, with tokenizers 0.23.2 installed, to regenerate all
prefixes or verify decoded pieces. The checks include split membership, donor
indices, raw ledgers, file receipts, ranks and coefficients, forecasts from
stored sufficient statistics, effect signs, decisions, family rows, paired
bootstrap intervals and the separate NumPy outputs. [crosscheck.py](crosscheck.py)
uses no project imports. It independently derives headline quantities using
factorial source weights, differences of edited scores and explicit bootstrap
indices. The observed weights and activations require the actual checkpoint
for independent regeneration. Ordinary replay uses a 0.005-nat tolerance.
The no-op edit can differ from the original by float32 roundoff.

The minimal intervention is available from [compact.py](compact.py) with
[solo-lock.json](solo-lock.json). The combined function needs the original
decoded token pieces and the ordinary L10.H1 attention row at the final query.
This runnable example uses data from the report's second sentence. The
learned direction is specific to this checkpoint.

```python
from compact import from_prefix
from contracts import load_npz, read

decoder = read("integrated.json")["pieces"]
ids = read("matched.json")["groups"]["M2a"]["tokens"][58]
pieces = [decoder[str(i)] for i in ids]
attention = load_npz("integrated.npz")["M2a_row"][58]
subject, was_plural, delta = from_prefix(pieces, attention)
print(subject, was_plural, delta.shape)
# Add delta to the head's 64-vector before W_O. Then run the rest of the model.
```

This shows the interface. The locator can use a self entry when scoring
the final noun, whereas the intervention requires the successor to be
strictly before the query. Use it only when that condition is met.
[test_compact.py](test_compact.py) exercises the two parts independently
against 9,216 recorded location decisions and 2,304 proposed edits.
[integration_verify.py](integration_verify.py) checks the combined procedure
against all 11,520 evaluation prefixes. [inspect_prefix.py](inspect_prefix.py)
prints actual outcomes. Change the frame and zero-based row to inspect other
examples. The model weights are needed only to recompute downstream blocks.

## What was measured

All arrays are compressed NumPy archives without pickle. Group codes prefix
their field names. Number masks go from 0 to 7, with bit 0 for A, 1 for B
and 2 for C. A set bit means plural. Flipping bit j locates the donor row.
The signed effect is s × (plain − edited), with s = +1 for an initially
singular subject and −1 for an initially plural one. The example in the
report instead shows raw edited minus plain for legibility.

| Ledger | Rows and columns |
|---|---|
| [tokens.json](tokens.json) | Development C1/C2, 36 triples × 8 masks each. Test N1/N2/W1/W2 with s and l endings, 40 triples × 3 rotations × 8 masks each |
| [development.npz](development.npz), [model.json](model.json) | Ordinary contrasts, isolated edits for all 384 heads, local terms, calibration and selected sites. Head IDs use 16 × layer + head |
| [forecast.npz](forecast.npz), [forecast.json](forecast.json) | Ordinary scores, sufficient local summaries, then row × 16 intervention arms × 10 forecasts |
| [measured.npz](measured.npz), [measured.json](measured.json) | Row × 58 live variants. The receipt gives exact order, including endpoints, dummy sources and crossed controls |
| [triples.csv](triples.csv) | One row per test triple, averaged across templates, masks and rotations |
| [individual.npz](individual.npz) | Exposed C1/C2 scan of each earlier word alone and then all except that word |
| [window-forecast.npz](window-forecast.npz), [window-edits.npz](window-edits.npz) | Ordinary attention, mixed vectors and role and score outputs. Eleven arms in [window-edits.json](window-edits.json) |
| [matched.json](matched.json), [axes.npz](axes.npz) | Thirty-two triples, first 16 with heard and second 16 with read. M1/M2/M3 are first/middle/last, suffixes a and m denote almost certainly and most likely. Three directions and calibration inputs |
| [matched-forecast.npz](matched-forecast.npz), [matched-edits.npz](matched-edits.npz) | Behavior and effect predictions. Live scores are row × 3 candidate nouns × 10 arms in [matched-edits.json](matched-edits.json) |
| [solo-tokens.json](solo-tokens.json), [solo-lock.json](solo-lock.json) | U1/U2/U3 subjects, s and p endings, 48 new triples, 8 masks. All coefficients and direction vectors |
| [solo-forecast.npz](solo-forecast.npz), [solo-measure.npz](solo-measure.npz) | Proposed scalar changes and every resulting contrast. [Column order](solo-measure.json) |
| [integrated.npz](integrated.npz), [integrated.json](integrated.json) | Reused evaluation rows. Decoded pieces, attention, automated selections, original contrast and four live downstream outcomes |
| [examples.csv](examples.csv) | One evaluation prefix per row with zero-based indices, selected noun and verb preferences. The last six columns are logit(is) minus logit(are) in nats after each condition, rounded to six places. Subtract the original for raw changes |

All comparisons use the same examples within a study. The integration
check is descriptive and has no new held-out sample. The intervals hold
the model and fitted methods fixed. They resample whole triples and cannot
address variation across checkpoints, fresh grammars or independent fits.
The matched sample resamples 16 triples in each of two verb strata.

## Full-sequence verification

NumPy used an independently implemented full-sequence reader, native
math.erf and the same weight file. The production PyTorch implementation
reuses earlier prefixes and runs only the last token after a change. The
verification readers use explicit attention recomputation or reconstruct
edited head vectors at the chosen layer. They share stimuli, specifications
and the checkpoint. They are separate code paths by the same author.

| Check | Contrast comparisons | Maximum absolute error in nats |
|---|---:|---:|
| [Main route check](reference.json) | 2,032 | 0.000376 |
| [Two-word check](window-check.json) | 960 | 0.000269 |
| [Matched permutations](matched-check.json) | 2,976 | 0.000500 |
| [One-sentence edits](solo-check.json) | 720 | 0.000430 |

These are 6,688 comparisons, with some repeated ordinary scores. The
post-test [integration check](integrated-check.json) adds 1,040 dense
scores with maximum error 0.000438, for 7,728 comparisons. These
numerical checks include many variants of the same sentence.

## Chronology

The local branch `research/number-transport` starts at `ba9c258`.
All phases guard against uncommitted inputs and refuse to overwrite results.
Receipts store the clean commit at process start and SHA-256 hashes. Some
jobs ran concurrently on disjoint outputs. Git history is local and supplies
neither independent registration nor an external timestamp.

| Stage | Commits |
|---|---|
| Primary plan and implementation | `45cf940`, `c30043a` |
| Fitted heads and evaluation code | `419aa4a`, `3b4757d` |
| Secondary exposed position scan | `045f254`, `fb1f74d` |
| Primary test forecasts committed | `a5ce1a5` |
| Secondary two-word plan and forecast lock | `9397e56`, `db5457b` |
| Matched permutation plan | `7a18188` |
| Development boundary correction | [Fit note](fit-note.md), `939cc0c` |
| Matched directions, forecasts, edits, decisions | `45b291e`, `4b5e132`, `1b85e15`, `b00c00d` |
| Primary measurements, primary and secondary decisions | `24e825f`, `7962432`, `aaf295c` |
| One-sentence plan, coefficients, forecasts, edits, decisions | `f32d113`, `762d733`, `4b704f7`, `f201759`, `f90e73e` |
| Integration plan and executable, separate reference, measurements | `f9f3b0f`, `a1b2a05`, `12e808a` |

All 265 recorded input hashes agreed with the 23 Git snapshots at the
start of their respective runs. No held-out measurement was rerun for selection.
The first one-sentence
forecast launch stopped at the clean-tree guard because a parallel reference
run had just finished. It started after committing that evidence. The
original calibration boundary issue occurred on development alone.

## Recompute from the checkpoint

Use a fresh checkout with LF line endings. The archive includes earlier
modules and their evidence, but excludes weights, tokenizer, packages and
Git history. The following checkpoint files are public. Verify SHA-256
before use. The scripts reject other weights.

* [Pythia-410M deduped weights](https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/c4fc8d586d62df497f1f9b69d66d3ca419992d3e/model.safetensors)
  `e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae`
* [Tokenizer](https://huggingface.co/EleutherAI/pythia-410m-deduped/resolve/c4fc8d586d62df497f1f9b69d66d3ca419992d3e/tokenizer.json)
  `c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624`

The run used Python 3.12.16, NumPy 2.3.5, torch 2.14.0+cpu, safetensors
0.8.0, tokenizers 0.23.2, pytest 8.4.2, four compute threads and one
interop thread on Windows. Set OPENBLAS_NUM_THREADS to 4. Synthetic
graph and formula tests run with `python -B -m pytest -q -p no:cacheprovider`.

For a complete new run create a **separate** clean Git working copy
containing the earlier research files, all study Python and Markdown
sources plus only the three input JSONs (tokens.json, matched.json,
solo-tokens.json) from this directory. Leave the published ledgers intact.
With the new copy committed, run each command below from this directory
and commit its outputs before the next command. Replace WEIGHTS with
the path to the same pinned file throughout. This serial order respects
all dependencies of the original overlapping runs.

```sh
python -B develop.py WEIGHTS
python -B forecast.py WEIGHTS
python -B individual.py WEIGHTS
python -B measure.py WEIGHTS
python -B score.py
python -B reference.py WEIGHTS
python -B window_forecast.py WEIGHTS
python -B window_measure.py WEIGHTS
python -B window_score.py
python -B window_reference.py WEIGHTS
python -B scalar_run.py fit WEIGHTS
python -B scalar_run.py forecast WEIGHTS
python -B scalar_run.py measure WEIGHTS
python -B matched_score.py
python -B matched_reference.py WEIGHTS
python -B solo_fit.py
python -B solo_run.py forecast WEIGHTS
python -B solo_run.py measure WEIGHTS
python -B solo_score.py
python -B solo_reference.py WEIGHTS
python -B integrate.py WEIGHTS TOKENIZER
python -B integration_reference.py WEIGHTS TOKENIZER
python -B integration_score.py
python -B examples.py
```

Replace TOKENIZER with the pinned tokenizer path.
Receipts will contain fresh Git hashes and times. Compare numerical values,
since compressed files and receipt hashes can vary across environments.
