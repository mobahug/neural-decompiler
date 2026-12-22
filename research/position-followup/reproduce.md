# Evidence and reproduction

The analysis is local to this directory. None of the closed experiment runners are used.
The [frame table](frames.csv) is a joined view of the measured contrasts. Its keys are
`group` and `id`. Empty cells mean the stage did not include that group.

- `one_nat`, `two_nat` and `shift_nat` come from the clamp study's plain prompts. The contrast is
  mean singular minus plural logit, and shift is two minus one. The metric is a log odds difference.
- `_ins` is the response to installing the two version in one, divided by the shift.
  `_blk` is the response to installing the one version in two, divided by the reversed shift.
  `_rec` averages those fractions. Multiply a column by 100 for percentage points of the shift.
- A = L07.H02, B = L07.H10, C = L17.H04. `source_` swaps the adjective part of one or more
  heads, with V and W indicating value only and attention weight only. `path_` transmits the
  indicated sender through only C's adjective term. `path_gain` subtracts A from the joint effect.
  `path_interaction` subtracts both A and B. `path_at_C` and `path_downstream` split that interaction.
- `network_` allows all paths. AB swaps both early heads and J is the interaction. A qualifier
  before AB or J indicates a clamp at layer 17. H04 restores that head's output, self or cue
  restores one source within it, and all restores all 16 heads. D24 is the final additive-state
  residual interaction. Full precision and additional arms are in the raw JSON files.
- In the paired summaries, `nat` orients the signed change toward the donor, averaged across
  directions, by multiplying each recovery by the magnitude of its sentence's shift. Intervals
  use 10,000 paired frame bootstrap replicates within each set. They are descriptive and unadjusted.

## What was checked

| Stage | Plan commit | Measurement code | Raw contrasts | Archived agreement | PyTorch comparison |
|---|---|---|---|---|---|
| Source and sender | `2f149be` | `42d5b7e` | [53 arms](contrasts.json) | [106](replay.json) | [9,646 directions](torch-check.json) |
| Pair interaction | `d3024f2` | `11c6e35` | [43 arms](interactions.json) | [104 and 105](extra-replay.json) | [14,018 directions](torch-interaction.json) |
| Receiver clamp | `a1c8bfc` | `2070a41` | [77 arms](clamp-contrasts.json) | [103](c3-replay.json) | [30,646 directions](torch-clamp.json) |

The two implementations agreed on every decision. Across 54,310 directional comparisons, the
largest absolute difference was 0.000150 of the full shift, rounded up. Across raw contrasts the
largest discrepancy was below 0.000914 nat. The NumPy implementation caches earlier keys and
values. The dense PyTorch check groups unpadded sentences by length, edits after projection and
uses all vocabulary logits. Both use the same token inputs and weights, with float32 hidden states.
This checks implementation agreement. Both implementations and the review are by the same AI
assistant, and share modeling assumptions.

**Execution notes.** The [noun lookup correction](data-note.md) preceded any forward pass.
An initial three-pair plain smoke test used only spent C₆ rows. The first PyTorch clamp verifier
stopped on a missing head key before writing results. The earlier helper exposed just H04 at
layer 17. The corrected verifier computes all heads there and cross-checks its H04 against that
helper. The NumPy results and decision rules did not change. The original paper checker used
an absolute macOS path. Commit `146c3ec` makes its location and UTF-8 decoding portable. The
pinned Paper II v4 checker passed on 8 quotes, 164 citation groups, 8 hashes and 31 labels.

## Check the records without a model

Run from `research/position-followup` in a checkout with LF line endings. Collection used
Python 3.12.16 and NumPy 2.3.5. The module names are local to this directory.

```sh
python -m unittest -v
python verify.py
```

The verifier checks input and code digests, contrast and report bindings, cross-check coverage,
all three summaries against the raw data, and every CSV field. Run with the recorded NumPy
version for exact bootstrap reproduction. The repository-wide historical tests are separate.

## Recompute from weights

Use [the pinned public checkpoint](https://huggingface.co/EleutherAI/pythia-410m-deduped/tree/c4fc8d586d62df497f1f9b69d66d3ca419992d3e).
Only `model.safetensors` is needed. The expected SHA-256 is
`e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae`.
No model file is distributed. Set `OPENBLAS_NUM_THREADS` to 4 before starting Python.
Replace WEIGHTS with its local path. Use new output names. Generated JSON contains a timestamp,
so compare measurements and decisions, not the hash of a fresh run.

```sh
python replay.py WEIGHTS new-replay.json
python measure.py WEIGHTS new-replay.json new-contrasts.json
python summarize.py new-contrasts.json new-summary.json
python extra_replay.py WEIGHTS new-extra-replay.json
python interaction.py WEIGHTS new-extra-replay.json new-interactions.json
python interaction_summary.py new-interactions.json new-interaction-summary.json
python c3.py WEIGHTS new-c3-replay.json
python clamps.py WEIGHTS new-c3-replay.json new-clamps.json
python clamp_summary.py new-clamps.json new-clamp-summary.json
```

The later stages verify overlap against the committed earlier measurements. Cross-checks below
compare to the committed NumPy runs. They used PyTorch 2.14.0+cpu and safetensors 0.8.0.

```sh
python torch_check.py WEIGHTS new-torch-check.json
python torch_interaction.py WEIGHTS new-torch-interaction.json
python torch_clamp.py WEIGHTS new-torch-clamp.json
python frame_table.py new-frames.csv
```
