# Evidence and reproduction

## Check the archive

From `research/controller-transfer` in a checkout with LF line endings, use
Python 3.12 with NumPy 2.3.5. No weight download, torch installation, Git
history or network is needed for these checks.

```sh
python -B -m unittest -v test_controller
python -B verify.py
python -B verify_ending.py
```

[verify.py](verify.py) checks file hashes, the D behavior gates, the fit,
the forecasts and all primary results. It reruns the channel analysis from
measurements and checks the independent reader's scores. [audit_rows.py](audit_rows.py)
separately loops over individual examples and reconstructs the primary
errors in absolute logit units, the family table, best competitor decisions
and paired uncertainty. It also provides the descriptive controller interval
and leave-one-triple-out ranges. Use the same NumPy build and LF text for
byte-exact CSV checks. [verify_ending.py](verify_ending.py) checks only the
exploratory follow-up. Neither verifier runs the language model.

## Local history

The branch is `research/controller-transfer`, starting from the previous
study at `285f3c6`. The chronology is recoverable from local Git. It has no
external timestamp or independent human review.

| Commit | Stage |
|---|---|
| `0bbf007` | [Protocol](design.md) and [8,544 tokenized prefixes](manifest.json) before any new forward |
| `40222d4` | Development gates, measurement code and controls |
| `44f0c02` | [Both gates](development.json), features and individual head edits |
| `7b5f7b7` | [Secondary channel comparison](channel-control.md) after D and before any held-out run |
| `e34809e` | Candidate, all controls, analysis and collection scripts |
| `6105497` | [Every fitted parameter](lock.json) before test features |
| `df6f9ae` | [Forecast commitment](forecast.json) with inputs and predictions before test logits or edits |
| `51d5660` | [Primary decisions](results.json) and observed scores |
| `7f40278` | [Additional channel results](channels.json), [family data](families.csv) and audit |
| `2487a9c` | [Independent NumPy scores](numerics.json) |
| `b7a135f` | Original comparison closed |
| `667d9bb`, `5455ec6` | Ending diagnostic plan and implementation after primary closure |

The original discovery experiment, the new rule and the later matched
diagnostic are distinct. Previously used vocabulary was permitted on D.
The 108 test words are disjoint from that study's vocabulary. This does
not imply absence from pretraining.

## Measurement ledger

* D used 768 ordinary runs and 4,608 single-site edits. Additional checks
  comprised 192 null replays and 48 full-sequence single-site replays.
  The largest absolute discrepancy in those checks was below .00030 nat.
* Forecasting used 7,776 ordinary prefixes through layer 22, excluding layer
  23 and the final readout. The test measurement pass reran them through
  the final readout and required exact equality of the three heads' features.
  There were 23,328 unique joint noun-value edits. No D joint edit was used.
  The 15 ordinary methods made 116,640 forecasts and 11 intervention methods
  made 256,608 forecasts. Nine methods supplied noun scores.
* The channel diagnostic reused measured outcomes and reran 2,592 ordinary
  prefixes to measure 5,184 additional edits, once per new condition.
* [numpy_reference.py](numpy_reference.py) uses the separate NumPy reader
  from [the earlier study](../position-followup/model.py), setting the output
  pair to is/are. It recomputes all tokens and explicitly replaces source
  vectors or patterns. The torch implementation reuses causally earlier
  keys and values and updates the final token. All 488 sampled contrasts
  agreed within .000666 nat, below the .005 tolerance. The sample was the
  first family and first rotation, every number mask, for all 11 patterns.
  This is implementation agreement by the same author with shared weights
  and inputs.
* After closure the paired ending diagnostic added 1,728 shortened ordinary
  runs, 1,728 long ordinary replays and 8,640 additional edits. Its 336
  independent numerical checks are separate from the primary 488.
* The [position plan](position-plan.md) was fixed at `e4a7b7d` with code at
  `112578a`. It added 3,456 preceding-token and joint edits in the original
  long prefixes, 1,728 ordinary replays and 576 last-only control replays.
  The largest discrepancy on the replays was below .000536 nat. Its 192
  NumPy scores are checked separately. Neither follow-up changed the
  original [decision](results.json).

## Raw arrays

The NPZ files hold compressed numerical arrays. Load with
`numpy.load(path, allow_pickle=False)`. Group letters and positions are defined
in the [manifest](manifest.json). For a three-noun family use zero-based row
index `24 * family + 8 * rotation + mask`. For D use
`8 * family + 4 * rotation + mask`. Low bit one pluralizes the first noun.
To flip slot j, XOR the row with 1 shifted left by j bits. Scores are in nats,
with c positive for *is*. A predicted edit is signed c(edited) − c(plain).
For shares orient a decrease as positive when the recipient noun is singular,
an increase as positive when it is plural.

| Data | Contents |
|---|---|
| [train.npz](train.npz) | D features, fixed direct directions, ordinary c and edited c by noun and site |
| [features.npz](features.npz) | For each test pattern, `_a` attention [row, noun, site], `_v` values [row, noun, site, 64], `_z` ordinary mixed output [row, site, 64] |
| [predictions.npz](predictions.npz) | `_choice` scores and `_edit` changes [row, noun, method], `_plain` predicted c [row, method]. Last axis order in [lock.json](lock.json) |
| [outcomes.npz](outcomes.npz) | Ordinary `_c` [row] and joint `_patched` absolute c [row, noun] |
| [channels.npz](channels.npz) | Each group [row, 2], all values and whole output, first rotation only |
| [ending.npz](ending.npz) | Shortened `_c`, `_shortened` absolute c for noun, all values, whole output and long `_additional` for earlier and self controls |
| [position.npz](position.npz) | Final c after whole-output swaps at the previous noun and at both tokens, first rotation only |

[Families](families.csv) contains 324 rows, one per triple and template.
`role_` columns are controller accuracy. `plain_` columns are ordinary mean
absolute error. `joint_` columns are edit mean absolute error across all
three possible source nouns. `controller_` restricts those errors to the
grammatical controller. `full` and `source_shift` are mean directed shifts.
`shift_1` through `shift_3` are slot-specific directed effects. `mixed_match`
and `hard_match` are rule agreement with the model's preferred verb.
Average repeated measurements within a triple before resampling.

## Reproduce from the model

Use the [pinned Pythia-410M-deduped revision](https://huggingface.co/EleutherAI/pythia-410m-deduped/tree/c4fc8d586d62df497f1f9b69d66d3ca419992d3e).
Only `model.safetensors` and `tokenizer.json` are needed. Both input digests
are checked against the [previous pinned values](../agreement-transfer/stimuli.py).
Collection used Windows 11, Python 3.12.16, NumPy 2.3.5, torch 2.14.0+cpu,
tokenizers 0.23.2 and safetensors 0.8.0. Use CPU float32 with four torch
threads. Set `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUTF8=1` and
`OPENBLAS_NUM_THREADS=4`. There is no BOS or padding.

Create a separate, empty Git checkout for a replay and preserve LF endings.
Copy only the following sources at their original relative paths, including
the two earlier studies' reader files.

* `research/controller-transfer/` Python and Markdown files
* `research/agreement-transfer/stimuli.py` and `network.py`
* `research/position-followup/inputs.py` and `model.py`

Commit these sources in the new checkout. Run inside its
`research/controller-transfer` directory. Replace TOKENIZER and WEIGHTS with
absolute paths. Do not copy previous results to the new working directory.
The stages below refuse to overwrite results and check for clean inputs.
Keep a failing development gate. The commands after development assume both
patterns passed. The two exploratory diagnostics originally followed the
primary result and cannot supply new confirmation on these examples.

```sh
python -B protocol.py TOKENIZER manifest.json
git add manifest.json
git commit -m "Pin manifest"
python -B develop.py WEIGHTS
git add development.json train.npz
git commit -m "Save development measurements"
python -B -m unittest -v test_controller
python -B freeze.py
git add lock.json
git commit -m "Freeze fitted coefficients"
python -B forecast_order.py WEIGHTS
git add forecast.json features.npz predictions.npz
git commit -m "Seal forecasts before measuring outcomes"
python -B measure.py WEIGHTS
git add outcomes.npz results.json
git commit -m "Archive primary measurements"
python -B diagnose.py WEIGHTS
python -B audit_rows.py families.csv audit.json
git add channels.npz channels.json families.csv audit.json
git commit -m "Record channel results"
python -B numpy_reference.py WEIGHTS
git add numerics.json
git commit -m "Check reader"
python -B verify.py
python -B ending.py WEIGHTS
git add ending.json ending.npz
git commit -m "Record ending comparison"
python -B ending_reference.py WEIGHTS
git add ending-check.json
git commit -m "Check ending scores"
python -B position_control.py WEIGHTS
git add position.npz position.json
git commit -m "Record token position controls"
python -B position_reference.py WEIGHTS
git add position-check.json
git commit -m "Check position scores"
python -B verify_ending.py
```

A replay will have different timestamps and Git hashes. Preserving the
historical order and exact feature matches guards against leakage. It does
not constitute an independent replication on new examples.
