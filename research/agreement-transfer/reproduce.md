# Evidence and reproduction

## Check the archived result without weights

From this directory in a checkout with LF line endings, use Python 3.12 and
NumPy 2.3.5. No network access, Git history or model libraries are required.

```sh
python -B -m unittest -v test_scoring
python -B verify.py
```

[verify.py](verify.py) reconstructs the D split, profile medians, singleton
rankings, greedy search, evidence for the MD-2 path, fitted constants,
forecasts, decisions, family table and secondary summaries. It verifies
source and data hashes. The frozen scorer requires exact regeneration of
the archived forecasts from the archived features. Use the same NumPy build
if vectorized operations differ in their last bits. [audit.py](audit.py)
is a separate row-by-row check of headline errors in absolute logit units,
family resampling and case order. It reads the forecasts directly.

## Order of work

All commit identifiers refer to the local branch `research/agreement-transfer`
based on `4d57887`. The chronology is recoverable from local Git. It is not
an externally timestamped registration.

| Stage | Before collection | Result | Evidence |
|---|---|---|---|
| Token manifest, behavior gate | `4eaba81` | `de90742` | [144 D scores](development.json) |
| Competition, search implementation | `07c62a0`, `9ba96b5` | `179c83a` | [All search rows](discovery.json) |
| Analysis, diagnostic and fit code | `cfdc7a8` | `17449a8` | [Sites and fitted constants](lock.json) |
| L/P/R ordinary runs only | `17449a8` | `d305046` | [All forecasts](predictions.json) |
| Held-out edits | `d305046` | `765e444` | [All edited scores](edits.json) |
| Frozen analysis and NumPy check | `765e444` | `97eb1ab` | [Scores](results.json), [cross-check](numpy-check.json) |
| Additional descriptive checks | after scoring | `97eb1ab`, `48e5182` | [Sensitivity](sensitivity.json), [third heads](followup.json) |

D used 144 unedited prompts, 1,728 subject profile edits, 18,648 distinct
head edits including all predictor training rows, and 64 numerical checks
including nulls. The separate NumPy cross-check added 240 D edit forwards.
Total 20,680 against the cap of 25,000. Selectors in isolation would use
15,948 edits for MD-2, 16,020 for greedy and 13,824 for individual ranking.
Attention and DLA use ordinary runs. Shared measurements are counted once
in the union. Predictor variants used a shared ledger. There was no search
on L/P/R. The 720 ordinary prompts produced 136,080 conditional forecasts
(21 arms × nine methods) before 25,920 test edits (36 unique arms per prompt).

## Read the data

Each group follows [stimuli.json](stimuli.json) order with four consecutive
rows per family. The within-family order is singular/singular, plural/singular,
singular/plural, plural/plural, with the subject first. The donor switches only
the subject. Head and layer indices start at zero. `+` joins simultaneous
clamps to ordinary donor values. A `c` value is logit(“ is”) minus logit(“ are”)
in nats. The forecasts use donor-oriented changes. To obtain predicted c,
subtract the forecast from ordinary c on a singular recipient and add it on a
plural recipient. The recovery measure divides this oriented change by the
singular-minus-plural ordinary gap and averages both directions. Weak flips
lose on carry tests and remain in absolute error comparisons.

[families.csv](families.csv) has one row per family and template. Columns
starting with `donor_` report mean absolute distance to donor c. Columns with
`forecast_` report mean absolute prediction error over 15 pairs and four
recipient cells. The `conflict_` columns use only the two conflicting cells.
`abs_added_md2` measures absolute change from the top two to MD-2.
`abs_interaction` measures the absolute joint effect beyond the two measured
singletons. `error_extra` measures error in predicting this extra effect.
All these columns use nats. For the primary comparison average P and R within
each ID before resampling IDs. Do not mix in L.

## Independent numerical check

The main CPU float32 PyTorch runner reuses keys and values only at causally
earlier tokens. For the subject profile it replays the full suffix of layers.
At D the full-sequence torch comparison and layer-zero check differed by at
most 0.000366 nat. The [NumPy check](validate_numpy.py) reads the same weights
using the earlier study's separate reader and recomputes all tokens, with
no saved activations. It changes the output lookup to the single is/are pair.
The first two families in each group include both directions and both intervening
noun numbers. For D some selected sets were measured only on the designated
anchors, so only existing rows contribute to discrepancy counts.

| Group | Matched scores including ordinary | Max absolute discrepancy in nats, rounded up |
|---|---:|---:|
| D | 196 | 0.000297 |
| L | 296 | 0.000462 |
| P | 296 | 0.000562 |
| R | 296 | 0.000939 |

All 1,084 matched scores met the .005 tolerance. The check covers a sample.
The two implementations share the model, token inputs and author.

**Tests and issues.** The new six known-answer tests and all 45 existing
read-discovery and read-chain tests passed. Including `tests/test_read_intervention.py`
gave 86 passes, six opt-in 70M smoke checks skipped, and one failure at line
169. The exact tensor digest in the historical isotropic-direction test differed
on this installation. The same failure repeated in an isolated archive of
upstream `1b9f3eb`, with default CPU dispatch as well. The specific cause is
unresolved. The agreement runner does not use isotropic directions. No original
test, pin or research code changed. A missing import interrupted the first
post-analysis sensitivity export after the CSV was written. Recomputing the
table matched byte for byte before the summary was saved. No model run
was repeated for this correction.

## Full scientific replay

Collection used Windows 11, CPython 3.12.16, NumPy 2.3.5, torch 2.14.0+cpu,
safetensors 0.8.0 and tokenizers 0.23.2. Use the pinned
[Pythia-410M-deduped revision](https://huggingface.co/EleutherAI/pythia-410m-deduped/tree/c4fc8d586d62df497f1f9b69d66d3ca419992d3e)
and the two input hashes in [stimuli.py](stimuli.py). There is no BOS or padding.
Ordinary and intervened runs use deterministic CPU execution with four torch
threads. No executable model code or pickle is required. Set
`PYTHONDONTWRITEBYTECODE=1`, `PYTHONUTF8=1` and `OPENBLAS_NUM_THREADS=4`.
Keep the model files and an empty cache directory **outside** the replay checkout.

The runners reject dirty inputs and refuse to overwrite results. For a fresh
replication create an empty, separate directory with these paths from the
current tree, preserving relative paths and LF endings.

- `src/neural_decompiler/`
- `research/position-followup/model.py` and `research/position-followup/inputs.py`
- The Python and Markdown files in `research/agreement-transfer/`, excluding all
  generated JSON and CSV files.

Initialize Git and commit those sources in that separate directory. From
`research/agreement-transfer`, replace TOKENIZER, WEIGHTS and CACHE with absolute
paths. Commit **each generated stage** before starting the next. Check the gate
after behavior, keep any stop, and compare the selected sites before using the
study-specific lock. Generated timestamps and commit hashes will differ.

```sh
python -B stimuli.py TOKENIZER stimuli.json
git add stimuli.json
git commit -m "Pin token manifest"
python -B behavior.py WEIGHTS CACHE development.json
git add development.json
git commit -m "Record D gate"
python -B discover.py WEIGHTS CACHE discovery.json
git add discovery.json
git commit -m "Record D search"
python -B lock.py lock.json
git add lock.json
git commit -m "Freeze fitted parameters"
python -B ordinary.py WEIGHTS CACHE predictions.json
git add predictions.json
git commit -m "Seal forecasts before edits"
python -B collect.py WEIGHTS CACHE edits.json
git add edits.json
git commit -m "Record edits"
python -B analysis.py results.json
python -B validate_numpy.py WEIGHTS numpy-check.json
python -B audit.py families.csv sensitivity.json
python -B followup.py followup.json
python -B verify.py
```

A replay tests implementation agreement. These sentences have been used.
Any future confirmation needs independently held-out data.
