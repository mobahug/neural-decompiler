# How to inspect and rerun the experiment

[Study report](README.md) · [Protocol](design.md) · [Added controls](extensions.md) ·
[Sparse connections](route-plan.md) · [Run notes](notes.md)

## What was independently rerun

We recollected the study from pinned files, in isolated temporary
checkouts for the three groups below. On this machine all array values,
types and shapes matched exactly, every array archive matched byte for
byte, and all listed table hashes matched. The summaries were checked
numerically. The jobs used different run times and temporary Git objects.

| Replay | Stages | Matched array entries | Matched table files |
|---|---:|---:|---:|
| [Primary and reserve](replay-receipt.json) | 13 | 14,615,076 | 4 |
| [Verbs, location and projection](extra-receipt.json) | 12 | 325,980 | 6 |
| [Unassisted trial](blind-receipt.json) | 4 | 329,200 | 1 |

The [direct search](minimal.md) was repeated in memory against the saved
inputs. Its 1,358,760 array entries also matched exactly. These are
reproducibility checks on the same samples. The separate native checks
use a different implementation on selected rows. All 26 tests in this
study passed. Neither repeated runs nor repeated measurements are
additional independent examples.

## Read the results without a model

From `research/single-prefix`, run the following in a checkout or extracted
bundle. Keep the directory layout and LF line endings. Python 3.12 and
NumPy 2.3.5 suffice. Neither a model nor an internet connection is needed.

```sh
python -B verify.py
python -B export.py
python -B audit_tables.py
python -B extra_verify.py
python -B extra_export.py
python -B search_verify.py
python -B budgets.py
python -B blind_verify.py
```

[Verification](verify.py) checks file hashes, data partitions, numerical
controls, the optimality of the learned subject selectors, direction and
coefficient calculations, the tuning grid for each original method, mask
construction, agreement with native Transformers, and every reported
comparison in the two decision files. The extra whole-model tuning choice
is checked against the stored error curve. The full replay below rebuilds
that curve and the original gradient estimates. The local-only option
`--local` checks private inputs and saved hidden changes. Use `--history`
in the original Git checkout to check that each stage's inputs were in
its recorded commit and that its outputs were absent. Archives contain
the receipts and source files without the historical Git objects.

[Export](export.py) creates the tables or checks their bytes if present.
The separate [table audit](audit_tables.py) reads rounded values, expands
cluster multiplicities to rows and recomputes paired intervals and switch
counts. Neither audit discards a row with an unfavorable model response.

The [additional verifier](extra_verify.py) checks the three follow-up
experiments, the first 3,166 evaluation prefixes and the expanded control sets.
[Additional tables](extra_export.py) cover the two new verbs, localization
on difficult sentences and the projection diagnostic. [Search verification](search_verify.py)
checks each saved decision with a separate per-row implementation, repeats
the paired inference and writes or verifies [search.csv](search.csv).
The search covers 1,690 previously evaluated prefixes and adds no new rows
to the count of distinct sentences. The [unassisted trial verifier](blind_verify.py)
checks the 320 later contexts, the two independent searches, controlled
noun changes, native Transformers calculations and the [trial ledger](blind.csv).
All four verifiers accept `--history`. All except search accept `--local`.

[The original budgets](budgets.csv) and [the final trial](blind-budgets.csv)
put both interventions on the same scale for plotting.
[The calculation](budgets.py) divides the mean **absolute** isolated successor effect under
each mask by its mean absolute size under a real noun change with all
connections available. Its whiskers use 10,000 paired stem resamples and
are pointwise 95% intervals. The planned keep test instead uses the ratio
of **signed** means. Individual masks need not add to 100%, and a subset
can have a stronger effect than the complete set.
In the final table `actual` uses a real noun change at the annotated
position and `blind` uses the estimated shift at the inferred position.
Both divide by the same measured effect in each model.

### Reading the evidence

* [Observations](observations.csv) contains one row per model and prefix.
  Row and token indices start at zero. The public sentence, cluster and
  stem keys are hashed. Only the local cache has the original token IDs.
  The subject index is specific to the tokenizer. The `pick_` columns
  give positions, including mistakes. A raw sign of +1 means the selected
  piece was interpreted as singular. The true number is in `number`.
* The original contrast `c` is logit(*is*) minus logit(*are*). An effect
  column records true sign × (c − edited contrast), in nats. The raw
  method uses its own sign to make its intervention. The table then uses
  the true sign to judge it. This prevents a wrong noun from changing
  the scoring convention. `pair` uses real K/V from the two positions,
  `full` uses a full input change and `successor` uses J alone. Each
  alternative noun is constructed by changing one regular token.
* Prefixes `given_` and `raw_` denote the supplied position and inferred
  position tests. In these columns `whole_p` and `whole_f` propagate the
  continuous input change everywhere with separate tuning gains. The
  score-only methods include the target name between condition and method.
  All other physical interventions use the same predicted contrast for
  both judging targets. The original arrays store absolute contrasts.
* [Comparisons](comparisons.csv) contains each method, target and control
  set. Advantage is control MAE minus method MAE. Lower and upper are the
  endpoints of the paired 95% interval in nats. Reduction, recovery, error
  fractions and agreement are ratios. For J the combined test has its own
  column. [All metrics](score.json) includes individual controls, vector
  results, per-number comparisons and switch counts.
* [Connections](connections.csv) lists every layer and head, zero-based,
  in the learned order. Rank starts at one. [Reserve](reserve.csv)
  gives the masked results, separating predicted interventions from
  actual paired causal tests. [Sparse metrics](sparse.json) contains
  the complete budget sweep. The random comparison averages **losses**
  over the eight masks for each row.
* `judge.npz` stores target energy, predicted energy, inner product and
  squared error by row, method, weighting, layer and position. The hidden
  vectors in the local cache are large and unnecessary for the offline
  calculations. Each array can be loaded with `allow_pickle=False`.

## Run the one-prefix calculation

For the small version start with the [quick start](QUICKSTART.md). It
needs only one checkpoint and one tokenizer. [Trace](trace_edges.py)
also exposes the individual predictions with selected connections
enabled or disabled. The steps below cover the full comparison software.

Use the directory layout `PROJECT/outputs/neural-decompiler` for the
repository and `PROJECT/work/natural` for public sources. The two Pythia
files sit directly under `PROJECT/work`. The [source list](../natural-transfer/sources.json)
and [Pythia configuration](../natural-transfer/hf-pin.json) pin the exact
public files. Consult the [previous data notes](../natural-transfer/reproduce.md)
for corpus provenance. The bundle omits weights, datasets and natural text.

The primary environment used Python 3.12.16 on Windows, PyTorch 2.14.0+cpu,
NumPy 2.3.5, tokenizers 0.23.2, safetensors 0.8.0 and pytest 8.4.2.
Install these in an isolated environment. The independent checks use a
separate installation of Transformers 4.57.6 and tokenizers 0.22.2 with
the same PyTorch, safetensors and NumPy. Both models run in float32 on
CPU with four compute threads and one interop thread, without padding,
dropout or a beginning-of-sequence token.

```sh
python -B ../natural-transfer/sources.py --download
python -B one.py --model pythia --prefix "the pilot near the cars"
python -B one.py --model gpt2 --prefix "the pilot near the cars"
```

The download helper verifies existing files and retrieves only missing
files. For a single prediction only the selected tokenizer and weights
are needed externally. The CLI uses the saved parameters in `lock.npz`.
An optional `--position` supplies the subject's zero-based token index.
Use a prefix just before *is* or *are*, with a regular subject token
followed by at least two tokens. The suffix rule is specific to this
domain. The CLI runs all comparison arms and prints the three main
contrasts. It does not construct an opposite noun or a second sentence.

## Recollect every result

```sh
python -B replay.py --reference-python /absolute/path/to/reference/python --keep-signals
python -B extra_replay.py --reference-python /absolute/path/to/reference/python
python -B blind_replay.py --reference-python /absolute/path/to/reference/python
```

Use `--reference-packages` for a directory containing separate reference packages
instead of another interpreter. An optional `--receipt path.json` writes
a new record after all checks pass. Use a new filename. The script creates
an isolated temporary Git repository under `PROJECT/work`, copies only
pinned sources and the required earlier evidence, rebuilds every split,
runs the models and removes its temporary files on exit. Allow several
gigabytes of scratch space. It checks each new archive against the old
one array by array, then verifies all summary decisions, Git inputs and
CSV digests. Exact reproduction is intended for the same software and
hardware. Small floating-point differences on another platform require
inspection. The first script handles the original 13 stages. The
second repeats the 12 follow-up stages using the archived primary
forecasts, measurements and fit parameters. The third repeats the four
unassisted stages in a new directory. It only needs the original fitted
parameters, model files and source data. All three require Git, which
they use only in the temporary directory.

The optional `--keep-signals` on the first command copies the two verified
value caches to `PROJECT/work/single-prefix` for the second command. Each
is approximately 745 MB. Existing caches must match their recorded hashes.
Omit this flag if the caches already exist or if only running the primary
study. Everything else in each temporary directory is discarded.

To run the unit and integration tests in the original workspace, first
build the local caches if they are absent. These commands reuse the
existing public indices and compare fingerprints.

```sh
python -B ../natural-transfer/corpus.py
python -B ../natural-transfer/twins.py
python -B ../natural-transfer/challenge.py
python -B inputs.py
python -B reserve.py
python -B verbs.py
python -B difficult.py
python -B blind_data.py
python -B -m pytest -q -p no:cacheprovider
python -B search_verify.py --recompute
```

The last command reruns both directions at every candidate using the
cached original tokens and verifies each array element against the saved
result. It does not refit a selector. The public tables and the
counterfactual outcomes are used only outside the model computation.
The tests require the local token caches. A complete run also needs
the archived model results from the full bundle.

### How the calculations are separated

1. [Fit](fit.py) and [tune](tune.py) use previous Wikipedia pairs with
   disjoint subject vocabularies. [Lock](lock.py) exports only model
   parameters and fitted controls.
2. [Forecast](forecast.py) first opens original tokens only, then also
   a table of position integers. The prediction code [one.py](one.py)
   has no counterfactual routine. Each pass guards against accidental
   reads of the scoring IDs and index. These guards enforce the script's
   data contract and cannot provide security isolation.
3. [Judge](judge.py) opens replacement token IDs after the forecasts are
   saved and committed. It measures real exchanges, checks the earlier
   treebank results and compares the hidden vectors. [Native](native.py)
   implements the controlled changes with full sequences and Transformers
   hooks. [Score](score.py) and [resampling](resample.py) use arrays only.
4. [Rank](rank_edges.py) learns the incoming connections on fit.
   [Predict](edge_predict.py) uses the frozen masks on separate stems.
   [Ablate](edge_judge.py) uses real alternative forms only after those
   forecasts are sealed. The independent [directed check](edge_native.py)
   runs different full sequences for the subject, successor and final
   token. [Sparse scoring](edge_score.py) separates necessity, sufficiency
   and comparative error.
5. [Verb predictions](verb_forecast.py) use the saved parameters with
   different output rows. [Verb judging](verb_judge.py) also checks the
   original 16 connections under real changes. [Location](locate.py)
   saves both signs for the three possible positions before its [judging
   step](locate_judge.py). [Projection](projection.py) explicitly uses
   true changes, so it is only a diagnostic.
6. [Shrink](shrink.py) extracts the reader and shift from the lock.
   [Search](search.py) uses the [direct rule](rule.py) on each eligible
   token. [Scoring](search_score.py) checks agreement with the larger
   calculation before assessing the candidate strategies. The existing
   files can be rechecked with `python -B shrink.py`,
   `python -B challenge_controls.py`, `python -B challenge_controls.py --verbs`
   and `python -B strata.py`. Collection scripts intentionally refuse to
   overwrite archived results. Use the replay commands above.
7. [Blind forecasts](blind_forecast.py) use the ordinary tokens,
   applying the two-position and unrestricted searches separately.
   The reader scores for the comparison strategies are computed later
   in each batch. [Judging](blind_judge.py) uses the true position and
   opposite noun, [scoring](blind_score.py) includes every error and the
   [independent audit](blind_native.py) checks the selected locations as
   well as the supplied ones.
