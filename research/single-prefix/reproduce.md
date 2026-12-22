# How to inspect and rerun the experiment

[Study report](README.md) · [Protocol](design.md) · [Added controls](extensions.md) ·
[Sparse connections](route-plan.md) · [Run notes](notes.md)

## Read the results without a model

From `research/single-prefix`, run the following in a checkout or extracted
bundle. Keep the directory layout and LF line endings. Python 3.12 and
NumPy 2.3.5 suffice. Neither a model nor an internet connection is needed.

```sh
python -B verify.py
python -B export.py
python -B audit_tables.py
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
python -B replay.py --reference-python /absolute/path/to/reference/python
```

Use `--reference-packages` for a directory of separate reference packages
instead of another interpreter. An optional `--receipt path.json` writes
a new record after all checks pass. Use a new filename. The script creates
an isolated temporary Git repository under `PROJECT/work`, copies only
pinned sources and the required earlier evidence, rebuilds every split,
runs the models and removes its temporary files on exit. Allow several
gigabytes of scratch space. It checks each new archive against the old
one array by array, then verifies all summary decisions, Git inputs and
CSV digests. Exact reproduction is intended for the same software and
hardware. Small floating-point differences on another platform require
inspection.

To run the unit and integration tests in the original workspace, first
build the local caches if they are absent. These commands reuse the
existing public indices and compare fingerprints.

```sh
python -B ../natural-transfer/corpus.py
python -B ../natural-transfer/twins.py
python -B ../natural-transfer/challenge.py
python -B inputs.py
python -B reserve.py
python -B -m pytest -q -p no:cacheprovider
```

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
