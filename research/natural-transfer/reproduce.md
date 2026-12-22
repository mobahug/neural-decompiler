# Evidence and reproduction

[Report](README.md) · [Main protocol](design.md) · [Data sensitivity](sensitivity-plan.md) ·
[Position comparisons](route-plan.md) · [Grammar challenge](challenge-plan.md) ·
[Run notes](run-notes.md)

## Read the evidence without running a model

Keep the directory structure and LF line endings. In a checkout or extracted
bundle, work from `research/natural-transfer`. Python 3.12 and NumPy 2.3.5
suffice for these commands. None downloads files or loads checkpoints.

```sh
python -B verify.py
python -B export.py
python -B audit_ledger.py
python -B switches.py
python -B inspect_row.py main 9
python -B inspect_row.py twins 0
python -B inspect_row.py challenge 0
```

The verifier checks hashes for the declared inputs and arrays, the original
synthetic replay, head ranking, fitted parameters, proposed vectors, role
choices, full and empty swaps, independent samples, decisions and uncertainty
intervals. The old parser's saved abstentions and positions are inputs to this
offline check. Its text-dependent choices can be recomputed with `--local`.
Use `--history` in the original repository to check the exact files in each
of 17 input commits and that the outputs did not exist in those commits.
An exported archive has no Git history. The export script compares both CSVs
byte for byte when they already exist. The last digits of floating-point
results can depend on the numerical libraries and CPU. The standalone
[ledger audit](audit_ledger.py) imports no analysis code. It reads the
rounded CSVs, recomputes headline effects, and independently resamples
the row totals to cross-check all 32 comparisons and both interval scales.
The optional switch counts are a later descriptive readout. They are
recomputed by the separate `switches.py` command.

The compact bundle includes the earlier input files needed here and
context from the preceding study. Other historical links in that study
refer to the full repository. The local Git history is the provenance
record for this collection. The archive is a snapshot.

### What the files contain

* [comparisons.csv](comparisons.csv) has one line per sample, model, method
  and comparison set. The one-head rows use Pythia L10.H1 or GPT-2 L17.H11.
  `sum` targets one-head effect H. `pair` targets full effect F. Their sample
  sizes and targets differ. Positive `improvement_pct` means reduced MAE.
  The original decisions use the paired difference in nats. The percent
  intervals are additional displays from the same paired draws and reselect
  the winner and recompute the ratio each time. `advantage_pass` covers the
  comparison only. A passing recovery check is also required for transfer.
* [observations.csv](observations.csv) has one row per natural prefix. All
  IDs for words, sources and clusters are hashes. Only the local cache
  contains token sequences. Blank cells mean unavailable. The row ID, noun
  indices, head and layer indices and token positions are zero-based. The
  parser token is −1 on abstention. `pick_*` columns index the candidate
  list. `subject` is the index of the governing noun. `c` is the ordinary
  contrast in nats. `F` is the full signed change. `d_whole` is H, and
  other `d_*` columns are changes caused by each intervention at the same
  head. `all_*` indicates exchanges at all layers and heads. `all_pair`
  is the subject with the following token. `all_rest` is the complement.
* The `main` sample contains 3,398 originals. Of these, 1,269 have a one-token
  opposite-number donor under both models. `twins` contains 512 additional
  originals, each an attested donor for its partner. `challenge` contains
  292 fresh examples in 73 groups of four. The latter covers only the
  position tests. Avoid pooling across samples. `two_or_more_partners`
  selects the main fair comparison of alternative second positions.
* All NPZ files contain finite numeric arrays loadable with
  `numpy.load(path, allow_pickle=False)`. The primary [input index](index.json)
  gives IDs, grammatical number, candidate positions and eligibility.
  [Forecasts](forecast.json) store ordinary scores and attention on all
  rows. Donor and edit arrays take the ordered subsequence where `paired`
  is true. [Measurements](measured.json) describe the column order, including
  all single-head arms and the first all-layer interventions. The `twins-`
  files follow the same convention. The [position sweep](routes.json)
  stores the fixed arms, then one contrast for each partner starting with
  the immediate successor. Use the first column of `*_choices` for the
  valid count. Remaining cells are zero padding. Model inputs are unpadded.

## Sources and local text inspection

The primary English sources are the [English Web Treebank](https://universaldependencies.org/treebanks/en_ewt/index.html)
and [GUM](https://universaldependencies.org/treebanks/en_gum/index.html), pinned
to UD release 2.17. We use annotated subject relations and noun tags. The
additional source is the [Linzen, Dupoux and Goldberg Wikipedia release](https://github.com/TalLinzen/rnn_agreement)
described in [their 2016 paper](https://aclanthology.org/Q16-1037/).
The original sentence column already has lowercasing and segmentation.
We use its ordinary words without substituting the vocabulary-reduced
sentence column. Follow each source's terms for redistribution.

* [Pythia-410M deduplicated](https://huggingface.co/EleutherAI/pythia-410m-deduped)
  at `c4fc8d586d62df497f1f9b69d66d3ca419992d3e`. Contrast IDs 310 and 403.
* [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium)
  at `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`. Contrast IDs 318 and 389.

The [source manifest](sources.json) and [reference config pin](hf-pin.json)
give the exact URLs and SHA-256 digests. The download helper reads only
these sources, skips matching files and stops on a mismatch. A host may
change access or retire an old download. The study does not bundle third-party
weights, training corpora, natural sentences or the private token caches.

For a fresh workspace, put the repository or extracted bundle at
`PROJECT/outputs/neural-decompiler`. Inputs belong at `PROJECT/work/natural`
with the two shared Pythia files one directory above. From
`research/natural-transfer`, install the primary dependencies in a dedicated
environment. The original run used Python 3.12.16 on Windows, CPU only.

```sh
python -m pip install numpy==2.3.5 tokenizers==0.23.2 safetensors==0.8.0
python -B sources.py --download --inputs-only
python -B corpus.py
python -B twins.py
python -B challenge.py
python -B inspect_row.py challenge 0 --text
```

The text option decodes only on the local machine. On challenge row 0 the
first line is the original and the second is a constructed donor. On
`twins` rows both are attested. All three builders compare their output
to the fixed input indices if present, including the token-cache digest.
Drop `--inputs-only` to include the weights (roughly 2.4 GB combined).
With all inputs present, `python -B sources.py` checks without downloading.

## Reproduce the model runs

We ran [the complete replay](replay.py) in a new local Git repository
from the implementation at `8e704d7`. All 17 stage summaries matched.
The 12 numerical archives contained 9,580,385 entries in total and
matched byte for byte, as did both CSV files. The [replay record](replay-receipt.json)
lists counts and digest checks. This repeated collection used the same
machine and software. The separate Transformers checks test implementation
agreement on a smaller sample. The later verb-switch summary was also
checked from the CSV using independent arithmetic.

Use PyTorch 2.14.0+cpu, four compute threads, one interop thread, float32,
no dropout, no BOS and batches grouped by exact sequence length. The
independent reference environment used the same PyTorch, NumPy and
safetensors versions with Transformers 4.57.6 and tokenizers 0.22.2.
Keep the reference packages separate from the primary tokenizer installation.
For example, with the CPU wheels installed in both environments, add
`transformers==4.57.6 tokenizers==0.22.2` to the reference environment.
The primary tests used pytest 8.4.2.

```sh
python -B sources.py --download
python -B -m pytest -q -p no:cacheprovider
python -B verify.py --local
python -B replay.py natural-replay --reference-python /absolute/path/to/reference/python
```

Use a new sibling folder name for every complete replay. This creates a local
Git repository beside the study, copies the source code, input indices and
earlier development evidence, rebuilds the three datasets and runs each
stage under its clean-input guard. Reference packages installed into a
separate target directory can instead be selected with `--reference-packages`.
The original worktree is unchanged. The last step checks equality of every
numeric array, reconstructed summaries, Git freezes and the CSV digests.
This is a strict reproduction check for the same software and hardware.
On a different numerical platform, inspect deviations explicitly. The
independent implementation tolerance for scientific checks is 0.005 nat.

### Stage ordering and checks

| Stage | Script | Key evidence |
|---|---|---|
| Synthetic calibration | [develop.py](develop.py) | [Development lock](development.json) |
| Plain prompts and predictions | [forecast.py](forecast.py) | [Proposals](forecast.json) |
| Role and behavior | [score.py](score.py) | [Ordinary results](ordinary.json) |
| Intervention | [measure.py](measure.py) | [All replay errors](measured.json) |
| Full-sequence audit | [reference.py](reference.py) | [Independent sample](reference.json) |
| Main decisions | [inference.py](inference.py) | [Results](results.json) |
| Attested pairs | [twins_run.py](twins_run.py) | [Verification](twins-reference.json) and [results](sensitivity.json) |
| Alternative positions | [routes.py](routes.py) | [Verification](route-reference.json) and [results](route-results.json) |
| Matched grammar | [challenge_run.py](challenge_run.py) | [Verification](challenge-reference.json) and [results](challenge-results.json) |

The independent implementation runs the entire sequence through the native
Transformers attention modules. It replaces keys and values before positional
rotation and restores earlier mixed outputs before projection, preserving
ordinary earlier states. The faster primary reader recomputes only the last
token with cached prefix states. The independent audit injects the saved
scalar proposals, checks ordinary attention and paired value changes, and
reconstructs the K/V swaps separately.

The main audit covered every edit on the first two paired examples per
number per source, plus plain scores on the first two unpaired examples
per number per UD source. Additional checks covered four complete attested
pairs and two complete groups in the grammar challenge. The largest
full-sequence contrast discrepancy across the independent checks was
0.000638 nat or less. Repeating the original all-layer conditions in the
larger position sweep differed by at most 0.001364 nat. The analysis
reconstructs every table from saved arrays using NumPy and checks finite
values and cluster-level intervals. The independent sample validates the
implementation on those rows. The complete same-engine replay addresses
repeatability.
