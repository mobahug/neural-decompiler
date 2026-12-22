# Change grammatical number using a single prefix

This program takes one sentence up to the verb. It estimates the change
in the model's preference between two verb forms if the subject's number
were reversed. No second sentence or dictionary of replacement nouns
is needed at inference. The learned arrays for both models occupy 20,340
bytes compressed. They work with the original transformer weights.

## Run

Extract the bundle under a writable `PROJECT/outputs/` directory, keeping
`neural-decompiler/research/` intact. Start in
`PROJECT/outputs/neural-decompiler/research/single-prefix`. Use a Python
3.12 environment. The study used NumPy 2.3.5, PyTorch 2.14.0 on CPU,
tokenizers 0.23.2 and safetensors 0.8.0. No GPU or corpus is required.

```sh
python -m pip install numpy torch tokenizers safetensors
python -B setup_model.py --model pythia --download
python -B rule.py --model pythia --prefix "the pilot near the cars"
```

[Setup](setup_model.py) fetches only the requested tokenizer and weights
to `PROJECT/work`, matching the pinned SHA-256 digests in
[sources.json](../natural-transfer/sources.json). Omit `--download` for
a local check. The checkpoint files are large and excluded from this
bundle. For GPT-2 Medium use `--model gpt2` in both commands.

## Read the output

The program should select *pilot* at token index 1. In Pythia the original
log odds of *is* over *are* are about +1.15 nats. Updating the subject,
its neighbor *near* and the final token gives −3.37. Allowing all tokens
to respond gives −3.55. A negative value favors *are*. The estimates
may differ from a real noun replacement. This example illustrates how
to read the output and is separate from the evaluation.

* `--verb have` reads *has / have*. `--verb include` reads *includes /
  include*. The default `be` reads *is / are*.
* `--method strongest` tries up to three candidates suggested by a
  learned selector. It takes the largest change oriented by each
  candidate's apparent number. This is the exploratory default.
  `--method reader` uses the original top choice alone.
  `--method combined` adds the reader score to each of the three effects.
  `--method all` tests every eligible token without using the selector
  scores or computing gradients.
* `--position 1` supplies the subject's zero-based **model token** index
  and skips the selection step. `candidates` lists the positions actually
  tried. `two_positions` and `whole` use the same selected position.

## Limits

Use 3–64 tokens ending immediately before the verb. The subject must be a
single alphabetic token with at least two tokens after it. Use regular
English nouns with singular forms that do not end in *s* and plural forms
ending in *s*. The rule can select an irrelevant word. The two checkpoints
have separate fitted directions and selectors. The rule tests a particular
agreement mechanism and cannot reproduce the model's entire hidden state.
All model calculations are local and use the original nonlinear blocks.

## Inspect the 16 connections

```sh
python -B trace_edges.py --model pythia --prefix "the pilot near the cars"
python -B trace_edges.py --model pythia --method all --prefix "our pilot near the cars"
```

[Trace](trace_edges.py) runs the same one-prefix forecast and shows how
changes get from *pilot* to *near*. At the last token it lets only the
change at *near* affect the verb. Under `successor_only_signed_nats`,
positive numbers indicate a shift towards the opposite verb number.
`open` permits all 384 subject-to-neighbor connections. `keep_16` permits
only the 16 selected in training. `remove_16` permits the other 368.
`closed` should be nearly zero. `values` and `keys` let only the indicated
component change at that connection across all heads. The reported layer
and head indices start at zero. Use `--budget` to try 1, 4, 8, 16, 32 or
64 [ranked connections](connections.csv).

The second command uses the unassisted procedure tested on 320 new
contexts. It should find *pilot* without reader scores. Pythia predicts
a shift of about 0.88 nat through *near*, 0.85 with the selected 16 and
0.17 with those connections disabled.

This trace uses the estimated shift. A single example can differ from the
study averages, which also include a separate test using actual noun changes.
