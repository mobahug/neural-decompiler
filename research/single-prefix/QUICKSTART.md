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
