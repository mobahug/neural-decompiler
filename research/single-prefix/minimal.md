# Which word should receive the shift?

[Run the program](QUICKSTART.md) · [Rule](rule.py) · [Trace](trace_edges.py) ·
[Study](README.md) · [Follow-up](follow-up.md) · [Plan](minimal-plan.md)

**A learned shortlist reduced the number of intervention trials. It did
not show a reliable accuracy advantage over testing every eligible token.**
In 3,342 of 3,380 model–prefix cases the two procedures chose the same
word. The exhaustive method needs no fitted subject scores or gradients.
Both still use the same fitted number direction and the actual model.

## The calculation

Let the prefix end at token T. Cache one ordinary forward pass, including
the keys and values at every layer. For each eligible candidate S, let J
be S+1. Both precede T. Let the sign be −1 if S ends in *s* and +1
otherwise. The direction D is the equal-stem average of plural minus
singular input embeddings on the fit split, fixed separately per model.

```text
original = logit(singular verb) − logit(plural verb)
for S in candidates:
    x = original input states at S, S+1, T
    x[0] += sign(S) × 1.5 × D
    for each transformer layer in order:
        q, k, v = projections at these three positions
        keys, values = copies of ordinary keys and values at this layer
        replace entries for S, S+1, T by k, v
        z = causal attention from q to these keys and values
        x = native residual, projection, normalization and MLP update(x, z)
    edited[S] = final verb logit difference at T
    effect[S] = sign(S) × (original − edited[S])
choose S with the greatest effect
```

The two-position prediction is `edited[S]` at the selected S. The whole
prediction applies the same input shift at that position and runs every
position normally. There is no lookup of a replacement word. The rule
depends on the trained model for attention, nonlinearities and output.

The small [parameters](small.npz) are two 1,024-component directions and
two 770-component reader vectors. [Metadata](small.json) holds the gains
and readout token IDs. The reader scores use the last query's ordinary
attention to S and J in all heads, derivative along D and an indicator
that the immediately preceding piece is *the*. The reader selects up to
three candidates. The exhaustive method discards the scores and tries
all alphabetic pieces with two following tokens. This includes pieces
that could never be the grammatical subject.

## Where the shortlist helps

This analysis reuses 1,690 previously evaluated natural prefixes. It is
exploratory. Each cell gives the percentage of correct subject positions
and mean absolute error in nats on the two-position response. Each
selection rule sees the original prefix. Scoring uses the independently
annotated position and the true noun replacement.

| Sample | Model | Original reader | Three by reader, largest effect | All, largest effect | All, symmetric effect | Three by derivative, largest effect |
|---|---|---:|---:|---:|---:|---:|
| Difficult, 407 | Pythia | 83.3 / .545 | 95.1 / .325 | 95.6 / .316 | 95.1 / .318 | 89.7 / .459 |
| Difficult, 407 | GPT-2 | 81.6 / .650 | 95.1 / .299 | 95.3 / .299 | 95.3 / .298 | 71.7 / 1.291 |
| Stress, 771 | Pythia | 85.1 / .531 | 94.2 / .344 | 94.3 / .346 | 94.2 / .347 | 88.5 / .507 |
| Stress, 771 | GPT-2 | 82.7 / .620 | 95.6 / .323 | 95.1 / .329 | 94.7 / .329 | 73.4 / 1.169 |
| has / have, 256 | Pythia | 93.4 / .383 | 97.3 / .316 | 97.3 / .316 | 97.3 / .305 | 91.0 / .449 |
| has / have, 256 | GPT-2 | 93.8 / .396 | 98.0 / .254 | 98.0 / .254 | 98.0 / .254 | 67.6 / 1.539 |
| includes / include, 256 | Pythia | 94.5 / .284 | 97.3 / .243 | 96.9 / .244 | 97.3 / .238 | 90.6 / .344 |
| includes / include, 256 | GPT-2 | 93.0 / .303 | 96.9 / .217 | 97.3 / .222 | 97.3 / .222 | 67.2 / 1.153 |

All eight paired 95% stem bootstrap intervals comparing the learned
shortlist to exhaustive one-way search included zero for both subject
accuracy and error. The two procedures agreed on every *has / have*
example. This is limited evidence about small differences. It does
not establish equivalence. Symmetric selection compares opposite shifts
at each candidate and still reports the forward prediction at its winner.
The derivative shortlist used the top three ordinary directional
sensitivities. It performed particularly poorly in GPT-2.

Across both models, the exhaustive one-way method needs 21,941 candidate
trials. The learned shortlist requires 9,952 distinct trials and one
gradient per prefix. That saves 54.6% of the trials. We have no controlled
timing comparison. The fastest choice may depend on hardware, batching and
sentence length. The diagnostic actually ran both signs at all positions
to score every strategy with identical underlying estimates.

## Agreement with the larger implementation

For the 407 difficult cases we checked all three shortlisted positions
in both directions. The largest discrepancy was 0.000597 nat in Pythia
and 0.000039 nat or less in GPT-2. On the other samples we checked the
original reader's first choice. The largest difference was 0.001034 nat,
below the 0.005 tolerance. The small runner also checks that the open
two-position trace agrees with the direct calculation. The trace uses
the [ranked connections](connections.csv) and targets the token after
the subject in isolation.

[All choices](search.csv) · [Results and paired intervals](search-results.json) ·
[Candidate arrays](searched.npz) · [Independent ranking check](search_verify.py) ·
[Reproduction](reproduce.md)

We repeated all forward and reverse trials with
`python -B search_verify.py --history --recompute`. All 1,358,760
array entries matched exactly, including padded entries, candidate
features, contrasts and choices. These counts describe the replay
and are separate from the sample size.
