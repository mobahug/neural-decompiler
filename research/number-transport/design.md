# Which words deliver a number change to the final prediction?

Local prospective follow-up to [the position diagnostic](../controller-transfer/ending-note.md).
The earlier three-head edit recovered little when moved to the previous noun.
That leaves open a relay through other heads at that noun or other tokens.
This study covers **all incoming attention paths into the final position**.
It does not change any existing result or registered claim.

## Freeze before any new forward

Pinned deduplicated Pythia-410M checkpoint and scoring from
[agreement transfer](../agreement-transfer/network.py), no BOS, float32 CPU.
Use logit(" is") minus logit(" are"), in nats. The singular and plural members
of each pair differ at exactly the grammatical subject. Prespecify its identity.
For each recipient let s be +1 if the subject is singular, −1 otherwise.
The effect of edit E is d(E) = s × (c(recipient) − c(E)). Write F for the
same difference using the ordinary donor. Keep both directions, including
errors, and form shares by ratios of means. Shares can exceed 100% or be negative.

* Development uses the first rotation of 36 previously spent human triples in
  C1/C2 ending in "probably", 576 rows. Replay their previous ordinary scores.
* Evaluation uses 40 disjoint new triples (120 single-token nouns outside
  both earlier agreement vocabularies), three cyclic role rotations, all
  eight number patterns, four new frames and two endings, 7,680 rows.
  These are controlled synthetic strings. Some scenes are improbable.
  The subjects of N1/W1 are first, those of N2/W2 are second. B, C and
  the final token occupy matched positions within each frame pair.
  The two endings are "certainly" and "almost certainly". See
  [exact strings and pair checks](stimulus.py). No deletions or substitutions.
* Every frame must show mean F > 1, F positive on at least 75% of rows and
  correct verb preference on at least 60% of rows with mixed noun numbers
  (masks 1 to 6) for an unqualified agreement interpretation. Otherwise
  report the full result with the failed behavior gates. Do not select frames.

## Interventions and two directional predictions

At **every** layer the final token can receive information from earlier
positions only through their keys and values. With earlier positions taken
from ordinary runs, recompute the final position through every block.
Keep its embedding fixed and its query, self key/value, normalization,
softmax, parallel MLP and residual stream live. Interchange earlier keys
(after rotation) and values together from the donor for these groups:

| Bit | Group | Earlier positions |
|---|---|---|
| 1 | S | The changed subject alone |
| 2 | I | All tokens strictly between S and the final noun, including any intervening noun |
| 4 | P | Final noun, always a distractor |
| 8 | G | "almost" if present, otherwise empty |

Tokens before S coincide by causality. Enumerate all 16 subsets. Average the
incremental effect of each group over all 24 orders (exact Shapley values).
This partitions the last crossing into the final token. It cannot determine
the entire upstream path. Also report S alone, all except S, P alone and
the two-group interaction between S and the rest, plus raw nats.

1. Expect the **direct S share to exceed 50%** pooled with the lower 95%
   bound above 50%, and a majority point estimate in each of four frame
   pairs (N1, N2, W1, W2, both endings pooled within each).
2. Expect inserting "almost" to reduce the direct S share by **at least
   ten percentage points** pooled with the lower bound above zero.
   Report how much comes through G. Insertion changes the position as
   well as the available relay. This is a joint intervention.

Separately swap only keys and only values over the whole earlier prefix
and compute the symmetric two-factor split. Measure the first k layers of
incoming K/V swaps for k=0..24. Difference adjacent effects to locate
receiving layers. Because both directions are included with equal weight,
this averages the forward and reverse order for the normalized mean
contributions. These are descriptive, order-dependent allocations.

## A transferable read rule

Given two ordinary runs and the edit mask, predict d without executing
downstream blocks on any edited activation. This assumes a known subject
and donor, and tests **mechanistic fidelity**. It is not a parser or a
cheaper standalone substitute for Pythia.

1. In development measure the mean derivative of the ordinary contrast with
   respect to each head's mixed 64-vector at the last token. This incorporates
   downstream computation and freezes one direction per head.
2. For an edit, recompute each participating head's attention mixture once
   with the ordinary recipient query and self, selected earlier donor K/V
   and all other ordinary recipient K/V. No change propagates between layers.
   Dot the signed change (recipient minus local edit, times s) with the
   corresponding fixed direction.
3. Rank heads by mean signed projected change on full earlier K/V exchange
   on development, descending with flat index as tiebreaker. Retain the top
   12 of 384. Sum their projections and apply one scalar least-squares gain
   through zero fitted on all development rows and 16 arms below.
   Freeze 12 locations, 12 directions and that one gain.
4. Predict these 16 interventions with equal weight: S, I+G, P, their
   three complements, keys only, values only, each of four contiguous
   six-layer bands and its complement. All include all heads, so a sparse
   forecast has to account for the omitted heads. Endpoints are excluded.
   Save all test forecasts before measuring any edited test score.

Compare mean absolute error in nats against zero, a direct-only rule (F
if S is included, zero otherwise, fractionally weighted by K/V and layer
coverage), the development arm-and-slot median effect, the corresponding
ratio of means times test F, and ridge regression per arm on ordinary
contrasts, controller slot and recipient number pattern. Also compare
against ordinary attention mass times F and local projections using the
final logit gradient directly (12 and all heads) with their own fitted
gains. All ordinary scores, including F, are available to simpler baselines.
The all-head version of the downstream rule is a separate size comparison.

**Forecast success** requires at least 10% lower pooled MAE than the best
simple comparison, a positive lower bound for the improvement against the
best simple comparison chosen again within each bootstrap draw and lower
point MAE than the best simple comparison separately in each frame pair.
Failure on any part means no transferable accuracy win.

## Do those heads actually carry the change?

Physically swap the entire earlier K/V input only at the selected 12 heads
and run the live final token. Compare against 12 chosen by mean subject
attention, 12 by mean norm of local mixture change, 12 by the direct logit
score and 12 by largest mean effect of **individually intervening** on each
of the 384 heads in development. Stable descending ranks. Include the old
three sites for context. Measure the complement for the primary list to
check how much can bypass it. These are separate tests from prediction.

**Compact recovery** requires at least 80% pooled share, at least 65%
in each frame pair, mean absolute distance to F no larger than 25% of
mean |F|, and complement-alone share at most 20%. **Selector advantage**
additionally requires 10% lower MAE to F than the best equal-budget selection
and a positive lower bound versus the reselected best. Keep these decisions
separate. Raw differences matter since overshoot can inflate a share.

## Integrity and inference

Commit design, tokens and corresponding code before collection. Freeze
development artifacts before ordinary test forecasts, then freeze forecasts
before test edits. Retain raw per-row arrays. Use paired percentile 95%
intervals with 10,000 NumPy PCG64 draws (seed 20261222) resampling whole
test triples, matching frames, rotations, masks, directions and methods.
Only lexical variation within these templates is represented. These are
separate criteria, not a simultaneous significance claim.

Require finite values and maximum absolute error ≤ 0.005 nat on development
replay, clean, all-donor, opposite-direction complementary edits, Shapley
closure and a separate full-sequence NumPy calculation. The latter covers
the first eight number masks of the first triple in every frame, all source
subsets, K/V singles, four bands, selected heads and complement where
available. Verify recorded forecasts, selections and bootstrap summaries
from disk. Preserve failures and label any later analyses exploratory.
