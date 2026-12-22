# Do two-token attention and a scalar number edit survive real prose and a second model?

Prospective local study following [number transport](../number-transport/README.md).
The natural corpora, eligibility counts and token IDs were examined **before**
this design lock. No new model forward or natural score was observed. This
plan, the source hashes and input index precede all collection. The previous
findings are unchanged. Keep all results even if the transfer fails.

## Three questions

1. **Can the original code be used as is?** Run the old
   [compact.from_prefix](../number-transport/compact.py) on all original
   prefixes using each model's actual L10.H1 row. Count errors and abstentions
   against all rows. It expects exactly three nouns immediately after "the",
   guesses plural from final s, and needs two earlier tokens for its edit.
2. **Does the attention rule locate real subjects?** Supply all annotated
   common-noun candidates and compare the role rule with simple alternatives.
   This diagnostic uses extra information and cannot validate the original
   surface parser. Also score the models' ordinary next-verb decisions.
3. **Does one scalar reproduce a causal effect?** Supply the true subject
   position and number to every same-information method. Predict the change
   to one head using only the ordinary recipient. Compare the resulting
   downstream response with an actual whole-head K/V interchange. Separate
   paired-value controls may use donor activations. Test the literal rule,
   the fixed site with new parameters and a model-local head selection.

## Data

[Constructor](corpus.py) · [Source fingerprints](sources.json) · [Index](index.json)

* English Web Treebank (EWT) and GUM, Universal Dependencies release 2.17,
  all three splits. No model or parameter is trained on any part of either
  corpus. Use the exact text through the character before the space preceding
  a standalone present "is" or "are". Require exact reconstruction and
  token alignment, one attached preceding common-noun subject with consistent
  number and POS, no coordinated subject and at most 64 tokens in both
  tokenizers. Retain the 2,292 eligible unique prefixes (1,204 EWT, 1,088
  GUM). Report each and pooled UD. In 1,668 cases the subject is itself
  the prediction token. Retain them in surface, behavior and role counts.
* The Linzen, Dupoux and Goldberg Wikipedia release. Use orig_sentence only.
  These data are lowercased and segmented, with automatic syntactic labels.
  Use alphabetic definite article + common noun + preposition cases with
  another common noun before the verb. Require regular one-token singular
  and plural realizations in both tokenizers. Eliminate coordination and
  intervening verbs. Within each subject stem and presence/absence of an
  opposite-number intervening common noun, take one naturally occurring
  singular and one naturally occurring plural prefix by fixed hash order.
  Keep all 553 pairs (1,106 rows, 415 stems, 578 rows with conflict). The
  sentences within each such pair are separate natural observations.
  This is a balanced challenge, not a population frequency estimate.
* Deduplicate prefixes within and across sources. The role and behavior
  inputs are originals. For causal comparisons only, construct a separate
  opposite-number donor by adding or removing s at the subject. Require
  exactly one token difference and at least two subsequent prefix tokens
  under both tokenizers. For UD, additionally require a compatible determiner
  or possessive, conservative regular morphology and no numeric, clausal
  or conjoined subject modifier. This gives 163 UD test rows and all 1,106
  Wikipedia rows. Some donors may be implausible or clash with other words.
  Score **only the original as recipient**. The model never reads the true
  verb before predicting. No model-performance or confidence filter.
* Archive row fingerprints and statistics rather than republishing natural
  text. The local token cache stays outside Git. Separate observations may
  overlap with pretraining. Nothing here establishes unseen pretraining data.

## Settings and calibration

No BOS, no padding, CPU float32, no dropout. The contrast is logit(" is")
minus logit(" are"). Pythia-410M deduplicated and GPT-2 Medium both have
24 blocks, 16 heads per block and head width 64. Use each tokenizer and
native architecture. Report these four settings, with zero-based sites:

| Setting | Head | Direction and gain |
|---|---|---|
| Pythia | L10.H1 | Old unit gradient direction and 3.0749638658 |
| GPT-2 literal | L10.H1 | Identical Pythia vector, sign and scale |
| GPT-2 refit | L10.H1 | Re-estimate only on the synthetic development set |
| GPT-2 local | Highest synthetic projected response | Re-estimate on the same development set |

The literal test is intentionally demanding. Equal dimensions do not imply
a shared coordinate basis. The latter two settings test transfer of the
**procedure**. Use only old human C1/C2 development sentences. Pythia has
576. Restrict GPT-2 to the 27 of 36 triples (432 rows) for which all number
changes stay single-token and positions are unchanged. No optimization on
natural prefixes or evaluation of multiple test-selected heads.

For each head take the mean development derivative of the final contrast
with respect to its mixed output at the final token. Rank by the mean signed
local change for replacing earlier K/V (ordinary query and self) projected
onto that mean derivative, descending with flat index as tiebreaker. This
repeats the old head ranking. Check the original Pythia top head, direction,
score and fitted gain against the earlier receipts. Save a literal copy of
the original parameters for Pythia and GPT-2 literal. Freeze GPT-2 choices
and every comparison coefficient before ordinary natural runs.

## Rules and comparisons

**Behavior and location.** Score ordinary verb preference against the recorded
verb. Report accuracy and balanced accuracy alongside the majority baseline.
Use common nouns tagged NN/NNS before the verb, using the last subtoken of
each. At the final query rank candidates by attention to that position plus
the following position (including self when available, zero extension beyond
the prefix). This explicit missing-successor convention is diagnostic only.
Compare first, last, noun-only, successor-only, preceding plus noun and summed
noun attention across all heads. Tie to the first. Report role accuracy on
the nontrivial subset with at least two candidates, including the subset with
a conflicting noun, and verb choice from the selected noun's POS number.
Flag reliable localization only at ≥90% role accuracy and lower paired
95% bound above zero versus the best comparator on each corpus (UD and
Wikipedia). Report an additional restriction to cases with the true subject
at least two tokens before the query, as well as errors from strict parsing.

**Physical reference.** Score changes as d = s × (c_original − c_edited),
where s is +1 for an originally singular subject and −1 for plural. F is the
corresponding ordinary donor contrast change. For H, the reference at one
head, take every earlier K/V for that head from the donor, with recipient
query and self, recompute attention, and run all remaining computation live.
All other earlier edges stay ordinary. Check whether H is substantial before
interpreting fractions. Report signed mean H, share of mean F, absolute
magnitude and ordinary behavior. When mean H ≤0 or mean |H| <0.5 nat
flag a weak/inverted site and avoid interpreting recovery percentages.

**One-sentence edit.** Let a and b be the specified head's attention on the
annotated subject and successor. Add −s × gain × (a+b) × u to the mixed
64-vector, where u is the normalized development gradient. Use the downstream
network to obtain the score. Compare zero, constant, noun-only and successor-
only amplitudes, two separately learned coefficients, and summed attention
with either a direct logit or mean number direction. For these directions
use the centered final-LayerNorm-gain-weighted unembedding contrast projected
through the output weights, or the ordinary difference of mixed head means
between singular and plural subjects, normalized. Fit each scalar or pair
through zero to −s times the corresponding projection of the two-position
donor value change on synthetic development. All methods use the same head.
Also run the sum with the role rule's chosen candidate and its annotated
number (no change for an ineligible guess), and the unchanged parser where
available. Neither assisted choice enters the primary supplied-subject test.

**Paired comparison.** Let q = a ΔV_subject + b ΔV_successor, using donor
minus recipient. Physically add u (u · q). Compare the two equal-rank logit
and mean directions without gains. Include all 64 coordinates and the
orthogonal residual for context. Measure subject alone, successor alone and
both together as true K/V swaps inside the head. Separately test these same
source positions at all layers and heads entering the final token, with the
final query, self K/V, residual, normalization and MLP live. Full-prefix
exchange must recover the donor. Do not equate any head's effect with the
model's whole response.

## Decisions frozen before collection

For each setting, evaluate Wikipedia as the large balanced causal test and
the smaller pooled UD subset as a distinct check. Never transfer one label
to the other corpus. Retain all 1,269 original recipient rows.

* Interpret as agreement transfer only if original balanced accuracy on the
  causal subset is ≥70%, mean F >1 nat and F positive in ≥75% of rows.
* For either the one-sentence sum or paired projection to recover a
  substantial head effect require a passing behavior gate, mean H >0,
  mean |H| ≥0.5, relative MAE (MAE to H divided by mean |H|) ≤25%, ≤35%
  separately in each number, and pooled mean recovery of 80–120%.
* Score comparative advantage separately. Require at least 10% lower MAE
  to H than the best specified competitor, lower error in each grammatical
  number and positive paired 95% lower bound for the difference in nats.
  For the sum report both the simplest set (zero, constant, noun, successor)
  and all seven controls. Use the stricter set for a win. For the paired edit
  the two competitors are equal-rank directions. A claim of generalization
  **and** advantage requires both criteria in both corpora. Distinguish the
  literal and adapted GPT-2 tests. A weak site cannot count as success.
* Use percentile 95% intervals from 10,000 paired PCG64 draws, seed 20261223.
  Resample whole documents for UD and whole subject lemmas for Wikipedia.
  Weight rows equally by taking ratios of sums, reselect the best competitor
  in each draw. These intervals address variation in the samples conditional
  on fixed training and models. No family-wide significance claim.
* Lock ordinary predictions, candidate choices and proposed one-sentence and
  paired changes before live edits. Require finite values and ≤0.005 nat
  disagreement on ordinary, zero, all-prefix and independent checks. Verify
  all edit arms on the first two eligible rows per number per source with
  a separate Transformers full-sequence implementation. Also check the first
  two non-paired examples per number per UD source for plain logits. Preserve
  and explain any engineering incident. Do not tune against failures.
