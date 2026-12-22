# Is it the next position or a preposition?

This additional test follows inspection of [the position results](route-results.json).
The main Wikipedia construction puts a preposition after every subject. Most
of the doubly attested pairs do too. We have scanned word tags, candidate
counts and lexical overlap, without scoring the new inputs in either model.
No decision in the main study will change. This test concerns the distributed
mechanism and compares it with a linguistic alternative on fresh prefixes.

## Matched groups of four

Use the same lowercased Wikipedia release. Exclude all earlier natural
recipients and their generated or attested donors. Choose only regular
single-token NN/NNS subjects immediately after "the" with at least three
following words before the verb. Both models must be able to change exactly
the one subject token. Require ASCII letters, ≤34 words and ≤64 tokens.
Exclude each, both, all, either and neither immediately before "the".
Exclude coordination, modals and finite intervening verbs (CC, MD, VBD,
VBP, VBZ or explicit was/were). This reduces overt clashes with the donor.

* In the challenge, the subject is immediately followed by a word tagged
  VBN or VBG, then by a later preposition before the prediction token.
* In the control the subject is immediately followed by a preposition and
  there is no intervening verb.
* Use the old Wikipedia list of prepositions with tag IN. Require the
  participle and the relevant preposition each to be one whole token under
  both tokenizers. Use the first qualifying preposition. Keep a single
  example of each construction per stem and number. Require both numbers
  in both constructions. Prefer pairs matched on the words through the
  subject, then the gap in words from subject to verb, then the subject
  index, then the same preposition. Resolve ties by fixed hash ordering.
  Use only prefixes that are unique as either recipient or donor, ordered
  deterministically by stem. Keep every eligible stem.

## Decision

Use all heads and layers. Supply the correct subject and one-token donor
as before. Compare S+J to S plus the first qualifying preposition, beyond
J in the challenge. This position is supplied from corpus tags. Report
it separately and add it to the full earlier control set in the challenge.
Score all methods to the full number effect. Run the same 10,000 paired
bootstrap draws on whole stems across both constructions and numbers.
Require the earlier behavior, recovery, complement and ≥10% improvement
gates, including lower MAE for both numbers and a positive lower bound
against the best alternative, on each construction and each model for a
robust transfer finding. Report any difference between settings. A tie
with the first preposition in the control is by construction, so exclude
the identical procedure there. Control and challenge have different words
and remain observationally matched. A tag is not a guaranteed parse.

Verify the first two complete groups with full-sequence Transformers.
Check both tokenizers, empty and full swaps, and the same numerical
tolerance. Archive all contrasts. The matched check can challenge the
scope of the distributed result. It cannot validate an autonomous rule
or establish universality. No new parameter or fitted choice is allowed.
