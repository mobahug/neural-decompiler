# Two checks after observing ordinary predictions

The original location comparisons have finished. The intervention run has
printed progress counts but no effects or test errors. These checks are
secondary and cannot change the primary decisions.

## Does self attention explain the location misses?

The last noun is the prediction token in 1,056 of 1,106 Wikipedia examples.
Rerun the location comparison using only candidate nouns that have **two
subsequent tokens under both tokenizers**. Require the true subject to be
among them and at least two such candidates. The rows and choices available
are identical for both models. Also report the case in which the subject
itself has one token in each model. Ties go to the first. For each corpus
separately retain the same metrics, comparators and paired bootstrap as
before. This is a more favorable, selected problem. Never count dropped
rows as successes. Compare to the old location rule on these same rows.

## What if both sides occur in real text?

We scanned the Wikipedia input for attested pairs after seeing the role
results. A preliminary token-only scan found 256 candidate pairs in 98
stems. This sample differs in syntax and length from the primary test.
There is lexical overlap, so it is a sensitivity check on the donor choice.
Do not pool with the earlier results or claim an independent corpus.

Take original lowercased Wikipedia prefixes through the token preceding
"is" and "are", with the same subject position and the same words up to
the verb **except** for final s on that noun. Require NN and NNS respectively,
an alphabetic ASCII subject with a stem of at least three letters that does
not end in s, 2 or more words after the subject, and at most 35 words.
Exclude both primary recipients and their constructed counterparts. Key
by subject position, stem and remaining words, use the first source example
of each number. Require alphabetic ASCII words, the same other noun tags
and positions, and no intervening verb, conjunction or modal in either.
Require alignment of all noun endpoints to both tokenizers with ≤64 tokens,
exactly the one token change in the subject, two subsequent tokens, and
identical boundaries of both variants. Each variant is a recipient. Keep
the other as its actual donor. No performance filters. Cluster the two
directions and all other rows with the same subject stem together.

Apply the frozen sites, parameters, controls, bootstrap and thresholds
unchanged. Commit forecasts before running interventions. Check donor
symmetry, zero and full exchanges on all rows, and separately reproduce
all arms in Transformers for the first four complete pairs. These
additional natural sentences are from the same automatically analyzed
release. Attestation does not guarantee a correct parse, natural semantics,
or a continuation that differs only in the verb.
