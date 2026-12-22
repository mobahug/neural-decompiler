# Input clarification before any forward pass

The plan names 020's 79 scorable nouns correctly but attributes all token IDs to the screening manifest.
While building the loader on 2026-12-22, a lookup there failed for `stone`. The loader now follows
[008's pool construction](../../src/neural_decompiler/cue_suppression.py), using 60 entries from the
[screening manifest](../../screening/behavior-candidates/manifest-v1.json) and 20 from
[006's confirmation file](../../experiments/006-low-rank-cue-decompilation/confirmation-v1.json).
It orders the union by [020's exposed_noun_keys](../../experiments/020-readout-decompilation/confirmation-v1.json)
and excludes only the multi-token pair `peach`. No frame, word, outcome definition or threshold changed.
