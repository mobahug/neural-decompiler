# Does the read-discovery procedure transfer to verb agreement?

**Stage 1 • fixed before any new forward, 2026-12-22.** Codex, local study based on
`4d57887`. The user requested the transfer and baseline test in the
[previous decision](../position-followup/decision.md). This is separate from the closed
numbered experiments, their claim registry and manuscripts. No human expert review.

## Task

Use the same pinned Pythia-410M-deduped as 103–106. Replace count-cued noun selection with
prediction of **is** vs **are** after a subject separated from the verb by another noun.
The score c is logit(“ is”) minus logit(“ are”), in nats. The four forms in each cell are
the full 2 × 2 cross of singular/plural subject and singular/plural intervening noun.
An intervention changes only the subject between donor and recipient. Each plain prompt
is also scored individually against the grammatical preference. A tie counts as an error.

| Group | Prefix before verb | Families | Use |
|---|---|---:|---|
| D | The S near the N | 36 | Development only |
| L | The S near the N | 60 | Vocabulary transfer control |
| P | The S next to the N | 60 | Longer prepositional phrase |
| R | The S that the N saw | 60 | Object relative clause |

P and R are the primary transfer test, with equal weight. Both have six tokens including
the initial article, subject at index 1 and target at 5. R changes the syntax and the role of
the target token. L, P and R share the same 60 noun pairs. Never treat these as 180
independent families. No development noun, in either role or inflection, is in those 60.
Half the subjects are people, half are physical objects or animals. N always names a person,
so the relative clause has a plausible subject. Both noun forms must each be a single token.
Freeze by tokenizer checks only, no BOS. No replacement based on model performance.

This is a test of preference between two continuations, not next-token accuracy across the
whole vocabulary. The subject is always the first noun. A positive result could reflect
positional strategies. The design is inspired by the controlled agreement tests in
[Linzen et al. (2016)](https://aclanthology.org/Q16-1037/) and
[Marvin & Linzen (2018)](https://aclanthology.org/D18-1151/). The stimuli are new to this
study. We make no claim about absence from pretraining.

## Development behavior gate

D has 144 prompts, 72 with subject and nearer noun in conflict. Require ≥ 60% correct
on the conflicts overall, ≥ 50% in each conflict direction, ≥ 75% of the 72 subject
flips reducing c, and median c(singular) − c(plural) ≥ 1 nat. If this fails, keep every
result and stop this candidate before any L/P/R forward. Report separately the original
MD-2 gate (≥ 30 of 36 designated anchor flips with Δc ≤ −1). If just MD-2 fails,
leave it failed. Other predeclared competitors can still be tested if the task gate passes.

Each D family contributes one anchor for MD-2. Use the original SHA split of stable family
IDs into D1 and D2. Alternate N number within that ordering, starting singular within each
half, giving nine anchors per N number per half. The complementary forms remain available
to all methods for the separate predictive comparison. The unmodified thresholds and
decisions in the project's `read_chain.py` govern MD-2. Keep any stop. The new
interaction predictor is an extension and will be scored separately.

## Boundaries for the comparison

Only a passing D gate permits discovery. Freeze all algorithms and budgets before
discovery. Lock chosen sites, fitted coefficients, comparisons and gates before any
test forward. Where prediction is conditional on a pair of ordinary, unedited runs,
give all methods equal access to them, commit individual predictions before any
test intervention, and label the result accordingly. For the primary prediction
comparison, use all P and R edits (including weak and incorrect rows), both directions,
a shared panel, mean absolute error in logit units, and resample whole lexical families
after within-family averaging. A win requires ≥ 20% lower error than the strongest
budget-matched baseline, a paired 95% interval excluding zero benefit, and positive gain
on conflict recipients. Include a floor on effect size and test behavior per template.
No tuning on L/P/R outcomes or rebranding a negative primary decision.
