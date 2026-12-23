# C005. A small set of subject-to-successor connections carries most of an isolated number effect in two English language models

## Metadata

| Field | Record |
|---|---|
| Current supported maturity | `CAUSAL_EVIDENCE` (Level 3) |
| Disposition | `ACTIVE` |
| Created and last reviewed | 2026-12-23 |
| Origin | Confirmatory tests of a hypothesis developed through earlier exploratory work |
| Related studies | [Natural transfer](../natural-transfer/README.md), [single-prefix interventions](../single-prefix/README.md), [unassisted test](../single-prefix/blind.md) |
| Synthesis | [Paper III](../paper-iii/paper.md) and [phase decision](../paper-iii/README.md) |

The experimental phase is closed. This claim remains open to contrary evidence. The review below was carried out by Codex from the project's records. Independent human review is outstanding. C004 concerns a different hypothesis and remains in [draft](drafts/C004-draft-2026-10-14.md).

## Hypothesis

In each of two pinned models, a set of 16 directed attention connections chosen on development examples carries most of the effect of changing a subject's number **through the immediately following token**, when that token is the only changed earlier source the final position can read. A program given just the original prefix can locate the subject and forecast this effect. Jointly allowing or blocking these connections during an actual noun change should produce the prespecified retention and suppression below.

## Scope

- [Pythia-410M deduplicated](https://huggingface.co/EleutherAI/pythia-410m-deduped/tree/c4fc8d586d62df497f1f9b69d66d3ca419992d3e) and [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium/tree/6dcaa7a952f72f9298047fd5137cd6e4f05f41da). Each has its own direction, ranking and mask. Both use a fitted gain of 1.5.
- The decisive test uses 320 eligible English Wikipedia contexts from the Linzen release before *is* or *are*. Each regular noun and its counterpart occupy one token in each vocabulary. There are 160 contexts per number and one per stem. None has *the* immediately before the subject. All contexts are new. Sixty stems are new to earlier evaluations. None occurred in fitting or tuning.
- Earlier tests supplied the subject position on a separate lexical reserve (353 contexts) and in connection tests for *has / have* and *includes / include* (256 each). These are separate supporting tests. The 320-context unassisted decision does not extend to those verbs.
- The test predicts the model's response, including cases where its preferred verb differs from the attested verb. It concerns a directed intervention within the intact model.

## Operational definitions

Let S denote the subject token, J the next model token and T the final prefix token. For the contrast c = logit(*is*) minus logit(*are*), an oriented effect is s times (ordinary c minus edited c), where s is +1 for an originally singular subject and -1 for a plural one. Score every row with the true sign. The isolated reference y gives T the changed keys and values from J alone, obtained from the real opposite-number token at S. T's own state is live. T still receives the ordinary keys and values from S.

One connection controls the change in S's key and value **only when J reads S**, in one layer and head. A closed gate restores the ordinary key and value on that connection. Each model has 384 such connections. Ranking uses eight midpoint derivatives along the path from all closed to all open on one recipient per fit stem. The top 16 are fixed across evaluation contexts. The [exact selections](../single-prefix/ranked.json) use zero-based layer and head indices.

The unassisted program searches eligible pieces by the signed pair effect of a learned input displacement, then applies the masks at its chosen position. Wrong locations stay in the loss. The causal check instead supplies S and the exact alternative embedding. Only this second test establishes the effect of intervention at the intended location.

## Predictions and decisions

The [connection protocol](../single-prefix/route-plan.md) and [unassisted protocol](../single-prefix/blind-plan.md) require the following **on each checkpoint**.

1. Locate S on at least 90% of the 320 prefixes. The mean signed reference must exceed 0.5 nat.
2. With only 16 connections open, mean signed retention must be 80% to 120% of the reference. Mean absolute error (MAE) divided by mean absolute reference must be at most 35% overall and 50% in each number.
3. With those 16 closed and the others open, mean absolute effect divided by mean absolute reference must be at most 35%. This intervention has a different denominator from signed retention.
4. Steps 2 and 3 must pass both for the unassisted forecast and for the real noun change at S. Use the connection-specific `circuit` decisions and final joint decision in E006. The generic pair and whole-response `passed` fields use different criteria.

A separate superiority test requires at least 10% lower MAE, a positive lower 95% bound on paired improvement in nats and lower MAE in both grammatical numbers. This additional claim failed across models. A failed retention, suppression or location criterion would invalidate the corresponding part of C005.


## Evidence

All evidence is available at [snapshot 44bfe59](https://github.com/mobahug/neural-decompiler/tree/44bfe59c961729afb6bda275c98f709cc16df5df/research). Revisions below identify protocols or committed results. For generated outputs the JSON `run.commit` identifies the source checkout used before collection. The corresponding `run.files` and `run.artifact` fields identify inputs and arrays where applicable. E001 fixes model and source revisions throughout.

| ID | Source and type | Artifact | Result | Revision |
|---|---|---|---|---|
| E001 | Inputs, methodological | [Models and data](../natural-transfer/sources.json), [design](../single-prefix/design.md), [splits](../single-prefix/inputs.json) | Pinned files, eligibility rules, 278 fit and 92 tuning stems. | `4137fee`, `9fc3867`, `eb01a12` |
| E002 | Connection test, methodological | [Plan](../single-prefix/route-plan.md), [ranks](../single-prefix/ranked.json), [forecasts](../single-prefix/masked.json) | Budget, controls and thresholds preceded reserve outcomes. Each set of 16 was fixed on fit data. | `47880e7`, `abd0fb0`, `4e1a85e` |
| E003 | Lexical reserve, supporting | [Masks](../single-prefix/ablation.json), [scores](../single-prefix/sparse.json), [native check](../single-prefix/directed.json) | At the supplied S, 353 prefixes gave real-change retention of 97.2% and 87.6%. Removal left 8.3% and 9.7%. | `0d7b1b1`, `7e31beb`, `7da0578` |
| E004 | Other verbs, supporting | [Plan](../single-prefix/verbs-plan.md), [scores](../single-prefix/verbs-score.json), [native check](../single-prefix/verbs-native.json) | All four supplied-position model and verb cells passed both connection tests. Real retention ranged from 89.3% to 97.8%. | `895b7a3`, `4ef4479`, `040e45a` |
| E005 | Final trial, methodological | [Plan](../single-prefix/blind-plan.md), [sample](../single-prefix/blind-data.json), [index](../single-prefix/blind-index.json), [forecasts](../single-prefix/blind-predictions.json) | 320 unique contexts and stems. Forecasts committed before model evaluation with replacement IDs. | `51fdf1b`, `32bd787`, `3be3f30` |
| E006 | Final trial, supporting | [Counterfactuals](../single-prefix/blind-judge.json), [scores](../single-prefix/blind-score.json), [ledger](../single-prefix/blind.csv) | Both checkpoints passed all joint requirements. Exact estimates and uncertainty appear below. | `aeab03e`, `25834ad`, `ff5567f` |
| E007 | Measurement, methodological | [Numerical controls](../single-prefix/blind-judge.json), [native hooks](../single-prefix/blind_native.py), [audit](../single-prefix/blind-native.json) | The largest native discrepancy was 0.000578 nat in 10 selected rows per model. The tolerance was 0.005 nat. | `aeab03e`, `2bfa508` |
| E008 | Ranking, contradicting superiority | [Matched controls](../single-prefix/blind-score.json), [budgets](../single-prefix/blind-budgets.csv) | Against attention times value-change norm, forecast error rose 8.5% in Pythia and fell 22.0% in GPT-2. | `25834ad`, `ff5567f` |
| E009 | Location, null comparison | [Search choices](../single-prefix/blind.csv), [paired comparisons](../single-prefix/blind-score.json) | Paired intervals for location accuracy differences between restricted and unrestricted search include zero. | `ff5567f`, `25834ad` |
| E010 | Whole response, contradicting a broader interpretation | [Earlier controls](../single-prefix/challenge.json), [final scores](../single-prefix/blind-score.json) | Letting all positions respond cut whole-response MAE by 18.3% and 58.7% at the same chosen position. | `4d2d56d`, `25834ad` |
| E011 | Boundary tests, contradicting broader recovery | [Natural transfer](../natural-transfer/README.md), [primary results](../single-prefix/score.json), [projection diagnostic](../single-prefix/projection-results.json) | The earlier one-head rule failed on natural language. The responsive rule missed substantial vector changes even where scalar forecasts were accurate. | `4dd5aa7`, `1eb57aa`, `bf33084` |
| E012 | Reproduction, methodological | [Instructions and versions](../single-prefix/reproduce.md), [verifier](../single-prefix/blind_verify.py), [independent rerun of final trial](../single-prefix/blind-receipt.json) | The final clean checkout matched all 329,200 stored array entries and the row ledger. Repeated observations add no cases. | `44bfe59`, `240edbb`, `9b988bd` |
| E013 | Channel controls, supporting | [Gates](../single-prefix/gates.py), [results](../single-prefix/blind-score.json) | Sending changed values alone from S to J gave 4.6% and 5.3% relative error. Keys alone gave 99.1% and 98.5%. | `44bfe59`, `25834ad` |

### Final trial estimates (E005 to E008)

Models are listed in Pythia, GPT-2 order throughout. Subject locations were correct on 310/320 and 314/320 rows. True mean isolated effects were 0.808 [0.755, 0.865] and 1.439 [1.340, 1.539] nats. Brackets give pointwise 95% intervals from 10,000 paired stem resamples.

| Intervention | Model | Retained, % | Relative MAE, % | Error by number, singular / plural, % | Left after removal, % |
|---|---|---:|---:|---:|---:|
| Unassisted | Pythia | 103.8 [101.0, 106.7] | 16.3 [14.3, 18.7] | 18.8 / 13.1 | 6.1 [5.2, 7.2] |
| Unassisted | GPT-2 | 85.8 [84.0, 87.6] | 16.9 [15.3, 18.4] | 17.5 / 16.0 | 11.0 [9.6, 12.8] |
| Real change | Pythia | 97.1 [95.4, 98.8] | 10.2 [9.0, 11.5] | 10.3 / 10.1 | 8.7 [7.7, 9.9] |
| Real change | GPT-2 | 87.1 [85.6, 88.5] | 14.1 [12.9, 15.4] | 14.4 / 13.8 | 11.1 [9.6, 12.8] |


## Evidence gates

### Level 0. Measurement validity

- [x] Quantities, objectives, thresholds and failure decisions were specified. E001, E002, E005.
- [x] Pinned tokenizers, token positions, sample identifiers and target contrasts are recorded or reconstructible from the source files. E001, E005, E012.
- [x] Unmodified, empty, all-open, all-closed and full-substitution checks agree with their intended references within tolerance. E006, E007.
- [x] Native full-sequence checks include incorrect subject choices. A discrepancy above 0.005 nat fails verification. E007, E012.
- [x] Runtime, dependencies, revisions, checksums and artifact locations are available. E001, E005, E007, E012.
- [x] Versioned commands reproduce the scores offline and document full recollection. E012.

### Level 1. Observation

- [x] Directly measure the isolated change in the logit contrast. E006.
- [x] Define the eligible population and count independent contexts separately from repeated analyses. E001, E005, E012.
- [x] Quantify variation with paired intervals and errors in each number. E006.
- [x] Measure related cases using held-out stems and two additional verb contrasts. E003, E004.
- [x] Distinguish exploratory selection on earlier contexts from the frozen final trial. E002, E005, E011.
- [x] Describe observed sizes and forecast errors separately from causal intervention outcomes. E005, E006.

### Level 2. Localization

- [x] Identify the directed read, the two positions and exact layer/head sets. E002.
- [x] Compare other budgets, first and last layers, random sets, attention rankings and alternative subject positions. E002, E008, E009.
- [x] Check direct S access, empty changes, independent implementations, role errors and an article cue. E005, E006, E007.
- [x] Repeat the localization using the frozen sets across reserved stems, other verbs and the fresh contexts. E003, E004, E006.
- [x] Use the ranking only for selection. Independent masked measurements supply the causal evidence. E002, E003, E006.

### Level 3. Causal evidence

- [x] Versioned predictions and interventions precede inspection of the relevant held-out measurements. E002, E004, E005, E006.
- [x] Jointly blocking the selected changes suppresses the isolated response to the prespecified level. E003, E004, E006.
- [x] Allowing only those changes meets the retention and error criteria at the true location and with forecast inputs. E003, E004, E006.
- [x] Matched budgets, random and layer controls, empty interventions, and channel controls are available. E002, E007, E008, E013.
- [x] Report magnitudes, residuals, stratified errors and pointwise paired uncertainty. E006, E008.
- [x] Compare attention strength, value magnitude, position search, direct access and wider propagation as alternatives. E006, E008, E009, E010, E013.

### Level 4. Falsification tested

- [x] Challenge position shortcuts and inspect failures on harder natural inputs. E005, E009, E011.
- [ ] A controlled test on meaning-preserving paraphrases and adversarial contexts that dissociate grammatical role from local morphology remains open. Removing one article cue leaves other cues available.
- [x] Discriminate changed keys from changed values and test simpler forecasts. E008, E010, E013.
- [x] Preserve failures and null comparisons, including the stronger Pythia baseline. E008, E009, E010, E011.
- [x] Restrict the conclusion to a group intervention on J's isolated effect. E006, E010, E011.

### Level 5. Generalized

- [x] Document transfer across contexts, two checkpoints with separate fits and two further readouts at supplied positions. E003, E004, E005, E006.
- [ ] Level 4 remains incomplete. The unassisted trial tested one English contrast in a selected corpus. No general maturity promotion follows from the narrower transfer results.

### Level 6. Algorithmic explanation

- [x] Specify an executable forecast, test consequences of novel interventions and quantify residual error. E002, E005, E006, E008.
- [ ] The procedure still relies on the checkpoint's attention, residual and feed-forward computations. A compact reconstruction of the wider behavior remains unestablished. Earlier gates remain open.


## Contradicting evidence and failed tests

The best matched simple ranking beats the unassisted selection in Pythia (E008). The two search methods are statistically unresolved for location (E009). For the full noun change, unrestricted propagation wins on both models (E010). Neither an earlier one-head account nor high-fidelity reconstruction of the hidden vectors survived the transfer tests (E011). These results rule out broader interpretations of a positive connection test.

## Competing explanations

- **Large attention-weighted displacements.** An ordinary attention weight times the norm of the generated value change is competitive. The selected set has a measured effect, but no unique discovery procedure follows from it (E008).
- **Changing attention weights alone.** The key-only intervention leaves nearly all of the prediction error. The value-only result favors changed content at this particular read. Queries and later layers remain responsive (E013).
- **A direct subject read.** Holding the direct S input at T fixed isolates J. Allowing other positions to respond improves full-change predictions, leaving room for parallel routes and interactions (E006, E010).
- **Local morphology or lexical cues.** Exclusion of adjacent *the* and testing held-out stems weaken particular shortcuts. Regular suffixes, other determiners and selection effects remain. A matched paraphrase test could separate these explanations (E003, E005).

## Relationship to prior work

[Finlayson et al.](https://arxiv.org/abs/2106.06087) used interventions to analyze agreement. [Marks et al.](https://arxiv.org/html/2403.19647v3) found agreement-related features at the subject and the start of its modifier. [Hanna et al.](https://arxiv.org/abs/2403.17806) studied integrated attribution and faithfulness in circuit discovery. [Paper III](../paper-iii/paper.md) relates these approaches to the present estimand.

## Potential novelty if confirmed

The contribution is the combination of single-prefix forecasts, a fixed directed budget and an actual-change test that keeps or removes the same connections in fresh contexts. No priority claim follows from the targeted literature review.

## Supported conclusion

Under the specified intervention, most of J's isolated number effect depends jointly on the selected connections in each checkpoint. The frozen procedure predicts that effect on the tested prefixes even when it must first locate the subject.

## Not supported

The results do not establish that each connection is necessary, that 16 is minimal, that the two models use the same heads, that ranking by integrated effects wins generally, or that this intervention explains the whole agreement decision.

## Limitations

The samples select regular one-token morphology, English contexts and particular verbs. Opposite forms are constructed. Related contexts may share lexical material. Intervals describe sampled stems conditional on fitted parameters and checkpoints. Masking defines an artificial computation. The study has no independent external replication.

## Status history

| Date | Previous maturity | New maturity | Previous disposition | New disposition | Reason | Evidence |
|---|---|---|---|---|---|---|
| 2026-12-23 | Unregistered | CAUSAL_EVIDENCE | Unregistered | ACTIVE | Initial registration at phase closure after a gate review. Both prespecified joint tests passed within the stated scope. Broader claims were excluded. | E001 to E013 |
