# How subject number reaches the next token

*Forecasting a local effect on English verb agreement from a single prefix*

**Neural Decompiler project** · Technical report III · 23 December 2026

### Abstract

When a subject changes from singular to plural, how does information about that change reach a language model's verb prediction? We isolate one route through the token immediately after the subject. Given only the original prefix, our procedure searches for the subject, perturbs its input embedding along a learned number direction and predicts the effect transmitted through that next token. We then test the predicted route with actual noun substitutions.

On 320 fresh English Wikipedia prefixes, the procedure found the annotated subject in 310 cases with Pythia-410M deduplicated and 314 with GPT-2 Medium. Keeping 16 of 384 directed connections per model gave relative mean absolute forecast errors of 16.3% and 16.9%. With the true subject and its replacement, those sets retained 97.1% and 87.1% of the mean isolated effect. Blocking them left 8.7% and 11.1% of its mean absolute size. A simpler selection rule forecast this effect more accurately in Pythia. Allowing all tokens to respond predicted the full substitution better in both models. The evidence supports a compact account of one step in agreement. The rest of the computation still depends on the original transformer.

![Three positions in a prefix. A gate changes what the token near reads from pilot. The final token cars receives changed inputs only from near.](figures/route.svg)

*Figure 1. In the illustrative prefix “our pilot near the cars”, the subject S is pilot, its successor J is near and the final token T is cars. We measure how J changes the model's preference between is and are. The direct input from S to T stays at its original value.*

<!-- page 2 -->

## 1. From noun choice to agreement

A model can choose the right verb even when our explanation of its computation is wrong. In *our pilot near the cars*, the plural noun sits next to the missing verb. Three words separate the singular subject from the verb. If the subject becomes plural, how much does the model change its preference? How much of that response depends on what the token *near* learned by attending to *pilot*?

### A worked example

The [forecast on this prefix](example.json) picks *pilot* in both models. Pythia's log odds of *is* versus *are* start at +1.08. Allowing changes from *pilot* and *near* at the final position takes them to -3.21. Allowing only the change from *near* reduces the original log odds by 0.88 nat, leaving *is* ahead. GPT-2 starts at +0.56. Its predicted reduction through *near* alone is 1.84 nats, enough to flip the preference. This constructed example illustrates why we measure magnitudes as well as choices. It contributes no scored rows.

### Why test this route?

The project's starting task was noun selection after a number cue. In a [follow-up on that task](../position-followup/README.md), two heads interacted even when a proposed downstream receiver was held fixed. This weakened a simple account of the effect passing through a single receiver. We moved to subject-verb agreement and asked whether a recovered rule could beat simpler predictors across changes of grammar and word order.

The early answers constrained the current experiment. On [controlled agreement](../agreement-transfer/README.md), greedy search outperformed the proposed three-head search on every held-out noun pair averaged over two patterns. Across [5,184 three-noun prefixes](../controller-transfer/README.md), a rule located the intended noun 97.3% of the time, yet its error in predicting preference strength was 69% higher than a direct readout.

On [1,536 matched prefixes](../number-transport/README.md), a scalar edit reproduced 99.3% of one head's mean exchange effect. That head accounted for 36.2% of the whole subject-number effect. The rule subsequently [failed on natural English](../natural-transfer/README.md), even with annotated subject locations. Exchanging inputs from both the subject and the next token across layers worked better. That observation motivated a forecast from one prefix without access to the opposite noun.

### Prior work and contribution

Linzen et al. [1] studied sensitivity to syntactic dependencies. Finlayson et al. [2] used causal mediation to examine agreement across structures. Marks et al. [3, Appendix C.1] identified subject-number features and, one position later, features responsive to the onset of a relative clause. They reported related circuits for prepositional phrases. Ferrando and Costa-jussà [4] compared English and Spanish agreement in Gemma. Yao et al. [5] traced changes in the heads involved in agreement during training.

We ask whether we can predict the effect of this particular next-token route before evaluating the opposite noun, then test the proposed connections by allowing and blocking them. Our contribution is the combination of these tests. The literature review was targeted, and we make no priority claim.

<!-- page 3 -->

## 2. Models, samples and information access

We study Pythia-410M deduplicated [8] and GPT-2 Medium [9], each with 24 layers and 16 attention heads per layer. The procedure is common to both checkpoints. Each uses its own tokenizer, direction, fitted parameters and selected connections. We never transplant weights or head indices between models.

### Natural English prefixes

We use lowercased prefixes of attested Wikipedia sentences from the Linzen et al. release [1, 10]. The prefix stops before the target verb. The primary contrast is *is* versus *are*. The construction requires an eligible regular common noun with an article or possessive, at most 32 alphabetic words and at least two words after the subject. It excludes intervening coordination and specified finite verbs. Both subject forms must be single tokens in both vocabularies, with exactly one token changing. These filters allow the subject and its successor to precede the final prediction position.

We reserve previous paired data for fitting (1,152 rows, 278 stems) and tuning (314 rows, 92 other stems). These include controlled examples. No evaluation stem occurs in either split. We use both original and constructed forms to screen duplicate contexts. The original prefix is attested. Its opposite-number edit need not have occurred naturally.

| Evaluation set | Prefixes | Sampling unit | Purpose |
|---|---:|---|---|
| Balanced | 960 | 480 stems | First test on fresh contexts |
| Stress | 771 | 635 stems | Earlier noun or atypical successor |
| EWT and GUM | 163 | 120 documents | Previously inspected treebanks [11] |
| Lexical reserve | 353 | 231 stems | Directed masks at a supplied subject |
| Two other verbs | 512 | 228 and 236 stems | Transfer to new verb contrasts |
| Difficult contexts | 407 | 348 stems | Alternative location strategies |
| Final trial | 320 | 320 stems | Frozen end-to-end test |

*Table 1. The single-prefix study covers 3,486 distinct evaluation prefixes. Some stems recur across sets. The search comparison on 1,690 earlier prefixes adds no new observations. The precursor experiments in Section 1 have separate samples.*

### The final trial

We removed contexts with *the* directly before the subject, an explicit cue for the earlier reader. We selected 160 singular and 160 plural contexts, one per stem, favoring previously unseen stems and difficult cases before deterministic hash ordering. Of these, 248 contain several common nouns and 147 meet the stress criteria. Only 60 stems were new to all earlier evaluations. This design tests new contexts under a deliberate sampling restriction.

<!-- page 4 -->

## 3. Forecasting a number change

Let c be the logit for the singular verb minus the logit for the plural verb, equal to their log probability ratio. For a contrast c' after an intervention, define its effect y = s(c - c') in nats. The sign s is +1 for an originally singular subject and -1 for a plural one. Positive y means a shift toward the opposite number. We score every row with the annotated number, including wrong guesses and original model errors.

### Three different reference interventions

Each reference uses the actual opposite noun at the annotated subject S. The successor J is the next model token after S, which may be part of a word. The final prefix token T is where the model predicts the verb. For restricted reads, T updates its query, attention, self contribution and feed-forward computation at every layer. All unspecified earlier inputs to T come from the original prefix.

| Target | Which earlier inputs can change at T? |
|---|---|
| Successor | Only the keys and values of J. The direct read of S stays fixed. |
| Pair | The keys and values of both S and J. |
| Whole | Every position responds normally to the noun substitution. |

*Table 2. Each target is a separate forward computation. Nonlinear updates at T prevent interpreting the effects as additive components.*

### Predicting from one prefix

On the fitting partition, we average plural-minus-singular input embeddings over distinct token pairs within each stem, then average the 278 stem differences equally. Call this 1,024-dimensional direction D. We select the gain by minimum mean absolute error on 92 other stems, breaking ties toward the smaller gain. The grid contains 0, 0.5, 0.75, 1, 1.25, 1.5, 2 and 3. Both models selected 1.5 for the responsive pair forecast and the unrestricted whole forecast. Inference uses no opposite token, donor state, noun list, verb label or position annotation.

```text
Cache the original forward pass and contrast c.
For each alphabetic token i with at least two later tokens:
    Set r to -1 if the piece ends in s, otherwise +1.
    Add 1.5 times r times D to the input at i.
    Update only i, i+1 and T. Call the resulting contrast p[i].
    Score this candidate by r times (c - p[i]).
Choose the highest score, resolving ties by the earliest position.
At that position forecast the masked successor effects.
```

The pair search recomputes attention at the three live positions. It retains the original keys and values elsewhere. An unrestricted search uses the same candidates but propagates each shift through every position. Both searches cost one intervention per candidate. A small mask limits the changed connections while the native transformer still supplies the computation.

<!-- page 5 -->

## 4. Testing directed connections

### The intervention

For each layer and head, a gate g affects a single read. When J attends to S, replace the original key K with K + g(K' - K) and apply the same interpolation to the value V. The primed quantities come from S after the input change. At zero, J receives the original input on this connection. At one, it receives the changed input. S evolves normally. J has a live query, self attention, residual stream and feed-forward layers. At T only J's change is available for the successor test. No attention head is removed globally.

We rank the 384 gates separately for each model. For the first saved recipient of each fitting stem, we use the learned shift at S and differentiate the signed successor effect with respect to each gate. We average derivatives at eight midpoints along the diagonal from all gates closed to all open, then average the signed scores across stems. This adapts integrated gradients [6] to a directed read. As in work on circuit faithfulness [7], direct interventions determine how well the selected set performs.

The [connection protocol](../single-prefix/route-plan.md) fixes 16 as the primary budget. We first open only those 16 gates and then close only those 16. We repeat the two interventions using the actual noun change at the true position. Only this last measurement tests whether the intended connections causally mediate the defined effect. An inaccurate forecast can target a different word.

The final layer supplies a structural negative control. T reads J's input to that layer before the layer writes a new output at J. A change arriving at J in that layer therefore has no later opportunity to reach T. The nominal budget includes these 16 inactive possibilities. Opening only that layer left less than 0.01% of the absolute real-change effect in both models.

### Prespecified decisions

For reference effects y, predictions with 16 open f, and effects after removing those 16 d, we calculate three ratios across examples.

| Measure | Formula | Required result |
|---|---|---|
| Signed retention | mean(f) / mean(y) | 80% to 120% |
| Relative MAE | mean(abs(f - y)) / mean(abs(y)) | At most 35% overall and 50% per number |
| Remaining effect | mean(abs(d)) / mean(abs(y)) | At most 35% |

*Table 3. MAE means mean absolute error. The two masks are separate interventions. Retention may exceed 100% and need not complement the remaining effect.*

The mean reference must exceed 0.5 nat. The [final protocol](../single-prefix/blind-plan.md) also requires at least 90% exact subject locations and all three criteria for both the forecast and the actual change in each model. We use 10,000 paired stem resamples with replacement and pointwise 95% percentile intervals. The decision thresholds apply to point estimates. Intervals condition on the fitted models and do not adjust for multiple comparisons.

<!-- page 6 -->

## 5. The unassisted trial

We committed forecasts before judging the 320 contexts with the annotated locations and opposite nouns. All rows enter every forecast error, including the 10 incorrect Pythia locations and six GPT-2 errors. The model itself favored the attested verb on 305 Pythia and 310 GPT-2 prefixes before any intervention.

### Finding the subject

The earlier reader fits a regularized conditional logit model to subject positions. Its 770 features include final-token attention to each candidate and its neighbor across heads and layers, sensitivity to the learned direction and an indicator for preceding *the*. The exhaustive pair search uses only the signed responses in Section 3.

| Model | Learned reader | Best of three | Pair search | Full search |
|---|---:|---:|---:|---:|
| Pythia | 293 | 311 | 310 | 312 |
| GPT-2 | 273 | 312 | 314 | 315 |

*Table 4. Correct locations out of 320. Best of three uses the largest oriented pair response among the reader's three leading choices. The two exhaustive searches use no learned reader.*

Pair search improved accuracy over the reader by 5.3 percentage points [2.5, 8.4] in Pythia and 12.8 [9.1, 16.6] in GPT-2. The two exhaustive searches chose the same location in 318 and 316 cases, respectively. Their paired accuracy differences had intervals spanning zero. This evidence does not distinguish their location accuracy.

### Predicting and testing the successor effect

The true mean signed effect was 0.808 nat [0.755, 0.865] in Pythia and 1.439 nats [1.340, 1.539] in GPT-2. Both models cleared the joint criteria. With the true position supplied but the same learned direction, relative error was 14.8% and 16.5%. The supplied-position results help separate the cost of locating the subject from the cost of estimating the change.

| Input | Model | Retained, % | Relative MAE, % | Left, % |
|---|---|---:|---:|---:|
| Forecast | Pythia | 103.8 [101.0, 106.7] | 16.3 [14.3, 18.7] | 6.1 [5.2, 7.2] |
| Forecast | GPT-2 | 85.8 [84.0, 87.6] | 16.9 [15.3, 18.4] | 11.0 [9.6, 12.8] |
| Real change | Pythia | 97.1 [95.4, 98.8] | 10.2 [9.0, 11.5] | 8.7 [7.7, 9.9] |
| Real change | GPT-2 | 87.1 [85.6, 88.5] | 14.1 [12.9, 15.4] | 11.1 [9.6, 12.8] |

*Table 5. Signed retention and relative error use the 16 selected connections. The final column measures absolute effect with those same connections disabled. Brackets show paired 95% intervals.*

Unassisted relative errors for singular and plural subjects were 18.8% and 13.1% in Pythia, and 17.5% and 16.0% in GPT-2. The corresponding real-change errors were 10.3% and 10.1%, and 14.4% and 13.8%. An accurate signed average alone could conceal offsetting errors. The per-row absolute errors also satisfy the planned bounds.

<!-- page 7 -->

## 6. What travels through the successor?

### The effect is distributed across several connections

The highest-ranked connection alone yielded 71.8% relative error in Pythia and 95.8% in GPT-2 under real noun changes. Keeping progressively larger sets recovered more of the effect. The budget of 16 was chosen before these measurements. Smaller sets were never exhaustively searched, so we cannot infer a minimum circuit size.

![Real noun changes. With more ranked connections open, absolute effect rises in both models. Closing the same connections instead reduces the effect.](figures/budgets.svg)

*Figure 2. Mean absolute effects under real noun changes, divided by the unmasked mean absolute effect at J. Whiskers give pointwise 95% stem intervals. Both series use absolute values here. Table 5 uses signed means for retention, accounting for the 87.0% versus 87.1% GPT-2 values at 16.*

### Keys and values have different roles

A key affects how much attention a source receives. A value supplies content for the weighted sum. We kept the original S keys at the J read and allowed the changed S values through all 384 connections. Relative error was 4.6% in Pythia and 5.3% in GPT-2. Reversing the test by changing only the keys gave 99.1% and 98.5% error. The content of the changed values is sufficient for a close approximation on this read. J can still change its own query and subsequent attention.

### How large is this effect in context?

| Model | Successor only | Subject and successor | Whole substitution |
|---|---:|---:|---:|
| Pythia | 0.808 / 19 | 3.872 / 266 | 4.047 / 271 |
| GPT-2 | 1.439 / 47 | 4.821 / 270 | 5.317 / 281 |

*Table 6. Each cell gives the mean signed effect in nats and the number of verb preference flips out of 320. This descriptive comparison was calculated after the trial. A flip requires opposite signs of the original and intervened logit contrasts.*

The isolated intervention flipped the verb on comparatively few rows. A large percentage of J's effect can coexist with a much smaller absolute change than the full substitution. These contrasts cannot identify a percentage of the total computation explained.

<!-- page 8 -->

## 7. When simpler methods win

For an accuracy advantage we required at least a 10% reduction in MAE, a positive lower bound on paired improvement in nats and lower MAE in each number. We selected the strongest eligible control again within each bootstrap draw and each number. The percentage reductions below are relative to that control. A method can pass the intervention test while losing the accuracy comparison.

![Relative reductions in mean absolute error. The integrated ranking loses to a simpler forecast in Pythia. Unrestricted propagation wins for whole substitutions in both models.](figures/comparisons.svg)

*Figure 3. Positive values favor the named procedure. Bars give 95% paired intervals. The 10% line is the point-estimate threshold. The last row compares unrestricted propagation with the responsive rule at the same chosen subject.*

### Selecting 16 connections

Controls ranked ordinary attention, ranked attention times the norm of the generated value change, selected the first or last layer, or averaged the loss of eight random 16-connection sets. Attention times value-change norm was strongest. Against it, integrated ranking **increased** forecast error by 8.5% in Pythia and **reduced** it by 22.0% in GPT-2. With real changes it reduced error by 6.7% and 24.5%. Only GPT-2 met the full advantage test in both comparisons.

The forecasts did beat a fixed training-mean prediction by 56.9% and 46.5%. Allowing all 384 connections gave lower relative errors still, 14.1% and 8.4%. Restricting the read to 16 connections buys a smaller intervention set at a measurable cost.

### Predicting the pair and whole targets

| Model | Pair, fixed | Pair, fixed + keys | Pair, responsive | Whole, responsive | Whole, unrestricted |
|---|---:|---:|---:|---:|---:|
| Pythia | 0.367 | 0.289 | 0.271 | 0.361 | 0.295 |
| GPT-2 | 0.430 | 0.308 | 0.273 | 0.647 | 0.267 |

*Table 7. MAE in nats at the pair-selected location. Fixed holds source attention at its original weights. Fixed + keys also changes the keys T reads. The unrestricted shift tuned for the pair gave 0.364 and 0.683 nat of pair error.*

For the pair, responsive updates beat fixed + keys by 6.0% and 11.3%. Only GPT-2 met all criteria. For the whole substitution, unrestricted propagation reduced error by 18.3% and 58.7%. Choosing its own location yielded 0.290 and 0.263 nat of whole error, a small further difference with intervals spanning zero.

<!-- page 9 -->

## 8. Transfer and earlier failures

### A reserved vocabulary and two new verb contrasts

Before the end-to-end trial, we tested the masks at the annotated subject in 353 lexical-reserve contexts. That experiment assessed whether the shift could generate the relevant change at J under a fixed subject address. It deliberately removed the difficulty of locating S.

We then held the directions, gains, selectors and connection sets fixed and changed the output tokens. Each new contrast used 128 singular and 128 plural contexts. None shared a fitting or tuning stem, though some stems had appeared in previous evaluations. We selected the two contrasts after inspecting eligibility counts. The same 16 connections met the planned criteria for both forecasts and real changes in each model.

| Contrast | Model | Forecast error, % | Real retention, % | Real error, % | Left, % |
|---|---|---:|---:|---:|---:|
| is / are | Pythia | 17.4 | 97.2 | 11.0 | 8.3 |
| is / are | GPT-2 | 16.4 | 87.6 | 14.3 | 9.7 |
| has / have | Pythia | 16.6 | 97.8 | 10.0 | 8.2 |
| has / have | GPT-2 | 17.1 | 89.3 | 13.1 | 6.9 |
| includes / include | Pythia | 17.1 | 96.9 | 11.8 | 9.4 |
| includes / include | GPT-2 | 16.7 | 89.4 | 12.8 | 9.3 |

*Table 8. Supplied subject locations throughout. Both errors are relative MAE. Retention uses signed means. Left measures the absolute effect remaining after blocking the 16 connections under real changes.*

### Why the trial uses a different search

In the [original experiment](../single-prefix/design.md), the primary method held source attention fixed and sent only changed values to T. The planned controls made no change, changed S alone, used average value changes at both sources or combined an S edit with an average J change. Each intervention could tune its own gain.

The primary method met the pair recovery threshold on the balanced and stress samples. It failed the advantage test in GPT-2 when it had to locate the subject. A responsive method did better. In a stricter comparison added after inspection, the responsive method's advantage over fixed + keys ranged from 5.0% to 7.4% across the four new comparisons, below the required 10%. We included this stronger control in the final protocol before testing the 320 contexts.

The learned reader also struggled under stress. On 407 additional difficult contexts it found 339 subjects in Pythia and 332 in GPT-2. Selecting the strongest effect among its first three candidates found 387 in both. We explored exhaustive search on previously scored examples, then froze it for the 320 new contexts. The later success leaves the earlier failures on record.

<!-- page 10 -->

## 9. Interpretation and limits

### What the intervention licenses

At a fixed subject location, the true number edit changes what its neighbor can read. Allowing a small subset of those changes recovers much of the neighbor's isolated effect at the verb. Jointly preventing the same changes suppresses most of that effect. Because the direct read from S to T stays fixed, a direct subject shortcut alone cannot explain this intervention. Sending the changed values is particularly effective. We have no corresponding evidence that each of the 16 connections is individually necessary.

Several mechanisms remain compatible with these results. The neighbor may receive general lexical information correlated with number. A downstream computation could turn that content into a verb preference using other context. The learned displacement averages over many nouns, but the actual noun changes can still change frequency, meaning or lexical identity. A dedicated grammatical code is a stronger interpretation than these experiments establish.

### Sensitivity to previously seen stems

We split the final trial by earlier evaluation exposure after seeing the aggregate results. Among 60 entirely new stems, the search found 58 subjects in Pythia and 59 in GPT-2. Relative forecast errors were 18.4% and 14.3%. On the other 260 stems the corresponding figures were 252 and 255 locations with 15.8% and 17.5% error. The new-stem subset has 51 singular examples and only nine plurals. This comparison is descriptive and cannot isolate a lexical familiarity effect.

### What remains unexplained

**Internal states.** On the earlier balanced and stress samples, the responsive rule's relative Euclidean errors for value changes ranged from about 48% to 73% across the two positions and models. A good scalar forecast can miss many vector components. The program still calls the original blocks and readout and requires multiple candidate evaluations. We establish neither a standalone implementation nor a speedup.

**External validity.** The eligibility screens favor regular morphology, selected determiners and short English prefixes. The two checkpoints have the same depth, width and number of attention heads. Transfer across these checkpoints uses separate fits. No experiment here establishes transfer to irregular nouns, new languages, arbitrary paraphrases or unseen model families without refitting.

### Conclusion

The phase resolves a local question. A frozen procedure can predict and test one directed transfer of subject-number information from a single natural prefix. For full behavioral forecasting the unrestricted shift is the stronger reference. We close this phase at that boundary. A further claim about the underlying algorithm would require a reconstruction that explains more of the full response and survives matched alternatives without relying on the original blocks for the disputed computation.

<!-- page 11 -->

## 10. Reproducibility and disclosure

### Order of evidence

The [repository](https://github.com/mobahug/neural-decompiler/tree/44bfe59c961729afb6bda275c98f709cc16df5df/research) records plans, fitted parameters, arrays, individual errors and software revisions. These are local Git records of prospective decisions. They are distinct from an external preregistration. The timing claims refer to the committed sequence. The data constructor necessarily knew subject positions and alternate forms. The forecasting calculation received original inputs only. We cannot infer independent blinding of investigators from the file history.

| Stage | Plan | Predictions | Judging | Scores |
|---|---|---|---|---|
| Lexical reserve | 47880e7 | 4e1a85e | 0d7b1b1 | 7e31beb |
| New verbs | 895b7a3 | 2d7b15c | 1472f26 | 4ef4479 |
| Final trial | 51fdf1b | 3be3f30 | aeab03e | 25834ad |

*Table 9. Short Git revisions identify the committed artifacts. The new-verb column for predictions refers to the supplied-position forecasts. The earlier unassisted verb predictions were committed in c9156a0. Each result manifest also records its source revision.*

| Model | Ranks 1 through 8 | Ranks 9 through 16 |
|---|---|---|
| Pythia | 4/9, 3/10, 5/2, 10/1, 4/0, 1/10, 3/4, 5/0 | 9/15, 9/8, 0/9, 3/0, 5/15, 7/10, 1/11, 5/5 |
| GPT-2 | 4/12, 5/11, 3/13, 4/13, 6/7, 2/9, 7/13, 8/6 | 9/15, 1/14, 3/3, 6/14, 17/11, 2/5, 5/15, 11/6 |

*Table 10. The selected S to J connections in rank order, written as zero-based layer/head pairs. The [full ranking](../single-prefix/connections.csv) includes both attention-based alternatives.*

### Implementation and verification

Scoring used Python 3.12.16 and NumPy 2.3.5. Model runs used PyTorch 2.14.0 on CPU with four threads and float32 arithmetic. A separate implementation using Transformers 4.57.6 hooks recomputed ten final cases per model, including two location errors per checkpoint. The largest absolute discrepancy was 0.000578 nat, below the 0.005-nat tolerance. Empty changes, full substitution and fully open or closed masks were also checked.

Three isolated replays matched 15,270,256 stored array entries. A separate in-memory search replay matched 1,358,760 more. These counts include repeated measurements and padding. Reproduction on the same machine tests numerical consistency. External replication is still outstanding.

The [reproduction guide](../single-prefix/reproduce.md) gives commands for offline scoring and full recollection. [Public tables](../single-prefix/blind.csv) use hashed identifiers. Model weights, source texts and row-level token caches remain outside the repository. The [paper audit](audit.py) recomputes paired comparisons from the public ledger and checks the descriptive results added during writing.

### Authorship and review

This project report was prepared with OpenAI Codex. Codex implemented and ran the reported follow-up analyses under the project owner's direction, drafted the manuscript and checked it against the archived evidence. It is an initial technical report. No independent human review, venue submission or peer review is claimed.

<!-- page 12 -->

## References

### Agreement and circuit analysis

[1] T. Linzen, E. Dupoux and Y. Goldberg (2016). [Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies](https://aclanthology.org/Q16-1037/). Transactions of the Association for Computational Linguistics.

[2] M. Finlayson, A. Mueller, S. Gehrmann, S. Shieber, T. Linzen and Y. Belinkov (2021). [Causal Analysis of Syntactic Agreement Mechanisms in Neural Language Models](https://aclanthology.org/2021.acl-long.144/). ACL-IJCNLP.

[3] S. Marks, C. Rager, E. J. Michaud, Y. Belinkov, D. Bau and A. Mueller (2024). [Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models](https://arxiv.org/html/2403.19647v3). arXiv 2403.19647, version 3, Section 3.3 and Appendix C.1.

[4] J. Ferrando and M. R. Costa-jussà (2024). [On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task](https://aclanthology.org/2024.findings-emnlp.591/). Findings of EMNLP.

[5] Q. Yao, S. Boguraev, T. Pimentel and K. Mahowald (2026). [The Emergence and Sparsification of a Syntactic Circuit](https://arxiv.org/abs/2610.33299). arXiv 2610.33299.

[6] M. Sundararajan, A. Taly and Q. Yan (2017). [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a.html). International Conference on Machine Learning.

[7] M. Hanna, S. Pezzelle and Y. Belinkov (2024). [Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms](https://arxiv.org/abs/2403.17806). arXiv 2403.17806.

### Models and data

[8] S. Biderman et al. (2023). [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://proceedings.mlr.press/v202/biderman23a.html). International Conference on Machine Learning. [Pythia-410M deduplicated, c4fc8d5](https://huggingface.co/EleutherAI/pythia-410m-deduped/tree/c4fc8d586d62df497f1f9b69d66d3ca419992d3e).

[9] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. [GPT-2 Medium, 6dcaa7a](https://huggingface.co/openai-community/gpt2-medium/tree/6dcaa7a952f72f9298047fd5137cd6e4f05f41da).

[10] T. Linzen, E. Dupoux and Y. Goldberg. [Subject-verb agreement data and code](https://github.com/TalLinzen/rnn_agreement). Wikipedia agreement release. File agr_50_mostcommon_10K.tsv.gz, original sentences.

[11] Universal Dependencies contributors (2025). [Universal Dependencies 2.17](https://hdl.handle.net/11234/1-6036). English [EWT](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17) and [GUM](https://github.com/UniversalDependencies/UD_English-GUM/tree/r2.17) treebanks. The [source manifest](../natural-transfer/sources.json) records the data and checkpoint file digests.
