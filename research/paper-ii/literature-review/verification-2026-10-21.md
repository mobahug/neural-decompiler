# Verification of the literature review for paper II, 2026-10-21

**Status.** This is the read-only verification pass that the [protocol](protocol-2026-10-21.md) requires
(research/paper-ii/literature-review/protocol-2026-10-21.md@418f676:99–101), run on the uncommitted
[review](review-2026-10-21.md). It is an AI verification pass by one agent (Claude) in one session on 2026-10-21. It is
not human validation. It covers:
1. every reference in the review's *Consequences for the draft*: 23 new entries and 3 fixed ones;
2. every factual statement in the suggested replacement and new paragraphs (items 2–9), each checked against the source;
3. the five verdicts in *The answer in brief*, by 17 independent searches of its own, 16 standard and 1 extended;
4. a spot check of 12 other entries across clusters A–E.

Pages were read with a fetch tool that answers questions about a fetched page with a small model. Every number and
claim below was therefore checked with targeted questions that asked for the section and a short phrase from the page.
WebSearch was used only to locate pages. One source, Xun (2026), has no HTML version and its PDF could not be read
through the fetch tool. The PDF that the tool saved was text-extracted with a small script in the session's scratchpad,
outside the repository. No model was loaded. No repository file other than this one was written, and no git command
that writes was run.

## Verdict

**PASS WITH CORRECTIONS.** No reference is fabricated. Every cited work exists at its URL, with the title, the full
author list in order and the year as stated. Two venues are out of date:
- Shao et al. (2026) is listed among COLM 2026's accepted papers.
- Rivière and Trott appeared in *TACL* 14 (2026).

Two entries lack pages that their proceedings give, and the Olsson entry lacks a URL. Of the statements in items 2–9,
most are confirmed at the source. Four need correcting:
- The adjacent-token heads in Clark et al. are not shown to be "common".
- Africa's caveat concerns the first token or a proper noun, not the previous token.
- Thomas et al. cover LLM-generated as well as LLM-annotated data.
- Xun's tracks are a post-result decomposition. The preregistered hypotheses were two single-onset forks, and the
  tracks were not registered.

Two passages need sharper wording:
- Munigety's paper calls its hypotheses pre-registered, so item 5 cannot contrast our test with it as "prospective".
- Dong's paper runs an automatic discovery engine "blind" to the known answer. Item 4 should not leave that out.

The five verdicts stand: each candidate is partly new, and none of my searches found a work that does what a
candidate's stated remainder claims. The searches did find one neighbor of candidate 1 that the review missed:
- **Xu (2026), *Spectral Probe-Circuits*:** a head-finding recipe with settings calibrated on smaller models, Pythia-160M
  and -410M among them. The settings were carried to Pythia-1B and two other 1B-class models without per-model
  re-validation.

It should be added to candidate 1's covered list and to §11's neighbors. It does not meet the remainder: it was not
preregistered, its outputs were not tested on fresh data, and the ablations test necessity only.

## References

All 26 entries exist. "Match" means that the title, the full author list in order, the year and the venue agree with the
pages fetched.

| # | Entry | URL(s) fetched | Exists | Title / authors / year / venue | Corrections |
|---|---|---|---|---|---|
| 1 | Africa (2025) | https://arxiv.org/abs/2506.22105 | yes | match (sole author; v1 27 Jun 2025; no venue) | none |
| 2 | Bhaskar, Wettig, Friedman and Chen (2024) | https://arxiv.org/abs/2406.16778; https://neurips.cc/virtual/2024/poster/96350 | yes | match; NeurIPS 2024, spotlight poster (arXiv comment and conference page) | none |
| 3 | Boguraev, Potts and Mahowald (2025) | https://arxiv.org/abs/2505.16002; https://aclanthology.org/2025.emnlp-main.1271/ | yes | match; EMNLP 2025 main conference, pp. 25021–25042, Outstanding Paper; the Anthology title has an en dash in *Filler–Gap* | add the pages; the venue now rests on the Anthology, not only the arXiv record |
| 4 | Clark, Khandelwal, Levy and Manning (2019) | https://arxiv.org/abs/1906.04341; https://aclanthology.org/W19-4828/ | yes | match; the title's capitalization follows the Anthology (arXiv: *Look At?*); BlackboxNLP 2019, pp. 276–286 | none |
| 5 | Gidi, Almudévar, Park, Saphra and Marxer (2026) | https://arxiv.org/abs/2608.18545; https://colm.cc/Conferences/2026/AcceptedPapers | yes | match (third author Core Francisco Park); COLM 2026 per the arXiv comment and the conference's accepted-papers list | none; the venue now rests on the conference list |
| 6 | Haklay, Orgad, Bau, Mueller and Belinkov (2025) | https://arxiv.org/abs/2502.04577; https://aclanthology.org/2025.acl-long.141/ | yes | match; ACL 2025, pp. 2792–2817 | none |
| 7 | Heimersheim and Nanda (2024) | https://arxiv.org/abs/2404.15255 | yes | match; arXiv, described there as a tutorial | none |
| 8 | Kumon and Yanaka (2026) | https://arxiv.org/abs/2604.22166; https://aclanthology.org/2026.acl-long.2078/ | yes | match; ACL 2026 (Long Papers), pp. 44866–44891 | add the pages; the venue now rests on the Anthology |
| 9 | Munigety (2026) | https://arxiv.org/abs/2605.22462 | yes | match (sole author; v1 21 May 2026) | none |
| 10 | Olsson, Elhage, Nanda, Joseph, DasSarma, Henighan, Mann, Askell, Bai, Chen and colleagues (2022) | https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html; https://arxiv.org/abs/2209.11895 | yes | the first ten of 26 authors are in order; Transformer Circuits Thread, 8 Mar 2022 | **add a URL**: the reference entry has none |
| 11 | Prakash, Rott Shaham, Haklay, Belinkov and Bau (2024) | https://arxiv.org/abs/2402.14811; https://iclr.cc/virtual/2024/poster/19313 | yes | match; ICLR 2024, poster | none; OpenReview returned only a browser check |
| 12 | Rai, Geva and Yao (2026) | https://arxiv.org/abs/2605.09129 | yes | match; v2 12 Oct 2026, under review | none |
| 13 | Rivière and Trott (2025) | https://arxiv.org/abs/2511.21974; https://aclanthology.org/2026.tacl-1.42/ | yes | title and authors match; **published** in *Transactions of the ACL* 14 (2026), pp. 936–959, DOI 10.1162/tacl.a.691 | **update the venue and year** (TACL 2026) |
| 14 | Shao, Wang, Cohen, Korhonen and Belinkov (2026) | https://arxiv.org/abs/2604.24302; https://colm.cc/Conferences/2026/AcceptedPapers | yes | title and authors match; **listed among COLM 2026's accepted papers** (the arXiv record names no venue) | **add COLM 2026** |
| 15 | Thomas, Gligoric and Shah (2026) | https://arxiv.org/abs/2606.27687 | yes | match | none |
| 16 | Trott (2025) | https://arxiv.org/abs/2509.22831 | yes | match | none; a workshop acceptance appears only in a search summary of the author's blog and was not verified |
| 17 | Vig and Belinkov (2019) | https://arxiv.org/abs/1906.04284; https://aclanthology.org/W19-4808/ | yes | match; BlackboxNLP 2019, pp. 63–76 | none |
| 18 | Voita, Talbot, Moiseev, Sennrich and Titov (2019) | https://arxiv.org/abs/1905.09418; https://aclanthology.org/P19-1580/ | yes | match; ACL 2019, pp. 5797–5808 | none |
| 19 | Wang and Veitch (2025) | https://arxiv.org/abs/2502.11447; https://mlanthology.org/icmlw/2024/wang2024icmlw-editing/; https://iclr.cc/virtual/2025/poster/31325 | yes | match as an arXiv preprint; also an ICML 2024 Mechanistic Interpretability workshop paper and an ICLR 2025 Blog Track poster | optional: name the ICLR 2025 Blog Track |
| 20 | Wu, Tonin and Cevher (2026) | https://arxiv.org/abs/2606.16920; https://icml.cc/virtual/2026/79333 | yes | match (first author Frank Zhengqing Wu); ICML 2026 Workshop on Mechanistic Interpretability, poster | none |
| 21 | Xu (2026) | https://arxiv.org/abs/2606.05378 | yes | match (sole author Yongzhong Xu) | none; label 2026a/b/c if B16 or the paper of correction 7 is also cited |
| 22 | Xun (2026) | https://arxiv.org/abs/2609.01048; https://arxiv.org/pdf/2609.01048 | yes | match | none |
| 23 | Zhong, Muhamed, Diab, Smith and Raghunathan (2026) | https://arxiv.org/abs/2604.11061 | yes | match | none |
| 24 | Tigges, Hanna, Yu and Biderman (2024), fixed | https://arxiv.org/abs/2407.10827; https://neurips.cc/virtual/2024/poster/96762; https://proceedings.neurips.cc/paper_files/paper/2024/hash/47c7edadfee365b394b2a3bd416048da-Abstract-Conference.html | yes | match; NeurIPS 2024 (Advances 37), poster; the proceedings page shows no page range | none |
| 25 | Friedman, Lampinen, Dixon, Chen and Ghandeharioun (2024), fixed | https://arxiv.org/abs/2312.03656; https://proceedings.mlr.press/v235/friedman24a.html | yes | match; ICML 2024, PMLR 235, pp. 14035–14059 | none |
| 26 | Syed, Rager and Conmy (2024), fixed | https://arxiv.org/abs/2310.10348; https://aclanthology.org/2024.blackboxnlp-1.25/ | yes | match; BlackboxNLP 2024, pp. 407–416 (the arXiv comment names an earlier NeurIPS 2023 workshop) | none |

## Statements in the suggested text

Each statement was checked against the source's HTML full text (or the PDF for Xun) at the location given.

**Item 2, the circuit-discovery paragraph.**
- **2.1 CONFIRMED.** ACDC and edge attribution patching were scored mainly by recovering reference circuits found post
  hoc. Conmy et al. frame discovery as edge classification against canonical circuits from prior manual work, which
  they call not fully reliable (§4.1); only one experiment, on induction, uses a held-out test set (§4.2). Syed et al.
  report a higher AUC for circuit recovery (abstract).
- **2.2 CONFIRMED.** Hanna et al. measure faithfulness rather than overlap (abstract; §4), and they run each task's
  circuit on other tasks' inputs (§5). Related tasks are highly faithful to each other, most pairs are near zero, and
  some pairs are asymmetric.
- **2.3 CONFIRMED.** The three works separate discovery data from evaluation data:
  - Bhaskar et al. split each dataset into training, validation and test sets "to avoid artifacts caused by overfitting"
    (§4.1). The paper does not state in so many words that the reported numbers come from the test split.
  - Haklay et al. sample 500 examples for discovery and another 500 for evaluation (§5.1).
  - Bayat Makou et al. extract on training splits, choose thresholds on a validation split and report on a held-out test
    split (§3.3).
- **2.4 CONFIRMED.** MIB keeps a private test set that users cannot see (§2.1).
- **2.5 CONFIRMED.** Hanna et al. test circuits across tasks (§5), and Rai et al. across prompt variants (§4.2).

**Item 3, Nainani et al.**
- **3.1 CONFIRMED.** The base IOI circuit, evaluated unchanged on DoubleIO and TripleIO, outperforms the full model there
  (§3.2, Table 1).
- **3.2 CONFIRMED.** The authors name the artifact "S2 Hacking". It is a byproduct of the knockout evaluation, which they
  say is not how the full model solves the task (§4). The word *partly* is apt: the authors also report genuine reuse of
  components (§5).
- **3.3 CONFIRMED.** The rediscovered circuits keep all 26 nodes (Table 2). The DoubleIO circuit reuses all heads and
  paths and adds 10 edges (§5.2), which the abstract calls input edges.

**Item 4, the nearest neighbors across models.**
- **4.1 CONFIRMED.** Shao et al. learn the map by optimizing a faithfulness objective on the target model, with
  target-model forward passes (introduction; §3.2).
- **4.2 CONFIRMED.** Prakash et al. evaluate the 72-head Llama-7B circuit without adjustment in Vicuna-7B, Goat-7B and
  FLoat-7B (Table 1). Rediscovery in Goat-7B and FLoat-7B gives 175-head circuits. The FLoat-7B circuit contains 54 of
  the 72 original heads (Table A10), which the authors call a superset, so *largely contain* is the accurate wording.
- **4.3 CONFIRMED, with a qualifier.** Xu applies a unified screen-and-ablate protocol to Pythia-1B, OLMo-1B and
  OLMoE-1B-7B, but the screens are task-specific. The abstract's claim that no two of the 12 cells share a primary
  causal screen carries the qualifier "at comparable effect size". In OLMoE, the previous-token screen is primary for
  three tasks (Table 12). *Whose circuits differ* is fair.
- **4.4 CONFIRMED.** Tigges et al. find circuits with EAP-IG on Pythia-70M to -2.8B at their checkpoints (§3.2, §5).
  Section 4 omits 70M, because it does not learn the task.
- **4.5 CONFIRMED, incomplete.** Dong's prospective tests used the previous-token head known from earlier work, in the
  paper's words a "human-known previous-token head from prior literature". Section 9 also reports that the paper's
  automatic engine was run blind: without access to the known parts, it recovered the known circuits in 10 of 11
  capability–scale pairs. The engine is not described as frozen or preregistered, the held-out status of those models
  is not stated, and no test on fresh data is reported. A reader may object if the draft implies that Dong ran nothing
  blind; see correction 6.
- **4.6 (optional text) CONFIRMED.** Bayat Makou et al. evaluate every circuit within its own model on held-out test
  splits (§3.3). No section of the paper, read in full (four passes of about 100,000 characters), moves a circuit
  between models.
- **4.7 (optional text) CONFIRMED.** Tigges et al. call the tasks other than IOI and greater-than MLP-dominant, with
  little head activity. The sentence does not name agreement, which is one of those two tasks.

**Item 5, the prompt-frame paragraph.**
- **5.1 CONFIRMED.** Rai et al. report 136 pairs: 43 transfer in both directions, 86 in one only and 7 in neither
  (§4.2, Table 1). Circuits come from EAP-IG. Each variant has a 600-prompt discovery set and a 200-prompt held-out test
  set. The IOI syntactic variants are word order and passive voice (Appendix A).
- **5.2 CONFIRMED.** The rediscovered circuits keep all of the published IOI circuit's nodes; see 3.3.
- **5.3 CONFIRMED, but the closing contrast needs rewording.** Munigety's heads keep their single-head recoveries on a
  cleft reformulation, for example L9H9 +1.02 → +0.96 (§11.3). But the paper says its hypotheses were pre-registered
  before any experiment was run, one of them that the circuit survives paraphrase (H6, §5). The paper names no
  registry or timestamp, and it lists seven hypotheses where it says four. The sentence "Our test differs in being
  prospective" is therefore not a clean contrast with this work; see correction 5.
- **5.4 CONFIRMED.** Kumon and Yanaka study Pythia-1B. Their out-of-distribution sets use disjoint vocabulary and
  separate templates. Figure 5c shows head-level patching consistent between in- and out-of-distribution sets for one
  construction, and the text says the trend holds for the others (Appendix D.5). Heads 7.5, 7.6 and 9.2 are shared
  across filler–gap constructions.
- **5.5 CONFIRMED.** Boguraev et al. train interventions on one construction or on all but one, and test them on
  held-out constructions in Pythia-1.4B. Results are similar at 2.8B and 6.9B (Appendix H).
- **5.6 CONFIRMED.** Wu et al. find that per-sample circuits cluster by template and conclude that templates trigger
  different circuits (§4, Figure 3).

**Item 6, Shi et al.**
- **6.1 CONFIRMED.** The IOI and greater-than circuits pass none of the idealized tests (§4.2, Table 1).
- **6.2 CONFIRMED.** All four circuits are more faithful than random circuits at some size (§4.2).
- **6.3 CONFIRMED.** Removing each circuit hurts more than removing random circuits drawn from its complement (Table 2).
- **6.4 CONFIRMED.** Measured against random circuits drawn from the whole model, the docstring circuit fails (Table 2).
- **6.5 CONFIRMED.** The tests use ACDC's configuration and the tasks' original data (§4.1). The paper describes no new
  or held-out data.

**Item 7, the previous-token paragraph.**
- **7.1 CORRECTED.** The suggested text says heads that attend to the adjacent token are "common" (Clark et al.). Clark
  et al. report that some heads specialize in the next or previous token, especially in earlier layers. In BERT-base,
  four of 144 heads put more than half their attention on the previous token (layers 2, 4, 7 and 8), and five on the
  next (§3). *Common* is not supported by this source; see correction 1.
- **7.2 CONFIRMED.** Voita et al. define a positional head as one whose maximum attention falls on a fixed relative
  position at least 90 % of the time. Such heads largely coincide with the most confident and the most important heads
  (§5.1).
- **7.3 CONFIRMED.** In Vig and Belinkov, head 4-11 of GPT-2 small is the most position-focused (variability 0.004)
  and attends to the previous token. It has the highest dependency alignment of any head. The authors explain this by
  the 42 % chance that adjacent tokens are in a dependency relation.
- **7.4 CONFIRMED.** Previous-token heads are part of the induction mechanism (Olsson et al.) and of the IOI circuit,
  heads 2.2 and 4.11 (Wang et al., Appendix D).
- **7.5 CONFIRMED.** Trott studies Pythia-14M to -410M, nine seeds each. Development is consistent across seeds and
  models, while positional consistency is low. The paper measures attention only; no ablation is run.
- **7.6 CONFIRMED, with a precision note.** In Pythia-1B IOI, ablating the previous-token circuit gives −82 pp, the
  largest effect in Table 3. No matched-random control is reported for this ablation: the n=10 sweep (Table 5) covers
  other screens only. *Largest ablation effect* is more exact than *largest causal effect*.
- **7.7 CONFIRMED.** Wang et al.'s Appendix A is titled *Disentangling token and positional signal in the output of
  S-Inhibition Heads*. It patches from datasets that flip names, swap positions, or both. Position signals have the
  greater effect.
- **7.8 CONFIRMED.** Clark et al. score heads against the best fixed-offset baseline for each relation (Table 1). The
  best determiner head reaches 94.3 %, against 51.7 % for the offset baseline.
- **7.9 CONFIRMED.** Rivière and Trott subtract each head's 1-back attention from its attention to the disambiguating
  word, insert a semantically bleached phrase between cue and target, and change the cue's part of speech. Their models
  are Pythia-14M and -410M.

**Item 8, number agreement.**
- **8.1 CONFIRMED.** Ferrando and Costa-jussà use the agreement-across-relative-clause subset from Arora et al. A
  relative clause separates subject and verb (§2), and the prediction is at the final position.
- **8.2 CONFIRMED, with a note.** L13H7 attends broadly to the context (§4; Appendix F). A second head, L17H4, focuses on
  the subject's noun. Since the subject is never adjacent to the verb, no previous-token confound arises either way.
- **8.3 CORRECTED.** In Africa (2025), the named subject ("Alice") directly precedes the verb slot, and seven heads attend
  from the verb position to the subject. The author's caveat is that these heads may just attend to the first token or
  to a proper noun. The previous token is not mentioned, so *the positional reading left open* should be stated as the
  first-token reading; see correction 2.
- **8.4 CONFIRMED.** Gidi et al. cover 29 languages and five model families, with six checkpoints (Table 1). The metrics
  are not identical across languages, which item 8 does not claim.

**Item 9, prospective evaluation.**
- **9.1 CORRECTED.** Thomas et al. address LLM-based research that uses models to generate, classify and annotate data
  (abstract), not only annotators. The rest is confirmed: the procedure is finalized on current models and the
  confirmatory analysis runs once on the first eligible model released afterwards. The authors' own AsPredicted
  preregistration ran on the next eligible model, where 6 of 7 hacked configurations failed to carry over (§4.1).
  Models are queried through an API only. See correction 3.
- **9.2 CORRECTED.** Xun preregistered a frozen grid, frozen estimands with stratified nulls, and a two-axis decision
  tree whose two single-onset hypotheses both resolved INDETERMINATE. The three tracks are introduced as a
  decomposition that explains this negative result (abstract; §1; §4.2). The paper's own lesson is that emergence
  claims need per-track estimands. *Registered … as separate tracks* is not supported; see correction 4.
- **9.3 CONFIRMED.** Pando's research agent developed variants on quick-evaluation and calibration sets and ran its
  holdout of 66 unseen models twice, without using it for development decisions (Appendix N.1).
- **9.4 CONFIRMED.** Heimersheim and Nanda show that denoising tests sufficiency and noising tests necessity, and that the
  two are usually not complements (§2.3, §3). They separate exploratory from confirmatory experiments (§2.1).
- **9.5 CONFIRMED as a statement of awareness.** None of my searches below found a study that combines a
  component-discovery procedure frozen before the target model ran any task prompt, a single blind run, and single
  preregistered tests of its output on fresh frames in two frames.

## The verdicts

Searches run, verbatim (all standard mode except the one marked):
```
preregistered circuit discovery procedure frozen then applied to held-out language model attention heads confirmatory test
"blind" localization attention heads larger model prospective prediction mechanistic interpretability Pythia frozen procedure
"registered report" OR "preregistration" mechanistic interpretability activation patching attention heads 2026 arXiv
circuit found in one prompt template tested on new templates prospectively preregistered "sentence frame" attention heads invariance patching sufficiency necessity
interpretability "held-out model" component discovery generalizes to unseen model same family "without rerunning" heads predicted in advance
noun number after numeral language model attention heads mechanism plural agreement "numeral" Pythia interpretability 2026
"pre-registered" OR "preregistered" attention heads "Pythia-410M" activation patching confirmatory
previous-token heads confound adjacent cue position control test number agreement noun plural attention heads language model
circuit discovery method fails on larger model diagnosed then multi-stage discovery procedure attention heads read across layers Pythia
frozen head set tested on new sentence templates "held-out templates" attention heads number agreement prospective once activation patching both directions 2026
"cue-attending" OR "best-ranked" heads null comparison specificity head set direct logit attribution ranking baseline selection preregistered interpretability
frozen protocol replication Pythia-410M attention heads github preregistered interpretability replication blind
prospective falsification mechanistic interpretability predictions registered before experiments circuit hypothesis tested on new model arXiv 2026
same attention heads carry number across sentence frames direct object versus prepositional object noun plural language model patching
"held-out model" OR "unseen model" mechanistic interpretability localization method evaluated once preregistered "Pythia" 2026 arXiv circuit transfer scale prospective   [extended]
determiner noun number agreement mechanism attention head "these" "this" plural noun prediction GPT-2 Pythia interpretability head-level
"quantifier" OR "numeral" cue noun plural prediction "attention head" causal intervention language model "two" "one" singular plural 2025 2026
```
Three further lookups followed leads: two for a preprint by Timkey and Linzen, and one for *Blinding the AI
Co-Scientist*. Every work named below was fetched, except where it is marked unverified.

**Candidate 1, the blind localization across models.** The verdict *partly new* stands. Found:
- **Xu (2026), *Spectral Probe-Circuits: A Three-Step Recipe for Identifying Attention-Head Circuits in Pretrained
  Transformers*,** arXiv 2605.24059 (abstract and HTML fetched). A head-finding recipe has two settings, which the paper
  says were first calibrated on a single model. Its top-K rule was validated on 124M, 160M and 410M models, and its 50×
  threshold came from a Pythia-410M sweep. Both settings were then carried to Pythia-1B, OLMo-1B and OLMoE-1B-7B
  "without per-model re-validation" (§3.5). The heads found are induction heads, tested by group ablation against
  matched random heads.
  - **What it does not do:** nothing is preregistered; discovery and most ablations use one fixed synthetic batch; a later
    per-model sweep found different best thresholds; the screen was changed for attention-sink models.
  - **Relation:** closer than A6 to carrying a fixed procedure from smaller to larger models of one family, and missing
    from the review. It partly overlaps candidate 1 and does not meet the remainder: no lock, no fresh data, ablation
    only, and no evidence that the procedure was frozen before the target models had run.
- **Dong (2026),** already E5. Section 9's engine runs blind, without access to the known parts, and recovers known
  circuits in 10 of 11 capability–scale pairs. The review's E5 and the brief should say so. The runs are not described
  as frozen, preregistered or tested on fresh data.
- **McCann (2026), *Polymorphism Is Rotation: Operational Mechanistic Interpretability from a Two-Layer Transformer to
  Pythia-70m*,** arXiv 2605.24577 (abstract page fetched). It describes itself as a pre-registered four-bar framework,
  applied to nine Pythia-70m seeds; rotations are fit per model pair. It is a preregistered interpretability study in
  Pythia, like E7, and partly overlaps candidate 1 weakly. No discovery procedure is run blind.
- **Zhang and Xin (2026), *A Negative Result on Cross-Model Activation Transfer in a Pythia Multi-Hop Setting*,**
  arXiv 2606.03280 (abstract page fetched). A learned bridge carries activations from Pythia-160M to -410M; the result
  is negative. Distinct: no localization is transferred.

None of these works does what candidate 1's remainder claims.

**Candidate 2, the specificity and selection tests.** Partly new stands.
- **Yagiz (2026), *When Circuits Are Too Broad: Unit Tests for Mechanistic Interpretability*,** ICML 2026 Workshop on
  Mechanistic Interpretability (https://icml.cc/virtual/2026/79409). It proposes negative-control unit tests: matched
  negatives, off-target damage, cheap baselines at the same budget, and nuisance rewrites. It is not preregistered, and
  its pilot uses distilgpt2. Partly overlaps, weakly, as a design for nulls and baselines.

Nothing found tests a head set, preregistered and once only, against cue-attending or best-ranked disjoint sets.

**Candidate 3, the failure and repair.** Partly new stands. Xu's *Spectral Probe-Circuits* documents failures of its
recipe and repairs them after the fact:
- in Pythia-410M, the top-6 spectral picks reduce induction accuracy by only 43 %;
- in Pythia-1B, the authors could not identify a consistent mechanism;
- in attention-sink models, the screen had to be changed.

It partly overlaps, weakly: the failures are diagnosed and the recipe adjusted post hoc, not frozen and then tested
once.

**Candidate 4, the cross-frame test.** Partly new stands.
- **Munigety (2026),** B8, comes closest on prospectiveness. It states a pre-registered expectation that the heads
  survive a cleft reformulation, but its test uses single-head recoveries, no nulls, no lock and no rediscovery.
- **Franco, Tassis, Rohr and Crovella (2026), *Finding Interpretable Prompt-Specific Circuits in Language Models*,**
  arXiv 2602.13483 (abstract and HTML fetched). It is listed under the review's *Unverified*. Prompt-specific IOI
  circuits cluster by template in GPT-2 small, Pythia-160M and Gemma-2 2B, and no circuit is tested across templates.
  Partly overlaps, weakly, as further evidence that localizations depend on the template, and in Pythia.

Nothing found runs a prospective, preregistered, once-only test of a frozen head set on a second frame.

**Candidate 5, the findings.** Partly new stands; nothing found on numeral-cued noun number.
- **Danh, Nouwen and Poesio (2026), *A Circuit for Plural Reference: How LLMs Represent and Retrieve Singular and Plural
  Entities*,** arXiv 2609.03687 (abstract and HTML fetched). The authors are listed as Anh Danh, Rick Nouwen and
  Massimo Poesio, and the submitter as Thi Thao Anh Dang. It finds heads for plural pronoun reference ("them" after
  coordinated entities) in Qwen3 and GPT-2 medium. Distinct: another behavior, not Pythia, and no previous-token
  discussion.
- **Unverified lead, carrying no weight:** a preprint by Timkey and Linzen, seen only on an aggregator page. It reports
  that syntax-tracking heads forced to attend to a distractor noun leave agreement predictions mostly unchanged. The
  author may want to locate it, since it bears on whether attention to a cue shows a head's role.

**Outside the candidates.** Khiani (2026), *Blinding the AI Co-Scientist: Mechanical Pre-Commitment for AI-Assisted
Empirical Research*, is a NeurIPS 2026 workshop poster (https://neurips.cc/virtual/2026/166242). It enforces
pre-commitment mechanically in a finance event study. It bears on the draft's process contribution, not on a
protocol candidate, and is listed under the review's *Unverified*.

## Spot checks

Twelve entries outside the reference list. Each was fetched at its arXiv or proceedings page and checked for existence,
metadata and paraphrase.
1. **A3, Merullo et al.** Existence and metadata match. The study uses GPT-2 Medium. About 78 % of in-circuit heads are
   shared (25 of 32). Intervening on four heads raises accuracy from 49.6 % to 93.7 %. Overlap of the top heads falls in
   GPT-2 Large and XL, and no held-out split is used. The paraphrase and the relations hold.
2. **A7, Gould et al.** The score uses each head's effective OV circuit, a weight-based measure, with a threshold of more
   than half the tokens. Models range from 31M to at least 12B. The mod-10 features and the Pythia-1.4B ablation on
   natural text are confirmed.
3. **A9, Dotsinski et al.** The journal reference is TMLR 2025, in the reproducibility challenge. Head specialization is
   greatly reduced in Llama 3.1 8B, and changes of prompt structure change the results. Confirmed.
4. **B10, Méloux, Portet and Peyrard.** Models are GPT-2 small and Llama-3.2-1B, base and instruct. Paraphrasing gives a
   mean Jaccard index of 0.799; agreement prompts were not paraphrased. The authors advocate routine stability reports.
   Confirmed.
5. **B14, Sun.** ACL 2025, pp. 9025–9040, sole author Alan Sun. Confirmed.
6. **B15, Khadka.** One policy is trained on 12 GPT-2-small behaviors and applied frozen to 7 held-out ones. The
   comparison uses the best of sixteen rollouts, and no preregistration is mentioned. Confirmed.
7. **B16, Xu (closure-validated).** Five matched random draws. Pythia-1B and OLMo-1B pass; OLMoE fails on natural text.
   Proposal and closure use the same batch, and the choices are not stated to be fixed in advance. Confirmed.
8. **B17, Anani et al.** ICML 2026, PMLR 306, pp. 2650–2676 (https://proceedings.mlr.press/v306/anani26a.html). The
   venue is now confirmed beyond the arXiv record; the pages can be added.
9. **C7, Singh et al.** ICML 2024, PMLR 235, pp. 45637–45662, authors in order. Confirmed.
10. **D9, Bayazit, Mueller and Bosselut.** The arXiv comment says *Accepted to ACL 2026*, and the authors match. The
    plural-quantifier feature rests on the first review and was not re-read here.
11. **E9, Marks et al.** Four blind teams, three of which found the hidden objective. Grading was set beforehand, and
    some rules changed during the game. Confirmed.
12. **E4, Li et al.** v4 is dated 12 Sep 2026; no venue or comments are listed. Confirmed.

Entries in the reference list whose paraphrases need fixing, found while checking the statements:
- **A6.** *The study is presented as exploratory* is not supported: the word does not appear. The author calls the
  OLMoE claim a starting hypothesis. *No two … share* omits the qualifier "at comparable effect size". No matched-random
  control is reported for the −82 pp previous-token ablation.
- **A4.** The venue is COLM 2026.
- **C1.** The venue is TACL 2026. Only two 410M heads, (1,7) and (1,14), are named as surviving both manipulations, not
  "several". The ablation effects in 410M are very small and absent in layer 24.
- **C3.** The paper's *especially in earlier layers* covers previous- and next-token heads together. The four
  previous-token heads lie in layers 2, 4, 7 and 8 of 12, and five heads attend to the next token (layers 1, 2, 2, 3
  and 6). C3 should give these counts rather than *many*.
- **D3.** *No held-out evaluation* is inexact. α is chosen on a validation set, and the direction is found on English
  training examples and applied to Spanish; the paper describes no test split. A second head, L17H4, attends to the
  subject's noun.
- **D5.** The caveat concerns the first token or a proper noun, so *as in the draft* overstates the parallel.
- **B8.** The paper itself uses the word *pre-register* for its hypotheses.
- **B9.** The review read 100,000 of 141,000 characters. Appendix H patches one sample's circuit into another sample,
  where it fails; this is a single cross-sample test.
- **B18.** Interventions are trained at each position from the filler onwards, not at every position.
- **E5.** The engine's blind runs (§9) are not mentioned.
- **The brief, candidate 3.** B9 is listed among procedures evaluated on held-out data, but B9 describes no held-out
  split.

Deviation 8 of the review was reproduced. On the Pando HTML, the fetch tool again attributed instruction-like text to
the page, and the text matched the questions sent with the fetch. It is an artifact of the tool. Nothing was acted on.
The ICML, NeurIPS and COLM pages fetched contained no instruction-like text.

## Corrections required before use

1. **Item 7, first sentence.** Replace *Heads that attend to the adjacent token are common (Clark et al., 2019) and, in a
   translation encoder, among the most important (Voita et al., 2019).* with:
   > Some heads attend mostly to the adjacent token (in BERT-base, four of 144 put more than half their attention on the
   > previous token and five on the next; Clark et al., 2019), and in a translation encoder such positional heads are
   > among the most confident and important (Voita et al., 2019).
2. **Item 8, Africa.** Replace *have been reported with the positional reading left open by their author (Africa,
   2025; D5)* with:
   > have been reported, with their author noting that they may simply attend to the first token or to a proper noun
   > (Africa, 2025; D5)

   In D5's relation, replace *with their positional reading left open, as in the draft* with *with a first-token or
   proper-noun reading left open; the previous-token reading is not discussed*. In candidate 5's brief, replace *with a
   positional reading left open* with *with a first-token or proper-noun reading left open*.
3. **Item 9, Thomas et al.** Replace *for studies that use language models as annotators* with *for studies that use
   language models to generate or annotate data*.
4. **Item 9, Xun.** Replace *a preregistered study of Pythia internals registered readability and causal efficacy as
   separate tracks (Xun, 2026)* with:
   > a preregistered study of Pythia internals, with frozen estimands and nulls matched for site and norm, found probe
   > readability and causal efficacy dissociated, while both of its preregistered onset hypotheses resolved
   > indeterminate (Xun, 2026)
5. **Item 5, the closing sentence.** Replace *Our test differs in being prospective: one frozen head set, …* with:
   > Munigety stated the expectation in advance, calling the hypotheses pre-registered, but tested single heads without
   > nulls. Our test differs in design: one head set, frozen by a procedure before any model ran the frames, patched
   > jointly in both directions on frames no model had run, once, against preregistered comparators, with the frozen
   > procedure rerun blind on the second frame.

   In B8, add that the paper describes its hypotheses as pre-registered (no registry or timestamp).
6. **Item 4, Dong.** After the Dong sentence, add:
   > Dong's automatic engine, run without access to the known answer, recovered known circuits in 10 of 11
   > capability–scale pairs; it is not described as frozen or preregistered, nor tested on fresh data.

   Add the same to E5's entry.
7. **Item 4, a missed neighbor.** Change *The closest work found carries* to *The closest works found carry*, and add
   after the Xu clause:
   > calibrates a head-finding recipe on smaller models, Pythia-160M and -410M among them, and carries its settings to
   > Pythia-1B and two other 1B-class models without per-model re-validation, testing the heads by ablation against
   > matched random heads on the same batch (Xu, 2026c)

   Add this work to candidate 1's covered list in *The answer in brief*, as a new cluster-A entry (and weakly to
   candidate 3). Add the reference: *Xu (2026). Spectral Probe-Circuits: A Three-Step Recipe for Identifying
   Attention-Head Circuits in Pretrained Transformers. [arXiv 2605.24059](https://arxiv.org/abs/2605.24059).* Label the
   Xu papers 2026a/b/c consistently.
8. **Item 7, Xu.** Replace *gave the largest causal effect* with *gave the largest ablation effect*. Optionally add that
   no matched-random control is reported for it.
9. **References, Shao et al.** Add the venue: *COLM 2026.* Update A4's venue line to match.
10. **References, Rivière and Trott.** Replace the entry with:
    > Rivière and Trott (2026). *Start Making Sense(s): A Developmental Probe of Attention Specialization Using Lexical
    > Ambiguity.* Transactions of the ACL 14, pp. 936–959. [arXiv 2511.21974](https://arxiv.org/abs/2511.21974).

    Change the in-text citation in item 7, and the entry C1, to 2026 and TACL.
11. **References, Boguraev et al.** Add *pp. 25021–25042* after *EMNLP 2025*.
12. **References, Kumon and Yanaka.** Add *pp. 44866–44891* after *ACL 2026*.
13. **References, Olsson et al.** Add
    [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
    (arXiv 2209.11895).
14. **The sentence before the new entries.** Replace *the venues of Boguraev, Gidi, and Kumon with their colleagues
    rest on the works' own arXiv records* with *the venues of Boguraev, Gidi, and Kumon with their colleagues were
    confirmed in the ACL Anthology and on COLM 2026's accepted-papers list by the verification pass*.
15. **Entries A6, C1, C3, D3, B9 and B18, and candidate 3's brief:** apply the fixes listed at the end of *Spot checks*.
16. **Optional:**
    - add Franco et al. (2026, arXiv 2602.13483) to candidate 4's evidence that localizations depend on the template
      (it is now fetched), and move it out of *Unverified*;
    - add McCann (2026, arXiv 2605.24577) beside E7, as a preregistered interpretability study in Pythia;
    - give B17's PMLR pages (306, pp. 2650–2676);
    - note Wang and Veitch's ICLR 2025 Blog Track version.

## Re-check of the revised review, 2026-10-21 (read-only)

The verification pass's reply after the search agent applied its corrections, kept as returned. The main session then
applied the four remaining fixes and the minor fixes below to the review, except the two cosmetic ones (E12's position
between E7 and E8, and the line breaks in B18 and in the Wang and Veitch entry), which change no content; in the draft,
the sentence of remaining fix 1 was corrected the same way, and item 4's batch wording took the optional change. This
is an AI verification (Claude), not human validation.

**Verdict: CONFIRMED, with 4 remaining fixes and 4 minor ones.** All 16 corrections are present as specified. The new and changed entries match their sources, apart from the precision points under *Remaining fixes*. In items 2–9, one statement added in this revision is not supported by its source: the optional sentence after item 6. The reference list matches its sources but lacks one entry. Line numbers refer to the uncommitted revision of `review-2026-10-21.md`. No file was written.

### The 16 corrections
1. **CONFIRMED.** Item 7 opens with the corrected Clark and Voita sentence (lines 1215–1217). C3 gives the counts, and C4 now says adjacent-token heads "can be among" the most important.
2. **CONFIRMED.** The Africa correction is in all three places: item 8 (1235–1236), D5's relation (877–878) and candidate 5's brief (97).
3. **CONFIRMED.** Item 9 says Thomas et al. cover data that models "generate or annotate" (1241–1242).
4. **CONFIRMED.** Item 9's Xun wording is replaced (1242–1244).
5. **CONFIRMED.** Item 5's closing sentence is replaced (1196–1199), and B8 records that the paper calls its hypotheses pre-registered, with no registry (536–538).
6. **CONFIRMED.** The sentence on Dong's engine is in item 4 (1177–1179) and in E5 (982–984).
7. **CONFIRMED.** Item 4 has *the closest works found*, with its verbs made plural (1170–1176). Xu (2026c) is added as A10, to candidate 1's brief (55–56), weakly to candidate 3's (78–79), and to the references. The labels 2026a, b and c are used throughout.
8. **CONFIRMED.** Item 7 now says *largest ablation effect* and that no matched-random control is reported (1221–1223); A6 says the same.
9. **CONFIRMED.** Shao et al. carry COLM 2026 in A4 and in the references.
10. **CONFIRMED.** Rivière and Trott are cited as TACL 14, pp. 936–959, 2026, in C1, in item 7 and in the references.
11. **CONFIRMED.** Boguraev et al. have pp. 25021–25042, in B18 and in the references.
12. **CONFIRMED.** Kumon and Yanaka have pp. 44866–44891, in B13 and in the references.
13. **CONFIRMED.** Olsson et al. have the URL and arXiv 2209.11895, in C6 and in the references.
14. **CONFIRMED.** The sentence before the references is replaced (1265–1268).
15. **CONFIRMED.** The entry fixes are applied:
    - **A6:** the qualifier "at comparable effect size", the starting-hypothesis wording, and the −82 points with no matched-random control.
    - **C1:** the two named heads, (1,7) and (1,14), and the very small 410M ablation effects, absent in layer 24.
    - **C3:** the head counts.
    - **D3:** the second head, L17H4, and the validation set.
    - **B9:** the appendix case.
    - **B18:** "from the filler onward".
    - **Candidate 3's brief:** B9 listed as *proposed*, not as evaluated on held-out data.
16. **CONFIRMED.** B19 (Franco et al.) and E12 (McCann) are added, B17's PMLR pages are given, and Wang and Veitch carry the ICLR 2025 Blog Track. Franco is moved out of *Unverified*.

### New and changed entries
I re-fetched each source.
- **A10:** confirmed. The details match the source:
  - the spectral signal is the participation ratio of each head's attention output, integrated over checkpoints;
  - the controls are matched random heads from the same layers;
  - the settings were first calibrated on one model and carried to the 1B panel "without per-model re-validation" (§3.5);
  - in Pythia-410M the top six spectral picks give a 43 % drop, while the 11 heads of the all-head screen drive induction to zero.

  Two phrasings need precision; see remaining fix 2.
- **B19:** confirmed. ACC++ is applied to GPT-2 small, Pythia-160M and Gemma-2 2B. The clusters follow the high-level template in GPT-2 small and the low-level template in Pythia-160M. No circuit is tested across templates.
- **E12:** confirmed against the first review's C13 (`57d6450:955–977`) and the arXiv record. That record calls the framework pre-registered, and the study uses nine Pythia-70M seeds.
- **A4:** confirmed: COLM 2026, on the conference's accepted-papers list.
- **C1:** confirmed: TACL 14 (2026), pp. 936–959, with the two named heads and the small 410M effects.
- **B13:** confirmed: ACL 2026, pp. 44866–44891.
- **B17:** confirmed: PMLR 306, pp. 2650–2676.
- **B18:** confirmed: EMNLP 2025, pp. 25021–25042, an Outstanding Paper; interventions are trained from the filler onward.
- **C6:** confirmed: arXiv 2209.11895 is the same work, with 26 authors.

### The Status note's nuances
All three are correct.
- **Xun.** Section 3 says all estimands were frozen before any criterion data. Section 3.1's frozen pipeline has a probe track, an output-level track and an intervention track. Section 3.2 defines Tracks 1–3 as the estimands. Only the two single-onset forks were preregistered as hypotheses. My statement 9.2 overstated when it called *registered as separate tracks* unsupported. The replacement wording is still accurate.
- **Munigety.** Section 5 announces "four hypotheses" plus "one new hypothesis" and lists seven, H1 to H7. My statement 5.3, which said four, was imprecise.
- **Franco.** In the part the review read, clusters are shown for GPT-2 small and Pythia-160M. Appendix H.2, beyond that part, reports only a weak, "not sharp" separation for Gemma-2 2B. My verdicts section, which put Gemma-2 2B alongside the other two without that qualifier, overstated. B19's two-model wording is accurate.

### Items 2–9
Every statement I had marked as needing correction has been replaced, and the new text matches its sources. One exception:
- **Item 6's optional sentence (1209–1211) is NOT CONFIRMED for Rivière and Trott.** Their controls are not random. Section 5.1 pairs each target head with a "matched control … from the same layer". The sentence holds for Xu (2026a, 2026b).

### Reference list
All entries match their sources in title, authors in order, year, venue and id. I re-fetched the venues of entries carried over from the draft: Conmy (NeurIPS 2023), Hanna (COLM 2024), Shi (NeurIPS 2024 page), Wang et al. (ICLR 2023 page), MIB (ICML 2025), Ferrando (Findings of EMNLP 2024, pp. 10115–10125), Bayat Makou (TMLR 2026) and Xu (2026b). One work is missing: optional item 11 cites Haklay et al. (2026), which the list does not have.

### Remaining fixes
1. **Item 6, the optional sentence.** Replace it with:
   > Random head sets of the same size, often from the same layers, are also common controls when a head set is ablated
   > (Xu, 2026a, 2026b); Rivière and Trott (2026) instead pair each target head with a matched control head from the
   > same layer.
2. **A10.**
   - Replace *Discovery and ablation use one fixed synthetic batch* with *Discovery and most ablations use one fixed synthetic batch, with a natural-text check for OLMoE and Pythia-410M (§6.4)*.
   - In its relation, replace *and no fresh data are used* with *and no preregistered test on fresh data is run*.
   - Replace *an anomalous matched-random result in Pythia-1B is left unexplained* with *an anomalous matched-random result in Pythia-1B is attributed to seed variance, with no consistent mechanism found*.
   - Optionally, in item 4, replace *on the same batch* with *mostly on the same synthetic batch*.
3. **E5 and candidate 1's brief.** Do not assert an absence. In E5's relation, replace *with the engine neither frozen nor tested on fresh data* with *with the engine not described as frozen, nor tested on fresh data*. In the brief, replace *though not frozen, preregistered or tested on fresh data* with *though not described as frozen or preregistered, nor tested on fresh data*.
4. **References.** Add:
   > *(new, only if item 11 is taken)* Haklay, Prakash, Pandey, Torralba, Mueller, Andreas, Rott Shaham and Belinkov
   > (2026). *Pitfalls in Evaluating Interpretability Agents.* [arXiv 2603.20101](https://arxiv.org/abs/2603.20101).

### Minor fixes
- **Candidate 1's brief.** Replace *preregistered studies of Pythia internals exist (E7, E12)* with *studies of Pythia internals described as preregistered exist (E7; E12 by its arXiv record, which cites no public registry)*.
- **B9.** The read depth (first 100,000 of 141,000 characters) does not cover the Appendix H case. Add that the appendix was read by the verification pass. Optionally note that in the reverse direction (858's circuit into 93) the effect stayed in the intended direction.
- **The Status note.** It says *three neighbors*, then lists four works.
- **Cosmetic.** E12 sits between E7 and E8, and B18 and the Wang and Veitch entry have stray line breaks.
