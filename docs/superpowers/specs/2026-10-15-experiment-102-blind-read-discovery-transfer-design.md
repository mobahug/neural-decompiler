# Experiment 102: blind transfer of an explicit read-discovery procedure to Pythia-160M, with specificity controls and simple baselines — design

**Status:** revision 5, 2026-10-15, **proposed, not decided.** This document contains no code, has run no model,
freezes no frame and computes no tolerance. It was written by the operator (Claude, an AI) on the user's authorization
of 2026-10-14 to *design* the next experiment and to preregister its hypotheses, controls, thresholds, failure criteria
and untouched confirmation data before any run.
- Revision 1 (`1cf99b4`) had an independent AI design review: **NOT READY** (two blockers, eleven SHOULDs, nine notes).
- Revision 2 (`53b1458`) applied all of them (§16). Its independent AI re-check: **READY WITH CHANGES**, no blocker, six
  SHOULDs and twelve notes.
- Revision 3 (`58ecf45`) applied all of those (§17). A focused AI check of its changes: **READY WITH CHANGES**, two
  SHOULDs and nine notes, no blocker.
- Revision 4 (`c97b866`) applied all of those (§18).
- Revision 5 (this file) changes only the frames (§15, §19): the implementation plan's re-check found that the freeze had
  no margin for the human linguistic check. Revisions 4 and 5 have not been re-reviewed as a whole.

All three reviews are in the companion file [2026-10-15-experiment-102-design-reviews.md](2026-10-15-experiment-102-design-reviews.md);
they are AI reviews, not human validation. Nothing here runs until the user decides §14 and authorizes each phase of §10.

Inputs: Experiment 101's closed record (`experiments/101-read-component-intervention/evidence/closure-2026-10-14.md`,
branch `exp101-phases`, `a9b6b33`); the critical assessment
(`research/synthesis/exp101-critical-assessment-2026-10-14.md`); two AI method surveys of 2026-10-14
(`research/synthesis/exp102-surveys/`); and two post-hoc, exploratory checks of 101's saved states and the 70M weights,
X101-1 (directions) and X101-2 (construction), `research/synthesis/checks/exp101_posthoc_{directions,construction}.{py,out}`,
as in the C004 draft. Numbers from those checks are labelled *post hoc*; estimates are labelled *(est.)*.

## 1. Why this experiment

**What 101 showed.** In 36 new coordinated frames of pinned Pythia-70M-deduped, setting the read coordinate
`r(x) = ⟨x, w_c⟩` of the residual entering layer 3 at the cue position — `w_c` being the covector through which
`L03.H04` writes onto its number axis — removed and installed the `one`→`two` shift against an equal-length off-read
control in 36/36 frames (`READ_COMPONENT_EFFECTS_AS_PREDICTED`). The draft claim C004 records this, narrowly.

**What 101 cannot show.** Whether the *procedure* that found `w_c` is a method. The 70M answer was found over twenty
experiments with human choices at every step: the head was selected on two coordinated development frames after a
screen had anticipated it, and was then kept as a constant (160M survey §3). A method generalizes if, written down and
frozen, it finds a causal variable in a model where nobody knows the answer. 101 also leaves the specificity questions
open (critical assessment §1–§5).

**The user's priority** (2026-10-14): prove that the decompilation method generalizes rather than keep improving the
explanation of one behavior; compare against simple baselines; make the method for finding the circuit explicit;
assess individual predictions, not only aggregates.

**What 102 tests, exactly.** The **read-discovery recipe**: causal patching to find the consumption layer and the
transport heads, then a weight-derived read of those heads (MD-1, §4). It does **not** test C003's decompiled programs,
which have no 160M counterpart. Its question: does MD-1, frozen before any number-agreement prompt has run on
Pythia-160M-deduped, return a read variable that, on fresh frames in 160M, carries at least half of the tested shift,
acts at the cue position and not as a generic direction elsewhere, moves the outcome in the signed direction, and is
sufficient — frame by frame — to account for other edits at its site? The same battery runs on 70M with C004's variable,
together with C004's own open tests.

**What 102 is not.** It does not test a second behavior, a second model family, other templates or a population of
frames. If 160M transfers, the next test of the recipe is a different behavior (§11).

## 2. Hypotheses

`T` is the read set MD-1 returns (one head in 70M), `L*` its layer, `V` the span of its read covectors (§5).

| id | hypothesis | model(s) | refuted, within scope, by |
|---|---|---|---|
| **H1** (recipe transfer) | MD-1 finds a compact read in 160M (one consumption layer, at most 3 heads, replicated on the held-out half of D), and on fresh frames its read coordinate removes and installs the `one`→`two` shift beyond an equal-length off-read control, carrying at least half of it | 160M | a discovery stop (§4), or R, I or M failing |
| **H2** (position specificity) | with the head's own routes removed — `T`'s outputs at `p_t` clamped and the read vector's components along `T`'s write axes projected out, then rescaled to the read's length — the read vector written at the prediction position `p_t` (same layer input) has less than half the read's effect at `p_c`, in both directions | both | the position family failing |
| **H3** (signed direction) | reversing the read change in the `one` prompt makes it more singular | both | A_neg failing (read as "not signed beyond the natural range", X101-1) |
| **H4** (per-length efficiency) | at equal edit length the read beats the frame's own cue-change direction in removal and installation | both | B failing while the two directions are not near-collinear |
| **H5** (held-out axis) | a read built from an axis estimated without `two` (from `three` and `many` against `one`) is non-inferior to the read, within 0.10 of the shift | both | H failing |
| **H6** (projection sufficiency) | the effect of other edits at the site is accounted for by how far they move the read coordinate: the mean-difference and mean-gradient edits by the frame's own read dose–response alone, and the frame's own cue-change edit by that dose–response plus the frame's measured off-read effect — each within a fixed margin | both (k = 1) | PS failing |
| **H7** (D-calibrated per-frame prediction) | each fresh frame's responses to the read, cue-change, mean-difference and gradient edits fall within the read's own between-frame spread around D's frozen dose–response, predicted and committed **before** the edits run (frame-specific only through `ρ` for the cue-change edit) | both (k = 1) | PT failing |
| **H8** (per-item completeness) | removal and installation are complete noun by noun | both | §8.7's criteria failing (secondary; no force on the primary label) |
| **PC** (positive control) | MD-1's own 70M read passes R and I on the fresh frames | 70M | PC failing, which makes any 160M read verdict unreadable as a statement about MD-1 |

**The verdict** `MD1_READ_TRANSFERS_TO_160M` (§8.6) requires a completed discovery, R, I, the magnitude criterion M,
the position family and A_neg. B, H, PS, PT and the per-item component qualify it; they do not gate it. Whatever `T`
MD-1 returns counts; no human may substitute another head.

**What does not count.** Finding "the analogue of `L03.H04`" by looking through 160M's heads; any 160M forward pass on a
D, C or reserve text before its authorized phase; any re-estimation after the lock.

## 3. Models, behavior and data

### 3.1 Models

| | 70M | 160M |
|---|---|---|
| checkpoint | `EleutherAI/pythia-70m-deduped`, revision `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` | `EleutherAI/pythia-160m-deduped`, revision `582159a2dfe3e712a8d47ae83dec95ae3bde8e7e` |
| layers × heads, d_model | 6 × 8, 512 | 12 × 12, 768 |
| role | development model: MD-1's retrodiction (§4.4) and positive control; C004's variable under the battery | held-out model: MD-1 runs once, blind to its outcome |

Both snapshots are in the local HF cache (no download); 160M has no `refs/main` and is loaded by commit SHA. The
tokenizer files are byte-identical (`tokenizer.json` sha256 `c24618a1…f25624`), so every token id, position and
tokenizer-only rule carries over. TransformerBridge, float32 on CPU, 4 threads, the pinned library versions as in 101.
No number-agreement prompt has ever run on 160M (160M survey §1).

### 3.2 Behavior, cues, nouns and outcome

As in 101: coordinated frames `NAME and NAME VERBED {cue} ADJ`, cue at `p_c`, adjective at `p_t = p_c + 1`; reference
`one` (581), primary plural `two` (767), stratum `three` (1264) and `many` (1142); the 79 scorable **exposed** nouns;
`c = log P(singular) − log P(plural)` at `p_t`, `Δc` its change from the reference prompt averaged over the nouns. The
template, cue pair and nouns were selected on 70M; every label's scope says so.

### 3.3 Data

| set | frames | status | used for |
|---|---|---|---|
| **D** | the 36 exposed coordinated frames of 020's pool (101's calibration set) | spent on 70M; **never run on 160M** | MD-1 on both models; calibration of both models |
| **C** | 101's unused candidates **37–60** (24) and the first **12** eligible of the new candidates 61–112 (§15), after the human linguistic check of §15 | **never executed on any model** | stage 1 and stage 2 of the one confirmation per model |
| **Reserve** | the new candidates not taken into C | never executed; **untouched by 102** | a later replication; to be cleaned linguistically before any use (§15) |
| **Smoke** | two smoke-only texts fixed in the plan, none of D, C, the reserve or any earlier frame text | — | launcher smoke tests only, never analysed; on 160M only after the MD-1 commit |
| **Neutral** | four contract-phase prompts with no cue word and no template frame | — | the 160M contract test and tolerances |

- **D's split.** D1 and D2 are 18 frames each: the frames sorted by `sha256("102|split|" + frame_id)`, the first 18 in
  D1. No other split is allowed.
- **D and 005.** D contains 005's two development frames (`coordinated-adjective-1`, `-2`), on which `L03.H04` was
  originally selected, and 005's extension frames. The 70M retrodiction is therefore partly in-sample to the head's
  original selection; it is a consistency check, not evidence of generality.
- **Why spent-on-70M frames serve 160M's discovery.** No 160M output on them exists; MD-1 is mechanical, so knowledge of
  70M's per-frame results cannot steer it. C is fresh for both models.

## 4. The discovery procedure MD-1

MD-1 is code with fixed rules. Its version, source digest, thresholds and the D1/D2 lists enter a record the **user
commits before the 160M discovery** (§10); the 160M launcher refuses to run otherwise. It runs once per model on D under
a guarded launcher, and its outputs are frozen before any C prompt runs. Its thresholds were chosen with knowledge of
70M's values (the last column).

**Definitions.** All patching is bidirectional on the `one`/`two` pair. *Installation* replaces a site of the `one` run
with the `two` run's value; *blocking* replaces the `two` run's site with the `one` run's value. For a patch `π` and a
frame `f`, `rec_f(π) = ½·[Δc(install π)/Δc_full + 1 − Δc(block π)/Δc_full]`. A statistic over frames is the **median**
of per-frame values over the frames with `Δc_full ≤ −1` nat. A **head patch** replaces that head's additive output at
`p_t` (its per-head result `z_h W_O^h`, before the sum over heads) and nothing else; a **joint** patch replaces every
head of a set at once. `γ_L` is the gain of block L's attention LayerNorm.

| step | data | rule | stop label | 70M reference |
|---|---|---|---|---|
| (a) behavior | D | `Δc_full ≤ −1` nat in ≥ 30 of 36 frames | `BEHAVIOR_ABSENT` | 101 calibration: 36/36 |
| (b) residual profile | D | `R_c(L)` = median `rec_f` of patching `RESID_PRE.L` at `p_c`, L = 0 … n_layers − 1; `R_c(n_layers) := 0`. `R_t(L)` likewise at `p_t` (descriptive). `R_c(0)` is an identity (G0) | — | 005 A3, 2 frames: L1 0.965, L2 0.938, L3 0.956, L4 0.125, L5 0.125 |
| (c) layer | D | `Δ_L = R_c(L) − R_c(L+1)` (a difference of medians); `L* = argmax Δ_L`, ties to the lower layer. **CONCENTRATED** if `Δ_{L*} ≥ 0.5` and `R_c(L*) ≥ 0.7` | `CONSUMPTION_NOT_CONCENTRATED` | `Δ_3` 0.831, `R_c(3)` 0.956 |
| (d) heads | rank on D1 | candidates: the heads of layer `L*` whose attention from `p_t` to `p_c` (the mean of the two runs' weights, median over D1) is **≥ 0.1**; ranked by singleton `s_h` = median `rec_f` of the head patch on D1 (ties: canonical order). `T` = the shortest prefix, of at most 3 heads (or of all candidates if fewer), whose joint patch has median `rec_f` ≥ **0.70** on D1 | `NO_COMPACT_READ` (no candidate, or no prefix reaches 0.70) | `L03.H04`: attention 0.747, alone 0.816 (005, 2 frames); *post hoc* on D its edited output carries about 0.93 of the removal |
| (d′) verify | D2 | `T`'s joint patch has median `rec_f` ≥ **0.60** on D2 | `DISCOVERY_NOT_REPLICATED` | — |
| (e) read | D (`one`/`two`) | for `h ∈ T`: `d̂_T^h` = unit vector of the unweighted mean over the 36 frames of `h`'s result at `p_t` (`two` run minus `one` run); `w_c^h = C(γ_{L*} ⊙ W_V^h W_O^h d̂_T^h)`; `V` = span of the `w_c^h`, orthonormalized by Gram–Schmidt in canonical head order | — | 011's recipe; X101-2: `w_c ≈ Kδ`, cos 0.95 |
| (e′) held-out axis | D (`three`, `many` vs `one`) | `d̂_T^{h,(−)}` = unit vector of the unweighted mean over the 72 pairs of `h`'s result change at `p_t`; `w_c^{h,(−)}` and `V^(−)` likewise | — | — |
| (e″) P1 diagnostic (k = 1) | D × {`two`, `three`, `many`} (108 pairs) | `y = ⟨ΔT_h, d̂_T^h⟩`, `ŷ = (A_c/σ_c)·⟨Δx, w_c^h⟩` with `A_c` the head's attention `p_t→p_c` and `σ_c` the LayerNorm scale of `x(p_c)`, both from the `one` run; `R² = 1 − Σ(y − ŷ)²/Σ(y − ȳ)²` about the identity line. `P1_SUFFICIENT` if ≥ 0.80, else `P1_NOT_ESTABLISHED`; recorded, no stop | — | none comparable (009's 0.909 was over 720 pairs including suppressed cues) |
| (e‴) position geometry | D, weights | for each `h ∈ T`: `cos(ŵ^h, d̂_T^h)`; the write-axis share `g_w = cos(ŵ^h, d̂_T^h)·σ_c/(A_c‖w_c^h‖)`; the self-attention `A_tt` at `p_t`; the self-read gain `g_s = (A_tt/σ_t)/(A_c/σ_c)`; and the median over D of `‖R_⊥‖/‖R‖` (§5). Recorded before any C prompt | — | *post hoc*: `cos(ŵ, d̂_T)` 0.20, `g_w` ≈ 0.20 *(est.)* |
| (f) record | — | every value above, `L*`, `T`, the `d̂_T`, `w_c` and `V` in float64 with digests | — | — |

**If `L* = n_layers − 1`** the layer control (§6) is not evaluable and is recorded so; nothing else changes.

**Reported, with no force** (both models): the full singleton ranking on D1 and on D2; `R_t(L)`; `T`'s value-path
share; every head's attention and `s_h`; an attribution-patching (first-order) head ranking; and the heads that **naive
selections** would pick — the highest attention from `p_t` to `p_c` in any layer (ATTN), the highest direct logit
attribution to `c` at `p_t` (DLA: the median over D1 of the head's output change, projected through the final
LayerNorm at the `one` run's scale and the unembedding onto the noun-mean contrast), and the highest `s_h` in any layer
(TOP). Each naive head outside `T` enters the confirmation through its own read (§6). In 70M the attention-selected head
would be `L05.H07` (0.999), not `L03.H04` (005 A4).

**A robustness map** (a preregistered output, no force): `L*` and `T` recomputed from the saved discovery measurements
with each threshold moved by ±0.1 (0.5, 0.7, 0.70, 0.60) and with the attention threshold at 0, 0.1 and 0.2, one at a
time. The discovery runs the joint patches of every distinct prefix (at most 3 heads) that arises under those three
attention thresholds, on D1 and D2, so that the map is computable.

### 4.4 Step 0: the 70M retrodiction, its read check and the revision cap

MD-1 runs unchanged on 70M with D before any 160M pass. It **passes** if all of these hold:
- (a) passes, `L* = 3` is CONCENTRATED, `T = {L03.H04}` and (d′) passes;
- **the read check:** MD-1's own 70M read, run on D with its matched off-read control (BREAD and BOFF, 144 runs on spent
  frames), gives `N_f > 0` and `S_f > 0` (§8.2's definitions) in at least 30 of 36 D frames each, with medians ≥ 0.5.

`cos(w_c^{MD-1}, w_c^{011})` is reported (011's axis also used `each`/`several` in cue-final frames, which MD-1 cannot
use). The same read is positive-controlled with force on C (PC, §8.5).

**Revision cap.** If the retrodiction fails, MD-1 may be revised **once**, for a stated principle (for example, "the
attention criterion should not exclude heads behind an attention sink"), never to match a 70M number; the revision and
its reason are recorded, and version 2 must pass. A second failure returns the design to the user. An **implementation
defect** (code that does not do what this document says) is fixed, re-reviewed and recorded without counting against
the cap; only a change of rule counts. A version-2 retrodiction and a 70M retrodiction re-run after a defect fix are the
only permitted repeats of a phase. No 160M prompt runs before a version passes, and no revision is allowed after any
160M pass; a defect found after the 160M discovery makes the 160M verdict `NOT_INTERPRETABLE`, and the discovery is
never re-run.

## 5. The read variable and the edits

For a frame, at `RESID_PRE.L*` and `p_c`: `x_ref`, `x_pl` the plain runs' residuals; `Δx = x_pl − x_ref`; `C` the
centring projector (applied to each vector, never across samples); `P_V` the orthogonal projector onto `V`.
- **Read part** `R = P_V Δx` (k = 1: `(Δr/‖w_c‖²)·w_c`, `Δr = ⟨Δx, w_c⟩`), of length `s = ‖R‖`.
- **Off-read part** `off_c = CΔx − R`, `û_off = off_c/‖off_c‖`; overshoot flagged when `‖off_c‖ < s`, as in 101.
- **The read vector without the head's write axes:** `R_⊥ = R − P_W R`, where `P_W` projects onto the span of the
  centred write axes `C d̂_T^h`, `h ∈ T` (for 70M, 011's `d̂_T`). The position control's edit is `R̃_⊥ = s·R_⊥/‖R_⊥‖`,
  of the read's own length (§6); `‖R_⊥‖/‖R‖` is recorded (70M: 0.980, constant across frames for one head).
- **Realized read change** of an edit `e` (k = 1): `ρ(e) = −⟨e, w_c⟩/Δr` on the `two` prompt (fraction removed) and
  `⟨e, w_c⟩/Δr` on the `one` prompt (fraction installed), in float64 from the float32 edit. For an equal-length edit along
  a unit direction `u`, `ρ = cos(u, ŵ)`.
- **Baseline directions**, each centred, unit, and oriented so that `⟨u, δ_D⟩ > 0`, where `δ_D` is the mean of `CΔx`
  over D for the cue `two`; all frozen at calibration from D except DX:
  - **DX** (per frame): `Δx̂_c = CΔx/‖CΔx‖`, the frame's own cue change;
  - **MD**: `δ_D/‖δ_D‖`, the mean cue difference;
  - **PC1**: the first right-singular vector of the 108 centred cue changes on D (`two`, `three`, `many` against `one`),
    stacked without subtracting their mean;
  - **LDA**: `(Σ_W + λI)⁻¹(μ_pl − μ_sg)` with the classes the centred `x(p_c)` of the `one` runs (36) and of the plural
    runs (108) on D, `Σ_W` the pooled within-class covariance, `λ = tr(Σ_W)/d`;
  - **GRAD**: the centred mean, over D's frames and both prompts, of `∇_x c̄` at `RESID_PRE.L*`, `p_c` (one backward pass
    per prompt; `c̄` the noun-mean contrast at `p_t`);
  - **NAT**: `P_nat` projects onto the top-k right-singular vectors of the same 108 stacked cue changes, k the smallest
    reaching 95 % of the summed squared singular values; `ŵ_nat = P_nat ŵ/‖P_nat ŵ‖`, and the out-of-span direction
    `u_dorm = C(I − P_nat)ŵ`, normalized and oriented so that `⟨u_dorm, ŵ⟩ > 0`. `k` and `‖P_nat ŵ‖` are reported.
  - **W^h** (each other head `h` of `L*`): the recipe of §4(e) applied to `h`, unit, oriented by `δ_D`.
- **The off-read coefficient** of an equal-length edit along a unit direction `u` in frame `f`: `λ_{u,f} = ⟨u, û_off⟩`,
  its component along the frame's own off-read direction per unit of `s` (for DX, `λ = √(1 − ρ²)`).
- **Held-out** `R^(−) = P_{V^(−)} Δx`, `s^(−)`, `û_off^(−)` as above.
- **For k > 1:** `cos(V, V^(−))` is the smallest principal cosine; B's collinearity uses the median of `‖P_V Δx̂_c‖`, the
  cosine between the cue change and `V`; PS and PT are not tested.
- **70M's primary variable** is C004's: 011's `w_c` at `RESID_PRE.L3` (G1 against 101's lock). MD-1's 70M read is the
  positive control (PC).

Every edit is an exact REPLACE of one residual vector, through the existing intervention with its landing and
zero-outside-change checks; every arm is one forward pass reading all 79 contrasts at `p_t`, and also records the KL
divergence of the full next-token distribution at `p_t` from the arm's own prompt run, the summed probability change of
non-noun tokens, `T`'s attention row and `⟨ΔT, d̂_T⟩` at `p_t`, and the edit's post-LayerNorm footprint
`‖γ ⊙ e‖/σ(x′)` at the edited position.

## 6. The arms

All arms run in every frame of D (calibration) and C (stage 2), for the cue `two`; stratum arms for `three` and `many`.
Arms come in three classes, which decide what a gate failure voids (§9).

**Verdict arms** (a gate failure makes the label `NOT_INTERPRETABLE`):

| arm | prompt | edit | family |
|---|---|---|---|
| REF, PL, NOOP | `one`, `two`, `two` | none; none; `x_pl` replaced by itself | references; G3 |
| NEC-READ, SUF-READ | `two`, `one` | `x_pl − R`; `x_ref + R` | R, I, M |
| NEC-OFF, SUF-OFF | `two`, `one` | `x_pl − s·û_off`; `x_ref + s·û_off` | R, I (matched control) |
| NEC-PTX, SUF-PTX | `two`, `one` | `R̃_⊥` (the read's length) subtracted from / added to `RESID_PRE.L*` at **`p_t`**, with `T`'s outputs at `p_t` clamped to their unedited values | position |
| SUF-NEG | `one` | `x_ref − R` | A_neg; ladder rung ρ = −1 |

**Qualifier arms** (a gate failure voids only the qualifier they serve):

| arm | prompt | edit | qualifier |
|---|---|---|---|
| NEC-Lq, SUF-Lq, q ∈ {−0.5, 0.25, 0.5, 0.75}; NEC-AMP | `two`, `one`; `two` | `x_pl − q·R`; `x_ref + q·R`; `x_pl + R` (rung ρ = −1) | PS, PT |
| NEC-u, SUF-u for u ∈ {DX, MD, GRAD} | `two`, `one` | `x_pl − s·u`; `x_ref + s·u` (equal length) | B (DX), PS, PT |
| NEC-HREAD, SUF-HREAD, NEC-HOFF, SUF-HOFF | `two`, `one` | READ and OFF with `R^(−)`, `s^(−)`, `û_off^(−)` | H |
| 70M only: NEC/SUF-BREAD, NEC/SUF-BOFF | `two`, `one` | READ and OFF with MD-1's 70M read | PC |

**Secondary arms** (a gate failure voids that arm alone):

| arm | edit | purpose |
|---|---|---|
| NEC-PT, SUF-PT | the full `R` at `RESID_PRE.L*`, `p_t`, unclamped | the total effect at `p_t` (est. 70M `Z′` near 0.4) |
| NEC-ABH-PT, SUF-ABH-PT | the full `R` at `p_t` with `T`'s outputs at `p_t` clamped, both ways | the self-read and query routes |
| NEC/SUF-WPT | `∓P_W R` at `RESID_PRE.(L*+1)`, `p_t` | the write-axis route |
| PC-SWAP-PL, PC-SWAP-REF | the whole `x(p_c)` from the other prompt | share through `p_c` |
| NEC/SUF-PC1, NEC/SUF-LDA | equal length `s` | further baselines |
| NEC/SUF-IX-u, u ∈ {MD, PC1, LDA, GRAD} | interchange: `x_pl − ⟨CΔx, u⟩u`; `x_ref + ⟨CΔx, u⟩u` | what a practitioner would run; predicted to pass R and I with edits 2–3× longer *(est.)* |
| NEC/SUF-DX-FP | DX at the smallest positive length whose post-LayerNorm footprint equals READ's | B under a footprint budget |
| NEC/SUF-NAT, NEC/SUF-DORM | `∓(Δr/⟨ŵ_nat, w_c⟩)·ŵ_nat` (moves `r` by exactly `Δr` within the natural span); `∓ s·u_dorm` | C004's subspace-illusion test (B8) |
| NEC/SUF-ISO-j, j = 1 … 8 | length `s` along mean-zero unit directions orthogonal to `V` (SHA-256 counter-mode, tag `102|iso|{model}|{frame_id}|{j}`) | isotropic controls |
| NEC/SUF-W^h, NEC-WS^h | each other head's read: equal length `s` both ways; and the swap of its own coordinate (removal) | selectivity of MD-1's head choice; "dead-salmon" check |
| NEC/SUF-ATTN, -DLA, -TOP | the read of each naive-selected head outside `T` (§4), swapped at its own layer's input at `p_c` | MD-1 against naive head selection, on the outcome |
| HEAD-NEC, HEAD-SUF (+ -V) | `T`'s outputs at `p_t` replaced by the read edit's exact effect on them (as 101) | head share |
| ABH-NEC, ABH-SUF | the read edit at `p_c` with `T`'s outputs at `p_t` clamped | the other readers' share |
| NEC/SUF-SITE | `R` at `RESID_PRE.(L*+1)`, `p_c` | layer control (not evaluable at the last layer) |
| NEC/SUF-PREV | `R` at `RESID_PRE.L*`, `p_c − 1` | the head's attention-gain law |
| NEC-UP | `R` at `RESID_PRE.(L*−1)`, `p_c` (if `L* ≥ 1`); realized `ρ` at `L*` captured | mediation through `r` |
| stratum: PL, NEC/SUF-READ, NEC/SUF-OFF | `three`, `many` against `one` | transfer across cues |

**Fractions:** `F(arm) = Δc(arm)/Δc_full`; `F_rem = F(NEC-READ)`, `F_ins = F(SUF-READ)`.

**Compute.** About 115–130 runs per frame and model, about 4,100–4,700 per model per phase; 70M ≈ 0.07–0.19 s and
160M an estimated 0.2–0.5 s per run (measured in the contract phase). With MD-1 (≈ 6k 70M passes, ≈ 12.4k 160M
passes, plus the map's joint patches), the experiment needs about 3–5 h of CPU in all. No GPU, no cloud cost, no
download.

## 7. Calibration on D

After the 160M discovery record is committed, a calibration phase runs every arm of §6 on D for both models. These data
are spent; the phase is exploratory. A revision here may never touch MD-1 or `T`. It freezes, by fixed rules:
- the baseline directions (MD, PC1, LDA, GRAD), `P_nat`, the other heads' reads and the naive heads' reads;
- **PS's margins:** `ε_rem = max(0.05, e₉₀^rem/4)` and `ε_ins = max(0.05, e₉₀^ins/4)`, where `e₉₀` is the nearest-rank
  90th percentile (33rd of 36) over D of the ladder's **leave-one-rung-out** error — predicting `F(NEC-L50)` from the
  rungs {0, 0.25, 0.75, 1}, and `F(SUF-L50)` likewise. That error spans a gap of 0.5; for a smooth curve it is about
  four times the error of the 0.25-spaced interpolation PS uses, hence the division. No DX, MD or GRAD arm enters `ε`.
  If `e₉₀/4 > 0.10` on either side, PS is uninformative for that model. D's DX, MD and GRAD discrepancies are reported
  as exploratory evidence on H6.
- **PT's pooled dose–response:** for removal and installation, the median over D of `F` at each rung
  ρ ∈ {−1, −0.5, 0, 0.25, 0.5, 0.75, 1}, linearly interpolated. **PT's tolerance** at a given `ρ` is the read's own spread
  between frames: `τ(ρ)` = the nearest-rank 90th percentile over D of `|ladder_f(ρ) − pooled_{−f}(ρ)|`, where
  `ladder_f` is frame `f`'s own interpolated ladder and `pooled_{−f}` the pooled curve without it; floor 0.02. An arm
  whose `τ(ρ)` exceeds 0.20 is uninformative for PT; DX, whose `ρ` varies by frame, uses `τ(ρ_f)` in each frame and is
  uninformative if the median over C of `τ(ρ_f)` exceeds 0.20. The medians over D of the OFF effects,
  `F(NEC-OFF) − 1` and `F(SUF-OFF)`, are frozen for PT's off-read term. The predicted arms' own D errors never enter `τ`, so a biased arm
  fails rather than being absorbed.
- the per-noun margin `ε_noun = max(0.10, e₉₀^noun/4)` from the cell-level leave-one-rung-out error (uninformative above
  0.20).

It reports `Δr`, `s`, `‖off_c‖`, overshoot flags, natural ranges of `r`, every direction's cosine with `ŵ` and its `ρ`,
every edit's Mahalanobis length (D's within-cue covariance) and post-LayerNorm footprint, and every family's exposed
distribution with its sign-test power — for 160M separately on D1 (in-sample to `T`'s selection) and D2. **Revision
triggers,** the only ones: a gate failure; `‖off_c‖ < s` in more than 6 of 36 D frames; a non-finite fraction. A
revision driven by the size of any exposed result is forbidden; an uninformative PS or PT is recorded, not revised.

## 8. Statistics and decision rules

The unit is the frame, n = 36 (C), cue `two`, per model. A frame with `Δc_full > −1` nat counts as a failure in every
count and enters every one-sided median as the worst value; ties count as failures. A count's p-value is its exact
binomial tail under a symmetric sign. Medians have frame-bootstrap 95 % intervals (10,000 resamples, seed 20261015),
with no decision force. The two models' families are separate (method transfer; C004's tests). A family **passes** —
and its hypotheses count as rejected for gatekeeping — only if its count passes Holm and its floor (and, for H,
non-inferiority) holds.

### 8.1 Precondition

At least **30 of 36** C frames with `Δc_full ≤ −1` nat (checked in stage 1); otherwise
`BEHAVIOR_PRECONDITION_NOT_MET`, no family is tested, and stage 2's measurements are reported descriptively.

### 8.2 The families and their order

- **Stage 1 — R and I** (as 101; Holm at 0.025: 26 and 25 of 36). R: `N_f = F(NEC-OFF) − F(NEC-READ)`, count of
  `N_f > 0`, median `N ≥ 0.05`. I: `S_f = F(SUF-READ) − F(SUF-OFF)`, count of `S_f > 0`, median `S ≥ 0.05`.
- **Magnitude M** (a criterion, not a test, applied after stage 1): median `F_rem ≤ 0.5` and median `F_ins ≥ 0.5`.
- **Position:** `Z′_f = min[(1 − F_rem) − 2(1 − F(NEC-PTX)), F_ins − 2·F(SUF-PTX)]`, count of `Z′_f > 0` (the effect of
  `R̃_⊥` at `p_t`, with the head clamped, is less than half the read's effect at `p_c` at equal length, both ways), median
  `Z′ ≥ 0.10`.
  **Not evaluable as a site test** if the median `‖R_⊥‖/‖R‖` on D (§4 (e‴)) is below 0.5 — that is, if the read
  direction is nearly the head's own write axis.
- **Direction:** count of `A_neg = Δc(SUF-NEG) > 0` (nats), no floor.
- **B:** `B_f = min(F(NEC-DX) − F_rem, F_ins − F(SUF-DX))`, count of `B_f > 0`, median `B ≥ 0.10`.
- **H:** `H_f = min(F(NEC-HOFF) − F(NEC-HREAD), F(SUF-HREAD) − F(SUF-HOFF))`, count of `H_f > 0`, median `H ≥ 0.05`,
  **and non-inferiority**: `F(NEC-HREAD) − F_rem ≤ 0.10` and `F_ins − F(SUF-HREAD) ≤ 0.10` in at least 26 of 36 frames,
  with both median differences ≤ 0.10. `cos(V, V^(−))` is reported; at ≥ 0.98 the H component carries the suffix
  `_NEAR_REDUNDANT`.

**The order differs by model, by design:**
- **160M (serial gatekeeping, each stage at 0.025, Holm 26/25 within a stage):** stage 1 R and I; stage 2 position and
  direction (the verdict's remaining gates); stage 3 B and H (the qualifiers). A later stage is tested only if every
  family of the stage before it passes, so the qualifiers never move a gate's threshold. A position family that is not
  evaluable counts as passed for gatekeeping only, and the verdict records it (§8.6).
- **70M (stage 1, then one Holm stage at 0.025 over position, direction, B and H: 26, 26, 26 and 25 of 36 by rank):** 70M's
  purpose is C004's Level-4 battery, in which H tests the top confounder; a failed position test must not leave H
  untested.

Holm's thresholds are by rank: the smallest p-value is compared with α/m, the next with α/(m−1), and so on, not one
threshold per family. A family that is not evaluable is dropped from its stage, and Holm runs over the rest (three
families: 26, 26 and 25 of 36; two: 26 and 25; one: 25). Both orders keep the familywise error at 0.025 per model.

### 8.3 PS — projection sufficiency, with fixed margins (k = 1; evaluated if R and I pass)

- **The ladders.** Removal: `{(−1, F(NEC-AMP)), (−0.5, F(NEC-L−50)), (0, 1), (0.25, F(NEC-L25)), (0.5, F(NEC-L50)),
  (0.75, F(NEC-L75)), (1, F_rem)}`; installation: `{(−1, F(SUF-NEG)), (−0.5, F(SUF-L−50)), (0, 0), (0.25, F(SUF-L25)),
  …, (1, F_ins)}`; linear interpolation on [−1, 1], which covers every equal-length edit. The margins are calibrated on
  [0, 1]; on [−1, 0] the rungs are 0.5 apart, so a prediction there carries up to about four times the margin's
  interpolation error, which is stated with every result at `ρ < 0`.
- **The predictions,** for each equal-length edit `u ∈ {DX, MD, GRAD}`: `F̂_rem(u) = ladder_rem(ρ_u) +
  λ_{u,f}·(F(NEC-OFF) − 1)` and `F̂_ins(u) = ladder_ins(ρ_u) + λ_{u,f}·F(SUF-OFF)`. The edit's component along the
  frame's own off-read direction is credited with that frame's measured OFF effect, scaled linearly; every other
  component is predicted inert. Without the term, 101's near-inert remainder (`F_ins_off` −0.033; DX's off-read length
  ≈ 0.91–0.95·s, MD's ≈ 0.91·s in 70M) would fail PS without any hidden channel.
- **Agreement.** A frame agrees for `u` if `|F(NEC-u) − F̂_rem(u)| ≤ ε_rem` and `|F(SUF-u) − F̂_ins(u)| ≤ ε_ins`.
- **PS passes** if, for each of DX, MD and GRAD, at least **27 of 36** frames agree and the median signed deviation
  `F − F̂` lies within **±0.05** on each side. A frame **cannot be evaluated** if its `Δc_full > −1` nat or an arm its
  prediction needs is voided by a gate; for the signed median it is entered once as +∞ and once as −∞, and both medians
  must lie within the band. If the margins are uninformative (§7), the component is
  `PROJECTION_SUFFICIENCY_NOT_EVALUABLE`. GRAD is the adversarial edit: its components outside the
  read are where a hidden channel would act.
- The same statistic is reported, with no force, for every secondary edit (PC1, LDA, NAT, DORM, ISO, W^h, UP with its
  realized `ρ`).

### 8.4 PT — the D-calibrated per-frame table (k = 1; stage 1)

After the lock, stage 1 runs REF, PL and the stratum PL prompts on C (unedited), computes every primary edit's `ρ` per
frame, and predicts `F` for NEC/SUF-READ, -DX, -MD and -GRAD from D's pooled dose–response at that `ρ`, plus, for DX,
MD and GRAD, `λ_{u,f}` times D's median OFF effect (§7) — both known before any edit. DX's prediction is frame-specific
through `ρ` and `λ`; MD's and GRAD's through `λ` only; READ's is one number, and PT tests whether fresh frames stay
within the read's own between-frame spread around it. The table (the predictions, the `ρ`s,
the tolerances and the precondition) is written, digested and **committed by the user before stage 2 runs any edit**;
stage 2 refuses to start otherwise. **PT passes** if every informative arm has at least **27 of 36** frames within
`τ(ρ)`; it is not evaluable if more than half the arms are uninformative.

### 8.5 PC — the positive control (70M)

MD-1's own 70M read, with its own matched off-read control, is scored by stage 1's rules (R and I, Holm 26/25 at
0.025, medians ≥ 0.05) as a separate family: `PC_PASSED`, `PC_FAILED` or `PC_NOT_EVALUABLE` (70M's precondition on C
fails, a 70M verdict-arm gate fails, or a qualifier-arm gate
failure). A failed or unevaluable PC is appended to every 160M verdict that involves a read
(`METHOD_POSITIVE_CONTROL_FAILED` or `…_NOT_EVALUABLE`), which then cannot be read as a statement about MD-1; it is not
appended to a discovery stop.

### 8.6 Labels and the 160M verdict

Per model, a compound label `PRIMARY | MAGNITUDE | POSITION | DIRECTION | B | H | PS | PT | PER_ITEM` (70M adds `| PC`;
160M after a discovery stop is `DISCOVERY_STOPPED`).

| component | values |
|---|---|
| PRIMARY | `NOT_INTERPRETABLE` (a verdict-arm gate failed), `BEHAVIOR_PRECONDITION_NOT_MET`, `READ_EFFECTS_NOT_ESTABLISHED`, `READ_REMOVAL_ONLY`, `READ_INSTALLATION_ONLY`, `READ_EFFECTS_ESTABLISHED` |
| MAGNITUDE | `READ_CARRIES_HALF_OR_MORE`, `READ_PARTIAL`, `NOT_REACHED` |
| POSITION | `POSITION_SPECIFIC`, `POSITION_SPECIFICITY_NOT_ESTABLISHED`, `NOT_EVALUABLE_AS_SITE_TEST`, `NOT_REACHED` |
| DIRECTION | `REVERSAL_DIRECTIONAL`, `REVERSAL_NOT_ESTABLISHED` (not signed beyond the natural range), `NOT_REACHED` |
| B | `PER_LENGTH_ADVANTAGE`, `NO_ADVANTAGE_COLLINEAR` (median `cos(CΔx, ŵ)` ≥ 0.9), `NO_ADVANTAGE`, `NOT_EVALUABLE`, `NOT_REACHED` |
| H | `HELD_OUT_AXIS_NONINFERIOR`, `HELD_OUT_AXIS_NOT_ESTABLISHED` (either with `_NEAR_REDUNDANT`), `NOT_EVALUABLE`, `NOT_REACHED` |
| PS | `PROJECTION_SUFFICIENT`, `PROJECTION_SUFFICIENCY_NOT_SUPPORTED`, `PROJECTION_SUFFICIENCY_NOT_EVALUABLE`, `NOT_TESTED_MULTI_HEAD`, `NOT_REACHED` |
| PT | `FRAMES_WITHIN_SPREAD`, `FRAMES_NOT_WITHIN_SPREAD`, `PT_NOT_EVALUABLE`, `NOT_TESTED_MULTI_HEAD`, `NOT_REACHED` |
| PER_ITEM | `PER_ITEM_COMPLETE`, `PER_ITEM_INCOMPLETE`, `NOT_EVALUABLE` |

**The 160M verdict**, always with the scope string *"MD-1 v{n}; coordinated `one`/`two` noun-number agreement; one
template; Pythia-70M-deduped → Pythia-160M-deduped; the read-discovery recipe, not the decompiled programs"*:

| outcome | verdict | what it answers |
|---|---|---|
| a verdict-arm gate fails | `NOT_INTERPRETABLE` | nothing |
| (a) fails on D | `BEHAVIOR_ABSENT_160M` | nothing about MD-1 |
| a discovery stop | `MD1_DISCOVERY_STOPPED_<NOT_CONCENTRATED \| NO_COMPACT_READ \| NOT_REPLICATED>` | **H1 is answered negatively for MD-1 as frozen** |
| C precondition fails | `BEHAVIOR_PRECONDITION_NOT_MET_ON_C` | nothing about MD-1 |
| R and I do not both pass | `MD1_READ_EFFECTS_NOT_ESTABLISHED_160M` (with `_REMOVAL_ONLY` or `_INSTALLATION_ONLY` when one passes) | H1 negative: the read did not pass R and I on fresh 160M frames |
| R, I pass; M fails | `MD1_READ_PARTIAL_160M` | H1 negative on magnitude |
| R, I, M pass; position or direction fails | `MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M` (the failing component named) | H1 holds causally; H2 or H3 negative |
| R, I, M, direction pass; position not evaluable | `MD1_READ_TRANSFERS_TO_160M_POSITION_UNTESTED`, with the qualifiers | H1 and H3 supported; H2 untestable for this head |
| R, I, M, position and direction pass | `MD1_READ_TRANSFERS_TO_160M`, with B, H, PS, PT and PER_ITEM | H1–H3 supported within scope |

No label says that a variable has no causal role.

### 8.7 Individual predictions

- **Per frame, with force:** PS (§8.3, each frame's own ladder) and PT (§8.4, committed before the edits).
- **Per noun, recorded as `PER_ITEM_COMPLETE` or `PER_ITEM_INCOMPLETE`, no force** (the 79 nouns share frames and are
  correlated): over cells (frame, noun) with the noun's PL shift ≤ −1 nat, the share with `|F_fn(NEC-READ)| ≤ 0.2` and
  the share with `|F_fn(SUF-READ) − 1| ≤ 0.2`, each **≥ 0.80**; at most **4** of 79 nouns with median
  `F_fn(SUF-READ)` below 0.8 and a frame-bootstrap upper bound below 0.9; noun-level PS on DX within `ε_noun` in a
  share **≥ 0.75** of cells. `NOT_EVALUABLE` if fewer than 300 cells qualify.
- **The stratum** (`three`, `many`): R's and I's counts and medians per cue, as 101's stratum, descriptive.
- **70M's H against MD-1's own read:** H's statistics are also reported with BREAD/BOFF in place of READ/OFF, separating
  the change of cue from the change of recipe (011's axis also used `each`/`several`).
- **Descriptive:** Spearman across frames of `F(NEC-DX)` against PT's prediction.

### 8.8 Power and what to expect

- **Per count:** at 80 % of frames with the predicted sign, 26/36 passes with probability 0.911 and 25/36 with 0.958
  (75 %: 0.725, 0.833; 70 %: 0.466, 0.609).
- **Per Holm stage of two families** at 80 %: 0.915; **the 160M verdict** (stages 1 and 2) about **0.84**; **70M's
  four-family stage** about 0.83 (simulation). The minimal effect of interest is a per-frame success probability of 0.8.
- **70M expectations (est.):** R, I, M and the position test (with the head clamped and its write axis removed) well
  above threshold; the unclamped `p_t` edit near `Z′` 0.4 (`g_w` ≈ 0.20); B around 0.36–0.54 against a floor of 0.10;
  PS and PT near their margins on the installation side because of the recorded remainder, which the off-read term is
  meant to absorb (without it, PT on SUF-DX would fall outside 0.05 in about 10 of 36 frames *(est.)*). 70M's
  Level-4 value lies in H, PS, PT, the position test and the NAT/DORM arms. For 160M nothing is known.

### 8.9 Baselines and naive selections (preregistered, no force)

- **Per baseline,** for u ∈ {MD, PC1, LDA, GRAD, DX-FP}: the count and median of `B_f^u = min(F(NEC-u) − F_rem,
  F_ins − F(SUF-u))`.
- **Interchange arms:** the counts and medians of `F(NEC-OFF) − F(NEC-IX-u)` and `F(SUF-IX-u) − F(SUF-OFF)`, and the
  median edit length relative to `s`.
- **Selectivity of MD-1's head choice:** the number of frames, read against 26 of 36, in which READ beats the median of
  the other heads' equal-length reads in both directions.
- **Each naive head (ATTN, DLA, TOP) outside `T`:** the medians of its `F_rem` and `F_ins`; the count of frames in which
  `T`'s read beats it in both directions; its edit length; and, if its layer is below `L*`, its realized `ρ` at `L*`.
- **The `p_t` routes:** `Z′` for the unclamped PT arms and for NEC/SUF-ABH-PT, and WPT's effect, against `g_w` and `g_s`.

## 9. Gates

- **G0, discovery identities.** Patching `RESID_PRE.L0` at `p_c` reproduces the other prompt's `Δc` bit for bit (both
  directions, every D frame); the D1/D2 split reproduces from its rule; every discovery number recomputes from the
  saved measurements bit for bit.
- **G1, geometry.** Each `w_c^h` recomputed from the weights and the recorded `d̂_T^h` within 1e-9; `V` orthonormal
  within 1e-12; every ISO and baseline direction unit and mean-zero within 1e-12, ISO orthogonal to `V`; `R_⊥`
  orthogonal to the centred write axes within 1e-9; 70M's `w_c` equal to 101's within 1e-9.
- **G2, the edits.** Landing bit for bit, zero change outside the slice; in float64 from the float32 vector, realized
  read coordinates within 1e-4 of target, centred lengths within 1e-4 relative, parallel/orthogonal within 1e-4;
  realized `ρ` recorded for every edit.
- **G3, the hook path.** NOOP reproduces PL bit for bit; the next-layer residual at the edited position equals `x′` plus
  the block's attention and MLP outputs within the model's tolerance (70M: 1e-4 max-abs).
- **G5, head arms and clamps.** Recomputed or clamped head outputs reproduce the captured ones (70M: attention rows
  1e-4, outputs along `d̂_T` 1e-3, 017's tolerances).
- **160M tolerances** for G3 and G5 are set in the contract phase on the four neutral prompts, as the larger of 70M's
  tolerance and 10× the largest discrepancy measured there for the same identity, and frozen before the discovery.
- **G4** (101's program identities) does not apply: 102 has no decoded program.
- **G6, determinism.** Stage 2's REF and PL runs reproduce stage 1's bit for bit; every result recomputes from the saved
  measurements bit for bit at the report; the committed MD-1 record, discovery record, lock and stage-1 table are
  digest-checked before the phases that depend on them.
- **G7, isolation and accounting.** Every run has a model-scoped, arm-tagged key `model|frame_id|word|token_id|arm`,
  executed once per phase. No C or reserve prompt's **token-id sequence** was **executed** in any earlier ledger
  (005–025, 101, and 102's retrodiction, discovery and calibration ledgers); for earlier ledgers kept only as digests,
  novelty rests on §15's text rule. No 160M run touches a D, C or reserve text before its authorized phase.
- **Which failures void what.** A gate failure on a verdict arm makes the label `NOT_INTERPRETABLE`; on a qualifier arm
  it makes that qualifier `NOT_EVALUABLE`; on a secondary arm it voids that arm alone. Every failure is reported.

## 10. Phases, authorizations and human commits

Each phase runs once (the one exception is a version-2 retrodiction, §4.4), with a read-only AI review between
phases. **Every phase that runs a model needs the user's explicit authorization;** the user commits four records.
1. **Design** (this document): AI reviews; an independent **human expert review is recommended here**, before anything
   is frozen; the user's decision on §14.
2. **Plan and implementation:** new modules only (the pinned modules of 101 and 022–025 are not edited); tier-A and
   tier-B tests on fakes; canonical component labels (`L10.H03`, never `L010.H03`); model-scoped ledgers.
   Implementation review.
3. **Contract** (*authorization 0*): 160M on the four neutral prompts only — architecture (12/12/768/3072), the parallel
   block identity, NOOP, run time, and 160M's G3/G5 tolerances, frozen.
4. **Freeze C** (tokenizer only, after the human linguistic check of §15): `confirmation-v1.json`; committed.
5. **Retrodiction** on 70M (spent D; *authorization 1*), with the read check and the revision cap of §4.4. Review.
   **The user commits the MD-1 record** (source digest, thresholds, D1/D2 lists, retrodiction result).
6. **160M discovery** (MD-1 once on D; *authorization 2*): an integrity-only review (did MD-1 run as committed?). **The
   user commits the discovery record.** A discovery stop ends the 160M part.
7. **Calibration** of both models on D (*authorization 3*): §7's frozen directions, margins, pooled curves and
   tolerances; revision triggers only. Review.
8. **Lock** (weights and committed records only): binds MD-1, the discovery record, C, every direction, margin and
   tolerance, §8 and §9. **The user commits the lock.**
9. **Stage 1** (*authorization 4*): REF, PL and stratum PL on C for both models; the PT table. **The user commits the
   table.**
10. **Stage 2** (*authorization 5*): every arm on C, each model once, under a guarded launcher (101's confirm launcher as
    template; smoke on the smoke-only texts, run on 160M only after the MD-1 commit).
11. **Report and closure,** with an independent AI confirmation review that recomputes every label.

A failure is reported as a failure; no frame is replaced after the freeze; no threshold is revised after an outcome is
seen.

## 11. What each outcome would mean

| 160M verdict | what it would support | what it would not |
|---|---|---|
| `MD1_READ_TRANSFERS_TO_160M` with `PER_LENGTH_ADVANTAGE`, `PROJECTION_SUFFICIENT`, `FRAMES_WITHIN_SPREAD` | a frozen read-discovery recipe found, in a model where the answer was unknown, a cue-position-specific, signed read carrying at least half of the tested shift, more efficient per unit length than the naive direction, sufficient within fixed margins against an adversarial gradient edit, with fresh frames inside the read's own spread — for this behavior and template | generality to other behaviors, model families or templates; anything about the decompiled programs; that the read is the model's algorithm |
| transfers, `NO_ADVANTAGE_COLLINEAR` | the recipe finds the variable, but in 160M the naive direction finds it too: the mechanism adds explanation, not search power | that the recipe is needed to find the direction |
| transfers, `NO_ADVANTAGE` or `PROJECTION_SUFFICIENCY_NOT_SUPPORTED` | `r` is not sufficient within ε at the site; the side, sign and size of the deviation are reported. A subspace claim needs a median absolute deviation above 0.10 | a one-dimensional variable |
| `MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M` (position) | position specificity was not established: with the head clamped and its write axes removed, the read vector at `p_t` had at least half the read's effect in too many frames, or too large a median | the "read of a transport head" reading as established; nor that the read is a generic direction (a failed test is not evidence for the alternative) |
| `MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M` (direction) | the read's reversal was not shown to be signed beyond the natural range of `r` | a signed variable outside the natural range |
| `…_POSITION_UNTESTED` | as transfers, but the read direction is nearly the head's write axis, so position cannot be tested this way | position specificity |
| `MD1_READ_PARTIAL_160M` | the read carries less than half of the shift; transport is shared beyond `T` | a complete read |
| `MD1_READ_EFFECTS_NOT_ESTABLISHED_160M` | the read did not pass R and I on fresh 160M frames | that 160M has no such variable, or that the read has no causal role |
| a discovery stop | a negative answer to H1 for MD-1 as frozen (one consumption layer, ≤ 3 heads); the reported profiles describe the failure | that the behavior has no mechanism |
| `BEHAVIOR_ABSENT_160M`, precondition failures | nothing about MD-1 | — |

For 70M, the components are C004's first tests of position specificity, held-out axis, per-length efficiency,
projection sufficiency, per-frame prediction, the natural-span (subspace-illusion) arms and output specificity (KL). A
failure narrows or contests C004 through its own review; 101's frozen record does not change.

**After 102** (proposals): if 160M transfers, the next test of the recipe is a **different behavior** with MD-1 frozen
and applied unchanged, then a second model family or seed (for example a PolyPythias 70M seed, after checking its data
variant) and a negative-control checkpoint on which MD-1 should stop. The reserve frames serve a replication within this
behavior.

## 12. What is definitional, what is implied, and what is at risk

- **Definitional, given the head:** that editing `⟨x, w_c⟩` moves the head's output along `d̂_T`, and that edits
  orthogonal to `w_c` do not, to first order. *Post hoc* (X101-2): `w_c ≈ Kδ` (cos 0.95), the mean cue change through the
  head's read metric; an edit along `w_c` writes `M d̂_T`, 0.34 of whose norm is off `d̂_T`; and `cos(ŵ, d̂_T)` = 0.20.
- **Predicted by the mechanism itself, and therefore removed from the position gate:** the read vector written at `p_t`
  acts through the head's own write axis, its self-attention and its query (re-check SHOULD 1). The gate clamps the head
  and removes the write axes; the unclamped arms measure these routes as secondary records.
- **Largely implied once the discovery and R/I pass:** B follows from geometry and the inert off-read part (it measures
  per-length efficiency); H is near-redundant when the numeral axes are collinear; the layer control is bounded by
  MD-1's own layer rule (hence secondary).
- **At risk, and not bounded by MD-1:** the discovery itself (layer, heads, replication); R, I and M on fresh frames;
  the position gate; A_neg; PS against the adversarial GRAD and the fixed MD edits; PT; the positive control and the
  70M read check; the naive-selection reads.

## 13. Risks

- **Distributed or redundant transport in 160M** (12 heads per layer): MD-1's scope (one layer, ≤ 3 heads) may not hold;
  recorded through the stop labels, the profiles and the robustness map.
- **Attention sinks** could hide a genuine reader: the attention filter is 0.1, and the map reports 0 and 0.2.
- **The winner's curse** over 144 heads: the D1/D2 rule; full rankings published; calibration reported by split.
- **Rank-1 adequacy:** the P1 diagnostic; PS and PT are not tested for k > 1.
- **A copy-like head** (read direction near its write axis) makes the position gate untestable; preregistered as
  `NOT_EVALUABLE_AS_SITE_TEST`.
- **Self-repair** in a deeper model would weaken R relative to I.
- **Saturation** at larger `|Δc_full|`: A_amp only enters as a ladder rung; A_neg is the direction gate.
- **Overshoot** if the read is a larger share of `Δx`: flagged.
- **Numerics:** 160M tolerances are measured and frozen in the contract phase; a failure is an incident.
- **Selection on 70M** of the template, cue pair and nouns favours transfer; stated in every scope.
- **Not blind in authorship:** the operator knows 70M's answer. Mitigations: MD-1 committed by the user before any 160M
  pass; mechanical execution under a guarded launcher; every head's scores, the robustness map and every forking path
  published; the user commits the discovery record.
- **Code hazards:** pinned module blobs; label formats; model-free ledger keys in older code; the 160M cache's missing
  `refs/main`.

## 14. Decisions for the reviewer

- **D1. Scope:** the 160M recipe-transfer test and the 70M battery in one experiment, with separate families.
- **D2. MD-1's rules:** CONCENTRATED at 0.5/0.7; attention ≥ 0.1; joint recovery ≥ 0.70 on D1 and ≥ 0.60 on D2; k ≤ 3;
  medians; the revision cap; the 70M read check (30/36, medians ≥ 0.5).
- **D3. Position:** the gate uses `R̃_⊥` (the read vector without the head's write axes, at the read's length) at `p_t`
  with the head clamped (floor 0.10), because the mechanism itself predicts a non-zero effect for the raw vector at `p_t`
  (70M est. `Z′` ≈ 0.4); not evaluable if `‖R_⊥‖/‖R‖` < 0.5; the raw and route-separating arms secondary; the layer
  control secondary.
- **D4. Direction:** A_neg as a gate; A_amp as a ladder rung only.
- **D5. B** as a per-length-efficiency qualifier, with the interchange and footprint forms secondary (§8.9).
- **D6. H** with non-inferiority at 0.10.
- **D7. PS** with fixed margins `max(0.05, e₉₀/4)`, ladders on [−1, 1] with a rung at −0.5, every edit's prediction
  including its component along the frame's own off-read direction credited with the frame's measured OFF effect, and a
  signed criterion. The alternative is the ladder alone, with 70M then predicted near 26 of 36 on DX.
- **D8. PT** with the read's between-frame spread as tolerance and D's median OFF effect as the off-read term, committed
  by the user before the edits.
- **D9. The 70M positive control** with force on the verdict's interpretation, plus the read check in the retrodiction.
- **D10. Frames:** C = 101's 37–60 and the first 12 eligible, unflagged, kept candidates of 61–112, after a human
  linguistic check of every candidate that could enter C (§15).
- **D11. Per-item criteria** secondary, without force.
- **D12. A second held-out model or a negative-control checkpoint now** (needs a download), or later as proposed.
- **D13. Gatekeeping:** serial for 160M; one four-family Holm stage for 70M.
- **D14. Authorizations:** six model-running phases (contract, retrodiction, discovery, calibration, stage 1, stage 2),
  each authorized separately, and four user commits.

## 15. The frames

**C = 101's candidates 37–60** (frozen eligible in 101's `confirmation-v1.json`, never executed) **and the first 12
eligible, unflagged candidates of 61–112 below**, in order, chosen by the tokenizer only under 101 §11's rules plus: the
adjective is none of 101's 60 candidates' adjectives, the text equals none of them, and the candidate is not on the
reserve's flag list below. A tokenizer-only pre-check (no model;
2026-10-15) found all 52 new candidates eligible, so C would take 61–72; the freeze re-checks and decides.

**The human linguistic check,** before the freeze, covers in one pass every candidate that could enter C: 37–60 and every
unflagged candidate of 61–112. A frame whose adjective reads in it as a noun or an adverb, or whose verb invites a
reading other than a plural object, is replaced by the next eligible, unflagged, kept candidate of 61–112, in order; the
check and its outcome are committed with the freeze. With 60 checkable candidates for 36 slots, a shortfall needs more
than 24 flags; if one occurs, the freeze writes nothing and the design is revised before any C prompt runs.
- **AI flags for the check** (an AI judgment, not a decision): 101's 39 `lush` and 58 `fast` (noun readings); 41
  `quick`, 43 `slow`, 48 `real` and 50 `early` (adverb readings, "picked one early"); 44 `told` and 53 `met`
  (reciprocal readings, "met one…"); arguably 37 `sick`, 49 `lost` and 55 `pretty`. 101 executed only its frames 1–36,
  so no outcome on 37–60 exists; frame 21 (`hugged`) is the only executed frame with a reciprocal-capable verb.
- **Revisions 2 and 3** replaced 65 `tender`, 69 `plain`, 70 `vintage`, 71 `antique` and 72 `hollow` (noun readings) and
  changed two verbs that invite a reciprocal reading ("shook one…", "greeted one…"): 65 now `swept`, 71 `hired`.
- **The new adjectives of 61–72** — `bulky`, `muddy`, `dusty`, `tasty`, `sandy`, `hot`, `lively`, `loyal`, `icy`,
  `rocky`, `bald`, `slender` — are plain attributive adjectives here (AI judgment).
- **Flagged in the reserve, skipped by the selection and the replacement rule, and to be replaced before any later use:**
  73 `groomed` and 80 `hugged` (reciprocal readings); 81 `solid`, 82 `delicate`, 83 `strong`, 85 `tart`, 86 `weak`, 87
  `sore`, 88 `healthy`, 89 `compact`, 93 `short`, 95 `poor` and 96 `rich` (noun readings); arguably 74 `skinny`, 84
  `mild` and 92 `floral`. Unflagged replacements are therefore, in order: 75, 76, 77, 78, 79, 90, 91, 94 and 97–112.

| # | text | # | text |
|---|---|---|---|
| 61 | Abe and Cara loaded {cue} bulky | 79 | Toby and Vera fixed {cue} twisted |
| 62 | Bart and Della rinsed {cue} muddy | 80 | Wade and Zoe hugged {cue} stuffed |
| 63 | Cody and Erin wiped {cue} dusty | 81 | Yuri and Alma lifted {cue} solid |
| 64 | Drew and Fiona baked {cue} tasty | 82 | Zane and Bess carried {cue} delicate |
| 65 | Evan and Gail swept {cue} sandy | 83 | Abel and Edna hired {cue} strong |
| 66 | Frank and Hazel roasted {cue} hot | 84 | Boyd and Faith chose {cue} mild |
| 67 | Glen and Ida raised {cue} lively | 85 | Chad and Iva picked {cue} tart |
| 68 | Hal and Joy rescued {cue} loyal | 86 | Dale and Jean nursed {cue} weak |
| 69 | Ike and Kay crossed {cue} icy | 87 | Earl and Lily treated {cue} sore |
| 70 | Jay and Lena climbed {cue} rocky | 88 | Ford and Nina adopted {cue} healthy |
| 71 | Kirk and Mae hired {cue} bald | 89 | Grant and Pearl bought {cue} compact |
| 72 | Lars and Nora planted {cue} slender | 90 | Heath and Rae replaced {cue} dim |
| 73 | Milo and Opal groomed {cue} curly | 91 | Ivan and Sage painted {cue} spotted |
| 74 | Nick and Pam fostered {cue} skinny | 92 | Joel and Tia sewed {cue} floral |
| 75 | Otto and Ruth kept {cue} cracked | 93 | Kurt and Willa returned {cue} short |
| 76 | Pat and Rhea sanded {cue} scratched | 94 | Lane and Wren hushed {cue} noisy |
| 77 | Reed and Sky stacked {cue} folded | 95 | Mitch and Bree helped {cue} poor |
| 78 | Sid and Tara tied {cue} rolled | 96 | Noel and Cass met {cue} rich |

Added in revision 5 (pre-screened: no noun or adverb readings, no reciprocal verbs; AI judgment):

| # | text | # | text |
|---|---|---|---|
| 97 | Owen and Paige adopted {cue} playful | 105 | Colin and Daisy bought {cue} silly |
| 98 | Rhys and Tessa hosted {cue} grateful | 106 | Derek and Elise hired {cue} tough |
| 99 | Sean and Ursula designed {cue} elegant | 107 | Felix and Gemma fed {cue} tame |
| 100 | Troy and Viola trained {cue} handsome | 108 | George and Hilda visited {cue} elderly |
| 101 | Victor and Wanda planted {cue} lovely | 109 | Henry and Irene scrubbed {cue} filthy |
| 102 | Wyatt and Xena interviewed {cue} hopeful | 110 | Isaac and Julia mended {cue} ragged |
| 103 | Zeke and Amber spent {cue} sunny | 111 | Jason and Kelly chased {cue} greedy |
| 104 | Brian and Clara spent {cue} rainy | 112 | Keith and Linda calmed {cue} restless |

## 16. What changed in revision 2 (review 1)

| review 1 finding | change |
|---|---|
| **B1** PS could not fail (ε calibrated on the tested discrepancy; one plane only) | fixed margins from the ladder's leave-one-rung-out error; a signed criterion; MD and the adversarial GRAD added as PS edits |
| **B2** the site control was near-implied by MD-1, could not discriminate a generic direction, mislabelled incompleteness, and passed by construction at the last layer | a position control at `p_t`, both ways, relative form, as the verdict's gate; the layer control secondary; the magnitude criterion M and `MD1_READ_PARTIAL_160M` |
| S1 B follows from geometry | B reframed as per-length efficiency; interchange and footprint arms; orientation rule; GRAD and LDA defined |
| S2 naive head selection barely tested | ATTN, DLA and TOP reads; other heads at equal length both ways plus swaps; an attribution-patching ranking |
| S3 no disruption test in 160M | A_neg as a gate |
| S4 H did not test material loss | non-inferiority at 0.10; `cos(V, V^(−))` |
| S5 Holm coupled the verdict's gate to its qualifiers | serial gatekeeping |
| S6 no prospective individual prediction | stage 1 restored with the PT table, committed by the user |
| S7 MD-1 governance | revision cap; the user commits MD-1 before 160M; the positive control PC |
| S8 MD-1 ambiguities | recovery, medians, Δ, hooks, averaging, P1 R² defined; attention 0.1; robustness map |
| S9 voiding; 160M tolerances; smoke on D | primary-only voiding; contract-phase tolerances; smoke-only texts |
| S10 labels overclaimed | `MD1_READ_TRANSFERS_TO_160M` with a scope string; recipe, not programs; stops named as negative answers |
| S11 C004's open tests missing | NAT and DORM arms; KL and non-noun probability |
| N1–N9 | companion file; P1 reference; D contains 005's frames; five C adjectives replaced; G7 by token sequences; joint power; negative-control checkpoint listed; 70M's Level-4 value located; estimates marked, G4 stated |

## 17. What changed in revision 3 (the re-check)

| re-check finding | change |
|---|---|
| SHOULD 1: the position gate could fail through the head's own routes | the gate edit is `R_⊥` at `p_t` with `T` clamped; `g_w`, `g_s`, `A_tt` and `‖R_⊥‖/‖R‖` recorded at discovery; `NOT_EVALUABLE_AS_SITE_TEST` and `…_POSITION_UNTESTED`; raw PT, ABH-PT and WPT arms secondary; §11 rows rewritten (§2, §4, §5, §6, §8.2, §8.6, §11) |
| SHOULD 1b: the 0.25 floor re-coupled magnitude and specificity | floor 0.10 |
| SHOULD 2: PS's margin set by curvature; edge rules; over-reading | `ε = max(0.05, e₉₀/4)`; ladders on [−1, 1] with NEC-AMP and SUF-NEG; DX's prediction includes the frame's measured off-read effect (D7); ±∞ rule for the signed median; `PROJECTION_SUFFICIENCY_NOT_SUPPORTED`; §11 row rewritten |
| SHOULD 3: PT frame-independent; tolerance absorbed bias | `τ(ρ)` from the read's between-frame spread; H7 and §11 reworded ("D-calibrated", "within the read's spread") |
| SHOULD 4: `MD1_READ_NOT_CAUSAL_160M` contradicted the no-null-claim rule | `MD1_READ_EFFECTS_NOT_ESTABLISHED_160M` with removal-only and installation-only variants |
| SHOULD 5: baseline and naive-selection statistics missing | §8.9 |
| SHOULD 6: the positive control came after the one 160M discovery | the read check (BREAD/BOFF on D) joins the retrodiction's pass rule; defects separated from revisions |
| NOTE 1 power | 0.84 for the 160M verdict; 0.83 for 70M's four-family stage |
| NOTE 2 contract phase; neutral prompts; smoke timing; repeat exception | the contract is authorization 0; neutral defined; smoke on 160M after the MD-1 commit; the version-2 retrodiction is the one permitted repeat |
| NOTE 3 robustness map not computable | the discovery runs the prefixes' joint patches for attention 0, 0.1 and 0.2 |
| NOTE 4 open definitions | centring per vector; `u_dorm` and W^h orientation; DLA's data; `γ_L`; DX-FP's root; k > 1 rules |
| NOTE 5 label gaps | `NOT_REACHED`/`NOT_EVALUABLE` values; `DISCOVERY_STOPPED`; PC values; PC not appended to stops; `_NEAR_REDUNDANT`; `READ_CARRIES_HALF_OR_MORE` |
| NOTE 6 voiding | verdict, qualifier and secondary arm classes |
| NOTE 7 G7 wording | "executed in any earlier ledger" |
| NOTE 8 frames | 65 and 71 verbs changed; the human check covers all 36 C frames with a replacement rule; AI flags for 37–60; the reserve's flag list completed; flagged reserve frames skipped |
| NOTE 9 gaps | the AUROC removed; stratum statistics; H against BREAD for 70M |
| NOTE 10 in-sample calibration | 160M's calibration reported for D1 and D2 separately |
| NOTE 11 gating order; "rejected"; precondition | 70M uses one four-family Holm stage; "passes" defined to include floors; nothing is tested after a failed precondition |
| NOTE 12 A_neg reading; calibration revisions; footprints | DIRECTION failure read as "not signed beyond the natural range"; calibration may not touch MD-1 or `T`; footprints recorded for every edit |

## 18. What changed in revision 4 (the change check of revision 3)

| finding | change |
|---|---|
| SHOULD A: the position gate compared a shorter `R_⊥` at `p_t` with the full `R` at `p_c` | the gate edit is `R̃_⊥ = s·R_⊥/‖R_⊥‖`, at the read's length (§2, §5, §6, §8.2, D3) |
| SHOULD B: PT predicted DX without the off-read term PS adds | PT adds `λ_{u,f}` times D's median OFF effect for DX, MD and GRAD; 70M expectation stated (§7, §8.4, §8.8, D8) |
| N1: dropped families in Holm; thresholds by rank | stated (§8.2) |
| N2: defect re-runs vs the one permitted repeat | a 70M re-run after a defect fix is permitted; a defect found after the 160M discovery makes the verdict `NOT_INTERPRETABLE` (§4.4) |
| N3: ABH-PT needed both directions | NEC/SUF-ABH-PT (§6, §8.9) |
| N4: write axes not centred; 70M's axis | `P_W` projects onto `C d̂_T^h`; 70M uses 011's `d̂_T` (§5, §9) |
| N5: MD's off-read length scored on the ladder alone | one rule for every edit: its component along the frame's `û_off` is credited with the frame's OFF effect (§5, §8.3, D7) |
| N6: the [−1, 0] segment spans a gap of 1 | a rung at −0.5 (NEC/SUF-L−50); the margin's limit at `ρ < 0` stated (§6, §7, §8.3) |
| N7: frames | reciprocal-capable verbs flagged (44, 53 in C; 73, 80 in the reserve); arguable adjectives flagged; flagged candidates skipped by the selection too; the "53 behaved normally" premise corrected (§15) |
| N8: definitions | `Δx̂_c`; "cannot be evaluated"; PS's uninformative label; DX's PT rule; PC's value after a failed 70M precondition or verdict gate (§5, §7, §8.3–§8.5) |
| N9: `MD1_READ_NOT_SPECIFIC_160M` asserted non-specificity from a failed test | renamed `MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M`; §11 reworded (§8.6, §11) |

## 19. What changed in revision 5

- **The frames only.** The implementation plan's re-check (2026-10-15) found that C had no margin: 44 selectable
  candidates for 36 slots, and the AI's eight firm flags on 37–60 for the human check would have left exactly 36.
  Revision 5 adds 16 pre-screened candidates, 97–112 (tokenizer-only pre-check: all eligible under 101 §11's rules, the
  101-adjective and 101-text rules, and with distinct adjectives), extends the selection and replacement rules to
  61–112, and has the human check cover every candidate that could enter C in one pass. 60 candidates can be checked
  for 36 slots.
- Nothing else changed. C is still selected by the tokenizer and the committed human check alone, before any model runs
  on it.

No model is run until the design is decided, the implementation and its review are complete, and the user authorizes
the phase.
