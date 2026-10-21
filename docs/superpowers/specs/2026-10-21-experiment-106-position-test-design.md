# Experiment 106: Do the read heads read the cue, or the previous token? (design)

**Status: revision 4, proposed; it applies the AI re-check of revision 3 (`4e1a9f0`; READY WITH CHANGES for `freeze`,
`reproduce` and `explore`: 0 BLOCKERs, 4 SHOULDs, 8 NOTEs) and the AI implementation re-check of `c425dc7` (GO WITH
FIXES: 0 BLOCKERs, 1 SHOULD, 8 NOTEs). Revision 3 applied the re-check of revision 2 (READY WITH CHANGES for `freeze`
through `lock`, NOT READY for `confirm`) and the implementation review of `8f2a34f`. Every review is recorded verbatim,
with the disposition of every finding, in `2026-10-21-experiment-106-design-reviews.md` and
`2026-10-22-experiment-106-implementation-reviews.md`.** Written by the assistant (Claude) on 2026-10-21/22, after the
user's authorization
([evidence/authorization-2026-10-21.md](../../../experiments/106-position-test/evidence/authorization-2026-10-21.md)).
Nothing in it has run on a model. Every review cited is an AI review, not human validation.

## 1. Why 106

In every frame of 102–105 the number cue (`one` or `two`) is the token directly before the adjective, and the model's
prediction of the noun is read at the adjective (`p_t = p_c + 1`). The reads that MD-2 found attend from the adjective
to the cue, so in those frames reading the cue and attending to the previous token are the same thing. Paper II states
this as its main limit: its heads "cannot be told from previous-token heads". 105's design noted that its frozen code
forces the adjacency (`pm.Frame` admits one token after the cue).

On spent data the read heads attend strongly to the cue at distance 1: in 410M L07.H02 0.805, L07.H10 0.557 and
L17.H04 0.653; in 160M L03.H01 0.862, L07.H07 0.792 and L11.H00 0.999; in 70M L03.H04 0.738 (median attention from the
target to the cue over D's first half; 103's discovery and MD-2 records). Those values fit either reading.

**Q6.** When one number-neutral word stands between the cue and the adjective (`p_t = p_c + 2`), do the read heads
still take the cue's information from the cue's position, or do they carry it, if at all, from the word in between, as a
head that attends to the previous token would?

**Why carrying the effect is not enough.** A head that attends only to the previous token could still carry the cue's
effect at distance 2 if the inserted word's representation has taken up the number from the cue in earlier layers (a
relay). So 106 does not stop at asking whether the heads' outputs still carry the effect. It splits each head's output
at the target by the source position it reads from, separates a source's value from its attention weight, and measures
where the heads attend, against a fixed-offset baseline.

## 2. The manipulation and the frames

**The two distances.** Each frame is used in two forms, which differ by one inserted token:
- distance 1 (`d1`): "A and B <verb> {cue} <adjective>", the template of 102–104, with `p_t = p_c + 1`;
- distance 2 (`d2`): "A and B <verb> {cue} very <adjective>", with `p_t = p_c + 2` and the token " very" at
  `p_m = p_c + 1`.

**Why " very".** It is one token in the GPT-NeoX tokenizer (1077; checked at validate and freeze), it carries no
number, it reads the same with `one` and `two` ("one very lovely ___", "two very lovely ___"), and it keeps the
adjective as the token at `p_t`, so the prediction is still made at the adjective, about the noun after it. It needs
gradable adjectives.

**The sets.**
- **E₆ (exploration):** the frames of 103's C₃ whose adjective the linguistic check marks gradable ("yes"; 19 frames),
  at `d2`. Their `d1` form ran in 103's confirmation, in all three models; at `d2` no model has run them. E₆ is
  exploratory: it rehearses the distance-2 measures and the qualifiers (no distance-1 arm runs on E₆; its distance-1
  plain runs give the weak flags and the attention baseline), gives the point predictions that the lock records, and
  changes no rule of §6. E₆'s `p_c` ranges over 4–7. Its 19 distance-2 sentences, and the gate's two (§7, step 4), are
  new sentences that run tonight with the AI gradability verdict only (E₆) or with no check (the gate's rehearsal, whose
  sentences matter only for the code path); E₆ has no force on any label. The user is shown E₆'s sentences with the C₆
  check, and the user's view is recorded beside it and changes nothing.
- **C₆ (confirmation):** 36 new frames, written for 106, each run once at `d1` and once at `d2` in the confirmation. No
  model has run any of them in either form. The frozen C₆ has `p_c` 6 or 7; a spare used after the user's check can bring
  `p_c` 5 (row 671).

**The candidates for C₆.** 130 rows (601–730), written in four batches. The first batch (601–654) broke the design's own
adjective rule in 26 rows; the later batches were written to the rules, but 19 of their rows still fail them (9 on 101's
earlier-cue rule, 8 on an earlier candidate's adjective, 1 on 025's lists, 1 on 105's prefix rule). The freeze excludes
every ineligible row mechanically. The rules, all checked by `validate` and
`freeze`:
- 101's frozen eligibility at `d1` (`ri.candidate_status`): one/two/three/many share the prefix and the suffix, `p_c`
  from 4 to 7, the adjective a single token that was not an earlier cue (005–025), not a word of 025's lists, not a
  target-noun form and not a number word, and not another 106 row's (the taken map, internal to 106);
- the text and the adjective new against every earlier candidate (101's, 102's new candidates, 103's, 104's, and 105's
  D₂, C₂ and spare rows) and against D's 36 frames (105's rule, extended to 105's rows);
- no prefix token is a target-noun form, a prior noun of 020 or an earlier cue (105's token-level rule; it removes row 696,
  whose verb begins with " arch");
- the `d2` form: for both cues, the sentence's own encoding equals prefix + cue + " very" + adjective, so the inserted
  word is one token at `p_c + 1` and the adjective's token is unchanged at `p_t`.

Names carry no rule: they need not be new, and some rows share a name. Freshness rests on G7's token sequences, as
103's design states (its l.79–81).

**The linguistic check before the freeze (an AI check, a recorded deviation).** Independent AI agents judged every row
in both forms and with both cues: agent A rows 601–654 and C₃'s gradability; agent B rows 655–730 in three rounds; agent C
rows 628 and 630 again (agent A's two rows that the freeze would have taken), so that every row in C₆ was judged under
the explicit distance-2 rules (a resultative or depictive reading that "very" makes more natural, "very" not fitting the
adjective, a noun or adverb reading) and 103's strict reciprocal rule. What each agent was given, and what each saw (no
model output; each session auto-loaded the project's memory index, which holds aggregate results of 005–105 and nothing
about 106), is in the evidence's addendum and the verbatim reports. Their keep/flag decisions are applied as they stand;
a kept row with a "borderline" note is ordered after every kept row without one.

**The freeze** takes the first 36 rows that are eligible, kept and fresh — the rows kept without a note in number order,
then those kept with a note in number order — as C₆, and freezes the rest of that order as the **spares**. A shortfall
stops the freeze before anything is written.

**The user's check before the lock.** The authorization's condition ("the user does the human linguistic check of any
new sentences") is met before `confirm`, the only phase that spends C₆ (the assistant's reading: the night's exploration
does not wait for it). So the lock waits for the user:
- **What the user is shown,** before any exploration result: the 36 frozen C₆ rows (both forms) with the AI verdicts and
  notes, the ordered spares with their notes (spare 637 was judged under agent A's rules only, and its note names a
  resultative reading; spare 671 has `p_c` 5), and E₆'s 19 distance-2 sentences. The 44 rows the AI check flagged are not
  shown and stay excluded.
- **The question,** recorded verbatim: the flag rules of §2's check (either form unnatural; "very" not fitting; a noun,
  adverb, resultative or depictive reading; a verb inviting another object, including 103's reciprocal rule), "judge the
  sentences only, without consulting the exploration's results", and an explicit option to waive the check.
- **The record,** `user-check.json`, committed after an AI integrity review and before the lock: `experiment` "106";
  `kind` "user check of C6"; `checker`; `date`; `instructions` (the question, verbatim); `exploration_results_shown` (true
  or false); and either `waiver` {`text`: the user's words, verbatim} or `answer` (the user's answer, verbatim) with
  `decisions` {row number: {`decision` keep or flag, `reason` (a flag cites a rule), `text` (the row's text)}} for every
  frozen row and any spare the user decided; optionally `e6_view` (the user's view of E₆'s sentences; it changes nothing).
- **The final C₆:** the frozen rows the user keeps, filled to 36 from the spares in their frozen order (each spare that
  is used must have the user's decision); a shortfall stops 106 before the lock.
- **The qualifier on every C₆ label:** "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows;
  AI notes advisory)", or, after a waiver, "C₆ checked by an AI agent only (the user waived the check)". The report
  states it in its heading and on every label.

**Freshness (G7) and the guards, by phase.** No `d1` or `d2` sequence of C₆ or of a spare (with any of the four cues of
102–105) may appear in any executed ledger (005–025, 101–105, and 106's own before `confirm`). The guards (sequences the
Executor refuses to run, a G7 incident):
- always: 102's C and reserve, 104's C₄, 105's D₂ and C₂;
- C₃ at `d1` (four cues): always, except the two reproduction frames' one/two prompts in `reproduce`, and E₆'s 19 frames'
  one/two prompts in `explore` (plain runs only, for the distance-1 weak flags and the attention baseline);
- the gate's D frames at `d2`: always, except their one/two prompts in `reproduce`;
- E₆ (`d2`, four cues): always, except their one/two prompts in `explore`;
- C₆ and the spares (both forms, four cues): always, except the final C₆'s one/two prompts in `confirm`.

## 3. Hypotheses and predictions (before any `d2` prompt has run on any model)

The read sets are frozen from 103: T₇₀ = {L03.H04}, T₁₆₀ = {L03.H01, L07.H07, L11.H00} and T₄₁₀ = {L07.H02, L07.H10,
L17.H04}. Every hypothesis is per model.

**H0, the behavior.** The one→two shift holds at each distance: `Δc_full ≤ −1` nat in at least 30 of 36 C₆ frames
(the precondition, per distance). Prediction: it holds in all three models (agreement across an intensifier is ordinary
English); 70M is the risk at `d2` (its C₄ range was [−5.83, −1.35]).

**H1, the read at distance 1 (a positive control on the new frames).** T `CARRIES` at `d1` on C₆ (103's criterion).
Prediction: yes in all three models, with medians near those of C₃ and C₄ (0.85–0.87).

**H2, the read at distance 2 (the primary question), by source.** At `d2`, T's joint output at `p_t` is split by key
position into four parts: the cue (`p_c`), the inserted word (`p_m`), the target itself (`p_t`, "self") and the prefix
(`s < p_c`). Each part is measured by swapping only its contribution (attention weight and value) between the `one` and
`two` runs (§5): `rec_cue`, `rec_mid`, `rec_self`, `rec_prefix`. The value-only parts at the cue and at the inserted
word (`rec_cueV`, `rec_midV`) swap the value and keep the recipient's attention weight. (The prefix's values are the same
in both runs, which precede the cue, so `rec_prefix` is attention moved to or from the prefix.) The label (§6) says which
position carries the effect; the qualifiers (§6) say whether the heads' attention follows the cue token beyond what its
offset earns, and whether a relay is carried by the inserted word's value.
- **Under the previous-token reading:** T's heads attend at `d2` mostly to " very", the cue's share of their attention
  is no more than the offset-2 share at `d1`, `rec_cue` is near 0, and whatever T still carries comes through `rec_mid`,
  carried by " very"'s value (`RELAY_READ`, value), or through the target or the prefix (`READ_VIA_OTHER_SOURCES`), or is
  lost (`READ_LOST`).
- **Under the cue reading:** T's heads keep attending to the cue at `d2`, beyond what its offset earns and more than to
  " very", and `rec_cue` beats `rec_mid` in at least 27 of 36 frames (`CUE_READ`, content).
- **The assistant's prior, stated before any `d2` run:** no direction is predicted; the readings are about equally
  likely in each model. Point predictions are set in the lock from E₆ (§7), never from C₆.

**H3, the read at distance 2, whole.** T's whole output (all sources) at `d2`: `rec(T)` and `CARRIES`, reported beside
`d1`, paired by frame. Prediction from E₆.

**H4, per head (descriptive, no force).** For each head of each T: its attention from `p_t` to `p_c` and to `p_m` at
`d2`, its attention to `p_c` and to the offset-2 position `p_c − 1` at `d1`, its own qualifier (§6, descriptive), and its
own `rec`, `rec_cue` and `rec_mid` at `d2` (multi-head T only).

## 4. Where the number travels at distance 2 (exploration only, descriptive)

On E₆, per model:
- the residual profile at the cue, `R_c(l)` (MD-1's measure: the residual entering layer `l` at `p_c` replaced by the
  other run's, install and block, at `d2`), and the same at the inserted word, `R_m(l)` (at `p_m`): where the cue
  position stops carrying the effect, and whether the inserted word takes it up;
- every head's attention from `p_t` to `p_c` and to `p_m` at `d2`;
- a second round: for the heads outside T whose median attention to the cue at `d2` is at least 0.1 (at most 32 per
  model, the highest first), their single-head `rec` and `rec_cue`: which heads read the cue at distance 2, if T's do
  not. A second-round head that fails the identity check (§5.6) voids only its own arms.

These describe; they decide nothing, and none of them is run on C₆.

## 5. The measures

**5.1 The frames in code.** `pm.Frame` admits exactly one token after the cue in this template, and it is a bound file
(101's and 102's blob pins, 103's code binding, which 104 and 105 enforce path by path). So 106 adds one new module,
`src/neural_decompiler/position_test.py`, and edits no existing file. Its `GapFrame` is a frozen subclass of
`pm.Frame` with its own check: the template id `coordinated-adjective-gap` (not one of `pm`'s templates, so a gap frame
can never pass for a frame of 102–105), the one/two cue ids, and exactly two tokens after the cue (the inserted word,
then the adjective). It inherits `p_c`, `p_t = p_c + 2`, `prompt_ids` and `to_dict`, so the existing run path
(`pm.capture_prompt` and `pm.run_patched`, through `rt.run_patch` and 102's `Executor`) runs it unchanged; 106's frame
loader builds a `GapFrame` from a record of the gap template (103's builds `pm.Frame` only). A C₆ row's `d1` form is the
frame `ri.candidate_status` builds, renamed; its `d2` form is the `GapFrame` with the same prefix and the suffix (" very",
adjective). The forms have distinct frame ids (`pos-106-d1-{n}`, `pos-106-d2-{n}`; E₆'s `pos-106-e-{C₃ number}`; the
gate's `pos-106-g-{D frame id}`), so ledger keys and G7 tell them apart.

**5.2 The plain runs and their captures.** Each frame's `one` and `two` prompts run once at each distance used,
capturing: every head's result at `p_t` (as 103–105); every layer's attention row at `p_t` (`ATTN_PATTERN.L{l}@p_t`, the
full key row); and the residual entering the layer (`RESID_PRE.L{l}`) at every position `0…p_t`, for the layers of the
split heads (reproduce, confirm) or every layer (explore at `d2`). E₆'s distance-1 plain runs in `explore` capture the
heads' results and the attention rows only. The bridge computes attention eagerly by default, so a captured pattern does
not change the computation; the reproduction (§7, step 4) checks the run path bit for bit against 103's archive.

**5.3 The whole-output patch.** As in 103–105: install is the `one` run with T's head results at `p_t` replaced by the
`two` run's captured results (all of T at once); block is the reverse. `ins`, `blk` and `rec` come from `md2.shares`,
with the mean contrast `c̄` over the 79 scored nouns (`log P(sg) − log P(pl)` at `p_t`); a frame is weak at a distance
when its `Δc_full = c̄(two) − c̄(one) > −1` nat there.

**5.4 The source-split patch.** A head `h = (l, i)` computes at the target `r_h = Σ_s A_h[p_t, s] · v_h(s) · W_O^h` over
the key positions `s ≤ p_t` (the output bias is added after the heads are summed, so it is not part of `r_h`), with
`v_h(s) = LN1_l(x_l(s)) W_V^h + b_V^h`. For a set S of source positions, the split replacement of `h` in a recipient run
R, with donor D (the other cue's run of the same frame at the same distance), is

`r̃_h(S) = r_h^R + Σ_{s ∈ S} [A_h^D[p_t, s] · v_h^D(s) − A_h^R[p_t, s] · v_h^R(s)] · W_O^h` (joint),

and the value-only replacement is `r_h^R + Σ_{s ∈ S} A_h^R[p_t, s] · [v_h^D(s) − v_h^R(s)] · W_O^h` (the recipient's
weight, the donor's value; `ht.ov_levels`' decomposition). `A` is the captured attention row (the model's own softmax);
`v` is recomputed in float64 from the captured `x_l(s)` with the checkpoint's attention LayerNorm and, for the split
heads only, their value and output weights (the tensors `atp.LayerProgram.from_model` reads, with which 102's and 103's
contracts recomputed every head's result on 160M and 410M); the sum is formed in float64, added to `r_h^R` and cast to
float32. The replacement lands through the existing exact-replacement path at `(h, p_t)`, like any head patch. Install
has R = `one`, D = `two`; block the reverse. With S = every position, the joint `r̃` equals the donor's result up to the
recomputation error (checked, §5.6).

The parts, each with install and block, all heads of T at once:
- at `d2`, joint: `cue` (S = {`p_c`}), `mid` (S = {`p_m`}), `self` (S = {`p_t`}) and `prefix` (S = {0, …, `p_c` − 1}),
  which partition the keys; value-only: `cueV` and `midV`;
- at `d1`: `cue` (S = {`p_c`}, descriptive: there it is the previous token);
- in the reproduction's rehearsal only: `all` (every key) and the value-only `prefixV`, which changes nothing (the
  prefix's values are the same in both runs) and so must reproduce the plain contrasts bit for bit.

`rec_<part>` is `md2.shares`' `rec` for the part's patch, with the frame's own `Δc_full` at that distance as the
denominator. As in 103–105's whole patch, the patched results are fixed values computed from the plain runs, so a later
head of T does not respond to an earlier one's patch; the parts need not sum to the whole (§9). For H4 the whole patch
and the joint `cue` and `mid` parts are measured for each head of T alone, when T has more than one head.

**5.5 Attention.** For a head and a frame at a distance, `att(s) = ½(A^one[p_t, s] + A^two[p_t, s])` (103's rule).
Measured: at `d2`, `att_c` (s = `p_c`) and `att_m` (s = `p_m`); at `d1`, `att_c` and the offset-2 baseline `att_b`
(s = `p_c − 1`, the token two before the target in the `d1` frame, which is not the cue). The offset-1-excluded shares
are `s_c(d2) = att_c(d2) / (1 − att_m(d2))` and `s_b(d1) = att_b(d1) / (1 − att_c(d1))`: the offset-2 key's share once
the offset-1 key is set aside. The ratio of two keys' weights does not depend on the other keys; a share counts every key
but the offset-1 key, so for a purely positional head it is nearly the same at both distances (the `d2` form adds one far
key, a small bias toward *positional*; on spent data below 0.01 against the margin of 0.10). The leftovers
`1 − att_c(d1)` and `1 − att_m(d2)` are reported beside the shares; a share whose median leftover is below 0.02 divides by
almost nothing, and its qualifier is *undefined*. T's value in a frame is the mean over its heads. Per head and for T: the median over the
frames that are not weak at that distance, and the paired medians of `att_c(d2) − att_m(d2)`, of `s_c(d2) − s_b(d1)` and
(descriptive) of the raw `att_c(d2) − att_b(d1)`, over the frames weak at neither distance.

**5.6 The split's identity check.** For every plain run of a frame whose split parts are measured, and every split head,
the recomputed result `Σ_s A_h[p_t, s] v_h(s) W_O^h` must match the captured `r_h` within the model's G5 output
tolerance (the Euclidean norm of the difference): 70M `rt.TOLERANCES_70M` (1e-3, a fixed value; 101's calibration
measured 1.1e-5 against it), 160M 102's contract (0.0304), 410M 103's contract (0.0475). The 160M and 410M tolerances
were set for a recomputation that also recomputed `A`; 106 uses the captured `A`, so a pass is expected with a wide
margin. The largest error per model is recorded. A failure voids that frame's split arms of the failing head (accounted,
never run). In the reproduction it stops 106. In `explore`, a void split arm of T stops 106 before the lock, for a
reviewed revision; a second-round head's failure voids only its own descriptive arms. In `confirm` the model's source
label is `SPLIT_NOT_EVALUABLE` (recorded as a split incident), while its whole patch, its `d1` control and its behavior
stand.

**5.7 Where the code lives.** `position_test.py` holds `GapFrame`, the gap-frame builder and its tokenizer check, the
capture sites, the value programs, the joint and value-only split replacements and the identity check, the attention
summaries and §6's label functions. It is pure (no forward pass) and tested with fakes, and the split on a tiny model.
The runner, `experiments/106-position-test/run.py`, runs every forward pass through 102's `Executor` (each round's
ledger written before its runs, exact-once accounting, the G7 guard) and `rt.run_patch`, loads 105's runner (and through
it 104's, 103's and 102's) as a frozen library, and changes none of them. Every patch's tag follows MD-1's grammar
(`MD1|R2|JOINT|<detail>|INS` or `BLK`, with details such as `P6-T-cue` or `P6-RM-L03`; MD-1 has no PROFm kind), so its
ledger key names the frame, the cue and the arm. Everything a model phase can check up front (every snapshot, runtime and
103 archive) is checked before its mark.

## 6. Labels and statistics (C₆ only)

Per model, over C₆'s 36 frames; a weak frame (`Δc_full > −1` nat at that distance) counts as a failure in every count
and takes the worst value in every median (`md2.guarded`), except where a row below says "non-weak medians".
- **Preconditions, per distance:** H0 at `d1` gates the `d1` control; H0 at `d2` gates every `d2` label. A model failing
  H0 at `d2` is `PRECONDITION_FAILED`. A model failing H0 at `d1` only keeps its `d2` labels, qualified.
- **`d1` control (H1):** `md2.carries` on T's whole patch at `d1`. If it is not `CARRIES` (or H0 fails at `d1`), the
  model's `d2` labels are reported with the qualification that T does not carry the effect on C₆ at distance 1.
- **The source label at `d2` (H2), the first matching row:**

| label | condition |
|---|---|
| `CUE_READ` | `rec_cue − rec_mid > 0.10` in at least 27 of 36 frames, and median `rec_cue ≥ 0.30` |
| `RELAY_READ` | `rec_mid − rec_cue > 0.10` in at least 27 of 36 frames, and median `rec_mid ≥ 0.30` |
| `READ_VIA_OTHER_SOURCES` | T's whole patch at `d2` gets any CARRIES label from `md2.carries`, the non-weak medians of `rec_cue` and `rec_mid` are both below 0.30, and the non-weak median of `rec_self` or of `rec_prefix` is at least 0.30 |
| `READ_LOST` | the non-weak medians of `rec_cue`, `rec_mid` and `rec(T)` are all below 0.30 |
| `SPLIT` | otherwise |

  The counts are `md2.beats(rec_cue, rec_mid)` and `md2.beats(rec_mid, rec_cue)` with the margin 0.10. A split arm
  that is void in any frame (§5.6) makes the label `SPLIT_NOT_EVALUABLE`.
- **The qualifiers (fixed now, applied mechanically, from T's mean attention; each head's is reported beside, with no
  force):**
  - `CUE_READ` is *content* when the paired median of `s_c(d2) − s_b(d1)` is at least 0.10 and the paired median of
    `att_c(d2) − att_m(d2)` is above 0; *mixed* when the share condition holds but `att_c(d2) − att_m(d2)` is at most 0;
    *positional* when the share condition fails; *undefined* when a median leftover is below 0.02 (§5.5).
  - `RELAY_READ` is *value* when the non-weak median of `rec_midV` is at least half the non-weak median of `rec_mid`;
    otherwise *attention*. For §8's wording of a *value* relay, the non-weak median of `att_m(d2) − att_c(d2)` is reported
    and decides whether the heads attend mostly to " very".
  - `READ_VIA_OTHER_SOURCES` names the source that reached 0.30: *self*, *prefix*, or both.
- **Whole read at `d2` (H3):** `CARRIES_AT_DISTANCE` if `md2.carries` on T's whole patch at `d2` gives `CARRIES`, else
  `NOT_CARRIED_AT_DISTANCE`; the paired `d2 − d1` differences of `rec(T)` and of `rec_cue` (median and 95 %
  frame-bootstrap interval, over the frames weak at neither distance) are reported, with no force.
- **Statistics:** 27 of 36 frames is an exact one-sided binomial tail of 0.00197 under a sign-symmetric null, below
  every Holm threshold for the six directions over three models at 0.025 (the smallest, 0.025/6, is 0.00417), so a
  count of at least 27 is significant in the family; the p-values and Holm's decisions are reported. Intervals are
  frame-bootstrap 95 % intervals (`md2.bootstrap_interval`, 10,000 resamples, its fixed seed), descriptive.
- **The prediction from E₆:** the lock records, per model, the label and qualifier that §6's rules give on E₆'s `n`
  frames (count threshold `⌈0.75 n⌉`, precondition `⌈(30/36) n⌉`; `md2.carries`' rule with the scaled count, which equals
  `md2.carries` at `n = 36`) and E₆'s medians of `rec(T)`, `rec_cue` and `rec_mid` at `d2`. A model whose exploration
  had an incident, failed E₆'s precondition or had a void split arm of T gets the prediction `NONE`. The report says, per
  model, whether C₆'s label equals E₆'s; the medians are compared descriptively.

## 7. Phases

1. `validate` (no model): inputs, pins, the bound files' digests, the candidates' eligibility in both forms, G7's
   sources (102–105's ledgers, 105's authenticated against 105's committed accounting digests).
2. The linguistic check of the candidates (the AI check of §2, with its addendum), with the gradability list for C₃'s
   adjectives, committed before the freeze.
3. `freeze` (tokenizer only): E₆, C₆ and the spares (both forms of every row) and the gate's frames, their positions and
   G7 (E₆'s, C₆'s and the spares' freshness checked mechanically).
4. `reproduce` (spent data only), per model, after checking every snapshot and 103 archive:
   (a) two C₃ frames outside E₆ (120 and 130) at `d1`: the plain runs and T's whole patch reproduce 103's archived
   contrasts bit for bit with 106's capture sets (each archive's sha256 checked first against 103's
   `confirm-result.json`; 106's tags mapped to 103's `C3-T`), and the joint split with S = every position gives `c̄`
   within 1e-3 nat of the whole patch's in every run;
   (b) a rehearsal of every distance-2 path that `explore` will use, on two D frames' `d2` forms (105's gate frames
   `coordinated-adjective-2`, "small", and `coordinated-adjective-fresh-1`, "plain"; new sequences, in neither E₆ nor
   C₆): the plain runs; T's whole patch; T's joint parts `all`, `cue`, `mid`, `self` and `prefix` and value-only parts
   `cueV`, `midV` and `prefixV`; the first head of a multi-head T alone (whole, cue, mid); the first head outside T alone
   (whole, cue: a second-round arm); `R_m(0)`; and the profile arms `R_c(1)` and `R_m(1)`. `R_m(0)` (" very" is the same
   token in both runs) and `prefixV` must reproduce the plain contrasts bit for bit; S = every position within 1e-3 nat.
   The identity check of §5.6 passes on every plain run. Any failure stops 106 for a reviewed revision. Per model, 72 runs
   (70M) or 84 (160M and 410M).
5. `explore` (E₆, all three models, once), after checking every snapshot and 103 archive: per frame, the `d1` plain runs
   (compared bit for bit with 103's archive; a mismatch stops 106 before the lock) and, at `d2`, §3–§5's measures and §4's
   descriptives; its record.
6. **The user's check of C₆** (§2), shown before any exploration result and committed as `user-check.json` after an AI
   integrity review.
7. `lock` (no model): the final C₆, the sets, §6's thresholds and E₆'s predictions, by sha256. It re-derives from the
   saved measurements the exploration's scores and the fields that gate it (the round-2 heads, the void runs of T, the
   identity maxima, the `d1` comparison with 103's archive), and it refuses without the user's check, after a void split
   arm of T in `explore` (an incident keeps what its model got to), and after a `d1` mismatch with 103's archive.
8. `confirm` (C₆, both distances, all three models, once): §6's labels.
9. `report`: every number recomputed from the saved contrasts, attention rows and identity errors (the scores, the
   answers, the Holm family, the void runs and the identity maxima).

Run counts, per model: explore, per E₆ frame, 18 runs for 70M (`d1` plain 2, `d2` plain 2, T's seven arms) plus 24 profile
runs (42 in round 1), 84 for 160M and 132 for 410M in round 1 (18 per-head runs; 48 and 96 profile runs), plus at most 128
in the second round (at most 260 × 19 = 4,940 on 410M, about 20–25 minutes at 103's rate). Confirm: 22 per frame for 70M
(792), 40 for 160M and 410M (1,440 each). The runner, the launcher and the tests follow 105's: allow-lists, ledgers
written before the runs, sentinels, the memory floor of 2.25 GiB (105's revision 6; the margin is thin on this machine,
so the launcher may refuse at times) and 10 GB of disk, value programs for the split heads only, and refusal to re-run a
once-only phase. The models run 70M, then 160M, then 410M.

## 8. Readings (before any `d2` run)

- **`CUE_READ`, content:** T's signal at distance 2 comes from the cue's position, and T's attention follows the cue
  token beyond what its offset earns (its share at offset 2 exceeds the offset-2 share at distance 1 by at least 0.10)
  and exceeds its attention to " very": with `d1`'s causal results, the heads find the cue token's information beyond
  their positional preference, for this behavior, frames and measure; the "previous-token" limit of 102–105 is lifted
  for that model, within the limit of §9 (avoiding the verb at offset 2 is not told apart from attraction to the cue).
- **`CUE_READ`, mixed:** T's signal at distance 2 comes from the cue's position, and the cue's share beyond its offset
  holds, but the heads still attend more to " very" than to the cue; the limit is narrowed, not lifted.
- **`CUE_READ`, positional:** T's signal at distance 2 comes from the cue's position, but the cue's share at distance 2
  does not exceed the offset-2 share at distance 1 by 0.10 (a local window that reaches two back); the limit is narrowed,
  not lifted.
- **`CUE_READ`, undefined:** the attention left beside the offset-1 key is too small to compute shares; the label stands
  without a qualifier.
- **`RELAY_READ`, value:** the heads carry the relayed signal through " very"'s value. If they also attend more to " very"
  than to the cue (§6), they act at `d2` as previous-token heads on the inserted word's representation, which has taken up
  the cue's number, and paper II's limit becomes its finding for that model; otherwise it is a relay read from " very" by
  heads that do not attend mostly to it, and the limit is narrowed.
- **`RELAY_READ`, attention:** the effect through " very" comes mostly from attention moved to or from it by the cue;
  a relay of its representation is not shown.
- **`READ_VIA_OTHER_SOURCES`:** T carries the effect at distance 2 (any CARRIES label) through the target's own value
  (*self*) or through attention moved to or from the prefix (*prefix*), while neither the cue's nor the inserted word's
  position carries 0.30 of the shift through T. For the multi-layer T of 160M and 410M, *self* can be T's own read in two
  steps: a later T head picking up at `p_t` what an earlier T head wrote there.
- **`READ_LOST`:** neither the cue's nor the inserted word's position, nor T as a whole, carries 0.30 of the shift; the
  effect, if the behavior holds, is carried elsewhere (§4 describes where, descriptively).
- **`SPLIT`:** both routes carry part, or neither clearly; the per-head results (H4) are the reading.

No reading is a claim about the model's algorithm beyond the measured routes, and none generalizes beyond the inserted
word, the behavior and the three models.

## 9. Known limits

- One inserted word (" very") and one template; a different word or a longer gap may behave differently.
- E₆ reuses C₃'s frames, whose `d1` forms ran; it is exploratory by design.
- The source split assigns a head's output at the target to its sources linearly, before the output's downstream
  effects; the downstream effect of each part is measured, and the parts need not sum to the whole.
- For the multi-layer T of 160M and 410M, a later T head's `self` and `prefix` parts can carry what an earlier T head
  wrote at `p_t`, and fixed replacement freezes that path in every split; read H4 with this in mind.
- The offset-2 token at `d1` is the verb (often its last sub-word). A head that avoids verbs reads as *content*; with one
  inserted word, attraction to the cue cannot be told apart from avoidance of the verb. The query also changes between
  the forms: at `d2` the adjective follows " very".
- C₆ differs systematically from D, C₃ and E₆: rare names split into sub-words (27 of 36 frames at `p_c` 7), longer and
  Latinate adjectives, and many multi-token verbs. The paired `d1`/`d2` comparison within C₆ is unaffected, but E₆'s
  predictions may transfer less well.
- The read sets were found at `d1`; heads that read the cue only at `d2` are found, if at all, only descriptively (§4).
- The linguistic check before the freeze is an AI check, and its 44 flags exclude rows the user does not see; the user's
  own check of the rows that reach C₆ comes before the lock (§2). E₆'s distance-2 sentences have the AI gradability check
  only.
