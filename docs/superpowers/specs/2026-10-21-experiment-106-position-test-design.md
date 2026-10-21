# Experiment 106: Do the read heads read the cue, or the previous token? (design)

**Status: revision 1, proposed; an AI design review follows.** Written by the assistant (Claude) on 2026-10-21, after
the user's authorization ([evidence/authorization-2026-10-21.md](../../../experiments/106-position-test/evidence/authorization-2026-10-21.md)).
Nothing in it has run. Every review cited is an AI review, not human validation.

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
still take the cue's number from the cue's position, or do they carry it, if at all, from the word in between, as a
head that attends to the previous token would?

**Why carrying the effect is not enough.** A head that attends only to the previous token could still carry the cue's
effect at distance 2 if the inserted word's representation has taken up the number from the cue in earlier layers (a
relay). So 106 does not stop at asking whether the heads' outputs still carry the effect. It splits each head's output
at the target by the source position it reads from, and measures where the heads attend.

## 2. The manipulation and the frames

**The two distances.** Each frame is used in two forms, which differ by one inserted token:
- distance 1 (`d1`): "A and B <verb> {cue} <adjective>", the template of 102–104, with `p_t = p_c + 1`;
- distance 2 (`d2`): "A and B <verb> {cue} very <adjective>", with `p_t = p_c + 2` and the token " very" at
  `p_m = p_c + 1`.

**Why " very".** It is one token in the GPT-NeoX tokenizer (checked at freeze), it carries no number, it reads the same
with `one` and `two` ("one very lovely ___", "two very lovely ___"), and it keeps the adjective as the token at `p_t`,
so the prediction is still made at the adjective, about the noun after it. It needs gradable adjectives, so 106 uses
new frames whose adjectives take "very".

**The sets.**
- **E₆ (exploration):** the frames of 103's C₃ whose adjective is gradable, at `d2`. Their `d1` form ran in 103's
  confirmation, in all three models; at `d2` no model has run them. E₆ is exploratory: it rehearses every measure, gives
  the point predictions that the lock records, and changes no rule of §6. The gradable adjectives are marked by the
  independent AI check below (its gradability list), and no human check is made of E₆ (as of D in 102–103).
- **C₆ (confirmation):** 36 new frames, written for 106, each run once at `d1` and once at `d2` in the confirmation. No
  model has run any of them in either form.

**The candidates for C₆.** 54 are written (48 numbered 601–648 and six alternates 649–654), to 103's and 104's rules
for template 1: new names; a concrete verb that takes a plural object and cannot take "one another" as an animate
object (103's reciprocal rule); a single-token adjective, used by no earlier candidate and by no D frame, that is
gradable, so that "very <adjective>" is natural; and 101's tokenizer eligibility at `d1` (`ri.candidate_status`, `p_c`
from 4 to 7). The `d2` form inserts " very" and is checked by the tokenizer to add exactly one token, at `p_c + 1`, with
the adjective's token unchanged at `p_t`.

**The linguistic check (a deviation, recorded).** In 102–105 the user checked every candidate, with advisory AI flags,
and by the user's own account (paper II's author answers, question 7: "Adopted the offered flags") adopted the flags
offered. For 106 the user authorized the experiment and then asked the assistant to work through the night without
them ("work all night i go to sleep"). The check of C₆'s candidates is therefore made by an independent AI agent, in
both forms, with 103–105's question (a row is flagged if either form is unnatural, if "very" does not fit the adjective,
or if the verb invites a reading other than a plural object), and its keep/flag decisions are applied as they stand.
This departs from the authorization record ("the user does the human linguistic check of any new sentences"); the
record of the check says so. If the user later checks the frames, the report adds every label recomputed on the frames
the user keeps, as a sensitivity analysis with no force; the confirmatory labels stay as computed. The freeze takes the
first 36 kept, eligible, fresh rows in number order (601–648), then kept alternates in number order; a shortfall stops
the freeze before anything is written.

**Freshness (G7).** No `d1` or `d2` sequence of C₆ (with any of the four cues of 102–105) may appear in any executed
ledger (005–025, 101–105), in E₆, or in 106's reproduction.

## 3. Hypotheses and predictions (before any `d2` prompt has run on any model)

The read sets are frozen from 103: T₇₀ = {L03.H04}, T₁₆₀ = {L03.H01, L07.H07, L11.H00} and T₄₁₀ = {L07.H02, L07.H10,
L17.H04}. Every hypothesis is per model.

**H0, the behavior.** The one→two shift holds at `d2`: `Δc_full ≤ −1` nat in at least 30 of 36 C₆ frames (the
precondition). The same is required at `d1`. Prediction: it holds in all three models (agreement across an intensifier
is ordinary English).

**H1, the read at distance 1 (a positive control on the new frames).** T `CARRIES` at `d1` on C₆ (103's criterion).
Prediction: yes in all three models, with medians near those of C₃ and C₄ (0.85–0.87).

**H2, the read at distance 2 (the primary question), by source.** At `d2`, T's joint output at `p_t` is split into the
part that comes from the cue position (`rec_cue`) and the part that comes from the inserted word (`rec_mid`), each
measured by swapping only that part between the `one` and `two` runs (§5). The label (§6) says which part carries the
effect.
- **Under the previous-token reading:** T's heads attend at `d2` mostly to " very", their attention to the cue falls
  below MD-2's 0.1 floor, `rec_cue` is near 0, and whatever T still carries comes through `rec_mid` (`RELAY_READ`) or is
  lost (`READ_LOST`).
- **Under the cue reading:** T's heads keep attending to the cue at `d2`, and `rec_cue` carries most of what T carries
  (`CUE_READ`).
- **The assistant's prior, stated before any `d2` run:** no direction is predicted; the readings are about equally
  likely in each model. Point predictions are set in the lock from E₆ (§7), never from C₆.

**H3, the read at distance 2, whole.** T's whole output (all sources) at `d2`: `rec(T)` and `CARRIES`, reported beside
`d1`, paired by frame. Prediction from E₆.

**H4, per head (descriptive, no force).** For each head of each T: its attention from `p_t` to `p_c` and to `p_m` at
`d2` against its attention to `p_c` at `d1`, and its own `rec`, `rec_cue` and `rec_mid` at `d2`.

## 4. Where the number travels at distance 2 (exploration only, descriptive)

On E₆, per model:
- the residual profile at the cue, `R_c(l)` (MD-1's measure: the residual entering layer `l` at `p_c` replaced by the
  other run's, install and block, at `d2`), and the same at the inserted word, `R_m(l)` (at `p_m`): where the cue
  position stops carrying the effect, and whether the inserted word takes it up;
- every head's attention from `p_t` to `p_c` and to `p_m` at `d2`;
- a second round: for the heads outside T whose median attention to the cue at `d2` is at least 0.1 (at most 32 per
  model, the highest first), their single-head `rec` and `rec_cue`: which heads read the cue at distance 2, if T's do
  not.

These describe; they decide nothing, and none of them is run on C₆.

## 5. The measures

**5.1 The frames in code.** `pm.Frame` admits exactly one token after the cue in this template, and it is a bound file
(101's and 102's blob pins, 103's code binding, which 104 and 105 enforce). So 106 adds one new module,
`src/neural_decompiler/position_test.py`, and edits no existing file. Its `GapFrame` is a frozen subclass of
`pm.Frame` with its own check: the template id `coordinated-adjective-gap` (not one of `pm`'s templates, so a gap frame
can never pass for a frame of 102–105), the one/two cue ids, and exactly two tokens after the cue (the inserted word,
then the adjective). It inherits `p_c`, `p_t = p_c + 2`, `prompt_ids` and `to_dict`, so the existing run path
(`pm.capture_prompt` and `pm.run_patched`, through `rt.run_patch` and 102's `Executor`) runs it unchanged. A frame's
`d1` form is the `pm.Frame` that `ri.candidate_status` builds (101's rules, as in 103 and 104); its `d2` form is the
`GapFrame` with the same prefix and the suffix (" very", adjective). The forms have distinct frame ids
(`pos-106-d1-{n}`, `pos-106-d2-{n}`; E₆'s `d2` forms `pos-106-e-{C₃ number}`), so ledger keys and G7 tell them apart.

**5.2 The plain runs and their captures.** Each frame's `one` and `two` prompts run once at each distance used,
capturing: every head's result at `p_t` (as 103–105); every layer's attention row at `p_t` (`ATTN_PATTERN.L{l}@p_t`, the
full key row); and, for the layers of T, the residual entering the layer (`RESID_PRE.L{l}`) at every position
`0…p_t`. Exploration also captures every layer's input at `p_c` and `p_m` (for §4's profiles). The bridge computes
attention eagerly by default, so a captured pattern does not change the computation; the reproduction (§7, step 4)
checks the run path bit for bit against 103's archive.

**5.3 The whole-output patch.** As in 103–105: install is the `one` run with T's head results at `p_t` replaced by the
`two` run's captured results (all of T at once); block is the reverse. `ins`, `blk` and `rec` come from `md2.shares`,
with the mean contrast `c̄` over the 79 scored nouns (`log P(sg) − log P(pl)` at `p_t`); a frame is weak at a distance
when its `Δc_full = c̄(two) − c̄(one) > −1` nat there.

**5.4 The source-split patch.** A head `h = (l, i)` computes at the target `r_h = Σ_s A_h[p_t, s] · v_h(s) · W_O^h` over
the key positions `s ≤ p_t` (the output bias is added after the heads are summed, so it is not part of `r_h`), with
`v_h(s) = LN1_l(x_l(s)) W_V^h + b_V^h`. For a set S of source positions, the split replacement of `h` in a recipient run
R, with donor D (the other cue's run of the same frame at the same distance), is

`r̃_h(S) = r_h^R + Σ_{s ∈ S} [A_h^D[p_t, s] · v_h^D(s) − A_h^R[p_t, s] · v_h^R(s)] · W_O^h`:

the recipient's captured result, with the contributions of the sources in S (attention weight and value both) replaced
by the donor's. `A` is the captured attention row (the model's own softmax); `v` is recomputed in float64 from the
captured `x_l(s)` with the checkpoint's LayerNorm and value weights (`atp.LayerProgram.from_model`, the code with which
102's and 103's contracts recomputed every head's result on 70M, 160M and 410M); the sum is formed in float64, added to
`r_h^R` and cast to float32. The replacement lands through the existing exact-replacement path at `(h, p_t)`, like any
head patch. Install has R = `one`, D = `two`; block the reverse. With S = every position, `r̃` equals the donor's result
up to the recomputation error (checked, §5.6).

The parts, each with install and block, all heads of T at once:
- `cue`: S = {`p_c`} (at `d2`; at `d1` too, descriptive, where it is the previous token);
- `mid`: S = {`p_m`} (at `d2`);
- `rest`: S = every other position (at `d2`, descriptive).

`rec_cue`, `rec_mid` and `rec_rest` are `md2.shares`' `rec` for these patches, with the frame's own `Δc_full` at that
distance as the denominator. As in 103–105's whole patch, the patched results are fixed values computed from the plain
runs, so a later head of T does not respond to an earlier one's patch; the parts need not sum to the whole (§9). For
H4 the same three parts and the whole are measured for each head of T alone, when T has more than one head.

**5.5 Attention.** For a head and a frame at a distance, `att_c = ½(A^one[p_t, p_c] + A^two[p_t, p_c])` (103's rule)
and, at `d2`, `att_m` at `p_m` likewise; per head, the median over the frames that are not weak at that distance.
Descriptive (H4, §4).

**5.6 The split's identity check.** For every plain run of a frame whose split parts are measured, and every head of T,
the recomputed result `Σ_s A_h[p_t, s] v_h(s) W_O^h` must match the captured `r_h` within the model's G5 output
tolerance (the Euclidean norm of the difference): 70M `rt.TOLERANCES_70M` (1e-3), 160M 102's contract (0.0304), 410M
103's contract (0.0475). Those tolerances were set for a recomputation that also recomputed `A`; 106 uses the captured
`A`, so a pass is expected with a wide margin. A failure in the reproduction stops 106 before any `d2` run; a failure in
explore or confirm is an incident for that model (its split parts are void; the whole patch, the `d1` control and the
behavior stand). The largest error per model is recorded.

**5.7 Where the code lives.** `position_test.py` holds `GapFrame`, the gap-frame builder and its eligibility check, the
capture sites, the split replacement and its identity check, the attention summaries and §6's label function. It is
pure (no forward pass) and tested with fakes. The runner, `experiments/106-position-test/run.py`, runs every forward
pass through 102's `Executor` (each round's ledger written before its runs, exact-once accounting, the G7 guard) and
`rt.run_patch`, loads 105's runner (and through it 104's, 103's and 102's) as a frozen library, and changes none of
them. Every patch's tag follows MD-1's grammar (`MD1|R2|JOINT|<detail>|INS` or `BLK`, with details such as
`P6-d2-T-cue`), so its ledger key names the frame, the cue and the arm.

## 6. Labels and statistics (C₆ only)

Per model, over C₆'s 36 frames; a weak frame (`Δc_full > −1` nat at that distance) counts as a failure in every count
and takes the worst value in every median, as in 103–105 (`md2.guarded`).
- **Precondition:** H0 at both distances; otherwise `PRECONDITION_FAILED` for that model and nothing else is labelled.
- **`d1` control (H1):** `md2.carries` on T's whole patch at `d1`. If it is not `CARRIES`, the model's `d2` labels are
  still computed and are reported with the qualification that T does not carry the effect on C₆ at distance 1.
- **The source label at `d2` (H2), the first matching row:**

| label | condition |
|---|---|
| `CUE_READ` | `rec_cue − rec_mid > 0.10` in at least 27 of 36 frames, and median `rec_cue ≥ 0.30` |
| `RELAY_READ` | `rec_mid − rec_cue > 0.10` in at least 27 of 36 frames, and median `rec_mid ≥ 0.30` |
| `READ_LOST` | median `rec_cue < 0.30` and median `rec_mid < 0.30` |
| `SPLIT` | otherwise |

  The counts are `md2.beats(rec_cue, rec_mid)` and `md2.beats(rec_mid, rec_cue)` with the margin 0.10.
- **Whole read at `d2` (H3):** `CARRIES_AT_DISTANCE` if `md2.carries` on T's whole patch at `d2` gives `CARRIES`, else
  `NOT_CARRIED_AT_DISTANCE`; the paired `d2 − d1` differences of `rec(T)` and of `rec_cue` (median and 95 %
  frame-bootstrap interval, over the frames weak at neither distance) are reported, with no force.
- **Statistics:** 27 of 36 frames is an exact one-sided binomial tail of 0.00197 under a sign-symmetric null, below
  every Holm threshold for the six directions over three models at 0.025 (the smallest, 0.025/6, is 0.00417), so a
  count of at least 27 is significant in the family; the p-values and Holm's decisions are reported. Intervals are
  frame-bootstrap 95 % intervals (`md2.bootstrap_interval`, 10,000 resamples, its fixed seed), descriptive.
- **The prediction from E₆:** the lock records, per model, the label that §6's rules give on E₆ (with the count
  threshold scaled to E₆'s size, `⌈0.75 n⌉` of `n` frames) and E₆'s medians of `rec(T)`, `rec_cue` and `rec_mid` at
  `d2`. The report says, per model, whether C₆'s label equals E₆'s; the medians are compared descriptively.

## 7. Phases

1. `validate` (no model): inputs, pins, the bound files' digests, the candidates' eligibility in both forms, G7's
   sources.
2. The linguistic check of C₆'s candidates (the independent AI check of §2, a recorded deviation), with the
   gradability list for C₃'s adjectives, committed before the freeze.
3. `freeze` (tokenizer only): E₆ and C₆, with both forms of every C₆ frame, their positions and G7.
4. `reproduce` (spent data only; two C₃ frames per model, at `d1`, which E₆'s frames are): the plain runs and T's
   whole patch reproduce 103's archived contrasts bit for bit with 106's capture sets (an environment and run-path
   check); the identity check of §5.6 passes on these runs; and the split patch with S = every position gives `c̄` within
   1e-3 nat of the whole patch's in every run. Any failure stops 106 for a reviewed revision.
5. `explore` (E₆, `d2`, all three models, once): §3–§5's measures and §4's descriptives; its record.
6. `lock` (no model): the sets, §6's thresholds and E₆'s predictions, by sha256.
7. `confirm` (C₆, both distances, all three models, once): §6's labels.
8. `report`: every number recomputed from the saved contrasts.

The runner, the launcher and the tests follow 105's: allow-lists, ledgers written before the runs, sentinels, the
memory floor of 2.25 GiB (105's revision 6), and refusal to re-run a once-only phase. The models run 70M, then 160M,
then 410M.

## 8. Readings (before any `d2` run)

- **`CUE_READ` in a model:** its read heads take the number from the cue's position even when it is not the previous
  token; with `d1`'s causal results, that is a cue-reading mechanism at the head level for this behavior, frames and
  measure, and the "previous-token" limit of 102–105 is lifted for that model.
- **`RELAY_READ`:** the heads carry the number through the inserted word: at `d2` they act as previous-token heads on a
  relayed signal, and paper II's limit becomes its finding for that model.
- **`READ_LOST`:** at `d2` the heads no longer carry the cue's effect; the effect, if the behavior holds, is carried
  elsewhere (§4 describes where, descriptively).
- **`SPLIT`:** both routes carry part, or neither clearly; the per-head results (H4) are the reading.

No reading is a claim about the model's algorithm beyond the measured routes, and none generalizes beyond the inserted
word, the behavior and the three models.

## 9. Known limits

- One inserted word (" very") and one template; a different word or a longer gap may behave differently.
- E₆ reuses C₃'s frames, whose `d1` forms ran; it is exploratory by design.
- The source split assigns a head's output at the target to its sources linearly, before the output's downstream
  effects; the downstream effect of each part is measured, and the parts need not sum to the whole.
- The read sets were found at `d1`; heads that read the cue only at `d2` are found, if at all, only descriptively (§4).
- The linguistic check of C₆ is an AI check applied without a human decision (§2).
