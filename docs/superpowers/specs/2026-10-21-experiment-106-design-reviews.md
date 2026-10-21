# Experiment 106 design reviews

Every review here is an AI review (Claude), not human validation.

## Review of revision 1 (`d820782`), 2026-10-21: READY WITH CHANGES, 0 BLOCKERs, 7 SHOULDs, 9 NOTEs (verbatim)

The reviewer was a separate agent, read-only, with the design, the authorization, the code and the records; it ran no
model. Its report follows unchanged.

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 106, design revision 1 (`d820782`): AI design review

**Verdict:** READY WITH CHANGES. 0 BLOCKERs, 7 SHOULDs, 9 NOTEs.

The question is well posed, and the source split is the right primary instrument. Nearly every claim about the code and the records holds (see "Verification results").

What needs fixing:
- **What the labels license.** CUE_READ, RELAY_READ and READ_LOST can each come from something other than what §8 says they mean (S2–S4).
- **Two gaps in the run plan.** Nothing says which sequences are guarded in which phase, and the reproduction re-runs C₃ frames that 104 and 105 always guard (S5). The distance-2 path first runs in a once-only phase (S6).
- **The candidate batch.** 26 of the 54 rows break the design's own adjective rule, so the freeze is certain to fall short (S1).
- **The linguistic check.** An AI check replaces the human check that the authorization names, and this is recorded only in the design (S7).

## Scientific assessment

- **The design can answer Q6.** The split rests on an exact identity: hook_result excludes b_O, so a head's result at p_t is r_h = Σ_s A[p_t,s]·v(s)·W_O. The per-source contributions therefore partition r_h. Swapping a subset of sources and measuring the downstream rec is a clean measure of "which source position the head's output difference comes from".
- **The joint swap should stay primary.** Of the alternatives (swap the value only, swap the weight only, path-patch the inserted word's residual into the heads' value input), only the joint swap is additive over a partition of the sources. The others should supplement it, not replace it. A path patch into the value input only is the same as the value-only swap at p_m.
- **What the joint swap mixes.** At each source it mixes (a) the change in value with (b) the change in attention weight, which can come from the cue's key, the target's query or renormalization.
  - For "from the cue's position", both count.
  - For "relay", only (a) at p_m fits §1's own definition: the inserted word's representation has taken up the number.
  - " very" is the same token in both runs. So v(p_m) differs between the runs only if information moved from the cue into p_m. The value-only swap at p_m is therefore the clean relay test (S3).
- **The two value differences are not the same size.**
  - At p_c, the value differs by a whole token ("one" against "two"). At p_m it differs only by what was relayed.
  - So a head that attends mostly to " very" and only a little to the cue at offset 2 can still produce CUE_READ.
  - The label stays literally true, but §8's "the previous-token limit is lifted" then overclaims (S2).
- **`rest` is two things.** It holds the target's own value (x_l(p_t) carries number relayed by earlier layers) and the reweighting of the prefix positions. READ_LOST ignores both, and ignores H3 (S4).
- **Handled adequately:**
  - the change in attention with position, which is measured;
  - the behavior's strength, through the precondition and the weak-frame rule at each distance;
  - fixed-replacement semantics, as in 103–105.
  - One gap: for the multi-layer T of 160M and 410M, fixed replacement freezes a later T head's relay of an earlier T head's output (N7).
- **The label rows** are mutually exclusive apart from SPLIT. CUE_READ and RELAY_READ cannot both reach 27 of 36, and READ_LOST needs both medians below 0.30. The margin (0.10), the count (27) and the floor (0.30) are sensible.
- **The prospective structure is sound.**
  - Every rule and set is fixed before any distance-2 run, and T is frozen from 103.
  - C₆ is frozen before explore, so nothing measured on E₆ can select C₆. E₆ supplies only non-binding point predictions.
  - The remaining leak is small: the AI gradability list for C₃ (N2).
- **Feasibility** is within 105's envelope (N1).

## Findings

### BLOCKER
None.

### SHOULD

**S1. The C₆ batch breaks the design's own rules, so the freeze is certain to fall short.**
- **The claim.** §2 (l.48–53) says the 54 rows follow 103's and 104's rules: new names, an adjective "used by no earlier candidate and by no D frame", and 103's rule against verbs that take "one another" as an animate object.
- **Adjectives.** 26 of the 54 rows reuse an adjective from a 101 or 102 candidate or from a D frame. The sources are 101's and 102's `confirmation-v1.json` and D's 36 frames (`rt.D_IDS`; for example "Nora and Felix stacked {cue} heavy").
  - The rows: 602 heavy, 603 bright, 604 thick, 605 shiny, 607 tiny, 610 smooth, 613 soft, 614 pale, 615 thin, 619 delicate, 621 warm, 622 fresh, 623 sticky, 624 sleek, 626 loose, 627 tight, 641 cozy, 642 stiff, 643 messy, 644 sour, 646 rough, 647 neat, 649 cool, 652 solid, 653 plain, 654 rich.
  - That leaves 26 main rows plus 2 alternates (650, 651): 28 eligible rows before any linguistic flag, where C₆ needs 36.
  - It also matters scientifically. T was found on D, so the distance-1 control (H1) would be partly in-sample on the adjective.
- **The replacement batch fails too.** The scratch batch `c6/new_rows_ok.json` (655–688) fails in 9 rows: 656 large, 658 dry, 659 wet, 661 deep, 666 small, 669 healthy, 674 dull, 676 strong, 677 mild.
- **Names.**
  - 24 names repeat within the batch: rows 641–654 reuse names from 601–616.
  - Petra, Mira, Ines, Milo, Pia and Tobias appear in earlier candidates or D frames.
  - Freshness rests on G7's token sequences, not on names (103 design l.79–81). So either fix the rows or drop the "new names" claim.
- **"One another".** Under the user's strict rule (103 design l.86–100), several verbs plausibly take "one another" as an animate object: 602 lifted, 603 framed, 613 washed, 632 copied, 634 guarded, 635 photographed, 638 carried, 640 tested.
- **Why the frozen rule does not catch this.** `ri.candidate_status`'s `taken` map covers only the batch it is given. 105 added the cross-experiment check by hand (105 run.py:809–817, 867–868).
- **Fix:**
  - Rewrite the failing rows before the AI linguistic check runs.
  - Make `validate` check mechanically, as 105 does, against the full set: `ri.FRAME_CANDIDATES`, `rt.NEW_CANDIDATES`, 103's and 104's `CANDIDATES`, 105's D₂, C₂ and spare rows, and D's 36 frames.
  - Add a name check, or drop the claim.
  - Correct §2's sentence.

**S2. CUE_READ's reading needs attention evidence and a fixed-offset baseline.**
- **The problem.** §8 (l.233–235) reads CUE_READ as "the 'previous-token' limit … is lifted". The label depends only on rec_cue against rec_mid.
  - The value difference at the cue is a whole token; at " very" it is only what was relayed.
  - So a head attending, say, 0.6 to " very" and 0.15 to the cue at distance 2 (a local-window head) can produce CUE_READ.
  - Paper II itself names fixed-offset baselines as the way to separate position from content (draft v3 l.688–691).
- **Fix (no extra runs; the attention rows are already captured):**
  - Report, for each head and for T:
    - att_c at distance 2;
    - att_m at distance 2;
    - att_c at distance 1;
    - an offset-2 baseline at distance 1: the attention from p_t to p_c − 1, a non-cue token at the cue's distance-2 offset.
  - Preregister the strong reading only when att_c(d2) > att_m(d2) and att_c(d2) exceeds the offset-2 baseline, for example by 0.1 in median.
  - Otherwise read CUE_READ as "T's signal at distance 2 comes from the cue's position; the heads' attention is mostly positional".
  - Say "the cue token's information" rather than "number".

**S3. RELAY_READ needs the value-only part at p_m.**
- **The problem.** The joint mid part is A^D[p_t,p_m]·v^D(p_m) − A^R[p_t,p_m]·v^R(p_m).
  - It includes ΔA[p_m]·v(p_m): attention moved to or from " very" by the cue's key, the target's query or renormalization.
  - That is not a relay of the inserted word's representation. Yet §8 (l.236–237) reads RELAY_READ as "previous-token heads on a relayed signal".
- **Fix:**
  - Add the value-only split A^R[p_t,s]·(v^D(s) − v^R(s))·W_O for s = p_m and s = p_c: T jointly, 4 runs per frame at distance 2. The weight-only split is optional.
  - Report both in explore and in confirm.
  - Make RELAY_READ's reading depend on the value-only mid part carrying (for example, a median of at least 0.30, or at least half of rec_mid).
  - Precedent: `ht.ov_levels` (head_transport.py:147) already implements ΔT = Σ A^ref Δv W_O + Σ ΔA v^patch W_O.

**S4. READ_LOST can come from causes other than its reading.**
- **(i) Weak frames push the label toward READ_LOST.** §6 (l.185–186) gives weak frames −∞ "in every median".
  - That is conservative for the positive labels but liberal for READ_LOST ("both medians < 0.30").
  - With the 6 weak frames the precondition allows, the guarded median is the mean of the 12th and 13th of the 30 non-weak values, about their 40th percentile.
- **(ii) READ_LOST ignores `rest` and H3.** T may carry the effect at distance 2 through the target's own value or through the reweighting of the prefix. The label is then still READ_LOST, while §8 (l.238–239) says "the heads no longer carry the cue's effect".
- **(iii) A partial share also reads as "lost".** A cue-reading head whose share falls to 0.29 counts as lost.
- **Fix:**
  - Compute READ_LOST's medians over the non-weak frames only.
  - Add a row before READ_LOST: if H3 gives CARRIES_AT_DISTANCE while neither part reaches 0.30, label `READ_VIA_OTHER_SOURCES` (or SPLIT).
  - Split `rest` into `self` (p_t) and `prefix` (s < p_c), both descriptive.
  - Reword the reading: "neither the cue's nor the inserted word's position carries at least 0.30 of the shift through T".

**S5. No guard sets are stated per phase, and the reproduction runs guarded C₃ frames.**
- **The problem.**
  - 104 and 105 always guard C₃ (105 run.py:923–945).
  - 102's Executor raises a G7 incident on any guarded sequence (102 run.py:444–446).
  - §7 step 4 re-runs two C₃ frames at distance 1. If 106 inherits 105's guards, `reproduce` stops at its first run.
  - §2's G7 rule (l.67–68) covers only C₆.
- **Fix: state the guards per phase, as 105 §4 does.**
  - 102's C and reserve, C₄, and 105's D₂ and C₂: always guarded.
  - C₃ at distance 1: guarded, except the two named frames in `reproduce`.
  - E₆'s distance-2 forms: guarded outside `explore`.
  - C₆, both forms and all four cues: guarded in every phase before `confirm`.
  - Name the two reproduction frames now, for example the first two E₆ frames in C₃'s order.

**S6. The distance-2 path first runs in a once-only phase, and nothing stops 106 if the identity check fails in explore.**
- **The problem.**
  - The reproduction runs only at distance 1 (§7 step 4).
  - Several pieces therefore run for the first time on E₆: the GapFrame ledger keys, the p_m captures, the mid and rest source sets, and the identity check and split at distance 2.
  - §5.6 (l.170–172) treats an identity failure in explore as an incident for that model. The once-only `confirm` would then run with the same defect.
- **Fix:**
  - Add a distance-2 rehearsal to `reproduce` on spent frames that are in neither E₆ nor C₆: one or two D frames with gradable adjectives (bright, small, heavy, soft, dusty, clean, …; their distance-2 forms are new sequences).
  - Run it through the real Executor path:
    - the plain runs, T's whole patch and the three parts;
    - S = all, within 1e-3 nat of the whole patch;
    - the identity check;
    - R_m(0) reproducing the plain logits bitwise.
  - State that an identity failure in `explore` stops 106 before `lock`, for a reviewed revision.

**S7. Replacing the human linguistic check with an AI check is recorded only in the design.**
- **The problem.**
  - The authorization's terms say "the user does the human linguistic check of any new sentences" (authorization l.20).
  - The user's "work all night i go to sleep" is quoted only in the design (l.57–58), and it does not explicitly waive the check.
- **Fix:**
  - Add a dated addendum to the evidence that quotes the user's message verbatim, with its context, and states that this condition of the authorization is not met.
  - Require the AI checker:
    - to be a separate agent with no access to model outputs;
    - to apply 105's flag rules and 103's strict "one another" rule;
    - to add distance-2 rules: a resultative or depictive reading that "very" makes more natural ("honed one very sharp", "laced one very tight"), "very" not fitting the adjective, and a noun reading of the adjective.
  - Show every C₆ label with the qualifier "C₆ checked by an AI agent only".
  - Specify the sensitivity analysis: which labels it recomputes, and the count threshold ⌈0.75 n⌉ on the n frames the user keeps.
- The conservative alternative is to pause before `confirm` (the only phase that spends C₆) for the user's own check. The user should be told this option exists.

### NOTE

**N1. Run counts, durations and margins, which §7 does not state.**
- Explore, per E₆ frame:
  - 70M: 162 runs (2 plain, 2 whole, 6 parts, 24 profile, up to 128 in the second round);
  - 160M: 210 runs (adds 24 per-head runs; 48 profile);
  - 410M: 258 runs (adds 24 per-head runs; 96 profile).
- E₆ will likely hold about 20–24 gradable C₃ frames. That is about 6,000 runs on 410M, roughly 25 minutes at 103's rate (17,856 runs in 72.5 minutes).
- Confirm: 576 runs for 70M and 1,440 each for 160M and 410M. Reproduce: 12 runs per model, plus S6's rehearsal.
- Margins at review time:
  - free, inactive and speculative memory: 2.31 GiB against the 2.25 GiB floor;
  - free disk: 12.4 GB against 10 GB;
  - free swap: 1.25 GB.
  - Expect the launcher to refuse at times.

**N2. E₆ needs a few rules of its own.**
- State E₆'s precondition for n frames.
- State that the scaled `carries` re-implementation equals `md2.carries` at n = 36.
- State what the lock records if E₆ has an incident or fails its precondition.
- Note that E₆'s p_c ranges over 4–7, while C₆'s is only 6–7.
- Ask the gradability checker not to consult 103's per-frame results.

**N3. Wording.**
- §5.4 l.147–148: the contracts recomputed head results on 160M (102) and 410M (103) only. 70M's 1e-3 is the fixed `rt.TOLERANCES_70M`; 101's calibration measured 1.1e-5 against it.
- §5.1 l.122: `ri.candidate_status` names frames with `FRAME_ID_FORMAT`, so the distance-1 form is that frame renamed, as `rt._renamed` does.

**N4. The reproduction step.**
- Verify each archive's sha256 against 103's `confirm-result.json` first. They match today.
- Map 106's tags to 103's `C3-T`.
- Justify the 1e-3 nat tolerance for S = all, or record the maximum observed.

**N5. The R_m profile tags.**
- MD-1's `KINDS` list has no PROFm (read_discovery.py:406). Name the tag, for example JOINT with a detail such as `E6-Rm-L03`.
- Check that R_m(0) reproduces the plain logits bitwise: " very" is the same token in both runs.

**N6. Integrity plumbing.**
- Check E₆'s distance-2 freshness mechanically at the freeze.
- Use a gap-aware frame loader in G7 and `report`. 103's and 105's `frame_from_entry` build `pm.Frame` and reject the gap template (103 run.py:220–222).
- Check 103's code binding path by path, as 104 and 105 do. 103's own `code_digests()` globs the whole package (103 run.py:197–200), so any new module changes it.
- Authenticate 105's ledgers for G7.

**N7. Multi-layer T.** For 160M and 410M, a later T head's `self` and `rest` parts can carry what an earlier T head wrote at p_t. Fixed replacement freezes that path in every split. State this in §9 and read H4 with it in mind.

**N8. Optional complement.** A path patch of x_l(p_c) and of x_l(p_m) into T's key and value inputs only attributes renormalization to its cause. It is descriptive and costs 4 runs per frame.

**N9. Gating.**
- §6 suppresses every distance-2 label when H0 fails at distance 1 alone. Consider labelling distance 2 on its own precondition, with the distance-1 failure as a qualification.
- 70M is the precondition risk at distance 2: its C₄ range was [−5.83, −1.35].

## Verification results

My scratch scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review106/` (`gapframe_check.py`, `adjective_reuse.py`, `d_texts.json`). They use the tokenizer only, offline. I ran no model and wrote nothing in the repository. Two untracked files exist that another agent is writing: `src/neural_decompiler/position_test.py` and `experiments/106-position-test/run.py`. The draft agrees with the design.

**§1 and §3 against 103's records**
- **The seven attention values: hold.**
  - 410M, from `discovery-410m.json` md2.attention: L07.H02 0.80517, L07.H10 0.55656, L17.H04 0.65310.
  - 160M, from `md2-record.json`: L03.H01 0.86170, L07.H07 0.79247, L11.H00 0.99886.
  - 70M: L03.H04 0.73813.
  - Each is the median over D1's non-weak frames of ½(A^ref + A^two) at (p_t, p_c) (103 run.py:956–965).
- **The read sets T₇₀, T₁₆₀, T₄₁₀: hold.** They equal the chains' read sets in the records.
- **H1's "0.85–0.87": holds.** C₃'s medians are 0.869, 0.853 and 0.850; C₄'s are 0.861, 0.854 and 0.858.
- **MD-2's 0.1 attention floor: holds.**

**The quoted sources**
- **Paper II: holds.** "cannot be told from previous-token heads" is draft v3 l.46.
- **Author answers, question 7: holds.** "Adopted the offered flags" (l.74–77).

**§5.1, the bound files and GapFrame**
- **`pm.Frame` and the bound files: holds.**
  - `pm.Frame` rejects other templates and coordinated frames whose suffix is not exactly one token (plural_mechanism.py:125–136).
  - Its blob is pinned by 101 and 102: `rt.assert_frozen_blobs()` passes for all 24 files.
  - It is in 103's 39-file binding, and all 39 files are unchanged.
  - 104 and 105 enforce the binding path by path, so a new module does not break it.
- **A frozen GapFrame subclass with its own `__post_init__`: holds.** Built in scratch, it gives p_c = len(prefix) and p_t = p_c + 2.
  - `prompt_ids` = prefix + cue + (1077, adjective).
  - `to_dict` gives template "coordinated-adjective-gap" with p_c and p_t.
  - `pm.Prompt` gives the key `pos-106-d2-n|two|767`.
  - `dataclasses.replace` works, and `pm.Frame` rejects the gap template.
- **The run path does not depend on the template id or the suffix length: holds.**
  - The Executor's claim uses `prompt.key` and the token ids (102 run.py:438–448).
  - `rt.run_patch` checks the tag and the cue id (read_transfer.py:1208).
  - `pm.capture_prompt` and `pm.run_patched` use `token_ids` and `p_t` (plural_mechanism.py:786–841).
  - `nouns.contrasts` uses the logits only.
  - Caveat: the G7 parser needs a gap-aware frame map (N6).

**§5.2–§5.6, the instrument**
- **Eager attention, so a captured pattern cannot change the logits: holds.**
  - The bridge defaults `attn_implementation` to "eager" (sources/transformers.py:792–796).
  - The NeoX bridge computes the softmax explicitly and fires `hook_pattern` on every forward (joint_qkv_position_embeddings_attention.py:208–210; attention.py:528).
  - Capture hooks return the activation unchanged (capture.py:186), and NeoX sets no conversion on the pattern hook.
- **hook_result excludes b_O: holds.** The hook fires on the per-head tensor; b_O is added after the sum (attention.py:793–796).
- **`atp.LayerProgram` provides what §5.4 needs: holds.**
  - `from_model` takes the weights in float64; `normalize` is an exact LayerNorm; `v` gives per-head values; `output` gives per-head OV vectors [heads, keys, d_model] (attention_patterns.py:171–227).
  - RoPE touches only Q and K.
  - `ht.reconstruct_head_result` (l.139) already computes Σ A v W_O from a captured row.
- **The exact-replacement path accepts a computed float32 value of the captured shape: holds** (plural_mechanism.py:798–816).
- **The G5 tolerances: hold.**
  - 70M: 1e-3 (read_transfer.py:251).
  - 160M: 0.030435, ten times the contract maximum of 0.0030435 (102 `contract-v1.json`).
  - 410M: 0.047492, ten times 0.0047492 (103 `contract-410m.json`).
  - "Set for a recomputation that also recomputed A": holds; the contracts used `ReferenceRow`'s recomputed A (read_transfer.py:1993–1999).
  - "On 70M, 160M and 410M": fails for 70M (N3).
  - "A wide margin with the captured A": plausible, not verifiable without a run.

**§6, the statistics**
- **The binomial tail: holds.** P(X ≥ 27 | n = 36) = 0.0019666. The tails at 25 and 26 are 0.0144 and 0.0057.
- **The Holm claim: holds.** α/6 = 0.0041667, and 27 is the smallest count at or below it, so any count of at least 27 passes every Holm step for m = 6.
- **The md2 functions used: hold as used.**
  - `shares` (read_chain.py:327).
  - `carries`: 0.60, 0.50, 27, 0.50 (l.349).
  - `beats`: margin 0.10, weak frames and ties lose, exact tail (l.372).
  - `guarded`: −∞ for a weak frame (l.344).
  - `holm`: α = 1/40 (l.380).
  - `bootstrap_interval`: seed 20261017, 10,000 resamples (l.396).
  - Caveat: S4(i).
- **The tag grammar: holds.** A detail such as `P6-d2-T-cue` is valid, and the ledger keys (`prompt.key|tag`) name the frame, the cue and the arm. MD-1's grammar has no PROFm kind (N5).

**§7, the reproduction and the run policy**
- **103's archives hold everything step 4 needs: holds.**
  - `outputs/experiment-103/confirm/{p70,p160,p410}.pt` match the sha256 digests in `confirm-result.json`.
  - Each holds `full`, `shifts` and `contrasts` for all 36 C₃ frames.
  - The keys `MD1|R0|PLAIN|ref|-`, `MD1|R0|PLAIN|two|-`, `MD1|R2|JOINT|C3-T|INS` and `MD1|R2|JOINT|C3-T|BLK` are float64 vectors of 79 values, enough for a bit-for-bit comparison.
  - 103's confirm captured every head's result at p_t (103 run.py:1742–1745), so 106's larger capture set really does test that captures are passive.
  - The environment equals 103's and 105's: Python 3.12.13, torch 2.14.0, TransformerLens 3.9.0, transformers 5.17.0, huggingface-hub 1.31.0.
- **The 2.25 GiB memory floor and the 10 GB disk floor: hold** (launch_105.py:51–52).
- **The guards: fail.** 105's guards put C₃ in the always-guarded set, which conflicts with step 4 (S5).
- **Run counts: not stated** in the design (N1).

**§2, the candidates**
- **The " very" insertion: holds.** " very" is one token (1077). For all 54 rows, the distance-1 and distance-2 encodings with one, two, three and many equal prefix + cue + [1077] + adjective, with the adjective's token unchanged at p_t; p_c is 6 in 23 rows and 7 in 31.
- **"New names; an adjective used by no earlier candidate and by no D frame; the reciprocal rule": fails** (S1).

## Disposition of revision 1's findings (revision 2)

| finding | disposition in revision 2 |
|---|---|
| S1 | Applied. The candidates are rows 601–730 in four batches; `validate` and `freeze` check mechanically, through 101's rules (`ri.candidate_status`: earlier cues, 025's words, target forms, number words, the taken map) and 105's rule extended to 105's rows, that each row's text and adjective are new against 101's, 102's, 103's, 104's and 105's candidates and D's 36 frames. The names rule is dropped (freshness rests on G7, as 103's design says). §2 rewritten. |
| S2 | Applied. The offset-2 baseline `att_b` (the attention from `p_t` to `p_c − 1` at `d1`) and the paired attention medians; `CUE_READ` carries a mechanical qualifier, *content* or *positional*; "the cue token's information" in Q6 and §8. |
| S3 | Applied. The value-only parts `cueV` and `midV` (the recipient's weight, the donor's value) at `d2`, in explore and confirm; `RELAY_READ` carries a mechanical qualifier, *value* or *attention*. |
| S4 | Applied. `READ_LOST` uses the non-weak medians; a new row `READ_VIA_OTHER_SOURCES` (T carries at `d2` while neither part reaches 0.30) comes before it; `rest` is split into `self` (`p_t`) and `prefix` (`s < p_c`); §8's readings reworded. |
| S5 | Applied. §2 states the guards by phase. The reproduction's C₃ frames are named: 120 and 130, the first two C₃ frames outside E₆, so that E₆ runs first in `explore` (the review suggested E₆ frames; either is spent data). |
| S6 | Applied. `reproduce` (b) rehearses the `d2` path on two D frames' `d2` forms (105's gate frames, "small" and "plain", both gradable), with `R_m(0)` bit for bit; an identity failure in `explore` stops 106 before the lock. |
| S7 | Applied. A dated addendum in the evidence quotes the user's message and states that the authorization's condition is not met; the checkers' rules (separate agents, both forms, 103's strict reciprocal rule, the `d2` rules) and their answers that they consulted no model output are recorded; every C₆ label carries the qualifier "C₆ checked by an AI agent only"; the sensitivity analysis is specified (§2). The conservative alternative (pausing before `confirm` for the user's check) was weighed and not taken, with the reason stated in §2 and the addendum. |
| N1 | Applied: §7 states the run counts and the durations. |
| N2 | Applied: E₆'s precondition `⌈(30/36) n⌉`, the scaled `carries` (equal to `md2.carries` at 36, tested), the prediction `NONE` after an incident or a failed precondition, the `p_c` ranges; the gradability checker's answer is recorded. |
| N3 | Applied: §5.4 and §5.6 say which contracts recomputed which models; §5.1 says the `d1` form is the renamed frame. |
| N4 | Applied: the archives' sha256 are checked first; the tag map is stated; the largest S = all gap is recorded. |
| N5 | Applied: `R_m` uses JOINT details (`P6-RM-L{l}`); `R_m(0)` is checked bit for bit in the rehearsal. |
| N6 | Applied: E₆'s and C₆'s freshness at the freeze; a gap-aware loader for 106's records and G7; 103's binding checked path by path; 105's ledgers authenticated against 105's committed accounting digests. |
| N7 | Applied: §9. |
| N8 | Not adopted: optional and descriptive; the value-only parts (S3) cover the relay question at lower cost. |
| N9 | Applied: H0 is checked per distance; `d2`'s labels are gated by `d2`'s precondition, with `d1`'s failure a qualification. |

## Re-check of revision 2 (`a9b56d2`), 2026-10-21/22: READY WITH CHANGES through `lock`, NOT READY for `confirm`; 1 BLOCKER, 4 SHOULDs, 9 NOTEs (verbatim)

A separate agent, read-only; it ran no model. Its report follows unchanged.

# Experiment 106, design revision 2 (`a9b56d2`): AI design re-check

*This is an AI review (Claude), read-only. It is not a human validation.*

**Verdict:** READY WITH CHANGES for `freeze` through `lock`; NOT READY for `confirm`. 1 BLOCKER (it gates `confirm` only), 4 SHOULDs, 9 NOTEs.

Revision 1 had 16 findings. 9 are resolved and 6 are partly resolved (S2, S4, S5, S6, S7, N1). N8 was declined, and that is acceptable. None is left unaddressed.

**What holds:**
- **The freeze works.** I replicated it with the runner's own helpers, using the tokenizer only:
  - 66 of the 130 rows are eligible, and all 66 are fresh.
  - 39 of them are kept without a note, so C₆ is 36 clean keeps and contains no borderline row.
  - E₆ is 19 frames.
- **The check record is transcribed exactly.** Its 130 decisions and 36 gradability verdicts match the verbatim AI reports.
- **The statistics and counts hold:** the tail of 0.00197, the Holm threshold, the scaled thresholds for E₆, and the run counts for `reproduce` and `confirm`.
- **The label rows stay mutually exclusive.** The guarded median is never above the non-weak median.

**What must change:**
- **`confirm` must wait** for the user's own check of the 36 frozen rows, or for the user's explicit waiver (B1).
- **The guard list contradicts `explore`.** It forbids the distance-1 runs of E₆ that the qualifier needs and that the code makes (SA).
- **Two label rows can mislead.** `READ_VIA_OTHER_SOURCES` and `READ_LOST` can arise from a split between cue and mid, or from a T that does carry the effect (SB).
- **The offset-2 baseline is too lenient.** A positional head that skips " very" reads as "content" (SC).
- **The rehearsal is incomplete.** It omits the value-only, `self` and `prefix` parts and the per-head arms, which would first run in the once-only `explore` (SD).
- **Timing.** Every SHOULD changes `position_test.py` or `run.py`, so each must land before `reproduce`:
  - `explore` refuses scientific changes made after the reproduction's commit (run.py:1120);
  - `lock` re-derives E₆'s predictions with the current code (run.py:1340–1353).

## Status of revision 1's findings

| # | status | evidence (revision 2 line numbers) and remaining gap |
|---|---|---|
| S1 | RESOLVED | §2 l.53–62 makes the rules mechanical: 101's eligibility, plus the text and adjective checked against 101–105's candidates and D. l.64–65 drops the name rule. The code enforces this in `candidate_rows` (run.py:705–734). Verified: all 26 adjective rows S1 named and all 9 scratch-batch rows are ineligible, and all 8 reciprocal rows S1 named are flagged. Residual problems: the sentence at l.53–54 is wrong (NA), and 105's prefix-token rule was not carried over (NC). |
| S2 | PARTLY | Added: the offset-2 baseline `att_b` (§5.5 l.197–201), the content/positional qualifier (§6 l.242–243), the readings (§8 l.294–299) and "information" in Q6 (l.21–23). Gap: the raw baseline is biased toward "content", and a positional head that skips " very" passes it (SC). |
| S3 | RESOLVED | `cueV` and `midV` are defined (l.114–116, l.179–180, l.188–189) and run in both `explore` and `confirm` (`t_arms`). The value/attention qualifier is at l.244–245. Wording note: NE. |
| S4 | PARTLY | Addressed: (i) the non-weak medians (l.223–224, l.236); (ii) the new row (l.235) and the split of `rest` into `self` and `prefix` (l.188); (iii) the rewording (l.304–308). Gap: the new row also catches a split between cue and mid, and `READ_LOST` catches a T that meets the rec criterion (SB). |
| S5 | PARTLY | The guards are stated by phase (l.90–97), and the reproduction frames are named (l.268–271; verified). Gap: the guard list forbids E₆'s distance-1 runs, which `explore` needs and which the code makes (SA). |
| S6 | PARTLY | Added: the distance-2 rehearsal (l.272–275), and a stop if the identity check fails in `explore` (l.209, l.279–280; run.py:1317–1319). Gap: the value-only mode, the `self`/`prefix` sets and the per-head arms first run in `explore` (SD). |
| S7 | PARTLY | Done: the addendum, the checkers' prompts and answers verbatim, the qualifier on every label (l.80; `answer_of`), and the sensitivity analysis (l.82–84). Not done: the user was never told about the pause option before the irreversible step; the design decided for the user (l.78–80). See B1. The addendum also overstates the rules agent A was given (NB). |
| N1 | PARTLY | Run counts are stated (l.284–290), but "22 runs for 70M" in `explore` is wrong (NA). |
| N2 | RESOLVED | l.47–49 and l.253–257, plus `carries_scaled` and the `NONE` prediction. Minor: C₆'s `p_c` range (NA). |
| N3 | RESOLVED | l.156–157, l.181–183, l.205–207. |
| N4 | RESOLVED | l.269–271; run.py:1084–1090. |
| N5 | RESOLVED | l.218, l.274–275. |
| N6 | RESOLVED | All four parts are in place: the freeze checks freshness (l.265–266), records are read with the gap-aware `frame_from_entry`, `own_executed` covers 106's own runs, the binding is checked path by path, and `authenticate_105` checks 105's ledgers. |
| N7 | RESOLVED | §9 l.320–321. |
| N8 | Not adopted (acceptable) | It was optional, and the value-only parts cover the relay question. |
| N9 | RESOLVED | l.225–228; `answer_of`. |

## New findings

### BLOCKER

**B1. `confirm` should not spend C₆ until the user has checked it or explicitly waived the check.**
- **The authorization's terms.** They include "the user does the human linguistic check of any new sentences" (authorization l.14–20).
- **What the user wrote.** The only later message is "work all night i go to sleep, lets have a breakthrough with this research when i wake up". The addendum itself says this message "does not mention the linguistic check and does not waive it explicitly" (deviation l.9–10).
- **What the design does.** It weighed pausing before `confirm` and did not take it (l.78–80). The assistant has therefore waived a condition of the user's authorization on the user's behalf, just before the one irreversible step that condition protects.
- **The cost of waiting is small:**
  - `freeze`, `reproduce`, `explore` and `lock` do not depend on the check, so the night's work is still done.
  - `confirm` is 3,672 runs (792 + 1,440 + 1,440), about a quarter of an hour at 103's rate.
  - The check itself covers 36 rows, all of them clean keeps.
- **The cost of not waiting is permanent.** The labels carry "C₆ checked by an AI agent only" forever, and a later check by the user has no force (l.82–84).
- **The project's own rules point the same way.** The working rules recorded in the assistant's memory (`codex-collaboration-workflow.md`) say to stop "only for a genuine spec conflict…". This is one, and the user "values a second pair of eyes over speed".
- **The human check has had force before.** In 103 (design l.95–100), a single AI pass was under-inclusive. After a review, the user flagged 4 more rows and chose the strict rule, which added 22 more flags.
- **Fix.** State in §2 and §7:
  1. Run `freeze` through `lock` overnight.
  2. Before `confirm`, show the user the 36 frozen rows with the AI verdicts and the three clean spares (727, 728, 729). Record the user's keep/flag decisions, or the user's explicit waiver in chat, in a committed addendum.
  3. If the user keeps all 36, run `confirm`. The qualifier becomes "C₆ checked by the user, AI flags advisory".
  4. If the user flags any frozen row, 106 stops for the user's choice:
     - (a) confirm as frozen, with the sensitivity analysis; or
     - (b) a reviewed revision that replaces the flagged rows from the spares before `confirm`. C₆ is still unspent, but the frames, the exploration's binding and the lock need that revision, because the runner forbids both a re-freeze and a re-lock.

  If the user waives the check, revision 2 stands as written.

### SHOULD

**SA. The guards by phase forbid the distance-1 runs that E₆'s qualifier needs, and the code runs them anyway.**
- **What the design says.**
  - §2 l.94 guards "C₃ at `d1` … always, except the two reproduction frames … in `reproduce`".
  - §7 step 5 (l.278) runs E₆ at `d2` only.
  - The CUE_READ qualifier needs `att_b(d1)` (l.198–201, l.242–243), and the lock records E₆'s qualifier (l.253–254).
  - 103's archives hold contrasts only, not attention rows.
- **What the code does.** `explore` runs the one/two plain prompts of all 19 E₆ frames at distance 1 and lifts their guard (run.py:1173–1183, 1180, 1195–1200). Verified: all 38 of these prompts are in the guarded set, labelled "103 C3 …".
- **The result.** As written, the design cannot produce E₆'s predicted qualifier, while the code departs from the design's G7 guard list.
- **The code also leaves one point open.** It records whether these runs equal 103's archive bit for bit (`d1_plain_equal_103`), but nothing follows from a mismatch.
- **Fix:**
  - Amend l.94 to read: "…and E₆'s 19 frames' one/two prompts in `explore` (plain runs only, for `att_c(d1)` and `att_b(d1)`)".
  - Amend §7 step 5 and §5.2 to match.
  - State what a mismatch with 103's archive does. Recommended: stop 106 before the lock, as an identity failure does.
  - Fix the run counts (NA).

**SB. `READ_VIA_OTHER_SOURCES` and `READ_LOST` can arise for reasons other than their readings (§6 l.235–236, §8 l.304–308; position_test.py:290–291).**
- **(i) A split reads as "other sources".** Take frames with `rec_cue` ≈ 0.28, `rec_mid` ≈ 0.26 and `self` + `prefix` ≈ 0.10 (§9 l.318–319: the parts need not sum to the whole). T can then carry the effect, and the label is `READ_VIA_OTHER_SOURCES`. Yet §8 says the effect comes "through the target's own value or the prefix", while the cue and the inserted word carry about 0.54 between them. That is SPLIT's reading.
- **(ii) A carrying T reads as "lost".**
  - The row tests `carries == "CARRIES"` only.
  - `md2.carries` returns `CARRIES_SUFFICIENCY_ONLY` or `CARRIES_NECESSITY_ONLY` when the median rec is at least 0.60 and at least 27 frames reach 0.50, but one share is below 0.50 (read_chain.py:349–369).
  - Such a T, with cue and mid below 0.30, is labelled `READ_LOST`. The reading then says "T does not carry the effect … carried elsewhere".
  - The guarded medians inside `carries` push weak frames the same way.
- **(iii) The prefix part is attention only.** The prefix values are identical in both runs, because the prefix precedes the cue. So `rec_prefix` is purely attention moved to or from the prefix by the cue.
- **Fix (no new runs; apply before `explore`):**
  - `READ_VIA_OTHER_SOURCES` requires three things:
    - T's whole patch meets `md2.carries`' rec criterion (any CARRIES* label);
    - the non-weak medians of `rec_cue` and `rec_mid` are both below 0.30;
    - the non-weak median of `rec_self` or of `rec_prefix` is at least 0.30.

    The reading then names whichever source reached 0.30: the target's own value, or attention moved to or from the prefix.
  - `READ_LOST` requires the non-weak medians of `rec_cue`, `rec_mid` and `rec(T)` all to be below 0.30.
  - Everything else is SPLIT.
  - At the minimum, reword `READ_LOST` to "not shown to carry (103's criterion)" and report the non-weak median of `rec(T)` beside it.

**SC. The offset-2 baseline does not separate following the cue from skipping " very" (§5.5 l.197–201, §6 l.242–243, §8 l.294–297).**
- **The baseline is lenient by construction.** At `d1` the cue sits at offset 1. T was chosen for strong attention there (0.56–0.999, §1 l.17–18). So `att_b(d1)` ≤ 1 − `att_c(d1)` is small, and "at least 0.10 above the baseline" is almost automatic once `att_c(d2)` is about 0.15 or more.
- **A worked example.** Take a purely positional head with weights 0.75 / 0.125 / 0.125 at `d1` (offset 1 / offset 2 / rest), which also avoids " very" by content. At `d2` it gives 0.2 to " very", 0.4 to the cue and 0.4 to the rest.
  - `att_c − att_m` = 0.2 > 0.
  - `att_c(d2) − att_b(d1)` = 0.275 ≥ 0.10.
  - The qualifier is therefore *content*, and §8 says the heads find the cue "by its content, not by position" and that the limit is "lifted".
- **Fix:**
  - Keep the first condition.
  - Replace the second with offset-1-excluded shares, computed from T's mean attention:
    - `s_c(d2) = att_c(d2) / (1 − att_m(d2))`
    - `s_b(d1) = att_b(d1) / (1 − att_c(d1))`
    - *content* requires the paired median of `s_c(d2) − s_b(d1)` to be at least 0.10.
  - Why this works: a softmax ratio does not depend on the other keys (independence of irrelevant alternatives). So if the other scores are unchanged, a positional head gives equal shares whatever stands at offset 1. In the example both shares are 0.5. A head with a real attraction to the cue still passes.
  - Keep the raw difference as a descriptive number.
  - Reword §8 to say that the heads' attention follows the cue token beyond what its offset earns. Drop "well above" (the margins are 0 and 0.10) and drop "by its content".
  - Add to §9: the offset-2 token at `d1` is a verb (in 13 of 36 C₆ frames, its last sub-word, such as 'azed' or 'ed'). A head that avoids verbs still reads as content, and with one inserted word, attraction to the cue cannot be separated from avoidance of the verb.

**SD. The distance-2 rehearsal does not cover several paths that would first run in the once-only `explore` (S6 partly).**
- **What `reproduce` (b) runs.** Only `whole`, `all`, `cue`, `mid` and `RM-L00` (l.272–275; run.py:1046).
- **What runs for the first time in `explore`:**
  - the value-only mode (position_test.py:176–178);
  - the `self` and `prefix` source sets;
  - the per-head arms of 160M and 410M;
  - the profile arms above layer 0;
  - the round-2 split on heads outside T.
- **Why it matters.** An exception there marks that model's exploration as an incident, its prediction becomes `NONE`, and `explore` is never re-run (run.py:1124–1125, 1145–1149).
- **Fix:**
  - Add to (b) the `self`, `prefix`, `cueV` and `midV` parts (16 more runs per model) and, on 160M and 410M, one head's per-head arms (6 per frame).
  - Add one bit-for-bit check of the value path. A value-only patch over the prefix changes nothing, because those values precede the cue and are identical in both runs, so it must reproduce the plain contrasts exactly, as `R_m(0)` does for the residual path.
  - Optionally, one round-2 split of a head outside T on one D frame.

### NOTE

**NA. Wrong numbers and sentences:**
- **Run count (l.284–285).** `explore` makes 16 runs per E₆ frame at `d2` for 70M (2 plain, 2 whole, 12 for the six parts), or 18 with SA's distance-1 plain runs. The design's 22 is `confirm`'s count. The 410M total, at most 260 × 19 = 4,940, does match "about 4,900".
- **`p_c` range (l.48–49).** The frozen C₆ has `p_c` 6–7 (27 frames at 7, 9 at 6), not 5–7.
- **The batches (l.53–54).** The sentence "the later batches were written to every rule" is wrong: 14 of 34 rows in 655–688 and 4 of 19 in 689–707 fail the mechanical rules. The freeze excludes them, so only the sentence is affected.
- **"Rehearses every measure" (l.45).** E₆ does not run the `d1` arms or the `d1` control.

**NB. The addendum overstates agent A's instructions.**
- Deviation l.18–22 and design l.71–75 say both agents were given the rule that flags a resultative or depictive reading at `d2`.
- Agent A's prompt (reports l.18–24) did not contain it, and phrased the reciprocal rule as "if animate objects come readily". Agent A reports applying the strict rule anyway (reports l.37).
- Agent B re-checked 655–707 under the explicit rule (reports l.472), but not 601–654.
- Two frozen rows come from agent A's batch: 628 (glazed / shallow) and 630 (rented / comfortable).
- **Fix:** correct the sentence, and include these two rows in B1's check, or have agent B re-check them before the freeze.

**NC. 105's token-level prefix rule is missing.**
- 105 forbade prefix tokens that are target-noun forms, 020's prior nouns or earlier cues (105 run.py:850–854; 105 review, SD).
- Frozen row 696, "Raila and Sami archived …", contains " arch". That is the same prior-noun token 105's review removed.
- **Fix before the freeze:** add the rule. Row 696 drops out and spare 727, whose prefix is clean, comes in. The other spares and all of E₆/C₃ are clean.

**ND. The qualifier uses T's unweighted mean attention (l.200).**
- A head that does not carry the effect can decide the qualifier. For example, 160M's L11.H00 attends 0.999 to the cue at `d1`.
- **Fix:** report each head's qualifier (H4) beside T's, and say in §8 that the qualifier is computed from T's mean.

**NE. A RELAY_READ wording is not checked.**
- The *value* reading (l.300–301) says the heads "act as previous-token heads", but nothing checks attention.
- **Fix:** add the condition "paired median of `att_m(d2) − att_c(d2)` > 0" for that wording, or say "carry the relayed signal through ' very''s value".

**NF. The sensitivity analysis (l.82–84) is only words.**
- It is not implemented, and no rule says what happens when its labels differ from the confirmatory ones.
- **Fix:** state that it uses `score_pairs` with the scaled rules (as for E₆), that it is an addendum outside the lock, and that any difference is printed beside the confirmatory label.

**NG. Two code points for the implementation review:**
- `confirm` lifts the guard on all four cues of C₆ (run.py:1414), whereas §2 l.97 lifts only `one` and `two`.
- `preregistration.md` omits the predicted qualifier (run.py:1368–1371), although the lock's JSON holds it.

**NH. C₆ differs systematically from D, C₃ and E₆.**
- Its names are rare and split into sub-words, which puts 27 of 36 frames at `p_c` 7.
- Its adjectives are longer, evaluative or Latinate: detailed, sophisticated, impressive, and so on.
- 13 of its 36 verbs are multi-token.
- The paired `d1`/`d2` comparison within C₆ is unaffected, but E₆'s predictions may transfer less well.
- **Fix:** add this to §9.

**NI. A descriptive head can stop 106.**
- If a round-2 head (descriptive, outside T) fails the identity check, the lock refuses and 106 stops (run.py:1317–1319). §5.6 l.209 does not distinguish these heads from T's.
- **Fix:** say so explicitly, or void only that head's descriptive arms.

## Verification results

**What I did and did not do.**
- I ran no model and no runner phase, and wrote nothing in the repository. `git status` still shows only the same three untracked 106 files. `outputs/experiment-106/` is empty.
- My scratch scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/recheck106/`: `freeze_sim.py` (with its output `freeze_sim.json`), `fresh_check.py`, `pc_check.py`, `prefix_check.py` and `transcription_check.py`.
- They import the runner as a library and call its pure helpers (`candidate_rows`, `validate_check`, `freeze_order`, `e6_frames`, `gate_d_frames`, `check_frames`), with the tokenizer only, `HF_HUB_OFFLINE=1` and no bytecode written.

**The check record.** It holds 130 decisions: 43 flags and 87 keeps, 22 of the keeps with a note. Its 36 gradability verdicts are 19 yes, 6 borderline and 11 no. Every one equals the verbatim reports, row by row, with a later report replacing an earlier one.

**The freeze, replicated.**
- 130 candidates; 66 eligible; all 66 fresh against G7's 48,605 executed sequences; 51 kept, 39 of them without a note.
- C₆ is: 628, 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 696, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726.
- No row with a note is chosen.
- The remaining order is 727, 728, 729, then the rows with notes.
- `check_frames` passes: E₆, C₆ and the gate frames are disjoint, and none touches a guarded sequence.

**Revision 1's S1 rows.** All 26 of its adjective rows and all 9 scratch-batch rows are ineligible. Its 8 reciprocal rows are all flagged.

**E₆.**
- 19 frames: 101, 105, 110, 114, 115, 122, 140, 141, 160, 166, 168, 171, 172, 174, 176, 180, 181, 184 and 185.
- `p_c` is 4 in 2 frames, 5 in 10, 6 in 6 and 7 in 1.
- No `d2` form has been executed.

**The gate.**
- C₃ frames 120 (mature, borderline) and 130 (terrible, no) are the first two outside E₆ in C₃'s order (101, 105, 110, 114, 115, 120, 122, 130, …).
- The D frames' `d2` forms ("Lena and Omar displayed {cue} very small" and "Ravi and Elena sorted {cue} very plain", `p_c` 5, `p_t` 7) are unexecuted.

**The guards.** All 38 one/two `d1` prompts of E₆ are guarded as "103 C3 …", and `explore` lifts them (run.py:1180).

**The statistics.**
- P(X ≥ 27 | n = 36, p = ½) = 0.0019666. At 26 it is 0.0057, and at 25 it is 0.0144.
- 0.025/6 = 0.0041667.
- The md2 constants match §6: 0.60, 0.50, 27, 0.50, the margin 0.10, the precondition 30, seed 20261017, 10,000 resamples, α = 1/40.
- For E₆: ⌈0.75·19⌉ = 15 and ⌈30·19/36⌉ = 16. The code's thresholds give 27 and 30 at n = 36.

**The run counts, from the code's plans.**
- `reproduce`: 36 per model.
- `confirm`: 22 per frame for 70M and 40 for 160M/410M, so 792, 1,440 and 1,440.
- `explore`, round 1 per E₆ frame: 42 (70M), 84 (160M) and 132 (410M). Round 2 adds at most 128.

**The tolerances.** 1e-3 (70M), 0.030435 (160M), 0.047492 (410M).

**The prefix tokens.** Among the chosen rows, only 696 (" arch", a prior noun from 020) hits the excluded types. The spares, E₆ and C₃ are clean.

**The quoted sources:**
- The author answers, question 7: "Adopted the offered flags" (research/paper-ii/author-answers-2026-10-21.md l.77) — holds.
- 103's design, l.79–81: freshness rests on G7 — holds.
- 103's design, l.95–100: the first AI flags were under-inclusive.

**The code implements §6 as written.** That covers `source_label`, `cue_qualifier`, `relay_qualifier`, `carries_scaled`, and `answer_of` with "C₆ checked by an AI agent only". So SA–SD need code changes before `reproduce`.

## Disposition of the re-check's findings (revision 3)

| finding | disposition in revision 3 |
|---|---|
| B1 | Accepted. The lock waits for the user's check of the 36 frozen C₆ rows (or the user's explicit waiver), committed as `user-check.json`; flagged rows are replaced from the frozen spares in their order; a shortfall stops 106 before the lock. The qualifier on every label states which check governed. The sensitivity analysis is dropped (§2, §7 step 6). |
| SA | Applied. §2's guards lift E₆'s 19 C₃ frames' one/two prompts at `d1` in `explore` (plain runs only); §5.2 and §7 say what they capture and why; a mismatch with 103's archive stops 106 before the lock; the run counts are corrected. |
| SB | Applied. `READ_VIA_OTHER_SOURCES` needs any CARRIES label at `d2`, both cue and mid below 0.30 and self or prefix at least 0.30 (the qualifier names which); `READ_LOST` needs cue, mid and `rec(T)` all below 0.30 (non-weak medians); everything else is SPLIT. The prefix part is described as attention only (H2). |
| SC | Applied. The content qualifier uses the offset-1-excluded shares `s_c(d2)` and `s_b(d1)`; the raw difference is kept, descriptive; §8 reworded ("beyond what its offset earns", no "by its content"); §9 adds the verb at offset 2. |
| SD | Applied. The rehearsal adds `self`, `prefix`, `cueV`, `midV` and `prefixV` (bit for bit), one head of a multi-head T alone and one head outside T alone (a second-round arm). |
| NA | Applied: run counts, C₆'s `p_c` 6–7, the batches sentence, E₆'s "rehearses" sentence. |
| NB | Applied: the addendum and the record state what each agent was given; agent C re-checked rows 628 and 630 under the explicit rules (628 flagged, 630 kept). |
| NC | Applied: 105's token-level prefix rule; row 696 (" arch") drops out. |
| ND | Applied: each head's qualifier is reported beside T's (descriptive); §6 says the qualifier uses T's mean attention. |
| NE | Applied: the *value* reading says the heads carry the relayed signal through " very"'s value; their attention is reported beside. |
| NF | Moot: the sensitivity analysis is replaced by the user's check before the lock (B1). |
| NG | Applied: `confirm` lifts only the final C₆'s one/two prompts; `preregistration.md` shows the predicted qualifier. |
| NH | Applied: §9. |
| NI | Applied: a second-round head's identity failure voids only its own arms (§4, §5.6). |

## Re-check of revision 3 (`4e1a9f0`), 2026-10-22: READY WITH CHANGES for `freeze`, `reproduce` and `explore`; 0 BLOCKERs, 4 SHOULDs, 8 NOTEs (verbatim)

A separate agent, read-only; it ran no model. Its report follows unchanged.

# Experiment 106, design revision 3 (`4e1a9f0`): AI design re-check

*This is an AI review (Claude), read-only. It is not human validation.*

**Verdict:** READY WITH CHANGES for `freeze` → `reproduce` → `explore` tonight. The lock and `confirm` wait for the user's check, as revision 3 provides. 0 BLOCKERs, 4 SHOULDs, 8 NOTEs.

The new findings are numbered S8–S11 and N10–N17, after revision 1's S1–S7 and N1–N9, so that every ID stays unique in the reviews document.

**The re-check of revision 2.** Of its 14 findings:
- 12 are resolved;
- NF is moot, because the user's check before the lock replaces the sensitivity analysis;
- NE is partly resolved.

**What holds:**
- **The freeze.** It replicates with revision 3's code and the current record.
  - 65 of 130 rows are eligible, and all 65 are fresh.
  - C₆ is 36 clean keeps: 628 drops out on agent C's flag and 696 on 105's prefix rule, so 727 and 728 come in.
  - The spares are 729, then 12 rows with notes.
  - E₆ has 19 frames, and `check_frames` passes.
- **The check record.** The uncommitted record equals the verbatim AI reports row for row: 130 rows, 44 flags, 22 notes, and gradability verdicts 19 yes, 6 borderline, 11 no. Agent C's prompt and report equal its session transcript byte for byte.
- **The label rows.** The tightened rows cannot overlap, and they do what SB asked.
- **The plumbing.** The run counts, thresholds, tolerances and guards by phase all match the code.
- **The content qualifier on spent data.** On D's 36 frames at distance 1, T's offset-2 share `s_b(d1)` is 0.48 (70M), 0.58 (160M) and 0.20 (410M). No frame of T's mean reaches 0.9.
  - So *content* is reachable in every model.
  - The extra key at `d2` has a negligible effect (N10).

**What must change, and when:**
- **Before `freeze`:** commit `linguistic-check.json` and the three evidence files.
  - The freeze refuses an uncommitted check (run.py:962).
  - The record verifies against the reports.
- **Before `reproduce`, in one revision committed together with `DESIGN` in run.py:82:**
  - S8: two strings in run.py and a test;
  - the text of S9, S10, S11 and NE.
- **Why before `reproduce`:**
  - `reproduce` runs the first distance-2 prompts (the gate's D frames). §3 and §8 are "before any `d2` run" only if they are final before it.
  - `explore` refuses scientific changes made after the reproduction's commit (run.py:1222).
  - The lock and `confirm` bind the runner's sha256 (1444, 1517). See N17.

## Status of the re-check's findings

| # | status | evidence (revision 3 line numbers) and remaining gap |
|---|---|---|
| B1 | RESOLVED | **Done.** §2 l.84–90: the lock waits for the user's keep/flag on the 36 frozen rows (a flag with a reason) or for a verbatim waiver, committed as `user-check.json`. Flagged rows are replaced from the frozen spares in order, and a shortfall stops 106 before the lock. Also §7 l.299–301 and addendum l.41–48. **Code:** `final_c6` (run.py:903–923), called by the lock (1439) and checked again by `confirm` (1520–1522). This is stronger than the re-check's fix: rows are replaced before the lock, so no re-lock is needed. **Remaining:** the qualifier on the labels and the report's heading misstate the check (S8); E₆'s new sentences are outside the check (S9); what the user is shown, and when (S10). |
| SA | RESOLVED | **Done.** §2 l.96–97 lifts E₆'s one/two `d1` prompts in `explore` only (plain runs). §5.2 l.168–169 says what they capture. §7 l.296–298 and l.300–301: a mismatch with 103's archive stops 106 before the lock. Run counts are at l.306. **Code:** run.py:1285–1304; `exploration_stops` at 1671–1682. **Verified:** all 38 prompts are guarded as "103 C3" and lifted only in `explore`. |
| SB | RESOLVED | **Done.** §6 l.249–250 and l.261; §3 l.118–119 (the prefix part is attention only); §8 l.328–332. **Code:** position_test.py:323–356. **The rows cannot overlap.** Any CARRIES label needs a guarded median `rec(T)` ≥ 0.60, which excludes `READ_LOST`'s `rec(T)` < 0.30. The re-check's examples now give SPLIT and `READ_VIA_OTHER_SOURCES` as intended. **Remaining:** wording only, N16(c). |
| SC | RESOLVED | **Done.** §5.5 l.207–212 (the shares; the raw difference descriptive); §6 l.257–258; §8 l.316–322 ("beyond what its offset earns"; "by its content" dropped); §9 l.346–347 (the verb at offset 2). **Code:** position_test.py:359–380. **Remaining:** the parenthetical at l.209–210 is imprecise (N10); the two conditions can disagree, and the positional reading then misstates the case (S11); per-head shares (N11). |
| SD | RESOLVED | **Done.** §7 l.288–295 adds to the rehearsal `self`, `prefix`, `cueV`, `midV` and `prefixV` (bit for bit), the first head of a multi-head T alone, the first head outside T alone, and `R_m(0)`. **Code:** run.py:1147–1151 and 1183–1187. The counts of 64 and 76 runs are verified. **Remaining:** low risk (N15). |
| NA | RESOLVED | **Done.** Run counts l.306–309 (verified). C₆'s `p_c` at l.52 (re-verified on the new C₆: 27 frames at 7, 9 at 6). E₆'s sentence l.47–49. **Remaining:** the batches sentence (l.54–56) now undercounts by one, because of the new prefix rule (N16a). |
| NB | RESOLVED | **Done.** §2 l.71–78; addendum l.19–28; the reports file's header table l.14–18. Agent C judged 628 (flag) and 630 (keep) under the explicit rules, so every frozen C₆ row was judged under them. **Remaining:** the second spare, 637, was judged by agent A only (N13). |
| NC | RESOLVED | **Done.** §2 l.63–64; run.py:756–758. **Verified:** 696 (" arch") is the only row the rule removes. No spare and no E₆ or C₃ frame is affected. |
| ND | RESOLVED | **Done.** §6 l.255–256 (T's mean; each head's qualifier reported beside it, with no force); H4 l.135; run.py:487–491. **Remaining:** N11. |
| NE | PARTLY | **Done.** §8 l.323–325 now says the heads "carry the relayed signal through ' very''s value" and reports their attention beside it. **Gap:** it keeps "paper II's limit becomes its finding for that model". That is the authorization's phrase for "they are previous-token heads" (authorization l.9), and it still has no attention condition. **Fix (text, before `reproduce`):** make that clause conditional on the paired median of `att_m(d2) − att_c(d2)` being above 0 (the code already reports `att_c − att_m`). Otherwise read: "a relay read from ' very' by heads that do not attend mostly to it; the limit is narrowed". |
| NF | RESOLVED (moot) | The sensitivity analysis is dropped (addendum l.47–48). The user's check before the lock replaces it. |
| NG | RESOLVED | `confirm` lifts only the final C₆'s one/two prompts (§2 l.100; run.py:1537). `preregistration.md` shows the predicted qualifier (run.py:1492). |
| NH | RESOLVED | §9 l.348–350. Re-verified on the new C₆: 27 of 36 frames are at `p_c` 7, and 13 of 36 verbs are multi-token. |
| NI | RESOLVED | §4 l.146–147; §5.6 l.220–222; run.py:261–264 (`is_t_arm`), 1344 and 1671–1682. |

## New findings

### BLOCKER

None.

### SHOULD

**S8. The check qualifier on every label misstates the process, and the report's heading states the opposite of the lock.**
- **What the qualifier says.** After the user's check, every label carries "C₆ checked by the user, AI flags advisory" (§2 l.89–90; run.py:511).
- **What actually happens.** The AI flags were applied at the freeze (§2 l.77–78).
  - The 16 eligible rows that the agents flagged are never shown to the user: 628, 631, 634, 635, 650, 651, 668, 678, 680, 682, 690, 702, 706, 710, 714 and 715.
  - They cannot be reinstated: `final_c6` fills C₆ only from the frozen spares (run.py:903–923).
  - In 102–105, by contrast, the user saw every row with its flag, and the flags were "AI advice, not decisions" (105's `human-linguistic-check.json`, `instructions`).
  - Here the flags decided; only the AI's borderline notes are advisory.
- **The report.**
  - `render_result` hard-codes the heading "## Labels (design §6; C₆ checked by an AI agent only)" (run.py:1705), and the label table has no column for the check.
  - After the user's check, the rendered report would therefore state the opposite of the lock and of `confirm-result.json`.
  - Its closing line, "C₆'s linguistic check is stated with every label" (1659–1661), would also be false.
  - The tests check only `answer["checked"]` (test_experiment_106_runner.py:407–408).
- **Why now.** Both strings are in run.py, which `explore`, the lock and `confirm` bind. A later fix would render as "NOT the locked runner" (1657–1658).
- **Fix, before `reproduce`:**
  - word the qualifier as what happened, for example "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)";
  - render the heading from `lock["checked"]`, or add a column for it;
  - test the rendered heading.

**S9. E₆'s and the gate's distance-2 sentences are new sentences. They run tonight with no user check, and revision 3 no longer says so.**
- **The authorization's term.** "the user does the human linguistic check of any new sentences" (authorization l.20).
- **What changed from revision 2.** Revision 2 said "no human check is made of E₆ (as of D in 102–103)" (its l.47–48). Revision 3 dropped that sentence.
  - §2 l.84–86 now reads the condition as protecting `confirm` only.
  - The addendum (l.41–48) and §9 l.352 cover C₆ only.
- **What runs, and what checked it:**
  - E₆'s 19 distance-2 forms run in `explore`: 76 sequences, none executed before.
  - The gate's two run in `reproduce`: "Lena and Omar displayed {cue} very small" and "Ravi and Elena sorted {cue} very plain".
  - E₆'s only check is agent A's verdict on "two very <adjective>" before a plural noun, given per adjective rather than per sentence (reports l.41, l.129–149).
  - The gate's two had no independent check at all.
- **The precedent.** 105's user checked its discovery set as well: "You are the checker for all 84 rows … (D₂ 301–336, C₂ 337–372, spares 373–384)" (105's `instructions`).
- **The stakes are low.** E₆ has no force on any label; it only sets the non-binding predictions that the lock records. So recording the deviation is proportionate, whereas waiting would cost the night's exploration.
- **Fix (text, before `explore`):**
  - say in §2 and in the addendum that these forms run with the AI gradability verdict only, and why;
  - show the user E₆'s 19 sentences together with the C₆ check;
  - record the user's view of them in an extra field of `user-check.json` (`validate_user_check` ignores fields it does not name), with nothing recomputed;
  - say in §9, and in the report's E₆ section, that E₆'s sentences were checked by an AI agent only.

**S10. The user's check comes after the exploration, and nothing keeps it blind to E₆'s results.**
- **The order.** `explore` (§7 step 5) runs before the user's check (step 6). A flag then changes C₆ mechanically before the lock (§2 l.87–89).
- **What §2 leaves unstated:**
  - what the user should not consult;
  - what a flag's reason must be;
  - what counts as an explicit waiver.
- **The precedent.**
  - 105's question told the user to "judge the sentences only, without consulting the paired template-1 per-frame results", and it listed the flag rules.
  - 105's design review named the risk that the human check's flags "could correlate with remembered C₄ per-frame results".
- **The risk here.** In the morning the exploration's per-frame results will exist, and the user asked for a breakthrough on waking. A flag prompted by E₆'s results would select C₆ on exploration outcomes. An example: frames with long verbs or Latinate adjectives turning out weak at distance 2.
- **Fix (text):**
  - present the check before reporting the exploration's results;
  - ask one question that carries the flag rules and the line "judge the sentences only, without consulting the exploration's results", with "waive the check" as an explicit option;
  - record that question verbatim in `instructions`, together with whether any exploration result had been shown;
  - require each flag to cite a flag rule.

**S11. The *content* rule's two conditions can disagree, and §8's *positional* reading then misdescribes the heads.**
- **The rule.** *content* needs two things (§6 l.257–258); otherwise the qualifier is *positional*:
  - the paired median of `att_c(d2) − att_m(d2)` is above 0;
  - the paired median of `s_c(d2) − s_b(d1)` is at least 0.10.
- **The reading.** *positional* says the heads' attention "is no more than their offset predicts (a local window that reaches two back)" (§8 l.321–322).
- **How they can disagree.** Take a head with both a previous-token preference and a cue preference. The share condition can hold while " very" still gets more attention than the cue.
  - Take 410M's spent baseline: T's `s_b(d1)` is 0.20 on D.
  - Suppose at `d2` that `att_m` = 0.45, `att_c` = 0.30, and 0.25 goes elsewhere.
  - Then `s_c(d2)` = 0.55, a share excess of 0.35, but `att_c − att_m` = −0.15.
  - The qualifier is *positional*, and "no more than their offset predicts" is false.
  - Such splits are plausible for 410M's heads. L07.H10, for example, gives 0.60 to the cue and 0.28 to the first token at `d1`.
- **Keep the first condition.** It also blocks a share artifact: when `att_m(d2)` is near 1, `s_c(d2)` divides by almost nothing.
- **Fix (text, before `reproduce`; `cue_qualifier` already reports both medians):** reword *positional* as follows. "The cue's share at `d2` does not exceed the offset-2 share at `d1` by 0.10, or it does but the heads still attend more to ' very'. The report says which. The limit is narrowed, not lifted."
- **Optional:** a third value, *mixed*. That is a code change, so it would also have to land before `reproduce`.

### NOTE

**N10. The softmax-ratio argument is right in direction but imprecise in wording. It does not make the qualifier err materially toward *positional*.**
- **The wording.** l.209–210 says "a softmax ratio does not depend on the other keys". That holds for the ratio of two keys' weights. A share, `A_k / (1 − A_offset1)`, depends on every key that is not at offset 1.
- **The extra key.** The `d2` form has one more such key. For a purely positional head, `s_c(d2) = s_b(d1)·D1/D2`. The share is therefore lower by `s_b(d1)` times the extra key's share: a bias toward *positional*.
- **The first token.** The prompts have no BOS token (`pm.capture_prompt` and `run_patched` use `prepend_bos=False`). The first token still acts as a sink:
  - in 410M, T's mean attention to position 0 at `d1` is 0.148 on D (L07.H10 alone gives 0.277);
  - in 160M it is 0.022;
  - in 70M it is 0.000.
- **Why the bias is negligible.** The sink sits at an absolute position, so it is in both denominators. The extra key is then a far prefix token: position 1 gets about 0.001 at `d1`. The bias is therefore below 0.01, against a margin of 0.10.
- **No ceiling.** T's median `s_b(d1)` on D is 0.48, 0.58 and 0.20.
  - The per-frame maxima are 0.73, 0.82 and 0.33, and no frame reaches 0.9.
  - At these baselines, the 0.10 margin equals about 0.40, 0.43 and 0.54 nats of extra preference for the cue.
- **Fix:**
  - reword the parenthetical, for example: "the ratio of two keys' weights does not depend on the other keys; the share counts them, and the `d2` form adds one far key, a small bias toward *positional*";
  - add to §9 that the query also changes between the forms, because at `d2` the adjective follows " very".

**N11. Per-head shares are noise when the offset-1 key takes nearly all of the attention.**
- **L11.H00** gives 0.999 to the cue at `d1`, leaving 0.001 elsewhere. Its `s_b(d1)` on D has an interquartile range of 0.04–0.83, and 8 of its 36 frames are at or above 0.9.
- **L07.H07** has 4 frames at or above 0.9.
- **At `d2`,** the same happens to `s_c(d2)` for any head that goes almost entirely to " very".
- These qualifiers have no force (H4), but L11.H00's is meaningless.
- **Fix:**
  - report each head's leftover, `1 − att_c(d1)` and `1 − att_m(d2)`, beside its shares;
  - call a head's qualifier undefined when its median leftover is below about 0.02, or state this in §9.

**N12. In 160M and 410M, `READ_VIA_OTHER_SOURCES` (*self*) can be T's own read, made in two steps.**
- A later T head's `self` part swaps in the donor's `x_l(p_t)`, which already contains an earlier T head's donor output (§9 l.344–345).
- So "through the target's own value" (§8 l.328) can mean that T read the cue in an earlier layer and picked it up again at `p_t`.
- **Fix:** say this in the reading for multi-layer T.

**N13. Spare 637 was never judged under the explicit "very" rule.**
- Row 637 ("Karin and Leif braised {cue} tender") is the second spare.
- Only agent A judged it, and agent A's prompt had no rule on resultative readings.
- Its own note reads "'tender' reads as braising's result". That is the reading agents B and C were told to flag (reports l.181, l.503).
- It enters C₆ only by the user's decision.
- **Fix:** show that note beside the row in the user's check.

**N14. The two check records.**
- **`user-check.json`.** `validate_user_check` requires the waiver to be quoted, but not the user's keep/flag answer.
  - **Fix:** quote that answer verbatim, as 102–105's records do, and give the record an AI integrity review before its commit, as the linguistic-check record had.
- **`linguistic-check.json`.** It changed after its integrity review: 628's flag, and the `method` and `instructions` fields.
  - This re-check verified the changed record (see Verification results).
  - **Fix:** say so in that review's disposition, or have its reviewer re-check it.

**N15. Rehearsal coverage.**
- The RC arms (at `p_c`) and every profile arm above layer 0 first run in `explore`.
- The risk is low. They use the same replacement path as RM-L00, and `explore` captures every layer's residual at every position (run.py:1306).
- An exception there would still turn that model's exploration into an incident, with the prediction NONE.

**N16. Numbers and wording.**
- (a) l.54–56: with 105's prefix rule, 19 rows of 655–730 fail, not 18:
  - 9 on the earlier-cue rule;
  - 8 on an earlier candidate's adjective;
  - 1 on 025's lists only;
  - 1 (696) on the prefix rule.
  So the sentence should say 19, and "nearly half" rather than "most".
- (b) l.3–4: the re-check's verdict was "for `freeze` through `lock`", not "through the exploration".
- (c) l.249: "meets `md2.carries`' rec criterion … (any CARRIES label)" names two different conditions. If the rec criterion holds but both shares are below 0.50, `md2.carries` returns NOT_CARRIES. The code uses "any CARRIES label"; keep only that wording.
- (d) l.126–127: `CUE_READ` needs `rec_cue` to beat `rec_mid`, not to carry "most of what T carries".
- (e) position_test.py:34: the comment on `CONTENT_MARGIN` still describes the raw difference.
- (f) Spare 671 has `p_c` 5, so the final C₆ can contain a row at `p_c` 5. l.52 speaks only of the frozen C₆.

**N17. The order of commits tonight.**
- `reproduce` runs the first distance-2 prompts: the gate's two D frames, each with 15 arms per model.
- §3 and §8 say they were written before any `d2` run. The text of §3, §6 and §8 should therefore be final, and committed, before `reproduce`.
- A text revision also needs `DESIGN` in run.py:82 updated. That is a scientific change, so it belongs in the same commit as S8's code.

## Verification results

**What I did and did not do.**
- I ran no model, no runner phase and no test suite (pytest would write to the repository's `.pytest_cache`).
- I wrote nothing in the repository. An audit hook refused any write inside it and any model boot; it refused nothing.
- `git status` was identical before and after, and `outputs/experiment-106/` is empty.
- My scripts and outputs are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/recheck106-r3/`: `guard.py`, `freeze_sim.py` (with `freeze_sim.json`), `fresh_guard_check.py`, `d1_shares.py` (with `d1_shares.json`), `transcription_check.py`, `agent_c_check.py`, `inspect_archives.py`, `slice_keys.py` and `find_attn.py`.
- They import run.py at `c425dc7` as a library and call its pure helpers with the tokenizer only (`HF_HUB_OFFLINE=1`, no bytecode, `GIT_OPTIONAL_LOCKS=0`). The spent archives were only read, with `torch.load`.

**The freeze, replicated (revision 3's code and the current record).**
- 130 candidates; 65 eligible, all fresh against G7's 48,605 executed sequences.
- Ineligible in 655–730 (19 rows): 655, 656, 658, 659, 660, 661, 666, 667, 669, 672, 673, 674, 676, 677, 693, 696, 699, 700, 705.
- 44 flags and 86 keeps, 22 of the keeps with a note. 49 rows are kept, eligible and fresh, 36 of them without a note.
- **C₆:** 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728.
  - No row in it has a note.
  - `p_c` is 7 in 27 rows and 6 in 9.
  - 13 verbs are multi-token.
- **The spares, in order:** 729 (clean), then 637, 665, 671, 681, 685, 689, 692, 694, 698, 720, 725 and 730, each with a note.
- **E₆:** 101, 105, 110, 114, 115, 122, 140, 141, 160, 166, 168, 171, 172, 174, 176, 180, 181, 184, 185.
  - `p_c` is 4 in 2 frames, 5 in 10, 6 in 6 and 7 in 1.
  - None is rejected.
- **The gate.**
  - C₃ 120, "Hector and Inez pruned {cue} mature" (`p_c` 7), and C₃ 130, "Tyler and Uma cooked {cue} terrible" (`p_c` 6).
  - The D frames' `d2` forms have `p_c` 5 and `p_t` 7.
- `check_frames` passes.

**Freshness and the guards.**
- E₆'s 76 `d2` sequences and the gate's 8 are unexecuted.
- E₆'s 38 one/two `d1` prompts were executed (in 103) and are guarded as "103 C3". Only `explore` lifts them (run.py:1285–1286).
- `reproduce` lifts only the gate's one/two prompts (1153–1155).
- `confirm` lifts only the final C₆'s one/two prompts (1537–1538).

**The check record.**
- All 130 decisions and notes equal the verbatim reports: agent A's table for 601–654, agent B's round-2 and round-3 tables for 655–730, and agent C for 628 and 630.
- The gradability verdicts are 19 yes, 6 borderline and 11 no.
- Agent C's prompt and its handback report equal its transcript (`a1cb845eaf47ba892`, 20:54:01–20:56:24Z) byte for byte.

**Spent attention at distance 1 (D's 36 frames, none weak).**
- Sources: 102's `retrodict-p70-a1.pt`, 102's `discover-p160.pt` and 103's `discover-p410.pt`.
- Each value is ½(A^one + A^two) at `p_t`, and the table shows medians over the frames.
- Attention to position 1 is at most 0.001 in every model.

| model | head | to the cue | offset 2 | self | first token | leftover | `s_b(d1)` median [IQR] | frames ≥ 0.9 |
|---|---|---|---|---|---|---|---|---|
| 70M | L03.H04 (= T) | 0.733 | 0.120 | 0.118 | 0.000 | 0.267 | 0.48 [0.39, 0.56] | 0 |
| 160M | L03.H01 | 0.883 | 0.049 | 0.027 | 0.033 | 0.117 | 0.39 [0.31, 0.53] | 0 |
| 160M | L07.H07 | 0.829 | 0.117 | 0.034 | 0.018 | 0.171 | 0.72 [0.58, 0.83] | 4 |
| 160M | L11.H00 | 0.999 | 0.000 | 0.000 | 0.000 | 0.001 | 0.30 [0.04, 0.83] | 8 |
| 160M | T (mean) | 0.879 | 0.061 | 0.025 | 0.022 | 0.121 | 0.58 [0.40, 0.70] | 0 |
| 410M | L07.H02 | 0.795 | 0.068 | 0.047 | 0.062 | 0.205 | 0.35 [0.32, 0.42] | 0 |
| 410M | L07.H10 | 0.601 | 0.030 | 0.098 | 0.277 | 0.399 | 0.07 [0.05, 0.11] | 0 |
| 410M | L17.H04 | 0.690 | 0.089 | 0.120 | 0.085 | 0.310 | 0.31 [0.23, 0.35] | 0 |
| 410M | T (mean) | 0.660 | 0.063 | 0.092 | 0.148 | 0.340 | 0.20 [0.17, 0.26] | 0 |

**Counts and thresholds, from the code.**
- `reproduce`: 64 runs (70M) and 76 (160M, 410M).
- `explore`, round 1, per E₆ frame: 42, 84 and 132 runs. Round 2 adds at most 128, so 410M runs at most 260 × 19 = 4,940.
- `confirm`: 22 runs per frame (70M) and 40 (160M, 410M), so 792, 1,440 and 1,440.
- E₆'s thresholds: ⌈0.75·19⌉ = 15 and ⌈30·19/36⌉ = 16.
- Tolerances: 0.001, 0.030435 and 0.047492.
- P(X ≥ 27 | 36, ½) = 0.00197, below 0.025/6 = 0.00417.

**The code against the design.**
- The code implements revision 3 as written, except for S8 (run.py:511 and 1705) and N16(e).
- `ValueProgram` reads the tensors that `atp.LayerProgram` reads: `ln1.w`, `ln1.b`, `cfg.eps`, `W_V`, `b_V` and `W_O`.
- **The bit-for-bit checks.**
  - The plain and patched paths both use `use_attn_result=True` and `prepend_bos=False`.
  - 102 compared its NOOP arms with the plain runs bit for bit (102 run.py:1870–1871); its calibration and confirmation records hold no failures.
  - So the new `prefixV` and `R_m(0)` checks are expected to pass. A failure would stop 106 at the gate without spending anything that runs only once.

## Disposition of the re-check of revision 3 (revision 4)

| finding | disposition in revision 4 |
|---|---|
| S8 | Applied. The qualifier reads "C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)" (or the waiver's); the report renders the governing check in its heading and on every label (a test checks both, after the user's check, a spare and a waiver). |
| S9 | Applied. §2 and the addendum say that E₆'s 19 and the gate's two distance-2 sentences run with the AI gradability check only or no check, and why; the user is shown E₆'s sentences with the C₆ check, and an `e6_view` field records the user's view without effect; §9 and the report's E₆ heading say so. |
| S10 | Applied. The user's check is shown before any exploration result; the question (recorded verbatim) carries the flag rules, "judge the sentences only, without consulting the exploration's results" and a waiver option; `user-check.json` records the answer verbatim and `exploration_results_shown`; each flag cites a rule; each decision carries its row's text (the runner checks it). |
| S11 | Applied, with the optional code: the qualifier has a third value, *mixed* (the share condition holds while " very" gets more attention), and *positional*'s reading is reworded; §8 reads each. |
| NE | Applied. The *value* relay's reading depends on the non-weak median of `att_m(d2) − att_c(d2)` (reported by `relay_qualifier`): previous-token heads if above 0, otherwise a relay read by heads that do not attend mostly to " very". |
| N10 | Applied: §5.5's sentence on the shares is reworded (the far extra key, a small bias toward *positional*); §9 adds that the query changes between the forms. |
| N11 | Applied: the leftovers are reported; a qualifier whose median leftover is below 0.02 is *undefined* (T's and each head's). |
| N12 | Applied: §8's *self* reading for multi-layer T. |
| N13 | Applied: the spares are shown with their notes, 637's provenance stated. |
| N14 | Applied: `user-check.json` quotes the user's answer and gets an AI integrity review before its commit; the linguistic-check record's changes after its first review were re-checked (its integrity re-check, PASS WITH NOTES, is in the evidence). |
| N15 | Applied: the rehearsal adds `R_c(1)` and `R_m(1)` (72 and 84 runs per model). |
| N16 | Applied: (a) 19 rows, by rule; (b) the header's verdicts; (c) "any CARRIES label" only; (d) CUE_READ's wording in H2; (e) the `CONTENT_MARGIN` comment; (f) a spare can bring `p_c` 5. |
| N17 | Applied: the design text and the code (with `DESIGN` updated) are committed together before `reproduce`. |
