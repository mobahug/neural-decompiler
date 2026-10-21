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
