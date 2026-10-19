# Experiment 105 design reviews

Every review here is an AI review (Claude), not human validation.

## Review of revision 1 (`0e69701`), 2026-10-19: READY WITH CHANGES, 0 BLOCKERs, 12 SHOULDs, 12 NOTEs (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 105, design revision 1 (`0e69701`): AI design review

**Verdict: READY WITH CHANGES.** 0 BLOCKERs, 12 SHOULDs, 12 NOTEs.

The design hangs together, and nearly every factual claim about the code and the records holds (see "Verification results").

**Two claims fail, both in the reproduction gate:**
- (b) names a frame whose head singletons were never archived;
- (a) cannot run "with no model" as written.

**The larger issues:**
- **Scientific framing.** CORE_SAME can say little while the cue–adjective window, adjacency and the direct-object construction are all held fixed. The authorization also expected a "general number read", which 105 cannot test.
- **The positive-control suffix.** On template 2, 70M's read is itself a hypothesis (H5), not a control.
- **Gate coverage.** The gate does not exercise the once-only `discover` path.
- **Missing pieces.** Several readings and predictions are not stated.

Apply the SHOULDs before implementation. S5 needs the user's answer.

## Scientific assessment (task 1, in brief)

- **The questions.** Q4 and Q5 are well posed, and their outcomes are mechanical.
  - Q4 is a near transfer of the recipe: the same model and the same cue–adjective window. H1 says little about the recipe's generality across models.
  - Q5's statistically tested answer is H4 (T₄₁₀'s X label). H2 is one deterministic observation of MD-2's output and should be secondary (S7, S8).
- **The paired design.**
  - *Value:* the token at p_t, the cue and adjacency are identical within each pair. So the per-adjective comparison (T₄₁₀ on C₂ against C₄) isolates what changes before the cue: the subject NP, the time adverb and the verb, jointly. The verb change cannot be separated from the subject change.
  - *Cost:* generalization holds only across frames, and the adjectives are spent. The NP's syntactic role (direct object of a past-tense transitive verb) is also unchanged, so template 2 is close to template 1 (S5).
- **Leakage.**
  - No measured quantity from C₃ or C₄ enters MD-2, the lock's sets or any test. Only the no-force paired analysis uses C₄'s values.
  - Every C₃ and C₄ adjective is used, so no per-frame result selected a word.
  - Residual channels are small:
    - the occupations and verbs were written with template-1 results known;
    - the human check's flags could correlate with remembered C₄ per-frame results (S11).
  - Scientifically, C₂'s cue–adjective bigrams were already run in all three models (as C₄). H4 and H5 are therefore partly predicted by C₄'s per-adjective results. That is the design's intent, and the readings should say so.
- **Adjacency (§12).** 105 remains informative about prefix invariance.
  - About 100 heads in 410M attend ≥ 0.1 to the cue (104 §4: N-CUE's pool alone has 97).
  - So CORE_SAME is not forced by previous-token attention; it depends on the specific heads' outputs.
  - It cannot separate number reading from previous-token copying, as the design says.
- **H2.** Its outcome is defined mechanically, with three gaps:
  - a `NOT_REPLICATED` stop carries a candidate set (S10);
  - `CORE_DISJOINT` can still share L07.H10 with T₄₁₀ (N7);
  - any T₂ that contains both core heads reads `CORE_SAME`, whatever its size or stages (S7).

  A "chance level" for MD-2 picking these heads is not a meaningful null, because MD-2 is driven by measured effects, not by sampling. Calibration should come from comparing D₂'s tables with D's and from the robustness map (S8), at no extra runs.
- **When CORE_SAME would be uninformative.** Suppose the read heads' outputs at p_t depend only on the cue and adjective tokens, through positional (previous-token) attention. Then CORE_SAME follows for any adjacent frame.
  - Template 2 changes nothing inside the window and keeps the construction. CORE_SAME would mainly rule out routing that depends on the subject or prefix.
  - S8, and optionally a template that changes the NP's role (S5), would make it more informative.

## Findings

### SHOULD

**S1. Gate (b) names a frame with no archived singletons.**
- §6(b) re-runs the singletons of L07.H02 and L17.H04 on "D's first two frames" and requires `torch.equal` with 103's archive.
- In pool order (`rt.D_IDS`), those frames are `coordinated-adjective-1` and `coordinated-adjective-2`.
- 103's `md2_rounds` keeps HEAD specs only for D1 frames (`spec.frame_id in d1_set`).
- 102's committed split puts `coordinated-adjective-1` in **D2** (`md1-record.json` at `/retrodiction/md1/d2`; also `discovery-160m.json`; `md1.split_d` agrees).
- Its 4 singleton runs therefore have no archived counterpart. The gate as written ends in a KeyError incident or a false mismatch.
- **Fix:**
  - Use `coordinated-adjective-2` and `coordinated-adjective-fresh-1`, the first two D1 frames in pool order.
  - Also add the L0 profile patch at p_c (discover's bitwise L0 check).
  - Require each profile patch's G3 value to be ≤ the contract's 1e-4, so the gate exercises both in-round checks of `md2_rounds`. This makes 2 × (4 + 10 + 4) = 36 runs.

**S2. Gates (a) and (b) do not exercise what is new and once-only.**
- (a) re-analyses D. (b) is a 32-run subset that cannot go through `md2_rounds`: `md1.split_d` raises unless given exactly 36 frames, and `md2_rounds` runs rounds 0 and 1 in full.
- Neither gate touches:
  - 105's `discover` building D₂ from `frames-105.json`;
  - D₂'s four prompts, their labels and cue ids;
  - the `saved` dict's initialization (including `dla_inputs`);
  - the ledger prefix and the subclass's state and record paths;
  - the guards in force (C₂ guarded, D₂ not);
  - the setup values reaching `split_d`, `behavior_min` and the thresholds;
  - G0's reload and H2's computation.
- A wiring defect would surface only during the run, and would spend D₂ and its blindness.
- **Fix: add three checks.**
  - **(c) A test-world rehearsal** of 105's own `discover` method, end to end, on D₂'s frozen frames with a stub model (as the 103 and 104 test suites do). It asserts that:
    - the R0, R1 and J ledgers' key sets equal `md1.round0_specs`, and `round1_specs` filtered as 103 filters them, over D₂ with the stated labels and cue ids;
    - every key parses through `rt.executed_sequences` against the frames file;
    - D₂'s D1/D2 equal `md1.split_d(ids, 18)`;
    - nothing is written outside 105's paths;
    - the record carries H2's outcome and recomputes (G0).
  - **(d) A tokenizer-only check** in `validate` or `freeze`: every D₂ and C₂ prompt's token ids equal `frame.prompt_ids(cue_id)` for the four cues.
  - **(e) Optionally, a 70M rehearsal** of the same `discover` code path on spent D, compared with 102's archive. 103 set the precedent: 2,736 contrasts reproduced bit for bit, in about 3 minutes.

**S3. Subclassing 103's Runner inherits 103's module constants.**
- What carries over cleanly: `md2_rounds`, `analyse`, `tables`, `dla`, `joint_plan` and `run_joint`. They depend only on:
  - `self.setup.d_split`, `.thresholds` and `.behavior_min` (103's `PRODUCTION` gives 18, `md2.THRESHOLDS` and 30);
  - `self.executor` and `self.write_state`;
  - the frames and prompts passed in.
- What reads 103's globals:
  - `experiment_dir`, `output_dir`, `state_path` and `file`: 103's folders and `FILES`. Unless overridden, ledger and state writes target `outputs/experiment-103/results.json`.
  - `provenance`: `EXPERIMENT = "103"`, 103's `DESIGN`, `md2.SCOPE`.
  - `load_state`: 103's `DURABLE`.
  - `require_committed_code` and `require_unchanged_since`: 103's `scientific_changes`, which does not count 105's runner as scientific.
  - `_recover`, `_ran` and `_withdraw`: 103's `MODEL_PHASES`, which has no `reproduce`.
  - `__post_init__`: refuses any setup other than 103's `PRODUCTION` object on the real repository.
- 104 avoided all of this by not subclassing.
- **Fix: choose one route in the design.**
  - (i) Keep 103's `PRODUCTION` setup object and override every path, provenance, state, scientific-path and recovery method. Add a test that lists the inherited methods 105 calls and asserts that none reads a 103 module constant.
  - (ii) Follow 104's pattern: a standalone runner that calls `md2_rounds` and `analyse` through a small adapter.
- The guarded launcher would refuse a stray write, but only at runtime.

**S4. Gate (a) cannot run "with no model" as written.**
- `analyse` → `dla` needs `nouns.dw[scorable]`, `weights.ln_final_w` and `weights.eps`.
- The archive saves `dla_inputs` (u_bar, gamma and eps) for exactly this purpose.
- **Fix: state the mechanism.**
  - Either a shim built from the archive's `dla_inputs` (`dw` = u_bar as one row, `scorable = (0,)`, `ln_final_w` = gamma, `eps`), or load 410M's weights with no forward pass.
  - State that the comparison excludes the fields `discover` adds after `analyse` (`measurements`, `ledgers`, `accounting`, `g3_max`).
  - Re-encode the recomputed record as `write_file` does (`jsonable` then `ri.encode_nonfinite`) before the canonical comparison.

**S5. Informativeness, against what the authorization promised.**
- The user's option read: "finds the same two heads (which would point to a general number read)".
- The design itself (§2, §12) says 105 cannot separate a number-reading head from a previous-token head that copies the cue.
- Template 2 also keeps the NP's role. It changes only the subject NP, adds a time adverb and changes the verb.
- **Fix:**
  - (i) Tell the user explicitly, before the human check, that the "general number read" reading is not testable here. The claim will be: invariance of the localization to the subject and prefix, with adjacency, the cue, the adjective and the object construction held fixed. Record the answer.
  - (ii) Restate Q5's readings (§8) and §12 to match.
  - (iii) As an option for the user: a template that changes the NP's role while keeping adjacency, for example a prepositional object ("Yesterday the florist worked with {cue} lovely"). This needs no code change and would make CORE_SAME more informative, at the cost of rewriting the 84 rows.

**S6. The positive-control suffix is confounded on template 2.**
- Whether T₇₀ carries on C₂ is H5, a cross-template hypothesis.
- **Effect on T₂:** a genuine non-transfer in 70M would attach `_POSITIVE_CONTROL_FAILED` to T₂'s labels. T₂ is discovered and confirmed on template 2 and involves no cross-template inference.
- **Effect on every 410M label:**
  - 70M's weakest C₄ frame was −1.35 nats (104's confirm integrity review: [−5.83, −1.35]).
  - A modest weakening on template 2 could fail 70M's precondition (30 non-weak frames of 36).
  - Every 410M label would then carry `_POSITIVE_CONTROL_NOT_EVALUABLE`, for a reason unrelated to 410M.
- **Fix:**
  - Drop the suffix from T₂'s labels.
  - For the X labels, drop it too, or restrict it to an incident in 70M's runs (a pipeline failure).
  - Rely on the reproduction gate and each model's own precondition for the measure's validity.
  - Report T₇₀'s outcome as H5 only.

**S7. The readings cover 2 of about 20 combinations, and the headline is the untested part.**
- §8 reads only CORE_SAME with `X_READ_TRANSFERS` and CORE_DISJOINT with `X_READ_TRANSFERS`. Missing are, among others:
  - CORE_PARTIAL, the threshold-sensitive case §12 anticipates;
  - CORE_SAME with `X_READ_NOT_TRANSFERRED` or with `X_READ_TRANSFERS_NOT_SPECIFIC`;
  - NO_READ with `X_READ_TRANSFERS`: the recipe is fragile while the read transfers.
- **Fix:**
  - Preregister a full table: H2's outcome × the X label, plus T₂'s label, with the sentence each cell licenses.
  - Make the X label Q5's primary answer, and H2 a secondary observation qualified by S8.
  - State how CORE_SAME is read when |T₂| > 3 or when T₂'s stage layers are not {7, 17}.

**S8. Calibrate H2 with graded descriptive evidence that needs no runs.**
- **Fix:** preregister these as no-force items of the discovery record:
  - (i) the ranks of L07.H02, L07.H10 and L17.H04 in D₂'s D1 singleton, DLA and attention tables, against their ranks in 103's D;
  - (ii) the Spearman correlation over the 384 heads between D₂'s and D's singleton tables (and DLA tables), and their top-10 overlap;
  - (iii) R_c for D₂ beside D's, with the drops at layers 7 and 17;
  - (iv) H2's outcome in each of the robustness map's 10 cells, reporting unmeasured cells as such;
  - (v) L07.H02's coverage of Δ₇ on D₂. In 103 it was 0.4926, just under the 0.5 rule that admitted L07.H10.
- Also make H1's "stages at L7 and L17" a mechanical check: T₂'s stage layers = {7, 17}.

**S9. Several predictions are missing.**
- None is given for X-T410, for T₂'s B-DLA and B-TOP, or for T₂'s members. 104 stated all of these.
- **Fix: state conditional predictions now.** For example:
  - T₂ = {L07.H02, L17.H04}: X-T410 is `NOT_BEATS`, because T₄₁₀ ⊃ T₂ (on C₄, T − L07.H10 measured 0.756 against T's 0.858).
  - T₂ = T₄₁₀ plus a late head: `NOT_BEATS` (GREEDY+1 measured 0.902 against 0.858).
  - B-DLA and B-TOP: `NOT_BEATS` if they share both core heads.
  - Let the lock add the proxies mechanically from D₂'s tables, before confirm.

**S10. The fallbacks after a discovery stop or incident are incomplete.**
- (i) N-BEST's fallback to 103's D tables covers only "the behavior stop". An incident in `discover` also leaves no D₂ tables.
  - **Fix:** apply it whenever the committed discovery record lacks D₂'s attention, singleton or DLA tables.
- (ii) `md2.decide` returns `STOP_NOT_REPLICATED` with a non-null `read_set` (the candidate).
  - **Fix:** compute H2 only when `chain.stop is None`; otherwise the outcome is NO_READ, with the candidate's overlap with T₄₁₀ reported descriptively.
- (iii) State that confirm's T₄₁₀ and H5 parts run whatever the discovery's outcome, an incident included.

**S11. The human check: a new flag rule, the spare budget and the pairing.**
- **A new rule.** The proposed rules miss a risk specific to template 2. With verbs that take an object complement (keep, make, find, report, abandon), "V one ADJ" parses as the pronoun `one` plus a predicate adjective ("kept one usable"), and then no noun follows.
- **Fix:**
  - Add the flag rule: "`one`/`two` can be read as a pronoun followed by a predicate adjective".
  - Instruct the checker not to consult the paired template-1 per-frame results.
  - Replacing a paired row by an unpaired spare erodes the design's key feature. Consider writing, before the check, one paired alternate per row (the same adjective, another verb or occupation), used before any spare.
- **The spare budget.** 4 of the 12 spares are rated likely flags in the advisory below. A check that flags more than about 8 main rows ends in a shortfall.

**S12. Operational: memory during the once-only runs.**
- At this review's time the machine had about 0.66 GB of its 11 GB swap free and about 60 MB of RAM free.
- `discover` holds the 410M model plus about 170 MB of saved slices for about 75 minutes. Every phase's `inputs()` also parses 019's 177 MB state file.
- An out-of-memory kill after the first ledger is an incident that spends D₂.
- **Fix:** add a launch preflight requiring memory headroom (for example, at least 4 GB of RAM plus swap available) and the closing of other heavy processes, before `discover` and `confirm`.

### NOTE

- **N1. The adjacency constraint's locus.** p_t = p_c + 1 is enforced by `pm.Frame.__post_init__`: coordinated frames carry exactly one suffix token, and the other two `TEMPLATE_ORDER` ids carry none. So no frame with a gap can be built without editing `plural_mechanism.py`, a bound file. `read_intervention` and `read_transfer` only assume it in their freeze checks. Cite `pm.Frame`.
- **N2. A frozen eligibility rule is inverted for the paired rows; say so.** The frozen rule "the adjective is not an earlier candidate's" (the taken map continued through 101–104, plus 104's earlier-adjective and D-adjective checks) is deliberately inverted for rows 301–372. Under the 101–104 taken map, all 72 paired rows fail it, as verified. State that the paired rows replace it by "equal to the paired frame's token", and that the spares keep it.
- **N3. Prompt labels.** D's `two` prompt carries 020's label `cardinal:pl` (103's keys look like `coordinated-adjective-1|cardinal:pl|767|…`), while 104's `one_two_prompts` used `two`. "As D's" is ambiguous; fix D₂'s and C₂'s labels in the design. G7 itself is label-independent.
- **N4. The occupation rule needs a definition for multi-token words.** 52 of the 84 occupations are multi-token (" to|ym|aker", " t|iler", " pl|umber"). Define "not an earlier cue word" at the word level, and by id for single-token words.
- **N5. Where X-T410 sits.**
  - In the selection family it raises B-DLA's and B-TOP's Holm counts from (26, 25) to (26, 26, 25).
  - It answers a different question (template-specific re-discovery against transfer) and is not size-matched.
  - Consider a separate family (m = 1).
  - Report the reverse direction (frames where T₄₁₀ − T₂ > 0.10) descriptively.
  - Remove the duplicate if X-T410 coincides with B-DLA or B-TOP.
- **N6. H4 with m = 1 (N-BEST only) is acceptable.**
  - N-ALL and N-CUE were nearly implied by CARRIES in 104, and when T₂ ≠ T₄₁₀ they would cost about 150 sets (about 40 minutes).
  - `X_READ_TRANSFERS` must never be reported as `READ_SET_SPECIFIC`.
  - Cheap descriptive additions for T₄₁₀ when T₂ ≠ T₄₁₀: U-OUT and ALL-LAYERS (2 sets, 144 runs).
- **N7.** `CORE_DISJOINT` means "neither core head", yet T₂ ∩ T₄₁₀ could be {L07.H10}. Rename it `CORE_NEITHER`, or define it precisely.
- **N8. Bind the gate and the freeze in `discover`.** It should refuse unless `frames-105.json` and `reproduction.json` are committed and the last `reproduce` attempt passed. The discovery record should carry both digests; §11 states only that the lock binds the freeze record.
- **N9. 160M's and 70M's N-BEST come from template-1 tables** (stated in §12).
  - Optional, after 410M's discovery so its blindness is unaffected: rounds 0–1 on D₂ for 70M and 160M (about 2,600 and 6,900 runs) would give template-2 tables.
  - Not required.
- **N10. Wording.** "A new verb for each adjective" means "different from the paired frame's verb". 31 of the template-2 verbs occur in some earlier template-1 candidate.
- **N11. The EXACT case.** If T₂ = T₄₁₀, the X family and T₂'s specificity family test the same N-BEST comparison, at m = 1 and m = 3. Say that both are reported.
- **N12. Extend the paired descriptive analysis** to T₁₆₀ and T₇₀ (C₂ against C₄). It needs no extra runs.

## Verification results

Scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-design/` (`eligibility.py`, `eligibility.json`, `d_frames.py`). They used the tokenizer only, with `HF_HUB_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`. Instead of `inputs()`, whose load of every earlier experiment's state file was too heavy for this machine, the exclusions were built with `ri.exclusions_from_committed` from the committed files. No repository file was created or changed, and `git status` is clean.

**The code claims:**
- **p_t = p_c + 1 and one adjective token: holds**, enforced by `pm.Frame` (N1). `ri.P_C_RANGE = (4, 7)` is enforced in `ri.candidate_status`.
- **`md2_rounds` and `analyse` are reusable with new frames and prompts: holds, with the caveats in S3.**
  - `split_d` requires exactly 36 distinct ids.
  - The prompts dict must hold `ref`, `two`, `three` and `many`.
  - `tables` and `dla` take p_c and p_t from each frame, with no D-specific assumption.
  - The singletons are measured on D1 only, and the D1 split sorts by sha256("102|split|<id>"), so it works for new ids.

**103's records:**
- **The code binding:** 103's discovery record binds 39 files (37 package files and the two runners). All are unchanged at `0e69701`, and there is no extra package file.
- **The archive:** `discover-p410.pt` (172 MB) has sha256 `3b135725…`, equal to the record's.
- **103's discovery accounting:** R0 144, R1 17,280, J1 360 and JM 72, which totals 17,856. 105's "about 17,900 runs, about 75 minutes" is plausible; a second pass would add at most about 432 runs.
- **The contract:** its tolerances include G3 = 1e-4, the only one `md2_rounds` uses. 103's G3 maximum was 1.5e-6.

**104's records:**
- **The plans:** 104's lock holds p70 with 60 sets and 4,392 keys, p160 with 164 sets and 11,880 keys, and p410 with 171 sets and 12,384 keys. Reuse "verbatim" works for the sets, names and null draws; the manifest must be rebuilt for C₂.
- **The runtimes:** 104's confirm integrity review records about 3, 46 and 18 minutes. 105's estimate for 410M, 36 × 354 = 12,744 runs (about 47 minutes), is consistent.
- **The ledgers:** all 6 of 104's ledgers authenticate against 104's committed accounting digests.
- **The behavior range:** Δc_full on C₄ was [−9.22, −4.97] for 410M, as cited; for 70M it was [−5.83, −1.35] (S6).

**The statistics:** Holm counts at n = 36 hold: m = 1 needs 25 wins; m = 2 needs 26 and 25; m = 3 needs 26, 26 and 25. The exact one-sided p at 25, 26 and 27 wins is 0.0144, 0.0057 and 0.0020.

**The candidates:**
- **Eligibility:** 84/84 pass `ri.candidate_status` with a taken map internal to 105.
- **Positions:** p_c is 4 in 27 rows, 5 in 45, 6 in 8 and 7 in 4; p_t = p_c + 1 in every row.
- **The pairing:**
  - Each paired adjective token equals its source frame's suffix token, in all 72 rows (`confirmation-103.json`, `confirmation-104.json`).
  - The order and texts of the paired frames equal C₃'s and C₄'s committed frames.
  - Under the 101–104 taken map, all 72 paired rows fail (as expected; N2) and the 12 spares pass. The spares' adjectives occur in no earlier candidate or D frame.
- **The text rules:**
  - Every text is new.
  - The occupations are distinct, and none is a noun of the manifest or of 020's nouns, a cue word, a word of 025's lists or a number word.
  - The main-set verbs are distinct, and the spares' verbs are distinct and disjoint from them. No row reuses its paired frame's verb.
  - No cue id occurs in any prefix.

**The D split:** `coordinated-adjective-1` is in D2, which breaks gate (b) (S1). With no flags, D₂'s D1 would be {301, 303, 309, 310, 312, 313, 315, 316, 318, 319, 321, 324, 326, 329, 330, 331, 333, 336}; it changes if a flagged row is replaced.

## Linguistic advisory (advice only; the user decides)

Background for these flags:
- A reciprocal reading of `one` is impossible with a singular subject, as the design says.
- Template 2's new risk is a pronoun `one` (or `two`) followed by a predicate adjective, with verbs that take an object complement or a depictive.
- All 72 paired adjectives were already kept under template 1's noun/adverb rule. Noun flags here therefore concern only verbs that strengthen a noun reading.
- No adverb reading was found.

**Likely:**
- 329 (D₂) "the plumber kept {cue} usable": `one` as a pronoun plus an object complement ("kept one usable").
- 341 (C₂) "the courier reported {cue} damaged": an object complement ("reported one damaged" = reported one as damaged).
- 358 (C₂) "the cobbler made {cue} durable": a resultative reading ("made one durable").
- 369 (C₂) "the archivist found {cue} shredded": an object complement ("found one shredded").
- 373 (spare) "the restorer cleaned {cue} antique": "antique" reads as a noun ("one antique").
- 377 (spare) "the framer mounted {cue} oval": "oval" reads as a noun.
- 380 (spare) "the archaeologist recovered {cue} intact": "intact" is mainly predicative, so `one` reads as a pronoun plus a depictive.
- 384 (spare) "the machinist drilled {cue} cubic": "cubic" mostly precedes measure nouns ("cubic inches"), a poor fit with "drilled".

**Borderline:**
- **A depictive or complement reading of `one`:**
  - 348 (C₂) "abandoned {cue} unfinished";
  - 333 (D₂) "returned {cue} burnt";
  - 362 (C₂) "drove {cue} loaded" ("loaded" is also slang for a person);
  - 350 (C₂) "carried {cue} filled" (a bare attributive "filled" is weak);
  - 323 (D₂) "marked {cue} slippery" (read as "marked one [as] slippery").
- **A noun reading of the adjective:**
  - 345 (C₂) "repaired {cue} electric" ("an electric");
  - 371 (C₂) "produced {cue} synthetic" ("a synthetic");
  - 330 (D₂) "ordered {cue} organic" (nominal "organic");
  - spares 374 "rented {cue} portable", 381 "picked {cue} edible" and 382 "potted {cue} exotic".
- **An animate object is natural:**
  - 336 (D₂) "the driver raced {cue} speedy" (rivals, horses);
  - 317 (D₂) "the agent booked {cue} pleasant" (guests, acts).
- **The fit of the verb, the occupation or the adjective:**
  - 310 (D₂) "the realtor inspected {cue} humid": "humid" suits air and rooms, and an inspector inspects;
  - 320 (D₂) "the brewer tasted {cue} fiery": "fiery" suits peppers and sauces;
  - 368 (C₂) "the tiler laid {cue} seamless": tiles have seams, and "tiler" is rare;
  - spare 376 "the drummer tuned {cue} hollow": a weak fit, plus the noun "a hollow".

No other row is flagged. If the user upholds the 8 likely flags, 4 main rows need replacement (one in D₂, three in C₂) from the 8 remaining spares, and the pairing is lost for those rows unless paired alternates are written first (S11).
