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

## Re-check of revision 2 (`518bdae`), 2026-10-19: READY WITH CHANGES, 0 BLOCKERs, 6 SHOULDs, 13 NOTEs (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 105, design revision 2 (`518bdae`): AI design review

**Verdict: READY WITH CHANGES.** 0 BLOCKERs, 6 SHOULDs, 13 NOTEs.

Of revision 1's 24 findings, 22 are addressed (a few leave small gaps, which are folded into the new findings) and 2 are addressed in part (S7, S12). None is left unaddressed.

**What holds:**
- **Gate (a) works.** I ran 103's `analyse` through a strict adapter on the archived 410M measurements, with the DLA shim. The result equals `discovery-410m.json["md2"]` in canonical JSON, after removing the four stated fields and re-encoding.
- **Gate (b) works.** Every one of its 36 runs has an archived counterpart.
- **Gate (e) is feasible.** But its stated exclusions are wrong, and as written it would report a false "code defect".
- **The candidates.** All 84 pass the frozen rules, and every eligibility claim in §4 holds.

**What needs fixing:**
- Two main rows and four spares use particle verbs, so the cue's noun phrase stays a direct object. That is the role the user chose to change.
- The mix of prepositions differs sharply between D₂ and C₂.
- Four occupations put a scored-noun, prior-noun or earlier-cue token into the prefix.
- The readings table is not crossed with T₂'s label.
- The memory preflight counts macOS's dynamic free swap. As specified, it would pass on this machine right now.

## Status of revision 1's findings

| # | status | evidence and remaining gap |
|---|---|---|
| S1 | Addressed | §6(b) names `coordinated-adjective-2` and `coordinated-adjective-fresh-1`. These are the first two D1 frames in pool order (`md1.split_d`). For each frame, all 18 contrasts are in `discover-p410.pt`, the G3 entries are there (max 9.3e-7 and 5.2e-7), and the ref/two logits are there for the L0 check. Gap: (b) cannot go through `md2_rounds` (N12). |
| S2 | Addressed (gaps) | (c), (d) and (e) were added. Gaps: (e)'s exclusions are wrong (SA); (c) does not assert the guards in force or the gating by `reproduce` (N4). |
| S3 | Addressed | Route (ii). The attribute set is verified below. There is a staticmethod pitfall (N3). |
| S4 | Addressed | Verified empirically (see "Verification results"). |
| S5 | Addressed | §14 and the authorization's second answer; §1, §2, §8 and §12 are restated. Some rows do not change the noun phrase's role (SB). |
| S6 | Addressed | §8: no suffix. |
| S7 | Partly | There is now a full table of H2 × the X label, the X label is primary, and the \|T₂\| > 3 rule is stated. The table is not crossed with T₂'s label or with X-T410's outcome, and two cells over-read (SE). |
| S8 | Addressed | Five calibration items plus the stage check. Some definitions are open (N7). |
| S9 | Addressed | The conditional predictions match 104's C₄ numbers (0.858, 0.756, 0.902). S9's optional "the lock adds proxies mechanically" is not mentioned. |
| S10 | Addressed | (i) §7, the fallback; (ii) §3, H2 only with no stop; (iii) §7, "the order". |
| S11 | Addressed | The pronoun rule, "do not consult the template-1 results", and paired alternates (written after the check, which is acceptable). Rules for particles and numeral idioms are missing (SB, N11). Under the new advisory, 5 of the 12 spares are likely flags. |
| S12 | Partly | A preflight was added, but its metric is not meaningful under macOS dynamic swap (SF). |
| N1 | Addressed | §2 cites `pm.Frame`. |
| N2 | Addressed | §4 states the inverted rule. Verified: all 72 paired rows fail the taken map of 101–104, and all 12 spares pass it. |
| N3 | Addressed | §4 fixes the labels `ref` (581), `two` (767), `three` and `many`. Gate (e) uses D's own labels (`cardinal:pl`), which is correct for comparisons keyed to the archive. |
| N4 | Addressed (gap) | The occupation rule is applied at the word level. A token-level gap remains (SD). |
| N5 | Addressed | X-T410 has its own family; both directions are reported. |
| N6 | Addressed | U-OUT and ALL-LAYERS for T₄₁₀; `X_READ_TRANSFERS` is never reported as `READ_SET_SPECIFIC`. |
| N7 | Addressed | `CORE_NEITHER`. |
| N8 | Addressed (gap) | `discover` binds the freeze and the reproduction. The design does not require that the runner be unchanged since the reproduction passed (N2 below). |
| N9 | Addressed | §12. |
| N10 | Addressed | Verified: no row reuses its paired frame's verb. |
| N11 | Addressed (wording) | The EXACT sentence names the wrong family (N8 below). |
| N12 | Addressed | The paired analysis covers T₁₆₀ and T₇₀. |

## New findings

### SHOULD

**SA. Gate (e)'s exclusions are wrong as written (§6(e), l.330–331).**
- §6(e) says "with the same exclusions as (a)", that is `measurements`, `ledgers`, `accounting` and `g3_max`. Those are the fields `discover` adds (103 `run.py:1507–1509`).
- The 70M record was written by `retrodict`, which adds `checks` (`match_committed`), `measurements`, `accounting` and `runtime` after `analyse` (`run.py:1326–1330`).
- Verified: the keys of `md2-record.json["models"]["p70"]` minus the keys `analyse` produces are exactly {accounting, checks, measurements, runtime}.
- As written, `checks` and `runtime` would stay on the committed side only. The comparison would fail, and the failure would count as a "code defect".
- **Fix:** state (e)'s exclusions as `measurements`, `accounting`, `runtime` and `checks`. The untracked draft runner already uses this set (`EXCLUDED_70`); the preregistration should match it.

**SB. Several rows do not change the noun phrase's role.**
- In these phrasal verbs, the particle can follow the noun phrase ("sewed two ragged patches on"). The cue's noun phrase is then the direct object, as in template 1:
  - main rows: 303 "sewed on" (D₂, a D1 frame) and 360 "swapped in" (C₂);
  - spares: 373 "dusted off", 378 "melted down", 383 "cleaned up" and 384 "sewed up".
- Ambiguous: 342 "traded in" (the part-exchange reading) and 377 "painted over".
- This undercuts §1's "direct object, against object of a preposition" and the frame change the user chose.
- **Fix:**
  - Before the check, rewrite 303 and 360 with prepositions that cannot be particles (the movement test: "*V the NP P*" must be ungrammatical).
  - Rewrite or drop the four particle spares.
  - Add a flag rule: "the particle can follow the noun phrase".

**SC. The mix of prepositions differs between D₂ and C₂, and within D₂.**

| set | prepositions |
|---|---|
| D₂ | for 11, with 9, on 6, about 4, then one each of through, after, along, against, over, at |
| C₂ | on 7, at 5, through 4, in 4, over 4, for 3, with 2, into 2, to 2, then one each of about, of, past |
| D₂'s D1 half | about 4 of 4, with 5, on 5, for 1 of 11 |

- So MD-2's tables (D1), its replication (D2) and the confirmation (C₂) differ systematically in preposition.
- A T₂ that fails on C₂, or a strong N-BEST for T₄₁₀, cannot then be separated from the shift in prepositions.
- **Fix:** before the check, reassign verb phrases between rows so that each preposition is split evenly between D₂ and C₂, and across D1 and D2 where possible. The pairing of adjectives to sets does not change. Also report descriptive results by preposition.

**SD. The prefix tokens of four multi-token occupations.**
The word-level rule passes these rows, but their tokens are excluded types. None of C₃'s or C₄'s prefixes contains such a token (checked).

| row | occupation | token | what it is |
|---|---|---|---|
| 357 (C₂) | dressmaker | " dress" (7619) | a target-noun form from 024; dress/dresses is one of the measured regular-plural nouns, and "dotted dresses" is the natural continuation |
| 369 (C₂) | archivist | " arch" (4222) | one of 020's prior nouns |
| 305 (D₂, D1) | weaver | " we" (359) | an earlier cue, and a plural pronoun |
| 325 (D₂, D1) | blacksmith | " black" (2806) | an earlier cue |

**Fix:** make the rule mechanical, at the token level, in `validate` and `freeze`: no prefix token may be a target-noun form, a prior noun or an earlier cue id. Replace these four occupations.

**SE. Finish S7: the readings in §8.**
- (a) "`X_READ_NOT_TRANSFERRED` | other → tied to template 1's frame" is unwarranted if T₂ also fails on C₂, or if there is no T₂. Condition the reading on T₂'s outcome:
  - T₂ carries and T₄₁₀ does not: the localization shifted with the frame;
  - neither carries: no compact set of heads carries the template-2 effect at `p_t`.
- (b) "`X_READ_TRANSFERS_NOT_SPECIFIC` → the frame shifts which heads carry it" over-reads, since T₄₁₀ still carries. Say instead: "other heads carry a comparable share on template 2".
- (c) Give a one-line reading for each X-T410 outcome (BEATS, NOT_BEATS, COINCIDES).
- (d) Qualify "invariant to … the noun phrase's role" if any particle rows remain (SB).

**SF. The memory preflight under macOS dynamic swap (§10, l.512–516).**
- "Free swap" is only the unused part of the swap files macOS has already created. macOS adds swap files on demand, so this number neither bounds capacity nor measures pressure.
- At this review, the metric gives 0.07 (free) + 1.50 (inactive) + 0.05 (speculative) + 0.82 (free swap) = 2.44 GiB, so the preflight passes. At the same moment:
  - swap in use is 11.2 of 12 GiB;
  - the compressor holds about 24.8 GiB of pages in 2.8 GiB;
  - disk free is 12 GiB.
- 410M's fp32 weights alone are about 1.5 GiB, and the load may hold them twice for a moment.
- **Fix:**
  - Drop the swap term.
  - Require free + inactive + speculative + purgeable ≥ about 3 GiB, and/or `kern.memorystatus_level` above a stated level (and `memory_pressure` reporting normal).
  - Require at least 10 GB of free disk, since dynamic swap grows into it.
  - Log memory and swap at every `persist()`.
  - Apply the preflight to `reproduce` too, since (b) loads 410M.

### NOTE

- **N1. Gate (e)'s wording and parameters.**
  - "Every round-0 and round-1 contrast" should read: every contrast 105 measures, that is 2,736 = 144 + 864 + 1,728. 102's archive is a superset: it holds HEAD singletons on all 36 frames (3,456) and 18 GRAD runs.
  - The joints should read "all 288 must exist in 103's archive and be equal", not "wherever they exist". The plan is identical.
  - State the G3 tolerance for 70M. `md2_rounds` skips G3 when given `None`. The draft uses `rt.TOLERANCES_70M`, and 102's archived 70M G3 maximum is 1.09e-6.
  - State the policy for a code defect in (e), as (a) has one.
- **N2. Bind `discover` to the runner that passed `reproduce`.** Refuse if any scientific path, 105's runner included, changed since `reproduction.json`'s commit (`require_unchanged_since`). The draft does this; §5 and §11 should say so.
- **N3. The adapter's mechanics.**
  - `tables`, `dla`, `arms`, `joint_detail` and `joint_per_frame` are staticmethods, and `Runner.<name>` returns the unwrapped function. Copy them from `Runner.__dict__`, or rebound methods take `self` as their first argument. Full-arity calls then raise TypeError. A call to `tables` that relies on its default `behavior_min` silently shifts `self` into `saved`; demonstrated in scratch.
  - `__getattr__` fires only for missing names. The "reaches nothing else" test needs `__getattribute__` recording or `__slots__`.
  - Make `setup` a minimal object holding exactly `d_split`, `thresholds` and `behavior_min`.
  - None of the nine functions is a classmethod (103's `arm_keys` is, but it is not exposed).
- **N4. The rehearsal's coverage.**
  - (c) should assert discover's guards (C₂ guarded, D₂ not) and should include `reproduce`, whose pass `discover` requires.
  - Add a known-answer test of 105's new H2 and calibration code, at no runs: apply it to (a)'s reproduced D record, used as both D and "D₂". It must give `EXACT`, identical ranks, Spearman 1, and L07.H02 coverage 0.4926.
- **N5. G7.**
  - State that confirm's barrier includes 105's own ledgers from `reproduce` and `discover`. The draft does this.
  - State that 105's `reproduce` ledgers carry D frame ids, so later parsers need D's frames.
- **N6. The alternates' ids.** State the id and numbering rule for alternates, since the ids fix the D1/D2 split. With no replacement, D1 = {303, 304, 305, 307, 308, 309, 310, 315, 316, 318, 321, 322, 323, 324, 325, 326, 333, 334}.
- **N7. The calibration's definitions.**
  - For ranks: the direction, ties and None entries.
  - For the Spearman correlation over 384 heads: None handling and tie handling.
  - L07.H02's coverage when layer 7 is not a stage on D₂.
- **N8. Naming.** "X-T410" (T₂ against T₄₁₀) collides with the `X_…` labels (T₄₁₀'s cross-frame family). In §7, l.399, "the X family's (m = 1)" means the T₄₁₀ cross-frame family. Rename one of the two.
- **N9. Holm counts for T₂'s members** (wins needed, in step-down order):
  - m = 4: 26, 26, 26, 25;
  - m = 5: 27, 26, 26, 26, 25;
  - m = 6: 27, 27, 26, 26, 26, 25;
  - m = 7: 27, 27, 27, 26, 26, 26, 25;
  - m = 8: 27, 27, 27, 27, 26, 26, 26, 25.
- **N10. Absolute position is not held fixed.** Over the 72 pairs, p_c(template 2) − p_c(template 1) is −3 in 4 pairs, −2 in 14, −1 in 23, 0 in 18, +1 in 9 and +2 in 4. Add this to §1 and §12, and to the paired analysis.
- **N11. Numeral idioms after prepositions.**
  - "over two" can mean more than two, "about two" approximately two, "at/past two" a time, "into two" a division, and "for two" or "in two" a duration or share.
  - These are new to template 2. "Over one" even implies a plural.
  - Add a flag rule ("the preposition plus the cue reads as a quantity or time expression"), or a known limit with a descriptive split. The rows are in the advisory.
- **N12. Gate (b) needs its own loop.** `md2_rounds` runs whole rounds only. State that (b) copies its per-spec captures, replacements, G3 check and L0 check, and also compares the `g3` values and logits digests with the archive.
- **N13. Wording.**
  - "No verb phrase repeats" holds, but some head verbs repeat: worked (301, 337), looked (312, 329, 338), sewed (303, 384), tripped (334, 350), cut (357, 361).
  - Template-2 frames carry `template_id = "coordinated-adjective"`. Add an explicit family field to `frames-105.json` so that reports do not mislabel them.

## Verification results

**How it was done:**
- Scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-rev2/`: `eligibility2.py` (with its `.log` and `.json`), `gate_a.py` (with its `.log`), `gate_b.py`, `inspect_archive.py` and `prefix_nouns.py`.
- They ran with the project venv, `-I -B` and the Hugging Face hub offline. No model was loaded, no runner phase ran, and pytest was not run. Peak RSS was 417 MB.
- I created, changed or committed nothing in the repository.
- **The working tree changed during this review, not by me:**
  - untracked: `experiments/105-cross-template-read/run.py`, `evidence/launch_105.py`, `evidence/self-test-2026-10-19/` and `tests/test_experiment_105_runner.py`;
  - modified: `tests/conftest.py`.
- I only grepped the draft runner, to see whether SA, N1, N2 and N3 are handled in code. It is not reviewed.

**The code (103's `run.py`):**
- **`self.` attributes the nine functions touch:**
  - `md2_rounds` (1145–1227): `setup.d_split`, `setup.behavior_min`, `setup.thresholds`, `executor`, `tables`, `joint_plan`, `run_joint`, `joint_per_frame` and `joint_detail`;
  - `analyse` (1028–1097): `setup.d_split`, `setup.thresholds`, `setup.behavior_min`, `tables`, `dla`, `joint_plan`, `joint_per_frame`, `joint_detail` and `arms`;
  - `joint_plan`: `setup.thresholds`;
  - `run_joint`: `joint_detail` and `executor`;
  - `tables`, `dla`, `arms`, `joint_detail` and `joint_per_frame` are staticmethods and touch no `self.` attribute.
- **Module globals.** The functions resolve these in 103's module, so 103's runner must be imported as a module: `md1`, `md2`, `rt`, `cr`, `rc`, `run102.layer_norm_scale`, `run102._SiteOnly`, `torch` and `IncidentError`.
- **The design's adapter list is exactly sufficient.**

**Gate (a), run empirically:**
- **The adapter.** The adapter exposed only the listed names, through `__getattribute__` with a `__slots__` setup. `analyse` read only `setup`, `tables`, `dla`, `joint_plan`, `joint_per_frame`, `joint_detail` and `arms`.
- **The shim.** It reproduces u_bar and gamma bitwise: the mean over one float64 row is exact. `eps` is 1e-05.
- **The fields.** The committed fields that `analyse` does not produce are exactly {accounting, g3_max, ledgers, measurements}.
- **The comparison.** After removing those four fields and applying `encode_nonfinite(jsonable(...))`, the canonical JSON is equal. The chain is {L07.H02, L07.H10, L17.H04}, with j = 2.

**The archives:**
- **103's `discover-p410.pt`** (sha256 `3b135725…`):
  - accounting: R0 144, R1 17,280, J1 360, JM 72;
  - contrasts: PLAIN 144, PROFc and PROFt 1,728 each, HEAD 13,824 (on the 18 D1 frames only);
  - `dla_inputs` (u_bar and gamma, each float64 [1024]), `g3` (3,456 entries, max 1.53e-6), `joint` and 17,424 logits digests;
  - three/many hold one slice each and no logits.
- **102's `retrodict-p70-a1.pt`** (70 MB):
  - accounting: R0 144, R1 4,338, R2 288;
  - contrasts: PLAIN 144, PROF 864, HEAD 3,456 (on all 36 frames), and R2 JOINT 288 (MD-1's {L03.H04+H00}, {+H00+H07}, {+H07}, {+H07+H02});
  - `g3` (864 entries, max 1.09e-6), `gradients` (the 18 D1 frames), 4,752 logits digests, and `plain` (4 prompts × 97 slices, with logits);
  - no `joint` and no `dla_inputs`.
- **103's `retrodict-p70-a1.pt`** (256 KB):
  - accounting: J1 144, JM 144;
  - `joint` only: J1 {L03.H04} and {L03.H04, L05.H07}; JM MD1P {L03.H04, L03.H07} and {L03.H04, L03.H07, L03.H02};
  - no R0 or R1.
- **The 70M record (`md2-record.json["models"]["p70"]`):**
  - chain {L03.H04}: j = 1, joint_d1 0.8289, joint_d2 0.8250;
  - checks: the joint matched the committed singleton on 36 of 36 frames, and both prefixes matched 102's round 2;
  - measurements: 103's file `04b7bca5…` and 102's archive `c9ff9105…`;
  - runtime: cpu, float32, 4 threads.
- **Gate (e) is feasible with SA's exclusions.** It has 3,024 runs, all with archived counterparts. 103's pinned rehearsal reproduced the 2,736 contrasts of rounds 0–1 bit for bit.

**The records:**
- All 39 files bound by 103's discovery record are unchanged, and no package file was added.
- The contract's G3 tolerance is 1e-4.
- L07.H02's coverage of Δ₇ is 0.1396 / 0.2835 = 0.4926.
- 103's robustness cell at coverage 0.3 is unmeasured.
- 104's C₄ values are as cited: T 0.858, T − L07.H10 0.756, GREEDY+1 0.902. B-DLA and B-TOP shared both core heads, and N-BEST was 0.13 and 0.10.

**The statistics:** the one-sided p is 0.0326, 0.0144, 0.0057 and 0.0020 at 24, 25, 26 and 27 wins. The Holm counts for m = 1, 2 and 3 are as stated.

**The candidates:**
- All 84 pass `ri.candidate_status` with a taken map internal to 105. The exclusions were built by `ri.exclusions_from_committed`.
- p_c is 4 in 19 rows, 5 in 37, 6 in 22 and 7 in 6, exactly as the design states. p_t = p_c + 1 throughout.
- **Pairing:** the order and texts equal C₃ and C₄, and all 72 paired adjective tokens are equal to their source frames'.
- **Spares:** their adjectives are new, against earlier candidates, D's adjectives and earlier frame texts.
- **Texts:** all are new, and no cue id occurs in any prefix.
- **Occupations:** all distinct; none is excluded at the word level or by id. 56 are multi-token, and the token-level hits are in SD.
- **Verb phrases:** all distinct, and no row reuses its paired verb. Twelve of the head verbs occur as some template-1 verb (descriptive).

## Linguistic advisory (advice only; the user decides)

**Likely:**
- **301 (D₂)** "worked with {cue} lovely": "worked with" favours people ("two lovely ladies"; lady is a scored noun).
- **303 (D₂)** "sewed on {cue} ragged": a particle reading ("sewed two ragged patches on"), which makes the noun phrase a direct object.
- **357 (C₂)** "cut into {cue} dotted": "cut into two" reads as a division. Its prefix also holds " dress".
- **360 (C₂)** "swapped in {cue} flexible": a particle, which makes the noun phrase a direct object.
- **Spares:**
  - 373 "dusted off", 378 "melted down" and 383 "cleaned up": particles, which make the noun phrase a direct object.
  - 384 "sewed up {cue} conical": a particle, and a weak fit.
  - 379 "ran out of {cue} stamped": a numeral is odd with "ran out of".

**Borderline:**
- **Tokens in the prefix:** 305 " we", 369 " arch" and 325 " black" (SD).
- **Particle or preposition:** 342 "traded in" and 377 "painted over".
- **An animate object is natural:**
  - 336 "relied on {cue} speedy";
  - 317 "arranged for {cue} pleasant" (also "arranged for X to …");
  - 370 "tended to {cue} swollen" (a vet's patients);
  - 306 "cared for {cue} mature" and 312 "looked after {cue} vacant" (weak).
- **Numeral idioms:**
  - "over" (more than): 328, 345, 350, 365 and 366;
  - "about" (approximately): 304, 308, 310, 323 and 344;
  - "past" (a time): 372;
  - "at" (a time): 335, 338, 353, 355, 364 and 368 (weak).
- **The verb with a numeral:** 351 "specialized in {cue} layered"; 367 "bargained for {cue} refined" (weak).
- **A noun reading of the adjective:**
  - 358 "invested in {cue} durable" ("durables", primed by "invested in");
  - 345 "electric" and 371 "synthetic";
  - 330 "organic" (weak).
- **Fit:**
  - 319 "the jeweler shopped for {cue} metallic";
  - 350 "tripped over {cue} filled" (a bare attributive "filled");
  - 380 "the linesman climbed up {cue} wired";
  - 305 "the weaver stitched with" and 381 "recycler" (weak).
- **A pronoun followed by a predicate adjective:** no likely case, because a prepositional object has no object-complement slot. Only the "with" + noun phrase + predicate pattern allows it, and only weakly: 333 "returned with {cue} burnt", 316 and 343.
- **An adverb reading:** none found.

The likely flags fall on 2 D₂ rows (301, 303), 2 C₂ rows (357, 360) and 5 of the 12 spares. The spares with no flag are 374, 375, 376, 381 and 382.
