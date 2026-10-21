# Experiment 106 implementation reviews

Every review here is an AI review (Claude), not human validation.

## Review of `8f2a34f`, 2026-10-21/22: GO WITH FIXES, 1 BLOCKER, 5 SHOULDs, 8 NOTEs (verbatim)

A separate agent, read-only for the repository; it ran no model and no phase but `validate`, and built a TinyPlural world
in scratch to run every phase. Its report follows unchanged.

# Experiment 106 implementation (`8f2a34f`): AI implementation review

*This is an AI review (Claude), read-only. It is not human validation.*

**Verdict:** GO WITH FIXES. 1 BLOCKER, 5 SHOULDs, 8 NOTEs.

The module and the runner implement revision 2's measures correctly.
- **The core holds.** The joint and value-only splits, the key partition, the attention summaries, the label table and its order, the qualifiers, the scaled E₆ thresholds, the NONE predictions and Holm all match the design.
- **G0 holds.** Every score re-derives exactly from the saved contrasts and attention rows.
- **The state machine holds.** On a TinyPlural world every phase ran end to end, and the incident, interrupt, kill and identity-failure paths behaved as designed.
- **What needs fixing:** a guard that contradicts design §2 (B1), a second guard deviation (S1), preflight checks made after a ledger (S4), explore's memory on 410M (S2), the missing sensitivity analysis (S5), and no phase tests (S3).

**Timing matters: make every `run.py` change before `reproduce`.**
- explore refuses scientific changes made since the reproduction's commit (run.py:1120).
- The lock refuses changes since the exploration's commit (1311).
- confirm refuses changes since the lock's commit and checks the runner's sha256 (1381, 1394–1395).
- A fix landing after `reproduce` therefore needs a reviewed re-run of `reproduce`. Once `explore` has started, no fix can land at all.

## Findings

### BLOCKER

**B1. explore runs C₃'s distance-1 prompts, which design §2 guards in explore. The design also contradicts itself on what explore runs.**
- **What the design says.**
  - §2 (design l.93): "C₃ at d1 (four cues): always [guarded], except the two reproduction frames' one/two prompts in `reproduce`".
  - §7 step 5 (l.278): explore runs "E₆, `d2`".
- **What the code does.**
  - `explore_model` lifts the guard on the one/two prompts of every E₆ frame's d1 form (run.py:1180–1181), plans them (1183) and runs them (1196).
  - That is 19 C₃ frames, so 38 spent C₃ prompts per model and 114 in all.
  - In the scratch world, every explore ledger's forbidden map lacks these sequences.
- **Why the runs exist.**
  - The CUE_READ qualifier on E₆ needs att_b(d1).
  - 103's archives hold only `full`, `shifts` and `contrasts`, no attention rows.
  - So §3–§5's measures on E₆ need d1 attention, while §2 guards exactly those prompts.
- **The run count is a second inconsistency.**
  - "22 runs for 70M" (l.284) equals confirm's count per frame: d1 6 plus d2 16. That implies d1 whole and cue arms as well.
  - The code runs 18 per frame: d1 plain 2, d2 plain 2, and T's 7 arms × 2. The profile runs come on top.
  - §5.2 also says explore captures every layer's residual; the d1 runs capture none.
- **Fix, before `reproduce`:** a dated design revision 3 that:
  - lifts, in explore only, the one/two prompts of E₆'s d1 forms;
  - states what those plain runs are for (the d1 weak flags and the offset-2 baseline) and what they capture (every head's result and every layer's attention row at p_t);
  - corrects explore's run counts, or adds the d1 whole and cue arms to the code;
  - and is followed by updating `DESIGN` in run.py:82.
- **Alternative fix:** drop the d1 runs, take E₆'s d1 weak flags from 103's archive, and predict the E₆ label without its CUE_READ qualifier.

### SHOULD

**S1. confirm lifts C₆'s three/many prompts from the guard.**
- Design l.97: "C₆ (both forms, four cues): always, except their one/two prompts in `confirm`".
- run.py:1414 lifts all four cues' sequences. The scratch world shows confirm's forbidden map without C₆'s three/many.
- Nothing can actually run them, because the Executor admits only ledger keys. Still, the guard set deviates from §2.
- **Fix:** lift only `{f.prompt_ids(CUES[c]) for f in c6_frames for c in ("ref", "two")}`.

**S2. explore holds every layer's program in float64, about 768 MiB more on 410M than any earlier 410M phase.**
- **The cost.**
  - run.py:1186 builds a `LayerProgram` for every layer.
  - Each one holds float64 copies of W_Q, W_K, W_V and W_O (attention_patterns.py:128–129, 171–185).
  - On 410M that is 24 × 4 × 8 MiB = 768 MiB; on 160M about 226 MB.
- **What is actually needed.**
  - The split uses only LN, W_V, b_V and W_O.
  - Round 1 needs only T's layers.
  - confirm already loads only T's layers (run.py:1453).
- **The context.**
  - The machine has 8 GB.
  - At 105's 410M launches, 2.3–2.9 GB was available and 1.0–1.9 GB of swap was already in use (105's evidence `run-*.json`).
- **The consequence of a kill.**
  - `_recover` marks the in-flight model and every later model as incidents (run.py:954–958).
  - explore never re-runs, so p410, which runs last, would lose its E₆ prediction.
- **Fix:**
  - Load programs per round: T's layers in round 1; in round 2 only the chosen heads' layers, after dropping round 1's.
  - Or build a value-only program (LN, W_V, b_V, W_O, with empty W_Q/W_K) through `program_loader`.
  - Re-check explore's memory floor either way.

**S3. No phase is tested.**
- **What is there:** tests/test_experiment_106_runner.py covers the pieces, the measure path on a tiny model and the answers.
- **What is missing:** every phase.
  - freeze;
  - reproduce: the archive comparison, `EnvironmentMismatch`/`MismatchError`, the re-run rules;
  - explore: its rounds, incidents, recovery and G0;
  - lock: the void refusal and NONE predictions;
  - confirm: the manifest, the guards, per-model incidents, recovery;
  - report: G0.
- **The precedent:** 105's suite runs every phase on TinyPlural worlds (tests/test_experiment_105_runner.py:287–354 and the scenario tests after it), and design §7 says the tests follow 105's.
- **What it cost:** a test of each phase's forbidden map would have caught B1 and S1.
- **Also:** `test_the_linguistic_check_record_validates` (l.52–70) reads `linguistic-check.json`, which is still untracked.
- **Fix:** port the scratch world into tests, with assertions (paths under Verification results).

**S4. Inputs that could be checked up front are checked only after a ledger, so they can spend a once-only phase.**
- **explore loads 103's archive after the model's ledger** (run.py:1187–1188), and only for a descriptive comparison.
  - Demonstrated in the world: an unavailable archive turns all three models' explorations into incidents.
  - The ledgers are written, the predictions are NONE, and explore then refuses to re-run.
- **explore checks each snapshot only inside `load`**, after earlier models' ledgers (call at run.py:1143). confirm checks all snapshots before its mark (1405–1407).
- **reproduce checks 103's archives after the model's ledger** (run.py:1054–1055). Design §7 step 4(a) says each archive's sha256 is "checked first". reproduce can be re-run, so here the cost is one attempt and a review.
- **Fix:** before `_begin` in both reproduce and explore, verify every snapshot and load and verify the three archives, then pass them in. Or drop explore's `d1_plain_equal_103`.

**S5. The sensitivity analysis has no code, and it cannot be added once `reproduce` has run.**
- **The promise.** Design §2 (l.82–84) and the deviation addendum's "remedy" say:
  - if the user later checks C₆, the report adds every §6 label recomputed on the kept n frames;
  - the count threshold is ⌈0.75 n⌉ and the precondition ⌈(30/36) n⌉.
- **The gap.** `report()` (run.py:1493–1530) has no input for such a check and no recomputation.
- **Why it must land now.** Added after the lock, it would make the report print "NOT the locked runner" (run.py:1522–1524). A separate script would depart from the design's "the report adds".
- **Fix:**
  - `report` reads an optional committed file, for example `human-check-c6.json` with keep or flag per C₆ number;
  - it recomputes `score_pairs(..., scaled=True)` on the kept pairs;
  - it renders the result as a sensitivity analysis with no force;
  - add a test.

### NOTE

**N1. The report's G0 check is incomplete.**
- The Holm family (run.py:1286–1287), `identity_max` and `void` are not recomputed by `report`.
- With the content digest recomputed, a forged Holm entry was rendered without complaint.
- **Fix:** recompute `holm_family(scores)` and `identity_max` (from the saved `identity`) and compare.

**N2. The lock omits a few things.**
- Its statistics leave out `CONTENT_MARGIN` 0.10 and `VALUE_SHARE` 0.5 (position_test.py:34–35; run.py:1328–1331). They are bound only through the module's digest.
- Its module digests leave out 104's and 105's runners, which are bound only by git and the launcher record.
- **Fix:** add them.

**N3. explore does not signal an identity failure.**
- explore returns 0 and logs "explore complete" when split arms were void (run.py:1159–1166). Only the lock reveals the stop, and its message lists every void tag, which can run to thousands (1317–1319).
- confirm's `SPLIT_NOT_EVALUABLE` is not entered in `incidents`, although §5.6 calls it an incident.
- `answer_of` reports `prediction_met: False` for a NONE prediction.
- **Fix:** log and return 2 with a short summary.

**N4. §5.5's per-head paired attention medians are missing.**
- The paired medians att_c(d2) − att_m(d2) and att_c(d2) − att_b(d1) are computed for T only, and only when the d2 precondition holds (run.py:466; position_test.py:300–312).
- They are descriptive (H4). **Fix:** add them per head.

**N5. `authenticate_105` reads 105's records without the committed/clean check** (run.py:1614–1633). 105 applied that check when it authenticated 104's ledgers. **Fix:** use `runner.committed(...)`.

**N6. Some text is stale or imprecise.**
- `SCOPE` still says "the cue, the inserted word, the rest" (run.py:83–86), and it goes into every record's provenance.
- The `Arm.part` comment still lists "rest" (run.py:223).
- Design l.49 says C₆'s p_c ranges over 5–7; the frozen C₆ has 6–7 only.

**N7. The launcher's sentinel is per phase, UTC date and HEAD** (launch_106.py:260–263), not per phase and HEAD as its docstring says. This is inherited from 105. The runner's own refusals are the real once-only guard.

**N8. The gate's maximum ignores NaN.** `max([all_max, *gaps])` keeps 0.0 when a gap is NaN (run.py:1076). **Fix:** check `math.isfinite(g) and g <= tol` explicitly, as the identity check already does.

## Verification results

All scratch files are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review106-impl/`.
- `guard.py` is an audit hook that refuses any write inside the repository and any model load.
- No Pythia model was loaded and no phase was run except `validate`.
- `git status` was unchanged throughout.

**validate** (`run_validate.py`): exit 0.
- The read sets are the design's.
- The tolerances are p70 0.001, p160 0.030435 and p410 0.047492.
- 66 of 130 candidates are eligible, and all 66 are fresh.
- G7 covers 48,605 executed sequences.
- The check has 43 flags; 51 rows are kept, eligible and fresh, 39 of them without a note.
- E₆ has 19 frames; none was rejected.
- The hook's only refusals were `filelock`'s dir_fd probe, a false positive of my own hook.

**Freeze, rebuilt in memory with the real tokenizer** (`freeze_dry.py`, nothing written):
- C₆ is 36 rows (628…726), all without a note.
- C₆'s p_c is 6 or 7; E₆'s ranges over 4–7.
- The gate's D frames are "small" and "plain", both at p_c 5.
- In C₃'s order, 120 and 130 are the first two frames outside E₆.
- `check_frames` passes.
- The payload, encoded as `write_file` does and reloaded the way `frames_106` does, gives identical frames, classes included.
- None of C₆'s 288 sequences is executed or guarded; none of E₆'s 76 is executed.

**103's archives:**
- The sha256 of each archive matches `confirm-result.json`.
- Frames 120 and 130 hold the PLAIN ref/two contrasts and the C3-T INS/BLK contrasts, each as 79 float64 values.

**Tests:** the 22 new tests pass, and tier A passes (681 tests).

**TinyPlural world** (`world.py`, `e2e.py`): three fakes, with a one-head T, a three-layer T, and a T with two heads in one layer.
- freeze → reproduce → explore → lock → confirm → report all exit 0.
- **(a) bit for bit.** 106's gate reproduced 103's own `measure_c3` exactly, a check of the claim that both use the same execution path.
- **The gate's other checks.** The identity error is at most 5e-7, the all-sources split differs from the whole patch by at most 3.4e-6, and R_m(0) is bitwise.
- **Run counts** are as designed: reproduce 36; confirm 22 or 40 per frame.

**Scenarios on the world** (`adversarial.py`, `archive_late.py`):
- An explore incident gives NONE, and the lock, confirm and report still run.
- An interrupt marks the later models as incidents, and a re-run is refused.
- A crash between the models and the record is recovered, and the lock's G0 passes.
- An explore identity failure leaves the arms void, the prediction NONE, and the lock refuses.
- A confirm identity failure gives `SPLIT_NOT_EVALUABLE`, and the report's G0 passes.
- A tampered measurement makes the report refuse.
- A late archive failure is S4.

**Forbidden maps per ledger** (`guards_check.py`): B1 and S1; everything else matches §2.

**Scoring G0** (`scoring_g0.py`):
- With 36 or 19 frames, weak frames at either distance, a failed precondition and −∞ medians, the JSON round trip of scores, predictions and answers is exact.
- A planted `CUE_READ` is labelled and qualified.
- `holm_g0.py` shows the N1 gap.

**Code against design:** §5.4–§6 formulas, the partition, att_b, the label rows, the qualifiers, ⌈0.75n⌉ and ⌈30n/36⌉, Holm at 1/40, and NONE all hold.

**Run marks and G7:**
- `_begin`, `_ran`, `_withdraw` and `_recover` match 103 and 105.
- Refusals come before the marks.
- `own_executed` covers every 106 ledger key.
- The E₆ and C₆ barriers run before the marks.
- Each of 105's 11 ledgers matches an accounting sha256 in 105's committed records.

**Launcher:**
- The diff to 105's launcher is as expected.
- The allow-list covers every write the runner makes: the records, their `.part` files, `outputs/experiment-106` (with `.run.lock` and the measurements) and the evidence folder.
- Only the three pinned models load, and only in the model phases.
- The preflight runs before the sentinel, and the self-test passed.

## Disposition (with design revision 3)

| finding | disposition |
|---|---|
| B1 | Fixed in the design (revision 3, §2, §5.2, §7): `explore`'s distance-1 plain runs are lifted from the guard in `explore` only; the run counts are corrected; a mismatch with 103's archive stops 106 before the lock (`exploration_stops`, refused in `lock`). |
| S1 | Fixed: `confirm` lifts only the final C₆'s one/two prompts; a test checks every ledger's forbidden map against §2. |
| S2 | Fixed: `ptest.ValueProgram` holds only the attention LayerNorm and the split heads' `W_V`, `b_V` and `W_O` (float64); round 1 loads T's heads, round 2 the chosen heads after round 1's are dropped. |
| S3 | Fixed: the review's scratch world is ported into `tests/test_experiment_106_runner.py` with assertions: every phase end to end with G0, the guards by phase, the user's check and the spares, an explore incident, an interrupt, a killed explore recovered, identity failures in explore and confirm, a tampered measurement, a missing archive refused before any ledger, a reproduction mismatch and its re-run rule. |
| S4 | Fixed: `preflight` checks every snapshot, runtime and 103 archive before the mark of `reproduce` and `explore`, and passes the archives in; the test shows a missing archive refused before any ledger. |
| S5 | Moot: the design re-check's B1 replaces the sensitivity analysis with the user's check before the lock. |
| N1 | Fixed: the report recomputes the Holm family, the identity maxima and the void runs from the saved measurements. |
| N2 | Fixed: the lock's statistics add `content_margin` and `value_share`; its module digests add 104's and 105's runners. |
| N3 | Fixed: `explore` logs and returns 2 when it stops 106 before the lock; `confirm` records split incidents; `prediction_met` is None for a NONE prediction. |
| N4 | Fixed: each head's qualifier (with its paired attention medians) is reported. |
| N5 | Fixed: `authenticate_105` reads 105's records through `committed`. |
| N6 | Fixed: SCOPE, the `Arm.part` comment, and the design's `p_c` range. |
| N7 | Fixed: the launcher's docstring says the sentinel is per phase, UTC date and HEAD. |
| N8 | Fixed: the gate checks every all-sources gap for finiteness and the tolerance. |
