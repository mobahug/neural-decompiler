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

## Re-check of `c425dc7`, 2026-10-22: GO WITH FIXES, 0 BLOCKERs, 1 SHOULD, 8 NOTEs (verbatim)

A separate agent, read-only for the repository; it ran no Pythia model and no phase but `validate`. It checked
`ValueProgram` and the bit-for-bit claims on a real TransformerBridge around a tiny random GPT-NeoX. Its report follows
unchanged.

# Experiment 106 implementation re-check (`c425dc7`, against `8f2a34f` and design revision 3): AI review

*This is an AI review (Claude). It is not human validation. I was read-only for the repository. I loaded no Pythia model and ran no runner phase except `run.py validate`. `git status` was the same at the end as at the start, and `outputs/experiment-106/` is still empty.*

**Verdict:** GO WITH FIXES. 0 BLOCKERs, 1 SHOULD, 8 NOTEs.

Every finding of the first implementation review and every code-relevant finding of the design re-check is fixed in the code. Three are only partly fixed:
- the re-check's B1, because `report.md` still misstates who checked C₆ (S-1 below);
- N4 (descriptive);
- S3 (some tests are missing).

I found nothing that would crash `explore` or `confirm` after their ledgers are written, nothing that breaks G0, and nothing that runs a phase with the wrong frames or guards. I checked `ValueProgram.from_model` and the two bit-for-bit claims (`R_m(0)` and `prefixV`) on a real TransformerBridge, built around a tiny random GPT-NeoX with nonzero biases: both hold.

**S-1 must land before `reproduce`.** From then on `run.py` is frozen in effect:
- `explore` refuses scientific changes made since the reproduction's commit (run.py:1222);
- `confirm` checks the runner's sha256 against the lock (run.py:1517).

## Status of earlier findings

| finding | status | evidence |
|---|---|---|
| impl B1: explore's distance-1 prompts against §2's guards; the run counts | RESOLVED | Design rev 3 §2 l.96–97 lifts E₆'s distance-1 one/two prompts in `explore` only; §5.2 l.169–170 says what they capture; §7 l.306–309 gives the counts. run.py:1285 lifts exactly these prompts. The counts computed from the code's plans match: 42, 84 and 132 runs per frame in round 1. A mismatch with 103's archive makes `exploration_stops` (1671–1682) stop 106, and the lock refuses (1434–1436). Checked in scratch: explore exits 2 and the lock refuses. |
| impl S1: confirm lifts three/many | RESOLVED | run.py:1537 lifts only the final C₆'s one/two prompts. `test_the_guards_by_phase` (tests:419–440) checks every ledger's forbidden map. |
| impl S2: explore's memory | RESOLVED (residual) | `ValueProgram` (position_test.py:126–169). Round 1 loads T (run.py:1291) and drops it (1316); round 2 loads only the chosen heads (1331); confirm loads T (1577). Residual: no re-check of the 2.25 GiB floor is recorded. Explore still keeps the 38 distance-2 plain runs for round 2 (about 0.1 GiB on 410M, my estimate). |
| impl S3: no phase tests | PARTLY | 12 phase and failure-path tests (tests:392–579). Missing: a round-2-only identity failure, the distance-1 archive stop, and a report run after a spare or a waiver. I ran all three in scratch. The check-record test still reads the untracked `linguistic-check.json`. |
| impl S4: checks after a ledger | RESOLVED | `preflight` (1125–1132) runs before the mark in `reproduce` (1077) and `explore` (1235) and passes the archives in. tests:555–565. |
| impl S5: sensitivity analysis | MOOT | Replaced by the user's check before the lock. |
| impl N1: report G0 incomplete | RESOLVED (residual) | The report recomputes the Holm family (1653), the identity maxima (1643) and the void runs (1644–1648). It compares the void runs as a set of tags, though (NOTE 2). |
| impl N2 | RESOLVED | The lock's statistics add `content_margin` and `value_share` (1446). Its modules add 104's and 105's runners (1458–1460), and `confirm` compares them (1517). |
| impl N3 | RESOLVED | `explore` returns 2 and logs the stop (1267–1270). `split_incidents` (1393). `prediction_met` is None for a NONE prediction (530, 532). |
| impl N4: per-head attention medians | PARTLY | `cue_qualifier_heads` (487–491) adds them per head. They are computed only when the distance-2 precondition holds (474), which §5.5 does not require, and `report.md` does not render them. |
| impl N5 | RESOLVED | run.py:1780 reads 105's records through `committed`. |
| impl N6 | RESOLVED | SCOPE (83–87), the `Arm.part` comment (225), and the design's `p_c` sentence (l.52). One new stale comment is in NOTE 7. |
| impl N7 | RESOLVED | launch_106.py l.18–19. |
| impl N8 | RESOLVED | run.py:1179–1180. |
| re-check B1: the user's check before the lock | PARTLY | The lock reads the committed user check (1439, 879–923). The spares are frozen (974, 989–990). `answer_of` and `preregistration.md` carry the governing check (511, 1488). `confirm` re-derives C₆ (1520–1522). But `report.md` still says "C₆ checked by an AI agent only" (S-1). |
| re-check SA | RESOLVED | run.py:1285; design §2. |
| re-check SB | RESOLVED | position_test.py:341–352; tests on the label rows. |
| re-check SC | RESOLVED | position_test.py:359–380; the review's worked example is tested and reads "positional". |
| re-check SD | RESOLVED (residual) | The gate's part (b) runs self, prefix, cueV, midV and prefixV, the first head of T alone, and the first head outside T alone (1146–1151); `RM-L00` and `T-prefixV` are checked bit for bit (1183–1187, 1203–1204). Not rehearsed: `RC-L*`, `RM-L*` above layer 0, and explore's all-layer capture set. 102's and 103's contracts ran these paths on the real models, and so did my bridge check. |
| re-check NA | RESOLVED | One nit in NOTE 7. |
| re-check NB | RESOLVED | The check record has agent C flagging 628 and keeping 630. |
| re-check NC | RESOLVED | run.py:744 and 756–758; `validate` shows row 696 ineligible for " arch". |
| re-check ND, NE, NG, NH | RESOLVED | `cue_qualifier_heads`; design §8; run.py:1537 and 1492; design §9. |
| re-check NF | MOOT | |
| re-check NI | RESOLVED | `is_t_arm` (261–264), `t_void` (1344). Checked in scratch: round-2-only failures voided 12, 24 and 36 runs, nothing stopped, and the lock ran. No test in the suite covers this. |

## New findings

### BLOCKER
None.

### SHOULD

**S-1. `report.md` misstates who checked C₆.**
- **What the code does.**
  - run.py:1705 hard-codes the heading "## Labels (design §6; C₆ checked by an AI agent only)", left over from revision 2.
  - The label table (1706–1709) never prints `answer["checked"]`.
  - Yet the closing paragraph (1661) says "C₆'s linguistic check is stated with every label."
- **What I saw in scratch worlds.**
  - A run with the user's check (C₆ including spare 608) rendered the "AI agent only" heading. Its `report.md` never says "checked by the user", although every answer in `confirm-result.json` does.
  - A waiver run rendered the same heading, without "(the user waived the check)".
- **Why it matters now.** Design §2 says every C₆ label carries the governing check. A fix after `reproduce` would make the report print "NOT the locked runner".
- **Fix, before `reproduce`:**
  - take the heading from `lock['checked']`;
  - add a per-label line or column with `answer['checked']`;
  - optionally render `cue_qualifier_heads` (N4) at the same time;
  - assert both in a phase test.

### NOTE

1. **The lock's G0 does not re-derive the fields that gate the lock.**
   - Read from the record, not recomputed: `t_void` and `void`, `d1_plain_equal_103`, `identity_max`, and the choice of round-2 heads. `exploration_stops` reads `t_void` and `d1_plain_equal_103`.
   - Related gap: an incident after round 1 (for example a kill during round 2) records the model as an incident and drops its round-1 `t_void`. A T identity failure in that model would then not stop the lock.
   - **Fix (hardening):** re-derive these from the saved measurements and 103's archive, as the report now does for confirm.
2. **The report compares void runs by tag set** (1644–1648). It cannot see which frames, or how many runs, were void, and it does not re-derive the `split_incidents` counts. **Fix:** compare (frame, tag) pairs, or the Executor's `accounting["void"]` keys.
3. **`own_executed` leaves the spares out of `by_id`** (1374).
   - This is correct today: no 106 ledger names a spare before `confirm`.
   - But after a confirm whose C₆ includes a spare, any later call fails closed ("names a frame in no source").
   - A later reader of 106's ledgers for G7 (107) must load the spares from `frames-106.json`.
4. **Missing tests.**
   - a round-2-only identity failure (the re-check's NI);
   - the stop on a mismatch with 103's archive;
   - the report after a spare, after a waiver, and stating which check governed.
   - Also: `test_the_linguistic_check_record_validates` reads the untracked `linguistic-check.json`. Commit it; the freeze needs it committed anyway.
5. **`user-check.json`'s schema exists only in the code and the tests.**
   - The schema:
     - `experiment` "106";
     - `kind` "user check of C6", with ASCII "C6";
     - `checker`, `date` and `instructions`;
     - either `decisions` {number: {decision, reason}} or `waiver` {text}.
   - Document it where the user will read it.
   - Consider requiring each decision to carry the row's text, as `validate_check` does (run.py:864), so the user's decision binds to the sentence shown.
6. **Spare 637, second in line, has a different provenance.**
   - It comes from agent A's batch and was never re-judged under the explicit distance-2 rules.
   - Its own note describes a resultative reading ("'tender' reads as braising's result").
   - If the user flags two or more frozen rows, 637 is used. Design §2's "every row in C₆ was judged under the explicit distance-2 rules" would then be false.
   - Spare 671 has `p_c` 5, outside the frozen C₆'s 6–7.
   - Say both when the spares are shown to the user.
7. **Stale or dead text.**
   - position_test.py:34: the `CONTENT_MARGIN` comment still describes the raw `att_c(d2) − att_b(d1)` rule; the rule is now the share difference (l.376–378).
   - `ptest.PARTS` is unused.
   - run.py imports `atp` and no longer uses it.
   - Design §2 says "18 of their rows still fail them". `validate` lists 19 ineligible rows in 655–730, counting 696 (removed by the prefix-token rule).
8. **If this re-check leads to a design revision 4, update `DESIGN` (run.py:82) before `reproduce`.** It goes into every record's provenance.

## Verification results

All scratch files are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/recheck106-impl/`. They run under `guard.py`, an audit hook that refuses any write inside the repository. No write was refused.

**`validate`** (`run_validate.py`): exit 0.
- The read sets are the design's. The tolerances are p70 0.001, p160 0.030435 and p410 0.047492.
- 65 of 130 candidates are eligible (696 now drops out on " arch"), and all 65 are fresh. G7 covers 48,605 executed sequences.
- The check (not yet committed) has 44 flags; 49 rows are kept, eligible and fresh, 37 of them without a note.
- E₆ has 19 frames; none was rejected.

**The freeze, rebuilt in memory** (`freeze_dry.py`, nothing written).
- **C₆:** 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728.
  - All 36 are kept without a note. `p_c` is 6 in 9 rows and 7 in 27.
- **Spares, in order:** 729 (clean), then 637, 665, 671, 681, 685, 689, 692, 694, 698, 720, 725, 730 (each with a borderline note).
- **E₆:** 101, 105, 110, 114, 115, 122, 140, 141, 160, 166, 168, 171, 172, 174, 176, 180, 181, 184, 185.
- **The gate:** C₃ frames 120 and 130; D frames "Lena and Omar displayed {cue} very small" and "Ravi and Elena sorted {cue} very plain".
- **Checks:**
  - `check_frames` passes.
  - The JSON round trip of the payload, spares included, gives identical frames and classes.
  - None of the 392 sequences of C₆ and the spares, the 76 of E₆, or the 8 of the gate's D frames is executed or guarded.

**Tests.**
- The 34 tests of 106 pass.
- Tier A passes under the write guard: 682 tests.

**Run counts from the code's plans** (`counts.py`): they match design §7.
- reproduce: 64, 76 and 76 per model;
- explore, round 1 per frame: 42, 84 and 132; round 2: at most 128;
- confirm: 22, 40 and 40 per frame, so 792, 1,440 and 1,440.

**103's archives** (`archive_check.py`).
- Each archive's sha256 matches 103's `confirm-result.json`.
- All 19 E₆ frames and frames 120 and 130 hold the PLAIN ref and two contrasts (float64, 79 values) in all three archives.

**`ValueProgram` and the bit-for-bit claims on a real TransformerBridge** (`bridge_check.py`).
- **The model:** a tiny random GPT-NeoX (4 layers, 8 heads, rotary 25 %, parallel residual, eager attention, nonzero biases), booted through TransformerLens 3.9.0's bridge, with no Pythia weights.
- **What held:**
  - `ValueProgram.from_model` equals `LayerProgram.from_model`'s slices exactly in every layer.
  - Running 106's own `run_plain` and `run_arms`, the identity error is at most 6.3e-7 and the all-sources gap at most 6.6e-8 nat.
  - The prefix residuals are bitwise identical between the one and two runs (60 of 60).
  - `RM-L00` and `T-prefixV` reproduce the plain contrasts bit for bit (12 of 12).
  - The RC and RM arms run at every layer.
- **Why the claims are exact on Pythia too:**
  - The bridge masks with `masked_fill(min_dtype)` (attention.py:580–593), and the joint-QKV path passes no HF mask (joint_qkv_position_embeddings_attention.py:123).
  - `hook_result` excludes b_O (attention.py:792–796).
  - `W_V`, `W_O` and `b_V` have the shapes `ValueProgram` indexes (attention.py:882–935).
  - 102's and 103's contracts record `noop_bitwise` and `head_noop_bitwise` as True on 160M and 410M.
  - 101 showed the positions before `p_c` identical across runs on 70M.

**Scenarios on the TinyPlural test world** (`scenarios.py`).
- **A spare in C₆, through the report:** report G0 passes, and the lock's C₆ is [601, 604, 605, 606, 607, 608]. This run is where the `report.md` heading of S-1 showed up.
- **A waiver, through the report:** also runs.
- **A distance-1 mismatch with the archive:** explore exits 2 and the lock refuses.
- **A round-2-only identity failure:** nothing stops, and the lock runs.
- **`user-check.json` changed after the lock:** confirm refuses.

## Disposition (with design revision 4)

| finding | disposition |
|---|---|
| S-1 | Fixed: the report's heading comes from the lock's `checked`; the label table has a column for each answer's `checked`; each head's cue qualifier is rendered; tests assert the heading after the user's check, a spare and a waiver. |
| N1 | Fixed: the lock re-derives the round-2 heads, the void runs, T's void runs, the identity maxima and the distance-1 comparison with 103's archive from the saved measurements; an explore incident keeps what its model got to (`t_void`, `d1_plain_equal_103`), and `exploration_stops` reads it. |
| N2 | Fixed: void runs are recorded and compared as `frame|tag` entries. |
| N3 | Fixed: `own_executed` includes the spares. |
| N4 | Fixed: tests for a second-round-only identity failure (nothing stops; the lock runs), the distance-1 archive stop (explore exits 2; the lock refuses), and the report after a spare and after a waiver. The check record is committed before the freeze. |
| N5 | Fixed: design §2 documents the schema; each decision carries its row's text, which the runner checks; the record also needs the user's answer verbatim and `exploration_results_shown`. |
| N6 | Fixed in the user's question and design §2 (637's provenance; 671's `p_c` 5). |
| N7 | Fixed: the `CONTENT_MARGIN` comment; the unused `PARTS` and `atp` import removed; the design's count of 19. |
| N8 | Fixed: `DESIGN` names revision 4 in the commit that lands before `reproduce`. |

## Final check before `freeze`, `reproduce` and `explore` (design revision 4 `8ccad6d`, code `63a087b`), 2026-10-22: GO, 0 BLOCKERs, 0 SHOULDs, 6 NOTEs (verbatim)

A separate agent, read-only for the repository; it ran no Pythia model and no phase but `validate`, on production-shaped
fake worlds and on real TransformerBridges around random GPT-NeoX models. Its report follows unchanged.

# Experiment 106: final AI check before `freeze`, `reproduce` and `explore` (design revision 4 `8ccad6d`, code `63a087b`, uncommitted check records)

*This is an AI review (Claude), not human validation. I did not write to the repository. I loaded no Pythia model and ran no runner phase except `run.py validate`. `git status --ignored` and the sha256 of the four uncommitted records were the same before and after my checks, and `outputs/experiment-106/` is still empty. Repository: /Users/gaborhorvath-ulenius/myprojects/neural-decompiler. File references below are relative to it, with line numbers at `63a087b`, design revision 4, and the uncommitted records.*

**Verdict:** GO for `freeze` → `reproduce` → `explore` now. 0 BLOCKERs, 0 SHOULDs, 6 NOTEs.

The one precondition is not a fix: commit `linguistic-check.json` and the three evidence files first, because the freeze refuses an uncommitted check (run.py:986). The order after that:
- run `freeze`, then commit `frames-106.json`;
- run `reproduce`, then commit `reproduction.json`;
- run `explore`.

No code change is needed. If any optional NOTE fix touches `run.py` or `src/`, it must land before `reproduce`, because `explore` refuses scientific changes made after the reproduction's commit (run.py:1247). Check free disk first (NOTE 1): it is 0.76 GB above the launcher's floor.

What I verified:
- **Earlier findings.** Every finding of the two latest review rounds and of the record re-check is implemented as its disposition states. Two of them have small residues, given as NOTEs 2–3.
- **No crash path found.** Nothing in the c425dc7→63a087b diff that I traced or ran could crash `freeze`, `reproduce` or `explore` after a ledger.
- **G0.** The lock's new G0 reproduces exactly what `explore_model` records:
  - `void` as `frame|tag` entries, `t_void`, `d1_plain_equal_103`, `identity_max` and the round-2 heads, in order;
  - checked on production-shaped fakes and on real bridges;
  - 7 of 7 tamperings were refused, and a reordered `void` list was accepted, as intended.
- **The records.** They are accurate and faithful to the transcripts.

## Status of the latest findings

| finding | status | evidence | remaining |
|---|---|---|---|
| Design S8 (qualifier wording; report heading) | RESOLVED | `CHECKED` run.py:525–526. The heading comes from `lock['checked']`, and the table has a "C₆'s check" column (1755–1759), so the closing line at 1706 is now true. Design §2 l.108–110. Tests 411–412 (user's check), 466 (a spare), 587–596 (waiver). | none |
| Design S9 (E₆'s and the gate's new sentences) | RESOLVED | Design §2 l.52–55, 94–97, 105 (`e6_view`) and §9 l.388–390; addendum l.56–59; report's E₆ heading run.py:1776. `validate_user_check` ignores `e6_view` (894–925). | Showing the user E₆'s sentences is a step for the morning. |
| Design S10 (keeping the user's check blind) | RESOLVED (one part procedural) | Design §2 l.94–105 and §7 l.324–325. The runner requires `exploration_results_shown` as a boolean (905–906) and a verbatim `answer` (913–914), and checks each decision's text (922–923). Test 598–610. | "A flag cites a rule" is not checked by the runner, which only requires a non-empty reason (920–921). NOTE 3. |
| Design S11 (*mixed*) | RESOLVED | position_test.py:384–389; design §6 l.280–282, §8 l.344–355; test_position_test.py:209 | none |
| Design NE (the *value* relay's reading) | RESOLVED | position_test.py:394–404. It is called with T's mean attention to `p_m`, then `p_c` (run.py:507). Design §6 l.283–285, §8 l.356–359; tests test_position_test.py:217–221. I also recomputed the difference by hand on the scratch worlds: equal to 1e-12, with the right sign. | none |
| N10 | RESOLVED | Design §5.5 l.229–231; §9 l.381–383 | none |
| N11 | RESOLVED | position_test.py:36 and 382–385, applied to T and to each head (run.py:504–505); design §5.5 l.232–233, §6 l.282; test_position_test.py:210 | none |
| N12 | RESOLVED | Design §8 l.364–365 | none |
| N13 | RESOLVED | Design §2 l.95–96; addendum l.46–47 | The morning's question is not yet written. |
| N14 | RESOLVED | `answer` required (run.py:913–914); integrity review before the commit (design §2 l.101); the record re-check is in the evidence file, verbatim (l.155–352) | none |
| N15 | RESOLVED | run.py:1173; design §7 l.317–320. The code's plans give 72, 84 and 84 runs. Ran on bridges of 6×8, 12×12 and 24×16. | none |
| N16 | RESOLVED (one docstring left) | (a) §2 l.60–63; (b) header l.3–8; (c) §6 l.272; (d) §3 l.146–147; (e) position_test.py:34; (f) §2 l.57–58 | The docstring at position_test.py:328 keeps the old wording (NOTE 5). |
| N17 | RESOLVED | Design in `8ccad6d`, code in `63a087b`, whose `DESIGN` is revision 4 / `8ccad6d` (run.py:81). The design is unchanged since `8ccad6d`, and both commits precede `reproduce`. | none |
| Impl S-1 | RESOLVED | As for S8; each head's qualifier is rendered (run.py:1764). | none |
| Impl NOTE 1 (the lock re-derives the gating fields) | RESOLVED (residue) | `rederive_exploration` run.py:1489–1519; `select_round2` 273–283; `d1_matches` 1716–1718. An incident keeps its progress: 1269, 1277, 1329–1331, 1341–1342, 1411–1413. Scratch scenarios A–D (see Verification). | A killed process loses `t_void` (NOTE 2). |
| Impl NOTE 2 (void runs compared by tag set) | RESOLVED | run.py:368, 1507–1508, 1512, 1688–1692 | none |
| Impl NOTE 3 (`own_executed` and the spares) | RESOLVED | run.py:1398–1400 | none |
| Impl NOTE 4 (tests; committing the check record) | RESOLVED (commit pending) | Tests 466 and 587–641; all 38 tests of 106 pass. | The four records are still uncommitted; this is the precondition above. |
| Impl NOTE 5 (`user-check.json`'s schema) | RESOLVED | Design §2 l.101–105; run.py:894–925 | NOTE 3 |
| Impl NOTE 6 (spares 637 and 671) | RESOLVED in the design | §2 l.57–58 and 95–96; addendum l.46–47 | The morning's question is not yet written. |
| Impl NOTE 7 (stale text) | RESOLVED | position_test.py:34; `PARTS` removed; no `atp` left in run.py (a static scan finds no undefined names); design §2 l.61 | Two new stale docstrings (NOTE 5). |
| Impl NOTE 8 (`DESIGN`) | RESOLVED | run.py:81 | none |
| Record re-check 1 (`deviation`) | RESOLVED | linguistic-check.json l.6 | It does not mention the waiver option (NOTE 6). |
| Record re-check 2 (row 628's reason) | RESOLVED | JSON l.173–178. The quoted text equals, byte for byte, the first three sentences of agent C's reason in block C.2, and C.2 equals the transcript. The caveat is paraphrased accurately, and `method` (l.8) says so. | Agent C's secondary rule-5 reason is left out. It rests on the same slang sense, so this is harmless. |
| Record re-check 3 (what stays AI-only; the qualifier) | RESOLVED | Addendum l.56–59; run.py:525; integrity-review disposition l.360 | none |
| Record re-check 4 (spare 637) | RESOLVED | Addendum l.46–47; design §2 l.95–96 | none |
| Record re-check 5 (a–g) | RESOLVED | Reports file: l.8–10 (a, b, e), l.15 (c), l.18 (d, 20:29:12), l.19 (f); addendum l.21–24 (g) | none |
| Record re-check 6 (report heading; 19 rows) | RESOLVED | run.py:1755; design §2 l.60–63 | none |

## New findings

### BLOCKER
None.

### SHOULD
None.

### NOTE

**1. The disk margin is thin, so the launcher may refuse `reproduce` or `explore`. This is operational; check it first.**
- **Evidence.**
  - The repository volume has 10.76 GB free (`shutil.disk_usage`; I had already removed my own 0.83 GB of scratch models). The launcher refuses a model phase below 10 × 1000³ bytes (launch_106.py:53, 189).
  - Swap is 2.57 of 3.07 GB used. macOS adds swap files on the same volume, so one more swap file during `reproduce` could leave less than 10 GB at `explore`'s preflight.
  - Available memory is now 3.21 GiB against the 2.25 GiB floor.
  - The session's scratch folder holds 3.4 GB on the same volume: `review-supplement` 2.3 GB, and `supcheck`, `supcheck2` and `supcheck3` at 0.24 GB each.
- **Effect.** A refusal comes before the sentinel and spends nothing (launch_106.py:259). It would, however, stop the night's run.
- **Fix.** Free a few GB before `reproduce`, for example temporary copies in the session's scratch folder, if they are disposable. Run `df` again before `explore`.

**2. Design §7's "an incident keeps what its model got to" holds only for errors the process catches.**
- **Evidence.**
  - `progress` lives in memory (run.py:1269, 1329–1331, 1341–1342) and reaches the record only through the `except` branch (1277).
  - After a killed process (SIGKILL, an out-of-memory kill or power loss), `_recover` writes the model as "interrupted" (1070). `_write_model_record` then gives it `t_void: []` and `d1_plain_equal_103: {}` (1411–1413), so `exploration_stops` finds nothing.
  - Scratch scenario E shows this: a T void in p160's round 1, then a kill before the incident's state write. The recovered record has `t_void []`, and the lock exits 0.
  - There is also a narrower case. `run_arms` returns its `void` list only at its end (353–372). If a later arm in the same frame raises, that frame's T void entries never reach `progress`.
- **Bounded.**
  - The killed model saved no measurements (they are written at 1365–1366), so its prediction is NONE.
  - If the failure recurs, `confirm`'s identity check voids T's split arms again (`SPLIT_NOT_EVALUABLE`).
  - The authorization requires the assistant to stop and report on any incident.
  - T identity failures are unlikely: the observed maxima are about 1e-6, against tolerances of 1e-3 to 0.047.
- **Fix (optional).** Either change the code (before `reproduce`): write `progress` into the state after each frame, and keep it in `_recover`. Or treat it as procedure: after any recovered (killed) `explore`, T's identity status is unknown, so stop for review before the lock.

**3. What the morning's `user-check.json` must contain, and what the runner leaves to the integrity review.**

The runner requires (run.py:894–947):

| field | requirement |
|---|---|
| `experiment` | `"106"` |
| `kind` | exactly `"user check of C6"`, with an ASCII 6; "C₆" is refused |
| `checker`, `date`, `instructions` | non-empty; `instructions` is the question, verbatim |
| `exploration_results_shown` | a JSON boolean; the string "false" is refused |

Then one of two forms:
- **A waiver:** `waiver: {"text": "<the user's words, verbatim>"}` and no decisions.
- **A check:** a non-empty `answer` (the user's words, verbatim), with `decisions`:
  - the keys are row numbers as strings;
  - all 36 frozen rows must be covered, and only frozen rows or spares may appear;
  - each entry has `decision` keep or flag, and a non-empty `reason` for a flag;
  - each entry's `text` must equal the runner's template, with `{cue}` left in, for example `"Pernilla and Rolf rented {cue} comfortable"`. A rendered sentence is refused.

How the spares are used and what else is accepted:
- `final_c6` fills each flagged row from the spares in frozen order: 729, then 637, 665, and so on. Every spare it reaches must have a decision, and a flagged spare is skipped.
- `e6_view` is ignored.
- A `content_sha256`, if present, must verify.
- The file must be committed and unchanged.

What the runner does not check:
- **That a flag cites a rule.** S10's rule is not checked, so the AI integrity review must check it.
- **Malformed shapes.** They raise a Python error instead of a refusal:
  - a `waiver` given as a string (910);
  - a non-numeric key (915);
  - a decision that is not an object (920).
  
  Nothing is written before `final_c6`, so this is harmless.

`explore`'s last log line prints E₆'s labels (1294–1295). Keep them from the user until the check is recorded (design §2 l.94).

Fix: none required. Optionally add `isinstance` checks.

**4. The freeze records the check record's sha256, but no later phase compares it. This predates the diff.**
- **Evidence.**
  - `frames-106.json` gets `check_sha256` (run.py:1017).
  - The lock hashes the current file (1470), and `confirm` compares against the lock (1557–1559).
  - Nothing compares the two, so an edit of `linguistic-check.json` between the freeze and the lock would pass. Only git history would show it.
- **Fix (optional hardening).** Compare the frames payload's `check_sha256` in `require_frozen`, before `reproduce` or in a later revision. Otherwise, never touch the record after its commit.

**5. Two stale docstrings; neither changes behavior.**
- position_test.py:328 still says "T meets `md2.carries`' rec criterion (any CARRIES label)", the wording N16(c) removed from the design. The code at 346 uses any CARRIES label.
- The gate's docstring (run.py:1160–1164) mentions `R_m(0)` but not `R_c(1)` and `R_m(1)`; only the comment at 1173 does.
- **Fix.** Leave both for a later revision. Editing `src/` or `run.py` after `reproduce` blocks `explore`.

**6. Two wording points in the records (optional, before their commit).**
- **(a) The question's wording.** The addendum (l.48–49) quotes the question as "judging the sentences only, without consulting the exploration's results". Design §2 (l.99–100) says "judge the sentences only, …". Use the design's words in the morning's question, which is recorded verbatim.
- **(b) The waiver.** `deviation` (JSON l.6) says "The user's own check of the frozen C₆ comes before the lock", but the design also allows an explicit waiver.
- The JSON's sha256 is bound at the freeze, so edit it before the freeze or not at all.

## Verification results

**How I ran.**
- An audit hook refused any write inside the repository.
- I imported `run.py` as a library and used `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`, `-B` and `pytest -p no:cacheprovider`.
- The only refusals were false positives: `filelock`'s import-time probe and an `rmtree` by directory descriptor, both resolved against the working directory, as recorded in 025's lock evidence.
- `git status --ignored` and the records' sha256 were identical before and after.

**Tests.**
- The 106 tests: 38 of 38 pass (54 s), including the new schema, waiver, round-2 identity and distance-1 archive tests.
- Tier A: 682 pass.

**`validate`.** Exit 0. Its summary line:
- pins and 103's records verified;
- read sets T70 {L03.H04}, T160 {L03.H01, L07.H07, L11.H00}, T410 {L07.H02, L07.H10, L17.H04};
- tolerances 0.001, 0.030435 and 0.047492;
- 65 of 130 candidates eligible, all 65 fresh; G7 covers 48,605 executed sequences;
- the check (NOT committed): 44 flags; 49 rows kept, eligible and fresh, 37 of them without a note;
- E₆ 19 frames, none rejected;
- 696 is ineligible on the prefix rule (" arch").

**The freeze, replicated in memory** (63a087b's code and the uncommitted record, sha256 `2d89e403…9379`):
- **C₆:** 630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728.
  - All 36 are kept without a note.
  - `p_c` is 7 in 27 rows and 6 in 9.
- **Spares, in frozen order:**
  - 729 (clean);
  - then 637, 665, 671, 681, 685, 689, 692, 694, 698, 720, 725, 730, each with a note.
  - 637 was judged under agent A's rules only.
  - 671 has `p_c` 5; every other spare has 7.
- **Flagged among the eligible rows:** 628, 631, 634, 635, 650, 651, 668, 678, 680, 682, 690, 702, 706, 710, 714, 715.
- **E₆:** 101, 105, 110, 114, 115, 122, 140, 141, 160, 166, 168, 171, 172, 174, 176, 180, 181, 184, 185.
  - `p_c` is 4 in 2 frames, 5 in 10, 6 in 6 and 7 in 1.
- **The gate:**
  - C₃ 120 ("Hector and Inez pruned {cue} mature") and 130 ("Tyler and Uma cooked {cue} terrible");
  - D: "Lena and Omar displayed {cue} very small" and "Ravi and Elena sorted {cue} very plain", with `p_c` 5, `p_m` 6 and `p_t` 7.
- **Checks:**
  - `check_frames` passes.
  - The JSON round trip gives identical frames and classes for E₆, C₆, the spares and the gate.
  - None of the 392 sequences of C₆ and the spares, the 76 of E₆, or the 8 of the gate's D frames is executed or guarded.
  - E₆'s 38 one/two `d1` prompts are executed and guarded as "103 C3"; only `explore` lifts them.

**Run counts from the code's plans** (they match design §7):

| model | `reproduce` | `explore` round 1 | `confirm` |
|---|---|---|---|
| 70M | 72 | 42 per frame (798) | 22 per frame (792) |
| 160M | 84 | 84 per frame (1,596) | 40 per frame (1,440) |
| 410M | 84 | 132 per frame (2,508) | 40 per frame (1,440) |

The gate's capture sites (`profile=True`) hold the inputs that `R_c(1)`, `R_m(1)` and `R_m(0)` need in every model.

**Production-shaped fake worlds** (TinyPlural fakes with 6×8, 12×12 and 24×16 layers×heads, production T sets; the test world otherwise):
- **A. Every phase exits 0.**
  - `reproduce`: 72, 84 and 84 runs; `RC-L01` and `RM-L01` saved on every gate D frame; the bitwise checks hold.
  - `explore`: 4 round-2 heads per model.
  - The lock's G0 passes; the report heading carries the user's check.
- **B. Second-round-only identity failures.** 18 to 24 void runs per model, recorded as `frame|tag` with an empty `t_void`. `explore` exits 0, and the lock's G0 re-derives them.
- **C. Tampered exploration records** (re-signed). The lock refused all seven:
  - round-2 heads reversed, or one dropped;
  - a void entry dropped, or duplicated;
  - void entries given as bare tags;
  - a `d1` key dropped;
  - `identity_max` changed.
  
  A reordered `void` list was accepted, as intended.
- **D. A T void in round 1, then an incident before round 2.** The incident keeps 24 `t_void` entries, and the lock refuses.
- **E. A simulated kill.** See NOTE 2.
- **F. The user check's schema.** The cases in NOTE 3 behave as described.

On these worlds:
- `select_round2` equals c425dc7's inline selection for caps 0, 1, 2, 4 and 32.
- `is_t_arm` classifies correctly every form tried: T and per-head tags, X tags and profile tags, with and without a `frame|` prefix.

**Real TransformerBridges around random GPT-NeoX models.**
- The models: no Pythia weights; 6×8 (d_model 256), 12×12 (384) and 24×16 (512); rotary 25 %, parallel residual, eager attention, nonzero biases; production T sets.
- All seven phases exit 0.
- `reproduce`: 72, 84 and 84 runs.
  - Identity maxima 2.0e-6, 3.3e-6 and 5.3e-6; the all-sources gap is at most 2.8e-7 nat.
  - `RM-L00` and `T-prefixV` are bitwise on every D frame.
  - The C₃ gate frames equal 103's own measure on the same bridge.
  - `RC-L01` and `RM-L01` ran and moved the contrasts by 0.08–0.70 nat.
- `explore`: every `d1` comparison is True, nothing is void, and the identity maximum is at most 6.6e-6.
- The lock's G0, `confirm` and `report` all pass.
- Random weights left every frame weak, so the scoring branches with non-weak frames ran only on the fake worlds.

**The records.**
- **The reports file.** All 12 fenced blocks are byte-identical to the agents' transcripts. The header's agent ids, session and times match the transcripts' first and last records:
  - A: 19:44:54 to 19:59:33, and the follow-up 20:24:30 to 20:24:57;
  - B: 20:05:42 to 20:29:12;
  - C: 20:54:01 to 20:56:24.
- **The record's rows.** All 130 rows match the governing reports on decision, reason and note; 628 carries agent C's flag. There are 44 flags and 22 notes.
- **The latest reviews.** The three latest hand-backs are reproduced verbatim in their documents: the design re-check, the implementation re-check and the record re-check.
- **The addendum.** Its new paragraphs agree with design revision 4 §2: the same schema, the same rows shown, and the same qualifier strings as run.py:525–526. They do not overclaim; the only point is NOTE 6(a).

**Scratch files** (all in /private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/final106/):
- the guard: guard.py, guardplugin.py;
- `validate`: run_validate.py with validate.log;
- the freeze replica: freeze_dry.py with freeze_dry.log and freeze_dry.json;
- the run counts: counts.py;
- the fake worlds: scenarios.py with scenarios.log;
- the bridges: bridge_world.py with bridge_world.log;
- the equivalence checks: equivalence.py;
- the records: records_check.py and verbatim_reviews.py;
- the static scan: undefined_names.py;
- the before-and-after state: git_status_before.txt, git_status_after.txt and sha_before.txt;
- the worlds/ folder.

I deleted my random-weight model folders to recover disk space.

## Disposition

| note | disposition |
|---|---|
| 1 | Done: the session's disposable scratch copies (2.9 GB, from paper II's supplement review) were removed; 14.0 GB free before the freeze. Disk and memory are checked again by the launcher before each model phase. |
| 2 | Adopted as procedure, no code change: after any `explore` that is recovered from a killed process, T's identity status is unknown for the interrupted model, and 106 stops for review before the lock. |
| 3 | Noted for the morning: the user check's record will be built to the schema (ASCII "C6", a JSON boolean, the templates with `{cue}`), and its AI integrity review will check that every flag cites a rule; E₆'s labels are kept from the user until the check is recorded. |
| 4 | Adopted as procedure: the linguistic-check record is never edited after its commit; its sha256 is in `frames-106.json`. |
| 5 | Left for a later revision (docstrings only; editing `src/` or `run.py` after `reproduce` would block `explore`). |
| 6 | (a) The morning's question will use the design's words. (b) Fixed before the record's commit: the `deviation` field now names the waiver option. |
