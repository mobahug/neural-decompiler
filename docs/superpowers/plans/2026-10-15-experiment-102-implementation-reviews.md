# Experiment 102 implementation: the reviews

Companion file of `2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md`. Three independent AI reviews
(Claude agents, read-only, run in parallel on 2026-10-15) of the implementation at `208f59f` (tasks 3–11). They are AI
reviews, not human validation. Plan revision 5 (§ Changes) records how every BLOCKER and SHOULD, and most NOTEs, were
fixed; a re-review of the fixes follows.

| review | scope | verdict | source sha256 |
|---|---|---|---|
| 1 | the MD-1 path | READY WITH CHANGES: no BLOCKER, 3 SHOULDs, 5 NOTEs | `a4b5427ad6d98bc57e35ad6218f6e1dd7bf38ec70a3c5864b3a243df52c773ca` |
| 2 | the battery, calibration and statistics | READY WITH CHANGES: no BLOCKER, 7 SHOULDs, 7 NOTEs | `4b89ddc003b08896b8ecc2f2849eee9cfa26ed5cac1ca05bd88c440969023bf7` |
| 3 | phase control, integrity and isolation | NOT READY: 1 BLOCKER, 9 SHOULDs, 6 NOTEs | `99221279a70b8eff7d1f71ed53350ec84c4c215d192d2018c46d0609b37b2eb2` |

---

## Review 1: the MD-1 path (verbatim)

# Experiment 102 implementation review: MD-1 and the discovery path

*An independent, read-only AI review (Claude), not human validation.* Branch `c004-exp102-design` at `208f59f`; design rev 5, plan rev 4.

**Verdict: READY WITH CHANGES.** There is no BLOCKER. There are three SHOULDs, and all three must land before `retrodict`: the MD-1 record freezes the discovery-path digests and the protocol commit, so after it any code fix makes `discover` refuse.

## What was checked

- I read `md1` in full. In `run.py` I read `_md1`, `_dla`, `_md1_read`, `_read_check`, `retrodict`, `discover`, `discovery_functions`, `round0_sites`, `calibrate`'s fix path and `_verdict`. In `rt` I read `run_patch`, `grad_at_sites`, `plain_capture_sites`, `g3_value`, `ReadSpace`, `pair_geometry`, `g1_space`, `arm_edit` (BREAD/BOFF), `g2_values_102`, `verdict_160m` and `discovery_path_digests`.
- The three permitted test files pass: 83 passed.
- **Independent recomputation** (scratch `spot_md1.py`, `spot_md1_extra.py`). I wrote my own hooks on the TinyPlural fakes, independent of `pm`, `rt` and `md1`. They recompute:
  - Δc_full, R_c and R_t;
  - the attention medians and the D1/D2 singletons;
  - DLA and the attribution scores (with my own autograd);
  - every required joint patch, L* and the ranking;
  - d̂_T, w_c and the held-out w_c;
  - ‖R_⊥‖/‖R‖, P1's R², cos/g_w/A_tt/g_s and the principal cosine;
  - the value-path share, the read-check fractions and all 11 robustness-map cells.

  This covered four worlds (L* = 0, 1 and 2; k = 1 and k = 2): about 560 quantities, **0 mismatches** (tolerance 1e-9; 1e-6 for attribution). G0's L0 identity reproduces bit for bit in both directions.
- **Stops** (scratch `stops.py`). `BEHAVIOR_ABSENT`, `CONSUMPTION_NOT_CONCENTRATED` and `DISCOVERY_NOT_REPLICATED` run end to end through `report`. Each gives the correct record and verdict.

## Findings

### SHOULD 1: MD-1 never saves its measurements, so G0's recomputation clause cannot be checked
- **Where:** `run.py:691–809`. The round-0 runs, the per-run shift table, the attention rows, the head-result changes and the gradients exist only in memory. The record keeps only the per-frame `full_shift` and medians. Nothing in `_md1` or `_read_check` is saved with `rr.save_durably`; compare `calibrate` at `run.py:1480`. The read check also drops each run's G2 values and realized ρ.
- **Violates:** design §9 G0 ("every discovery number recomputes from the saved measurements bit for bit"), design §9 G2 ("realized ρ recorded for every edit"), and plan § The capture set ("saved per frame durably … not held to the end").
- **Failure scenario:** after the one-shot 160M discovery, the integrity-only review can check the code digests and the key accounting. It cannot recompute any R_c, s_h, joint, map cell, ranking or the read. A suspected aggregation defect could never be settled, because the discovery is never re-run.
- **Fix (before `retrodict`):**
  - Save durably, per round and digested: every run's c̄ by tag; the captures MD-1 uses (attention rows and head results at p_t, `RESID_PRE.*` at p_c and p_t, the final residual at p_t); and the 18 gradients.
  - Put the files' digests into the MD-1 and discovery records.
  - Add a step that re-derives every recorded number from those files.

### SHOULD 2: the retrodiction's repeat rules dead-end, and an attempt can run on uncommitted code
- **(a) No defect path after a pass.**
  - **Where:** `run.py:984–985` refuses every re-run after a pass.
  - **Violates:** design §4.4 permits "a 70M retrodiction re-run after a defect fix", with no restriction to failures. Plan § Phases (`retrodict`) narrowed this to "after a recorded failure or incident".
  - **Failure scenario:** the design requires a review after the retrodiction (§10 step 5). If that review finds a defect, any fix to a scientific path makes `discover` refuse (`run.py:1064–1067`), and `retrodict --defect-review` also refuses ("passed"). The only way forward is to hand-edit the state. I reproduced this in scratch `deadlock.py`.
- **(b) Uncommitted code can run.**
  - **Where:** `retrodict` never checks that the scientific paths are clean. `_git_changed_paths` (`run.py:235–240`) counts working-tree diffs, so `--defect-review` accepts an *uncommitted* fix even though its message says "committed code fix" (`run.py:994–995`).
  - **Consequence:** the attempt records `commit = HEAD` (`run.py:1016–1019`), and that commit does not contain the code that ran. `discover` later refuses, which is safe, but this leads straight into the dead end of (a).
- **Fix:**
  - Refuse `retrodict` when `git diff HEAD` touches `src/` or `run.py`.
  - Allow `--defect-review` after a pass as long as `discover` has not started; rewrite `md1-record.json` and record the superseded attempt.
  - Align the plan with §4.4.

### SHOULD 3: the discovery-path pin leaves out the `rt` functions that compute the committed read and read check
- **Where:** `rt.DISCOVERY_PATH` (`read_transfer.py:1769–1770`). It does not include `ReadSpace` (`from_covectors`, `write_basis`), `pair_geometry`, `g1_space`, `principal_cosine` or `space_to_json`. It also leaves out the read check's `run_arm`, `arm_edit`, `arm_capture_sites`, `g2_values_102` and `definition_of`/`ARM_TABLE`. All of these are called from `_md1_read` and `_read_check` (`run.py:849–906, 921–949`).
- **Violates:** plan § Global constraints, which says the records pin "all of md1, and rt's and run.py's measurement and round functions".
- **Failure scenario:** a reviewed calibration gate-stop fix to the shared `rt.pair_geometry` passes `calibrate --fix-review`'s digest check (`run.py:1369`). Then:
  - 70M's position evaluability, and 160M's R̃_⊥, are computed with the new code (`run.py:1475, 1514`);
  - 160M's evaluability is still copied from a discovery record computed with the old code (`run.py:1516`);
  - the committed read check no longer reproduces.
- **Fix:** add these functions to `DISCOVERY_PATH` before `retrodict`, or route the read and read check through functions that are already pinned.

### NOTE 4: Gram–Schmidt runs in rank order, not canonical head order
- **Where:** `select_read_set` returns a prefix of the singleton ranking (`read_discovery.py:180–185`), and `_md1_read` builds V in that order (`run.py:834–850`).
- **Violates:** design §4 (e), "Gram–Schmidt in canonical head order".
- **Effect:** in the k = 2 world, T = `['L01.H02', 'L01.H00']`. P_V is unchanged. The recorded basis, its digest and `covectors[0]` all differ; `covectors[0]` feeds the natural range at `run.py:1494`.
- **Fix:** sort T with `label_parts` before building the spaces, and record the ranking separately.

### NOTE 5: the MD-1 record leaves out the attempt history
- **Where:** `run.py:1049–1054` records only the attempt number and kind. Earlier outcomes, the paths of the defect and revision reviews, and the revision's principle exist only in the git-ignored state (`run.py:1019–1020`).
- **Violates:** design §4.4, "the revision and its reason are recorded".
- **Fix:** copy `attempts`, with the review paths, into the record.

### NOTE 6: de-duplicated naive heads disappear from the report
- **Where:** `arm_schedule` de-duplicates correctly (`read_transfer.py:570–577`), but `_reported` (`run.py:2017–2023`) lists only names that have their own arm.
- **Effect:** in the default world the 70M report contains only DLA. ATTN (which is in T) and TOP (which equals DLA) are dropped with no explanation. The plan's O9 says "the record says which". The naive heads' edit length and realized ρ at L* from §8.9 are also missing.
- **Fix:** list every name, marked `in_T` or `same_as`, and add the two missing statistics.

### NOTE 7: tier B has one forced-stop world, not one per stop label
Only `NO_COMPACT_READ` has a world (`tests/test_experiment_102_runner.py:402–408`); plan § Testing asks for one per stop label. The three other stop paths work (scratch `stops.py`). Add them as tests.

### NOTE 8: the real-repository guard does not cover every injectable
`Runner.__post_init__` (`run.py:414–425`) refuses an injected configuration and injected loaders. It does not refuse an injected `model_loader`, `tracked`, `clean`, `head` or `changed_paths`. A Python-API caller at the real root could therefore bypass the user-commit and scientific-path checks; the CLI always uses the defaults. Refuse these as well.

## Verified as specified

- **MD-1's rules:**
  - recovery `rec_f`; the strict weak rule; medians over non-weak frames; the behavior gate (30 of 36);
  - R_c(n_layers) := 0; the argmax with ties to the lower layer; CONCENTRATED at 0.5 and 0.7;
  - candidates from the mean of both runs' attention (D1 median ≥ 0.1); the ranking; T of at most 3 heads at 0.70 on D1; the D2 check at 0.60;
  - every stop label and its 160M verdict; the 11-cell robustness map; `required_prefixes` over attention 0, 0.1 and 0.2; the D1/D2 rule.
- **Rounds:**
  - Patch sources are right: installation runs the `ref` prompt with the `two` value, and blocking does the reverse (`run.py:732–736, 783–784`).
  - Ledgers R0, R1, R2 and RC are each written before their round runs. Round 1 runs to completion, and round 2 still runs after a (c) stop.
  - G0 holds bit for bit in both directions. G3 failures on profile patches are incidents. GG is recorded only.
- **Read and read check:**
  - DLA and attribution are signed by Δc_full, as in plan computation 5.
  - The read steps (e)–(e‴), the value-path share and G1 are as plan rev 4 defines them.
  - The read check (N_f and S_f, 30 of 36, medians ≥ 0.5, weak frames entered as −∞) and the pass rule are correct.
- **Production values:** `md1.THRESHOLDS`, `RETRODICTION_EXPECTED` and `PRODUCTION` equal the design's values. The CLI cannot supply another configuration, and a non-production `Configuration` is refused at the real root.

---

## Review 2: the battery, calibration and statistics (verbatim)

# Experiment 102 implementation review: the battery, calibration and statistics

*This is an AI review (Claude), not human validation.* It was read-only, on branch `c004-exp102-design` at `208f59f`. In scope: `rt` geometry, arms, G2, baselines, calibration, statistics and labels, plus the runner's `_reads`, `_arm_runs`, `_calibrate_model`, `_pt_table`, `_score`, `_reported` and `_verdict`. I ran `tests/test_read_transfer.py` and `tests/test_experiment_102_runner.py`: 64 passed. I also ran scratch scripts, kept in this directory, on TinyPlural worlds and synthetic tensors. No pinned model was loaded.

**Verdict: READY WITH CHANGES.** There is no BLOCKER and there are seven SHOULDs. Every fix has to land before the retrodiction, for two reasons:
- `src/` and `run.py` are frozen from the MD-1 record's commit.
- `report` re-derives `_score` bit for bit (G6), so the scoring and reporting code is fixed once confirm runs.

**Checked and correct.** My independent recomputations agree to within 3e-16.
- `pair_geometry` at k = 1, 2 and 3 (R, off_c, R_⊥ ⟂ C d̂_T, R̃_⊥ of length s, the ratio).
- `realized_rho`, λ (DX: √(1−ρ²)), ISO directions and the principal cosine.
- Every arm's formula, site, prompt, clamp and ladder sign. NAT moves r by exactly Δr. DX-FP takes the signed root with F from the READ run. The −V δ is right. Naive swaps happen at their own layer.
- Schedules: 123/131 arms per frame (117/125 without naive heads), k = 2/3 `multi`, both edge layers, de-duplication.
- Orientation of MD, PC1, LDA, GRAD, NAT, DORM and W^h.
- F uses the cue's own shift. N, S, Z′, B, H, NI, A_neg (in nats) and M are right.
- e₉₀ uses the nearest rank over non-weak frames. The pooled curves, τ(ρ) and the OFF medians are right.
- PT's ρ, λ, predictions and τ match a hand recomputation from the stage-1 slices, and PS's agreement counts match too.
- Holm by rank: 25; 26/25; 26/26/25; 26/26/26/25. Both gatekeeping orders and `WORST` are right.

## SHOULD

**S1. PT silently drops the READ arms.** `run.py:1777` computes READ's planned ρ numerically, so it often comes out as 1 + 2.2e-16.
- `interpolate` returns NaN outside [−1, 1] (`read_transfer.py:1348`).
- The row then becomes uninformative (`:1459`) and τ falls to 0.02.
- `frames_within_spread` drops an arm if any one of its rows is uninformative (`:1574`).
- In the tier-B world, 2 of 6 p160 frames hit this. On synthetic d = 512/768 vectors, 77–89 % of READ rows have ρ > 1, so with 36 frames the drop is near-certain.

This breaks design §8.4: "READ's is one number, and PT tests whether fresh frames stay within the read's own between-frame spread". PT ends up scored on six arms or fewer, and that moves both the PT label and the not-evaluable rule.

*Fix:* set READ's ρ to exactly ±1, or clamp |ρ| ≤ 1 + 1e-12 in `interpolate`. Decide whether an arm is informative from τ alone, as design §7 does.

**S2. A void run triggers the terminal NONFINITE calibration stop.** The chain:
- `run.py:1302` turns every void run into a NaN fraction.
- `calibration_triggers` counts that NaN as non-finite (`read_transfer.py:1444`).
- `calibration_stop` ranks NONFINITE above GATE and marks it not clearable (`:1763`).

This contradicts plan § Statistics ("With no positive root, the arm is void"), the rule that a secondary arm's failure voids only that arm, and O8 (gate stops are clearable).
- Reproduced in `void_calibration.py`: one DX-FP with no positive root makes 70M `CALIBRATION_STOPPED_NONFINITE`, `clearable: False`. That ends the 70M battery and the PC.
- A landing failure (`gate:G2` plus a NaN) also turns into a non-clearable NONFINITE stop.

*Fix:* leave void runs out of the non-finite trigger. Record a DX-FP void as a void, and let a landing failure stand as GATE_G2.

**S3. G2's relative length tolerance fails short swaps, and in calibration any gate failure stops the model.** `length_error` is measured relative to the intended length (`read_transfer.py:855`), and every gate failure is a calibration trigger (`run.py:1477`).
- Swap edits whose length is not tied to s (NEC-WS^h, the naive swaps, IX) can be arbitrarily short.
- Float32 landing error is about 3–7e-8 absolute (101's G2_length times s). A swap shorter than about 5e-4 therefore fails; in simulation, 20–70 % fail at length 3e-4.
- (est.) If the other heads' coordinate changes spread around zero, the chance that at least one of a model's 252 (70M) or 396 (160M) WS^h edits on D is that short is roughly 0.2–0.4.
- The result would be `CALIBRATION_STOPPED_GATE_G2` caused by a secondary arm, followed by S4.
- 101 never tested this tolerance on short edits, because all its edits had length ≈ s.

*Fix:* measure the length and direction tolerances relative to max(‖e‖, s). Decide this before the retrodiction.

**S4. The O8 fix path deadlocks at the lock.** Suppose one model's gate stop is cleared by a committed `src/` fix.
- `lock` requires that no scientific path changed since every model's latest calibration record (`run.py:1616`).
- The other model's record predates the fix, and `calibrate` never re-runs a model that calibrated (`run.py:1342–1351`).

Reproduced in `fix_then_lock.py` with a commit-aware `changed_paths`: "scientific paths changed since calibration-p70.json's commit". The tier-B test hides this because its stub returns the same list for every commit and is emptied before the lock (`tests/test_experiment_102_runner.py:449–452`).

*Fix:* this needs the user's decision, because two plan rules conflict. Either re-calibrate every battery model after a fix, or bind the older record through function digests of the battery path.

**S5. Stratum arms are classed as verdict arms.** `arm_schedule` reuses the `two` definitions (`read_transfer.py:601–603`). As a result, NEC/SUF-READ and -OFF @three/@many carry class `verdict` in the calibration record and in the lock. `_score` (`run.py:1888`) then sets PRIMARY to `NOT_INTERPRETABLE` on any gate failure of these arms; reproduced with an injected G3 failure in `rescore.py`. Design §6 lists them as secondary arms.

*Fix:* give stratum arms class `secondary` and family `stratum`.

**S6. The PC qualifier is lost on the specificity verdict.** On the `MD1_READ_SPECIFICITY_NOT_ESTABLISHED_160M` path, `verdict_160m` returns `{"pc": "PC_FAILED"}` (`read_transfer.py:1687`) instead of `appended: METHOD_POSITIVE_CONTROL_FAILED` (or `…_NOT_EVALUABLE`). The confirm log and the report render only `appended` (`run.py:1853, 2078`). Design §8.5 appends PC to every verdict that involves a read.

*Fix:* use `appended` on that path.

**S7. Some preregistered reported outputs are missing or computed differently.** Once confirm runs they cannot be added, because of G6.
- NEC-UP's realized ρ at L* (design §6; the plan's mediation measure) is never computed. Neither are the naive heads' realized ρ at L* and their edit lengths (§8.9). The arm runs' L* captures are not saved, so these values are lost for good.
- §8.3's no-force PS for PC1, LDA, NAT, DORM, ISO, W^h and UP is not computed.
- §7's D discrepancies for DX, MD and GRAD (exploratory evidence on H6) are not in the calibration report. D's plain residuals are not saved, so λ cannot be recomputed later.
- §8.7's 70M H against BREAD/BOFF is not computed.
- `_reported["medians"]` drops weak frames (`run.py:1984`) instead of entering them at WORST. The report's "median N/S/…" and its intervals are therefore not the decision medians; 101 used WORST.
- The stratum summaries ignore each cue's own weak status (plan § Statistics; `run.py:1987–1991`).

*Fix:* compute these in `_arm_runs`, `_reported` and `_calibrate_model`, and save the L* slice for the UP and naive arms.

## NOTE

- **N1. G2's "parallel" check is loose.** It is 1 − cos ≤ 1e-4 (`read_transfer.py:857`), which allows ≈ 0.014 rad. That is about 140× looser than 101's sin ≤ 1e-4 (`ri.g2_values`). `G2_unit` is defined but never used.
- **N2. G1's runtime direction checks are not run.** Design §9 asks for ISO and baselines unit and mean-zero within 1e-12, ISO orthogonal to V, and R_⊥ orthogonal to the write axes within 1e-9. These hold by construction and tier A tests them. `calibrate` runs no G1 at all.
- **N3. The Mahalanobis covariance differs from the design.** It is the two-class LDA covariance plus tr/d shrinkage (`run.py:1463–1467`), not a within-cue covariance. It is also applied to p_t and p_c − 1 edits using the p_c covariance. The choice should be recorded.
- **N4. NaN handling can hide failures.**
  - `min(x, nan)` returns x, so a NaN on the SUF side is silently ignored (`read_transfer.py:1495–1499`, `run.py:1996`).
  - `ri.median` sorts NaN in an arbitrary order.
  - Any `ValueError` raised in `arm_edit` (`run.py:1234`) becomes a silent void with no gate failure, including for verdict arms (for example, a zero R_⊥).
  - Per-arm voiding masks all this today; it is worth making explicit.
- **N5. PC is appended where it does not belong.** `BEHAVIOR_PRECONDITION_NOT_MET_ON_C` gets the PC qualifier (`read_transfer.py:1693`), although that verdict says nothing about MD-1.
- **N6. Missing records.**
  - Runs keep T's attention only at p_c, not the whole row (design §5; `run.py:1274`).
  - When one model's calibration stops and the other proceeds, the report omits the stopped model's label.
- **N7. Tier B never reaches the later families.** The world has 6 C frames, so it can never pass stage 1. The pass paths for position, direction, B, H, PS and PT are exercised only on tier A's synthetic tables.

Scratch scripts: `world_run.py`, `independent.py`, `geometry_k2.py`, `rho_one.py`, `void_calibration.py`, `rescore.py`, `fix_then_lock.py`, `tiny_swaps.py`.

---

## Review 3: phase control, integrity and isolation (verbatim)

# Experiment 102 implementation review: phase control, integrity, isolation

**This is an AI review (Claude), read-only. It is not human validation.** It covers branch `c004-exp102-design` at `208f59f`.

What I ran:
- production `validate` (exit 0; nothing written);
- the fake-world tests (`test_read_transfer.py`, `test_experiment_102_runner.py`, `test_tiers.py`) with `-m "not pythia_smoke"` and the real-160M-boot test deselected: 70 passed;
- scratch scripts (`check_*.py`, in this directory) on the tier-B TinyPlural worlds, which confirm every finding marked "confirmed".

No model or tokenizer was loaded. I checked the conftest 160M guard with its captured loader replaced by a stub.

**Verdict: NOT READY.** There is one BLOCKER, a one-line fix, and nine SHOULDs. I found no code path that runs a C or reserve prompt before `stage1`, or a 160M number-agreement prompt before `discover`.

## BLOCKER

**B1. Stratum arms are classed as verdict arms.**
- **Where:** `read_transfer.py:600-603` builds `PL/NEC-READ/SUF-READ/NEC-OFF/SUF-OFF@three|many` from the `two` rows, so they get class `verdict`. `run.py:1886-1888` then voids by that class.
- **Clause:** design §6 and plan § The arm tables class these arms as secondary ("voids that arm alone").
- **Confirmed failure:** one G3 failure on `NEC-READ@three` in stage 2 makes both models `NOT_INTERPRETABLE`, and the 160M verdict becomes `NOT_INTERPRETABLE`. The wrong classes are also written into the calibration records and bound by the lock.
- **Fix:** give the stratum arms `cls="secondary"` in `arm_schedule`, and pin that in tier A.

## SHOULD

**S1. Voids become terminal NONFINITE stops or incidents.**
- **Voids as NaN:** `run.py:1302` turns every void into NaN. `calibration_triggers` (`read_transfer.py:1436`) counts that NaN as a non-finite fraction, which outranks gate triggers (`:1763`) and can never be cleared.
  - Confirmed: when DX-FP has no positive root (a planned void of a secondary arm), both calibrations stop with `NONFINITE`.
  - Confirmed: a single landing failure on a secondary arm gives `NONFINITE` instead of `GATE_G2`.
- **KeyError on the HEAD arm:** when `NEC-READ` is voided, `dependencies` is still non-empty, so `HEAD-NEC` raises `KeyError` (`read_transfer.py:742`).
  - In calibrate this is an incident (exit 2), and 101's rule forbids the code fix it needs.
  - In stage 2, one 70M landing failure makes the whole confirmation an incident before 160M runs.
- **Clause:** plan O8 (only properties of the model and the read are non-clearable) and the gate map (G2 in confirm voids by class).
- **Fix:** keep void entries out of the non-finite trigger and report them instead. Treat a missing dependency as void plus `fail`. Register every `ex.skip` void as a failure of its arm.

**S2. The lock refuses after any reviewed calibration fix.**
- **Where:** `run.py:1615-1616` applies `require_unchanged_since` to every model's latest calibration record.
- **Failure (confirmed with a commit-aware git fake):** a fix that clears one model's gate stop is committed at c1. The other model's record dates from c0, before that scientific change, and calibrate will not re-run that model. The lock refuses ("scientific paths changed since calibration-p70.json's commit").
- **Why tests miss it:** the tier-B `changed_paths` fake ignores its commit argument (`test_experiment_102_runner.py:150`).
- **Related:** a calibrate incident caused by a code defect can never be fixed (`run.py:1358-1361`).
- **Fix:** bind the lock to the newest record and accept intervening changes that are the reviewed fix outside `DISCOVERY_PATH`. Give defect incidents the same fix path.

**S3. The one-shot rules are kept only in the git-ignored state.**
- **Where:** `load_state` (`run.py:458-464`) silently starts a fresh state when the file is missing.
- **Confirmed failures:** after `outputs/experiment-102/results.json` is deleted (for example by `git clean -fdx`):
  - `discover` runs the 160M discovery a second time;
  - `stage1` runs C again;
  - after a failed retrodiction, an `MD-1 v3` attempt runs as `first`, which bypasses the revision cap.
- The MD-1 record keeps only the passing attempt.
- **Fix:** refuse a fresh state when any phase file exists. Refuse `discover` and `stage1` when their product already exists. Write the full attempt history (versions, outcomes, reviews, incidents) into the MD-1 record.

**S4. The discovery saves no measurements.**
- **Where:** `_md1` (`run.py:674-809`) holds the per-run shifts, attention, DLA and attribution in memory, and only medians reach the record. Confirmed: after `discover`, `results.json` is the only output.
- **Clause:** design G0 requires that every discovery number recomputes from the saved measurements bit for bit. That cannot be checked, and the integrity-only review cannot recompute the discovery.
- **Fix:** save the per-frame tables and per-run logits digests for each round durably, record their digests, and recompute them in the integrity review.

**S5. `DISCOVERY_PATH` misses functions the discovery uses.**
- **Missing from `read_transfer.py:1769`:**
  - used by `_md1_read` and `_dla`: `pair_geometry` (which sets position evaluability), `g1_space`, `ReadSpace`, `centre`, `principal_cosine`, `space_to_json`;
  - used by the read check: `run_arm`, `arm_edit`, `g2_values_102`, `arm_capture_sites`;
  - constants such as `TOLERANCES_70M`.
- **Failure:** a calibration "fix" to the shared `pair_geometry` or `arm_edit` passes the guard at `run.py:1369`.
- **Clause:** plan § Global constraints ("rt's and run.py's measurement and round functions").
- **Fix:** derive the list from the discovery functions by a transitive AST walk, pin it in tier A, and digest the constants too.

**S6. Test knobs are accepted against the real repository.**
- **Where:** `run.py:414-425` refuses only the config, raw prompts, snapshot verifier, weights loader, inputs loader and freeze builder.
- **Confirmed:** `model_loader`, `tokenizer_loader`, `tracked`, `clean`, `head`, `changed_paths` and `versions` are all accepted at `ROOT`. A test could therefore run real phases on a fake model, or bypass every commit check, and write real records into the repository.
- **Fix:** refuse any non-default knob at the real root.

**S7. Report incidents are erased, and the report is not bound to the lock.**
- **Erasure (confirmed):** `run.py:2090` replaces the report block, which drops its incidents. A G6 incident followed by a clean re-render leaves no trace in the state or in `report.md`.
- **No binding:** `report` (`:2059`) skips `_check_lock` and `require_unchanged_since(lock)`. The binding table says "report | the lock's".
- **Fix:** keep and render the incidents, or refuse to re-render after one. Bind the report to the lock.

**S8. C can be replaced after model phases.**
- **Where:** `freeze` refuses only if the confirmation file exists (`run.py:598`), not if it was ever committed or a later phase has run. Its freshness check excludes 102's own ledgers (`:613`).
- **No binding before the lock:** no record before the lock holds the confirmation's digest. The discovery record's `md1_record_sha256` and `contract_sha256` (`:1089`) are written and never verified.
- **Confirmed:** after calibrate, deleting the committed file lets `freeze` write a new C.
- **Clause:** design §10 ("no frame is replaced after the freeze").
- **Fix:** record the confirmation's sha256 in the state and in every record. Refuse the freeze once any later phase exists. Verify the cross-digests at each phase.

**S9. A defect found after a passing retrodiction has no path.**
- **Where:** `run.py:984-985` refuses any re-run after a pass; the plan allows defect re-runs only after a failure or an incident.
- **Clause:** design §4.4 permits "a 70M retrodiction re-run after a defect fix" before any 160M pass.
- **Confirmed failure:** the defect fix then also blocks `discover`, through `require_unchanged_since`.
- **Fix:** allow a defect re-run after a pass while `discover` has not started, superseding the MD-1 record.

## NOTES

- **N1. Integrity failures before the first ledger are refusals that leave no record.**
  - In `stage1` and `confirm`, a G1 or frozen-direction digest `IncidentError` for the first model escapes `main`, which catches only `PhaseError` (`:2115`). It ends in a traceback with nothing recorded.
  - `_check_lock` mismatches and a spent S2 key are refusals.
  - The plan's gate map and barrier call all of these incidents.
  - `calibrate` runs no G1 at all. No phase checks design G1's unit, mean-zero and orthogonality conditions at run time.
- **N2. The runner does not enforce the environment.**
  - It checks no clean tree, versions, thread count or `HF_HUB_OFFLINE`.
  - `protocol_commit` carries no dirty flag.
  - `freeze`, `contract`, `retrodict` and `lock` accept uncommitted scientific edits.
  - The guarded launchers (sealing, counted loads, O_EXCL sentinels, preflight) are not in this commit. Each needs its own review before its phase.
- **N3. Contract.**
  - It runs no head-result NOOP or clamp on 160M, yet the one-shot discovery is mostly head patches.
  - `run_tokens`' allow-list inside `contract_measure` is the caller's own prompts (`read_transfer.py:1863`). Safety rests on the number-cue check alone.
- **N4. The 160M guard works, with caveats.**
  - With its loader stubbed, `load_model(PYTHIA_160M)` is refused, including when a bridge submodule is imported first; 70M passes through.
  - `test_read_transfer.py:889-896` makes a real 160M boot attempt.
  - Running that file by explicit path also runs it and the `pythia_smoke` freeze test.
  - The static guard checks only four files.
  - Setting the contract variable disables the guard for the whole session.
- **N5. Report gaps.** The report renders:
  - no 70M `CALIBRATION_STOPPED_*` label when 160M survives;
  - no 160M verdict when both the 70M calibration and the 160M discovery stopped;
  - nothing after a stage-1 incident.
- **N6. Freeze checks.**
  - `validate_human_check` ignores the `text` fields; the template's texts are correct today.
  - The AI flags in the README and template match design §15 and plan § The freeze: 17 candidates flagged, 43 would remain.
  - With an all-keep check the reserve is complete: 40 frames, 73–112.

## Test coverage gaps against plan § Testing

- **Tier-B world sizes:** the worlds are not 6 × 8 and 12 × 12; they use 3–4 layers, 4 heads and d 16.
- **Missing forced-stop worlds:** `BEHAVIOR_ABSENT`, `NOT_CONCENTRATED`, `NOT_REPLICATED` and `NONFINITE`, and the contract's NOOP, parallel-block, G2-floor and backward stops.
- **Refusals with no test:**
  - the 160M-D-in-ledger refusal;
  - uncommitted or modified files, non-ancestor commits and digest failures (the git fakes are constants);
  - S1/S2 manifest mismatches;
  - the preregistration mismatch and the changed-since-lock refusal;
  - the runner's freeze shortfall (exit 3).
- **Other missing tests:**
  - voiding by arm end to end in confirm;
  - G1 incidents;
  - the freeze's 61–112 rejection branches on a toy tokenizer;
  - tier-C guards on `grad_at_sites` and `run_patch`, and the refusal of every outcome function.
