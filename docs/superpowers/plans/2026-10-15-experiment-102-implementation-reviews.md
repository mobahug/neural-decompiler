# Experiment 102 implementation: the reviews

Companion file of `2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md`. Three independent AI reviews
(Claude agents, read-only, run in parallel on 2026-10-15) of the implementation at `208f59f` (tasks 3–11). They are AI
reviews, not human validation. Plan revision 5 (§ Changes) records how every BLOCKER and SHOULD, and most NOTEs, were
fixed. Two AI re-reviews of those fixes (2026-10-16) follow the three reviews; plan revision 6 records their fixes.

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

---

## The re-reviews of the fixes (2026-10-16)

| re-review | scope | verdict | source sha256 |
|---|---|---|---|
| A | re-review of reviews 1 and 2's fixes (`3e6b49e`) | FAIL (narrowly): one SHOULD partly fixed, four NOTEs | `1637e259941001e7a0528fbd039121c5f6ef113242f9a7d4dd810f957eaf823c` |
| B | re-review of review 3's fixes (`3e6b49e`) | FAIL (narrowly): two new SHOULDs, seven NOTEs | `5cabc32da8c8f2296df0ecf9e921df4258c4a4478bec07c4722c487d5e42dfb7` |

---

## Re-review A: re-review of reviews 1 and 2's fixes (`3e6b49e`) (verbatim)

# Re-review A of the `3e6b49e` fixes: implementation reviews 1 and 2

*An independent, read-only AI review (Claude), not human validation.* Branch `c004-exp102-design` at `3e6b49e`. Scope:
implementation review 1 (the MD-1 path) and review 2 (the battery, calibration and statistics).

**Verdict: FAIL (narrowly).** There is no BLOCKER.
- 22 findings were in scope. Twenty are fixed, and one (2 N7) was deliberately recorded instead of changed.
- One SHOULD, review 2's S4, is only **partly fixed**: the lock still deadlocks when a model's calibration record
  predates the fix (SHOULD A below).
- There are four NOTEs, mostly about tests that do not exercise their fix.

**What I ran.**
- **The permitted fake-world tests** (`-m "not pythia_smoke and not slow"`): 98 passed, 2 deselected.
- **`closure_check.py`:** the discovery digests computed in separate processes: under `__main__` (as the CLI runs
  `run.py`) with PYTHONHASHSEED 1 and 2, and as an imported module with seed 3.
- **`g2_short_swap.py`:** G2 on tier A's synthetic world.
- **`test_rereview_scenarios.py`:** eight tier-B replays of the original failure scenarios. All pass, which means every
  fix holds except S4's.

No model was loaded, no tier C or `pythia_smoke` test was run, and the repository is unchanged.

## Status of every finding

| finding | status | evidence |
|---|---|---|
| 1 S1: measurements not saved | FIXED | `_save` after every round, with the file's sha256 in both records (run.py:755–759, 775–852, 1081–1086). `_md1_analysis` is a function of the saved file and the weights (887–939). Tier B re-derives the discovery from the file (tests/test_experiment_102_runner.py:299–305). See NOTE B. |
| 1 S2a: no defect path after a pass | FIXED | No refusal after a pass. A defect re-run needs a committed scientific change and the same version and thresholds (run.py:1126–1140), and is refused once discover has started (1121, 1225–1229). Test :680. |
| 1 S2b: uncommitted code | FIXED | `require_committed_code` (run.py:490–495; `git status --porcelain --untracked-files=all`) runs before `retrodict` (1118). Test :331 (a dirty run.py; checked at discover). |
| 1 S3: discovery pin incomplete | FIXED | `rt.discovery_closure` (read_transfer.py:1816–1869) from the roots at run.py:1037–1046: 66 digests. They include `ReadSpace`, `pair_geometry`, `g1_space`, `principal_cosine`, `space_to_json`, `run_arm`, `arm_edit`, `arm_capture_sites`, `g2_values_102`, `definition_of`, `ARM_TABLE` and `TOLERANCES_70M`. The digests are identical across processes and under `__main__` versus import, and no reached constant has an address- or hash-order-dependent repr. See NOTE C. |
| 1 N4: Gram–Schmidt order | FIXED | run.py:963, 927, 1032 (`ranking`); read_discovery.py:385–392 compares sets. In the k = 2 world the ranking `[L01.H02, L01.H00]` becomes read set `[L01.H00, L01.H02]`. `_reads` and `g1_space` consume that order consistently. |
| 1 N5: attempt history | FIXED | run.py:1204; `retrodiction-a<n>.json` (1176, 1191). |
| 1 N6: naive heads dropped | FIXED | run.py:2280–2297. Scratch, 70M: ATTN is `in_T`, TOP is `same_as` DLA, and DLA has `edit_length` and `rho_at_read`. The markers follow `arm_schedule`'s de-duplication order. |
| 1 N7: forced-stop worlds | FIXED | Tests :741 (three stops) and :440. |
| 1 N8: injectables at the real root | FIXED | run.py:428–443; test :651. |
| 2 S1: PT dropped READ | FIXED | READ gets ρ = 1 and λ = 0 (run.py:2048–2050); `RHO_SLACK` (read_transfer.py:1356–1376). Scratch: 160M's SUF-READ is informative and counted in PT. See NOTE D. |
| 2 S2: voids became NONFINITE | FIXED | run.py:1394–1413, 1400–1404, 1729–1730. Scratch: a DX-FP without a root stays calibrated with no trigger; a landing failure on NEC-PC1 gives a clearable `GATE_G2`; a void NEC-READ voids HEAD-NEC with a G2 failure and no KeyError. |
| 2 S3: short swaps failed G2 | FIXED | read_transfer.py:860–867; both call sites pass `s` (run.py:1073, 1428). Scratch: a swap of length 1.5e-5 fails `208f59f`'s measure (2.3e-4) and now passes (5e-7). See NOTE A. |
| 2 S4: lock deadlock | **PARTLY FIXED** | Every non-terminal model is re-run (run.py:1560–1563; test :480). See SHOULD A. |
| 2 S5: stratum arms' class | FIXED | read_transfer.py:603–605; the lock compares classes (run.py:1892). Tests rt:905 and runner :697. |
| 2 S6: PC on the specificity verdict | FIXED | read_transfer.py:1714–1717; test rt:905. |
| 2 S7: reported outputs | FIXED | ρ and λ at `L*` for every run (run.py:1442–1449); `x_read` saved (1732–1734); D's discrepancies (1755–1759). The naive heads, UP's ρ, the secondary PS, H against BREAD, the WORST medians and per-cue weak status are at 2256–2327. See NOTEs A and D. |
| 2 N1: loose parallel check | FIXED | The perpendicular component over `max(‖e‖, s)` (101's sine). `G2_unit` (read_transfer.py:251) is still unused. |
| 2 N2: no G1 at run time | FIXED | `_g1_directions` (run.py:1620–1646) runs before the arms (1711). |
| 2 N3: Mahalanobis covariance | FIXED, recorded | The four cues' pooled within-cue covariance plus tr/d. It applies to read-site edits only and is `None` at zero variance (run.py:1712–1719, 1437, 1752). |
| 2 N4: NaN handling | FIXED | `nan_min` (read_transfer.py:1508–1527; run.py:2262, 2301); undefined edits are now G2 failures. A NaN reaches `ri.median` only in a stopped record's descriptive report. |
| 2 N5: PC on C's precondition | FIXED | read_transfer.py:1723. |
| 2 N6: rows; stopped label | FIXED | run.py:1461 and 2365–2366. |
| 2 N7: later families tier A only | NOT CHANGED (recorded in plan revision 5) | — |

**Regressions checked; none found.**
- **The `_md1` split.** `_md1`, `_md1_tables` and `_md1_analysis` follow design §4 step by step: c̄, the shifts, the
  behavior gate, the profile, attention, singletons and joints; then `decide`, the map, DLA, attribution and the read.
- **PS's ρ and λ.** PS's realized ρ is the old G2 ρ (same slice, same base). The realized λ differs from ⟨u, û_off⟩ only
  by float32 landing error (about 1e-7).
- **Other changes.** `retrodiction_passes` compares sorted tuples, and `interpolate`'s slack changes only values
  within 1e-9 beyond either end.

## New findings

### SHOULD A: the fix path still deadlocks at the lock

- **Where:** run.py:1880–1881 applies `require_unchanged_since` to every model's latest record, terminal stops included.
  run.py:1555–1563 lets `--model` narrow a fix re-run.
- **Clause:** plan § Phases, `calibrate`:
  - every non-terminal model re-runs at the fix's commit, because otherwise "the lock could never bind both";
  - "the lock binds only the surviving model";
  - terminal stops "are never cleared".
- **Scenario (both reproduced in `test_rereview_scenarios.py`):**
  - **(a) A terminal stop beside a fixed one.** In tier B's "last" world, 160M stops with OVERSHOOT (terminal) and 70M
    with `GATE_G3` (sabotaged weights). A reviewed fix is committed, and `calibrate --fix-review` re-runs 70M only. The
    lock then refuses: "scientific paths changed since calibration-p160.json's commit". No phase can refresh the
    terminal record.
  - **(b) A fix narrowed by `--model`.** A 160M gate stop is fixed with `--model p160`. The lock refuses on 70M's
    pre-fix record. After that, `calibrate --fix-review` refuses ("there is none"), and plain `calibrate` refuses too.
- **Fix:**
  - Bind stopped records by their committed digest only, and keep `require_unchanged_since` for the surviving records.
  - Refuse a `--model` filter on the fix path that omits a non-terminal model.
  - Add both scenarios as tier-B worlds.

### NOTE A: some tests do not test their fix

- **The short-swap test** (`test_g2_judges_a_short_swap_on_the_reads_scale`, test_read_transfer.py:926) does not build
  a short swap.
  - It scales the WS covector by 1e-6, but the swap −(⟨Δx, c⟩/‖c‖²)·c does not depend on the covector's scale.
  - The edit therefore stays at length 1.84 (5.7 s), both scales coincide, and the assertions hold for any edit that
    lands.
  - A short swap needs Δx nearly orthogonal to `c` (see `g2_short_swap.py`).
- **No tier-B test replays S2's voids.** The voiding test at :697 uses G3 failures, not voids.
- **No assertion covers:**
  - the canonical order against `ranking`;
  - S7's new outputs;
  - READ's ρ = 1 in `_pt_table`.

### NOTE B: G0's in-run check is a self-consistency check

`_md1` and `_read_check` run the same code twice on bit-identical data: once in memory, once reloaded from the file.
That catches only an incomplete save or nondeterminism.
- The independent re-derivation that design G0 implies for the integrity review has no entry point in `run.py`. The
  tier-B test shows the call.
- The files are git-ignored; the records bind them by sha256.
- **Fix:** add a verify step that reloads each file in a fresh process and calls `_md1_analysis`.

### NOTE C: the closure's roots miss a few functions

The roots do not include `nouns_for` (it sets the scorable nouns that c̄ averages over), `Inputs.d_prompts`, `retrodict`
or `discover`.
- **Consequence:** a calibration fix that changes the scorable set in `nouns_for` passes the digest check.
- **Fix:** add these four to `discovery_roots`.

### NOTE D: smaller departures

- **`ps_secondary`** (run.py:2318–2320) is not PS's statistic. A missing SUF side counts as agreement, and its medians
  drop non-evaluable frames instead of entering them at ±∞.
- **PT's `informative`** still requires a finite prediction. Review 2's S1 suggested deciding it from τ alone; that was
  not adopted.
- **Departures recorded only in the change table.** Three changes depart from the design as worded:
  - G2's `max(‖e‖, s)` scale (design §9);
  - PS's realized λ (design §8.3);
  - the read-site-only Mahalanobis length (design §7).

  Plan revision 5 lists them in its change table, but not in § Deviations from the design.

---

## Re-review B: re-review of review 3's fixes (`3e6b49e`) (verbatim)

# Experiment 102: re-review of the review-3 fixes (`3e6b49e`)

**This is an AI review (Claude), read-only. It is not human validation.** Scope: phase control, integrity and isolation (review 3: B1, S1–S9, N1–N6, its test list) on `c004-exp102-design` at `3e6b49e`.

**Verdict: FAIL.** B1 and eight of nine SHOULDs are fixed. S2 is only partly fixed: the calibrate fix path still deadlocks in two reachable cases (two new SHOULDs, each a small fix). No new BLOCKER. No path runs a C or reserve prompt before `stage1`, or a 160M number-agreement prompt before `discover`.

**Ran:** `validate` (exit 0, tree unchanged); the three fake-world files with `-m "not pythia_smoke and not slow"` (87 passed, 2 deselected); scratch scripts here, no model loaded, conftest 160M guard installed: `check_runtime_prod.py` (production runtime/versions check against 020), `closure_digests.py` (closure under two hash seeds), `scenarios.py` cases a–j on the tier-B worlds with the commit-aware git fake (output in `scenarios-out*.txt`).

## Review 3's findings

| finding | status | evidence |
|---|---|---|
| B1 stratum arms as verdict arms | FIXED | `read_transfer.py:603-605` (`cls="secondary"`, family `stratum`); tier A `test_the_implementation_reviews_fixes_in_rt`; tier B `test_voiding_is_per_arm_by_class_end_to_end` (G3 on `NEC-READ@three` voids that arm alone) |
| S1 voids → NONFINITE; HEAD KeyError | FIXED | `run.py:1400-1419` (missing dependency, failed landing → void + G2; DX-FP without a root → void, no gate), `:1729` (voids out of the trigger). Scenario i: DX-FP rootless → both `calibrated`, no trigger. Scenario j: landing failures on `NEC-PC1`, `NEC-READ` → clearable `GATE_G2`, `HEAD-NEC` void, no KeyError; confirm completes both models, voids by class |
| S2 lock refuses after a fix | PARTLY FIXED | tested case passes with the commit-aware fake; incidents take the fix path; two deadlocks remain (NEW-1, NEW-2) |
| S3 one-shot rules only in the state | FIXED | `run.py:71-72, 476-488`; product refusals `:1225, :1994, :2073`; `retrodiction-a<n>.json`; `attempts` in the MD-1 record; `test_a_missing_state_never_restarts_a_phase_and_c_is_never_replaced` |
| S4 no saved measurements | FIXED | `run.py:755-852` (saved every round, G0 from the file), read check `:1081-1086`; end-to-end test recomputes from the file |
| S5 `DISCOVERY_PATH` incomplete | FIXED (NOTE e) | `rt.discovery_closure` (`read_transfer.py:1816-1869`): 66 digests hold every name S5 listed and `TOLERANCES_70M`, identical under `PYTHONHASHSEED` 1 and 2; other modules blob-pinned |
| S6 knobs at the real root | FIXED (NOTE c) | `run.py:428-443`; `test_the_real_root_refuses_every_test_knob` |
| S7 report incidents; lock | FIXED (NOTE a) | all phases' incidents rendered, block kept (`run.py:2345-2347`); `_check_lock` + `require_unchanged_since` (`:2350-2353`); `test_a_report_incident_is_kept_and_rendered` |
| S8 C replaceable | FIXED | `freeze` refuses after any later phase or durable file (`run.py:670-674`); `confirmation_sha256` in state and every record; cross-digests (`:501-514`); S3's test |
| S9 defect after a pass | FIXED | `run.py:1121-1140`; `test_a_defect_found_after_a_passing_retrodiction_reruns_it_before_discover`; scenario h: a failing defect re-run removes the candidate record, discover refuses |
| N1 integrity refusals | FIXED (NOTE g) | `_phase_failure` (`run.py:1975-1982`), barrier incidents (`:2086-2093`), calibrate G1 (`:1620-1646`); `test_a_g1_failure_before_stage_1s_ledger_is_an_incident` |
| N2 environment | FIXED as recorded (NOTE f) | `require_committed_code` freeze…confirm; `check_runtime` passes on the real inputs; `HF_HUB_OFFLINE` unchecked; launchers deferred (recorded) |
| N3 contract | part 1 FIXED, part 2 NOT CHANGED | head NOOP and head clamp with a residual edit at every layer (`read_transfer.py:1988-1995`); `run_tokens` still allows the caller's prompts (the runner pre-checks them against C, reserve, 160M D) |
| N4 160M guard | NOT CHANGED, mitigated | boot test now `slow` and asserts the guard is installed before calling; static guard still four files; the contract variable still disables it session-wide |
| N5 report gaps | PARTLY FIXED | 70M stop label renders when 160M survives; both-stopped verdict renders (scenario e); nothing after a stage-1 incident (scenario c) |
| N6 freeze checks | FIXED | `text` checked when present; `test_the_human_check_texts_must_be_the_candidates` |
| test coverage gaps | PARTLY FIXED | last section |

## New findings

**NEW-1 (SHOULD): the fix path cannot calibrate a model that has no record.**
- **Where:** `run.py:1557-1559, 1583-1584`. A record-less model keeps kind `first`, bound by `require_unchanged_since(discovery)`, which the committed fix itself breaks.
- **Clause:** plan § Phases (`calibrate`): the fix re-run "calibrates every battery model that is not terminally stopped at the fix's commit"; for incidents, "on the fix path, every model that is not terminal".
- **Confirmed (scenario a):** a code-caused incident in 70M's arms (160M never runs; the phase returns) → fix committed → `calibrate --fix-review` refuses ("scientific paths changed since discovery-160m.json's commit"). `--model p70` then fixes 70M, after which 160M is refused as `first` and as `fix` ("there is none"), and `lock` refuses permanently ("p160 has no calibration record"). A first run with `--model p70` ending in a gate stop deadlocks the same way. Only calibrating 160M before committing the fix escapes it.
- **Fix:** under `--fix-review`, give a record-less model kind `fix`; add an incident-fix world to tier B.

**NEW-2 (SHOULD): the lock binds terminally stopped records.**
- **Where:** `run.py:1880-1881` applies `require_unchanged_since` to every latest record, stopped ones included.
- **Clause:** plan § Phases (`calibrate`): "The lock binds only the surviving model"; overshoot and non-finite stops never re-run.
- **Confirmed (scenario b):** 160M terminal (`OVERSHOOT`, simulated), 70M `GATE_G3` → the reviewed fix correctly re-runs 70M alone → `lock` refuses permanently: "scientific paths changed since calibration-p160.json's commit".
- **Fix:** bind only surviving records by `require_unchanged_since`; bind each stopped record by its file sha256 (the lock keeps only its `stop` today); align the plan's binding table.

**NOTEs**
- **a.** Report gaps remain (`run.py:2354-2364`), against plan revision 5's "stops and verdicts rendered on every path": nothing renders after a stage-1 incident (scenario c) or an uncleared calibrate incident; after a barrier incident on a lock-bound file the report's own `_check_lock` refuses (scenario d).
- **b.** A hard kill (SIGKILL, power loss) after a ledger leaves a `running` block and no incident (pre-existing, by code). After `discover`, it refuses (runs once) and `calibrate` refuses (no discovery record), so even the 70M-only path is blocked; stage 1 and confirm likewise. Fix: at phase start, record a `running` block with ledgers as an incident (for `discover`, write its incident record).
- **c.** The real-root guard compares the configuration by value (`run.py:437`), `production` by identity (`:447`): `Runner(config=dataclasses.replace(PRODUCTION))` is accepted at the real root with `production == False` (scenario f), skipping the 70M-spent and `w_c` checks. Compare with `is`.
- **d.** `_git_uncommitted` (`run.py:251-253`) keeps only a rename's destination and reads quoted paths literally: a staged `git mv` out of `src/`, or a `src/` path with a space, is not scientific (scenario g). Parse `--porcelain -z`, both sides.
- **e.** The closure roots omit `Runner.nouns_for` (`run.py:608-610, 1037-1043`), which sets the scored nouns behind every MD-1 contrast and DLA; a calibration fix to it passes the discovery-path check. Add it and `Inputs.d_prompts` as roots.
- **f.** `freeze` and `lock` skip `check_runtime`, though plan § Phases requires the versions check from freeze to confirm; the lock runs no G1 on the weights its phase-table row lists.
- **g.** At confirm, `check_confirmation` (`run.py:2072`) runs before the barrier's `try`, and `_check_lock` raises `PhaseError` for an uncommitted preregistration even with `error=IncidentError` (`:1949-1950`): these barrier failures are refusals, not incidents.

## Plan § Testing (revision 5): still without a test
- **Forced stops:** calibration `NONFINITE`, `GATE_G2`, `GATE_G5`, `GATE_GG`; the 70M retrodiction's individual stop labels; contract `NOOP_NOT_BITWISE`, `HEAD_NOOP_NOT_BITWISE`, `CLAMP_DID_NOT_LAND`.
- **The fix path** for an incident, and beside a terminal stop (NEW-1, NEW-2).
- **Refusals:** modified or uncommitted committed files (`tracked`/`clean` fakes are constants); content-digest failure (asserted only as some `PhaseError`); S1/S2 manifest mismatch; preregistration mismatch; changed since the lock (stage1, confirm, report); runtime or version mismatch (no tier-B reference); product-file refusals with an intact state.
- **G1 incidents** in calibrate (`_g1_directions`) and confirm; only stage 1 is tested.
- **Tier B:** 6 × 8 and 12 × 12 worlds at d 48 (recorded as not changed); naive heads coinciding with `T` or each other (tier A schedule only).
- **Tier A:** the freeze's 61–112 rejection branches on a toy tokenizer (only the tier-C real tokenizer).
- **Tier C:** guards on `grad_at_sites`, `run_patch` and every outcome function (only `Executor.arm` and `run_tokens`).

---

## The final re-check of revision 6's fixes (`6f5e40c`, 2026-10-16): FAIL (narrowly), two SHOULDs, four NOTEs; source sha256 `2cda6895a1eca6d7c54b26999596ba8b3d1378e1019e5c76cf6570bfd83bee88` (verbatim)

# Experiment 102: re-check of the `6f5e40c` fixes

*This is an AI review (Claude), read-only. It is not human validation.* Branch `c004-exp102-design`, HEAD `6f5e40c`.

**Verdict: FAIL (narrowly).** There is no BLOCKER. Every finding of the two re-reviews is fixed, or recorded as not
changed. Two SHOULDs remain:
- **SHOULD-1, a regression from `6f5e40c`:** the discovery closure now pins the whole runner class.
- **SHOULD-2, a residual fix-path gap:** an incident in the first model of a fix run leaves the other model's record from
  before the fix.

**What I ran:** `validate` (exit 0); the three fake-world test files (96 passed, 2 deselected); and, in this folder,
`test_recheck_scenarios.py` (15 tier-B scenarios, each reproducing as stated below) and the `closure_*.py` scripts.
Only the fakes were loaded, and the tree is unchanged.

## Status of every finding

| finding | status | evidence |
|---|---|---|
| A SHOULD (a) / B NEW-2: a terminal stop beside a fixed model | FIXED (over-broad, see SHOULD-2) | run.py:1988–1990, 2026–2027, 2066–2068; test :820 |
| A SHOULD (b): `--model` narrows a fix | FIXED | run.py:1664–1667; test :840; scenario `test_A_b` |
| B NEW-1: the fix path cannot calibrate a model without a record | FIXED | run.py:1657–1659; test :840; scenario `test_B_new1` (first run `--model p70`, then a fix for both; the lock passes) |
| A NOTE A: tests that did not test their fix | FIXED | test_read_transfer.py:926 (a genuinely short swap); runner tests :889 and :910 |
| A NOTE B: G0's in-run check is self-consistency | FIXED (see NOTE-2) | `verify`, run.py:2464–2501; test :874 |
| A NOTE C / B NOTE e: closure roots | FIXED, but caused SHOULD-1 | run.py:1134–1135 |
| A NOTE D: PS's secondary statistic, PT, deviations | FIXED | run.py:2440–2446; read_transfer.py:1480; run.py:2181; plan § Deviations |
| B NOTE a: report gaps | FIXED | run.py:2517–2548; test :924 |
| B NOTE b: a hard kill leaves no incident | PARTLY FIXED (see NOTE-1) | run.py:632–664; test :857 |
| B NOTE c: an equal copy of PRODUCTION | FIXED | run.py:476; test :815 |
| B NOTE d: `-z` parsing | FIXED | run.py:252–267; a scratch git repository (a staged rename out of `src/`, a one-letter origin, a space, non-ASCII, an untracked file) |
| B NOTE f: the runtime check in freeze and lock; G1 in the lock | FIXED | run.py:759, 2001–2006 |
| B NOTE g: barrier digest failures were refusals | FIXED | run.py:2209. An uncommitted preregistration is still a refusal (2069–2070; N7), which revision 6's wording allows |

## New findings

### SHOULD-1 (regression): the closure pins the entire `Runner` class, and the checkout's path

- **Where:**
  - run.py:1134–1135 makes `retrodict` and `discover` roots. Both call `discovery_digests`, whose source names `Runner`
    (:1138).
  - read_transfer.py:1851–1855 therefore queues `run.Runner`. Its digest is the whole class source (:1808), and the
    closure walks every `self.X` in it.
- **Clause:** plan § Global constraints pins "rt's and run.py's measurement and round functions". Plan § Phases says a
  reviewed calibration fix "may not change the discovery path".
- **Evidence:**
  - The closure grows from 66 digests to 298.
  - An edit inside `Runner._arm_runs` alone changes `run.Runner` and `run.Runner._arm_runs` (none under `3e6b49e`'s
    roots), so `calibrate --fix-review` refuses (run.py:1681–1682).
  - Only 5 of `rt`'s 113 functions and classes stay outside, and 24 other modules are blob-frozen. After `discover`, O8's
    fix path is dead code. Tier B misses this because its fake git changes no source.
  - `run.ROOT` and `rt._FROZEN_MODULES` have reprs that hold the checkout's path, so moving the checkout between
    `retrodict` and `discover` makes `discover` refuse (:1316). The digests are hash-seed stable.
- **Fix:**
  - Keep `runner_class`, `discovery_roots` and `discovery_digests` out of the walk, or replace the two roots with the
    helpers they call.
  - Keep path-valued constants out of the closure.
  - Add a tier-A test that edits a copy's calibration-only method and expects identical digests.
- **When:** before the retrodiction. Its MD-1 record stores these digests. After it, only a defect re-run can repair
  them; after `discover`, nothing can.

### SHOULD-2: an incident in a fix run's first model strands the other model's pre-fix record

- **Where:**
  - run.py:1662–1663: 101's rule re-runs only the model with the incident.
  - :1696 and :1714: 70M runs first, and its incident ends the phase.
  - :1988–1990: every stopped record is bound by its digest, clearable stops included.
- **Clause:**
  - O8 exists because otherwise "the lock could never bind both".
  - The binding table binds "a terminally stopped one by its digest alone".
- **Scenarios:**
  - **N1a:** 70M has a gate stop and 160M is calibrated. A fix is committed, and the fix run's 70M is interrupted.
    Under 101's rule 70M re-runs alone. The `lock` then refuses for good ("scientific paths changed since
    calibration-p160.json"), and `--fix-review` reports "there is none".
  - **N1b:** as N1a, with 160M as the clearable stop. The `lock` binds 160M's pre-fix `GATE_G3` record, and the verdict
    is `CALIBRATION_STOPPED_160M_GATE_G3`, although a committed review attributed that stop to a code defect.
  - **N1c:** the same binding happens after a mere refusal in 160M's fix run. `3e6b49e` refused this case.
- **Fix:**
  - After an incident in a fix run, re-run every non-terminal model whose record predates a scientific change.
  - Bind a clearable stop by `require_unchanged_since` as well as by its digest.
  - Recover interrupted runs in `lock`.
  - Add N1a–c as tier-B worlds.

### NOTE-1: the interrupted-run recovery is weaker than the in-process path

- **Clause:** plan § Phases, "Interrupted runs".
- **The recovered discovery record** (run.py:660–664) carries HEAD at recovery time as its `protocol_commit` and omits
  `md1_record_sha256`, `contract_sha256` and `discovery_path`.
  - **Scenario N2:** a discovery is killed, then a scientific change is committed. A `contract` call writes the record,
    and 70M then calibrates on the changed code. The in-process incident record refuses this.
- **No ledger check:**
  - **Scenario N3:** a kill before the first ledger spends the 160M discovery as `NOT_INTERPRETABLE` with no ledgers.
    In process, the same failure is a refusal.
  - In the retrodiction, such a kill forces a code change before any re-run.
- **Mark cleared before the record is written** (:1361–1364, :1286–1303). A kill in between leaves `discover` and
  `calibrate` both refusing (scenario N6). This window existed before `6f5e40c`.
- **Fix:**
  - Take the commit and the cross-digests from the running mark.
  - Recover a run as an incident only when its ledger exists.
  - Write the record before clearing the mark.

### NOTE-2: `verify` and `no_forward`

- **`verify` needs a committed record** (run.py:2470), but the README and the plan put the integrity review before the
  user's commit (scenario N4). It also checks neither for committed code nor the record's `discovery_path`.
- **`no_forward` has a gap** (393–422). It refuses `run_with_hooks` and the `rt` and `pm` entry points, but not
  `model(...)` or `forward` (scenario N5).
- **Fix:** allow an uncommitted record with its digest checked, and patch the instance's `forward` too.

### NOTE-3: an interrupted retrodiction can re-run only as a defect fix

- **Where and clause:** run.py:1227–1233; design §4.4.
- **Scenario:** after a Ctrl-C, an out-of-memory error or a kill, the retrodiction can re-run only under
  `--defect-review` with a committed scientific change.
- **Fix:** 70M's D is already spent, so 101's rule (a new commit, nothing scientific changed) would expose nothing. The
  user should decide this before authorization 1.

### NOTE-4: test gaps that revision 6 does not record

Plan § Testing: the 70M retrodiction's stop labels and an S1 or S2 manifest mismatch still have no test. Revision 6
does not list them among the tests it leaves unchanged.

## Judgment for a first authorized contract and retrodiction

- **Contract:** no BLOCKER or SHOULD. It re-runs under authorization 0 after any fix.
- **Retrodiction:** no BLOCKER, but both SHOULDs (ideally NOTE-1 and NOTE-3 too) should be fixed before it:
  - its commit freezes `src/` and `run.py` (and the closure in its record);
  - after that, only a defect re-run before `discover` can repair them;
  - after `discover`, nothing can, because SHOULD-1 also blocks the calibration fix path.

## The re-check of revision 7's fixes (`7984872`, 2026-10-16): FAIL (narrowly), one SHOULD, four NOTEs; source sha256 `5124b8bd8aae37419f188c4806cec2e633d3c2451e3823ecc78a0bdbab49510b` (verbatim)

# Experiment 102: re-check of the `7984872` fixes

*This is an AI review (Claude), read-only. It is not human validation.* Branch `c004-exp102-design`, HEAD `7984872`
(`798487259ef7d0766b0939d818faf3d78e3a24c9`).

**Verdict: FAIL (narrowly).** There is no BLOCKER, and both SHOULDs of the `6f5e40c` re-check are fixed. One SHOULD
remains (SHOULD-A), the unfixed part of NOTE-1: revision 7's interrupted-run rule is not enforced on three paths, and
the new restore step trusts partly written records. Both failure windows are narrow, but either one can strand the
pipeline. There are also four NOTEs.

**What I ran** (fakes only; a scratch conftest refuses `TransformerBridge.boot_transformers`):
- `run.py validate`: exit 0. The three fake-world test files: 116 passed, none deselected.
- In this folder: `closure_digests.py`, `closure_main.py` and `pinnable_scan.py` (the digests of HEAD, of `3e6b49e` and
  `6f5e40c` via `git archive`, and of HEAD copied to two other paths); `edit_scenarios.py` (17 single edits to a copy of
  `run.py`); `test_recheck4.py` (22 tier-B scenarios on the repository's worlds, all passing, so each claim below
  reproduces; a "kill" is a `BaseException` that no handler records).
- The tree is unchanged: `git status` is clean, and `outputs/experiment-102` does not exist.

## Status of every finding of the `6f5e40c` re-check

| finding | status | evidence |
|---|---|---|
| SHOULD-1: the closure pinned the whole runner and the checkout's path | FIXED (residual: NOTE-A) | run.py:1194–1201; read_transfer.py:1816–1881 (`_pinnable` :1819, runner class :1838, shallow :1847, opaque :1858). 70 digests, without `run.Runner`, `run.ROOT` or `rt._FROZEN_MODULES`. All 66 of `3e6b49e` stay (`TOLERANCES_70M` and `ARM_TABLE` included). Identical under `PYTHONHASHSEED` 0, 1, 2 and 31337, under `__main__`, and at two other checkout paths. The path filter drops only `ROOT`, `_REPOSITORY` and `_FROZEN_MODULES`. Calibration-only and lock-only edits leave every digest unchanged. Edits to `_md1_analysis`, `Executor`, `round0_sites`, `Inputs.d_prompts`, `PRODUCTION` or `retrodict` change them. |
| SHOULD-2: an incident inside a fix run stranded a pre-fix record | FIXED | run.py:1718–1720, 1742–1749, 1764–1766, 1798–1799, 2061–2067. See the scenarios below the table. |
| NOTE-1: recovery weaker than the in-process path | PARTLY FIXED | (i) The record's base travels in the mark: FIXED (:1407–1411, :715–721). N2: the recovered record carries the run's own commit and cross-digests, and `calibrate` then refuses after a scientific change. (ii) No ledger means the run is withdrawn: FIXED (:646–654, :695–700). N3 passes for `discover` and for a retrodiction, which re-runs as attempt 1 with no review. (iii) The record is written before the mark is cleared: fixed for retrodict, for discover's result and stop (N6, with a real kill), for calibrate and for stage 1. Not fixed elsewhere: SHOULD-A. |
| NOTE-2: `verify` and `no_forward` | FIXED | `verify` (:2547–2555) reads the candidate record with its digest checked, on committed code whose discovery-path digests equal the record's. No phase reads `phases.verify`, so the relaxation skips no user commit. G0 is still a fresh-process re-derivation from the digest-checked file and the weights. `no_forward` (:409–426): see the note below the table. |
| NOTE-3: an interrupted retrodiction | RECORDED | Plan § Questions, item 5; run.py:1282–1296 unchanged. |
| NOTE-4: test gaps | FIXED | tests/test_experiment_102_runner.py:1081 covers a 70M stop label, and :1091 an S1 mismatch. An S2 mismatch is still untested; it takes the same code path in `confirm`. |

**SHOULD-2 scenarios**, each ending in a lock that binds only records written after the fix:
- **N1a, with a real kill:** `lock` recovers it as an incident and refuses the pending fix; plain `calibrate` refuses;
  the continuation re-runs both models; the lock binds r3 and r2.
- **N1b:** the pending fix blocks the lock. With `fix_pending` deleted by hand and 70M re-run under 101's rule, the lock
  still refuses 160M's clearable stop from before the fix.
- **N1c** (a snapshot refusal in 160M's fix run), and a kill between `fix_pending` and the first mark.

I found no deadlock: a continuation is always possible. By reading the code: if every covered model ends terminally,
the lock refuses either way, and the report (which ignores `fix_pending`) renders.

**`no_forward` on the model the project loads:** `TransformerBridge` (TransformerLens 3.9.0) defines `forward` and
`run_with_hooks` as plain methods and inherits `__call__` from `nn.Module` (`_call_impl` calls `self.forward`). The guard
therefore refuses `model(...)`, `run_with_cache` and `generate`. It does not refuse `original_model(...)`, `hf_generate`
or calls to the bridge's components, but nothing under the guard calls them (checked with grep).

## New findings

### SHOULD-A: the interrupted-run rule is not crash-safe

- **Where:**
  - `record_incident` clears the mark and writes the state (run.py:623–630). Discover's incident path writes its record
    only after that, in the in-process path (:1420, then :1422) and in the recovery (:714, then :720).
  - `contract` (:881–890) and `confirm` (:2321–2323) also clear the mark before writing their records.
  - `write_file` (:723–730) uses `path.write_text`: the write is neither atomic nor fsynced.
  - `_restored` (:656–684) parses the record left by the killed run. For stage 1 it only checks that the file exists.
- **Clause:** plan § Phases, "Interrupted runs" (revision 7): "writes its record, and only then clears the mark … with
  its record written it is restored from the record … so the 70M-only path stays open".
- **Scenario (a), a second Ctrl-C:** a KeyboardInterrupt in round 1 (after a ledger), then a second one while the handler
  writes `discovery-160m.json`.
  - The state says `incident`, with no mark and no record.
  - `discover` refuses (it runs once). `calibrate` and `lock` refuse because the record is not committed. `contract` and
    `retrodict` refuse because discover has started.
  - No command writes the record, so O3's 70M-only path is stranded.
  - The recovery of a killed discovery has the same window.
  - The contract and confirm windows are recoverable: the contract re-runs as attempt 2, and the report renders
    without `confirm-result.json`.
- **Scenario (b), a kill during a record write, which leaves the file truncated:**
  - **`retrodiction-a1.json`:** `contract`, `retrodict`, `retrodict --defect-review` and `discover` all raise
    `JSONDecodeError` inside `_recover_interrupted`. `main` does not catch that error. This is a deadlock at
    authorization 1.
  - **The discovery record:** `contract`, `retrodict`, `discover`, `calibrate`, `lock` and `report` (:2622) fail the
    same way.
  - **A calibration record:** `calibrate`, `lock`, `contract`, `retrodict` and `discover` fail the same way.
  - **The stage-1 table:** it is restored as `complete`, and `confirm` then crashes.
  - This is a regression for the attempt file, the calibration record and the stage-1 table. At `6f5e40c`, nothing
    read the attempt file during recovery, and the other two kills became incidents. A truncated discovery record
    already crashed `calibrate` at `6f5e40c`.
- **Fix:**
  - Write every record atomically and durably: a temporary file, fsync, `os.replace`, then a directory fsync, as
    `rr.write_state_atomic` does.
  - Write discover's incident record and incident file before the state that clears the mark, or keep `base` in the
    discover block and re-create a missing incident record whenever the status is `incident`.
  - Have `contract` and `confirm` write their records before `_end`.
  - In `_restored`, verify the content digest (and, for a pass, `md1-record.json`'s attempt), and otherwise treat the
    run as an incident.

### NOTE-A: shallow `retrodict`/`discover` unpinned the model loader and the inputs loader

- **Where:**
  - Shallow phases (run.py:1196) and the roots (:1185–1192).
  - Now unpinned: `Runner.load` (:736–745), `Runner.inputs` (:519–525) and `load_production_inputs` (:160–221). The last
    supplies the noun list (:220) that `nouns_for` scores, and D's frames and labels.
- **Clause:**
  - § Global constraints: "run.py's measurement and round functions".
  - § Phases: a fix "may not change the discovery path".
- **Evidence:**
  - All 70 digests stay unchanged when a noun is dropped in `load_production_inputs`, when `model.eval()` or
    `seed_runtime` is deleted from `load`, or when `inputs`' D-order check is removed. No record binds the noun set.
  - Walking the two phases would reach 61 more names, these among them. `6f5e40c` pinned them (through the whole
    runner); `3e6b49e` did not.
  - Retrodiction to discovery is safe: `discover` refuses any scientific change. The gap is the calibration fix path,
    which could score a contrast other than the discovery's; a later `verify` would report G0, not pass silently.
- **Fix:**
  - Add the three as roots, or bind a digest of the production `Inputs` (D's frames, labels and nouns) in the MD-1
    record.
  - Do it before authorization 1: the MD-1 record stores the digest set.

### NOTE-B: a pending fix's continuation is weaker than both re-run rules

- **Where:** run.py:1742–1749. The fix checks run only when nothing is pending.
- **Clause:**
  - Incidents follow 101's rule (a new commit, no scientific change) or the fix path (a committed code fix after a
    review).
  - "calibrate runs only as another reviewed fix run".
- **Evidence:** after an in-process incident inside a fix run, the continuation re-runs at the incident's own commit,
  and also at a later commit with further, unreviewed `run.py` changes. Any committed file serves as "the review".
- **Fix:** require 101's rule against `fix_pending["commit"]`, or a new scientific change with a review other than
  `fix_pending["review"]`.

### NOTE-C: a restored retrodiction can differ from the in-process outcome

- **Where:** run.py:1347–1364 (the MD-1 record or its removal, then the attempt file, then the state), :665–672 and
  :706–710.
- **Evidence:**
  1. A failed attempt killed after the candidate's removal and before its attempt file becomes an incident. The one
     revision, which needs a recorded `RETRODICTION_FAILED`, is then refused.
  2. A pass killed between `md1-record.json` and the attempt file becomes an incident beside a stale candidate.
     `discover` refuses, and only a defect re-run remains.
  3. An in-process incident killed after its attempt file is restored as `failed`, with no incident entry, and the
     report omits it.
- **Fix:**
  - Write the attempt file before removing the candidate.
  - Restore an `incident` attempt through `record_incident`.
  - Restore a pass only beside a matching `md1-record.json`.

### NOTE-D: `verify` checks only the record's MD-1 section

- **Where:** run.py:2551–2558 and :2583; `calibrate` takes its battery from the record's top-level status (:1716).
- **Evidence:**
  - A discovery record whose `status` is flipped to `stop`, with its digest recomputed, still verifies. `calibrate`
    then silently drops 160M.
  - The state entry stores no digest of the file that was verified.
- **Fix:**
  - Check `status` and `stop` against the section's `found` and `stop`.
  - Record the verified file's sha256.

## Judgment for authorization 0 (contract) and authorization 1 (retrodiction)

- **Contract:** ready. No BLOCKER. SHOULD-A's contract window costs only a re-run under authorization 0 (verified).
- **Retrodiction:** no BLOCKER, but fix SHOULD-A first, ideally with NOTE-A and NOTE-C:
  - A kill or power loss while `retrodiction-a1.json` is written deadlocks every phase that could follow (`contract`,
    `retrodict` and its defect re-run, `discover`). Only hand-editing the outputs gets past it.
  - The retrodiction's commit freezes `src/` and `run.py`, and the MD-1 record stores the closure's digests. After it,
    these fixes can land only through a defect re-run before `discover`. That re-run exposes nothing new, since 70M's D
    is spent.
  - Plan question 5 (NOTE-3) remains the user's.

## The re-check of revision 8's fixes (`a19a00f`, 2026-10-16): FAIL (narrowly), one SHOULD, four NOTEs; source sha256 `0ee44b139c60314a6ea102492ca2764a18982c77394f9dbaa5f465b5cb851bbe` (verbatim)

# Experiment 102: re-check of the `a19a00f` fixes

*This is an AI review (Claude), read-only. It is not human validation.* Branch `c004-exp102-design`, HEAD `a19a00f`
(`a19a00f0f21bc3efb29e7e9251df54243fc4b79d`; `run.py` sha256 `e7ce9d1529be…`).

**Verdict: FAIL (narrowly).** There is no BLOCKER, and every finding of the `7984872` re-check is fixed (plan question 5
stays recorded). One new SHOULD: the record-first ordering lets a kill drop an incident that stage 1 or the barrier
records before its first ledger, and the phase can then run again. There are also four NOTEs.

**What I ran** (fakes only; a scratch guard refuses `TransformerBridge.boot_transformers` and every model class's
`from_pretrained`; tokenizers stay allowed for the one in-memory real-tokenizer freeze test):
- The three fake-world test files: **122 passed** (249 s). `run.py validate` on the real root: exit 0.
- `closure_digests.py` and `closure_main.py` on `git archive` copies:
  - HEAD has 84 digests. They are identical under `PYTHONHASHSEED` 0, 1, 2 and 31337, at two other checkout paths, as
    `__main__`, and equal to the repository's own.
  - Against `7984872` (70 digests): 14 added, none removed, `retrodict` and `discover` changed.
- `edit_scenarios.py`: 18 single edits to a copy of `run.py`. I also built a copy of `read_transfer.py` without the
  qualname rule, and one with `verify_snapshot`'s comparison disabled.
- `test_recheck5.py`: **26 tier-B scenarios on the repository's worlds, all passing**, so each claim below reproduces.
  - A "kill" is a `BaseException` that no handler records.
  - A SIGKILL inside a write leaves a half-written `.<name>.*.part` file and never reaches `os.replace`.
- The tree is unchanged: `git status` is clean, and `outputs/experiment-102` does not exist.

## Status of every finding of the `7984872` re-check

| finding | status | evidence |
|---|---|---|
| SHOULD-A (a): discover's incident record was written after the state | FIXED | `_commit_incident` (run.py:671–687) writes the phase's record, then the incident file, then the state. Discover passes its record (:1584); the recovery rebuilds it from the mark's `base` (:872–876). A second Ctrl-C inside the record's write keeps the mark. The next `discover` writes the record (with the run's id, commit and `inputs_sha256`) and one incident file, then refuses; the 70M-only path then runs. A kill inside that recovery is recovered once. |
| SHOULD-A: contract and confirm cleared the mark first | FIXED | Contract :1044–1050. Confirm :2502–2510 writes its result, with the state's results, first. A confirm killed at `_end` restores a state equal to an in-process twin's (the same keys; the results and verdict equal in canonical JSON), and `report` recomputes it without G6. |
| SHOULD-A (b): records were written in place, and partial records were trusted | FIXED | `write_file` now goes through `_write_atomic` (:169–186). `_verified` (:712–722) and the run id gate every restore (:748–823). `_json` (:161–166) makes a damaged file a refusal (exit 1). A SIGKILL while writing the attempt file, the discovery record, a calibration record, the stage-1 table, the confirm result or an incident file leaves only a `.part` file. The next command recovers an interrupted incident, and the path moves on: a defect re-run, the 70M-only path, 101's rule then the lock, or the report. The previous re-check's truncations now end in refusals, never a `JSONDecodeError`. `.part` names match no `DURABLE_PATTERNS` glob, are not counted in incident numbering, and are not scientific paths. An incident restored across two killed recoveries gives one entry and one file. |
| NOTE-A: the inputs and model loaders were unpinned | FIXED | Roots at :1350. Each of these edits changes one digest: dropping a noun in `load_production_inputs`; removing `inputs`' D-order check; removing `model.eval()`, `seed_runtime` or the snapshot call from `load`. Calibration-only, lock-only and recovery-only edits change none. `inputs_sha256` (:154–158) is `0e830d6e…` on the real inputs (36 frames, 80 nouns) and is stable across hash seeds. It is in the MD-1 record (:1516) and the discovery record (:1572), and discover (:1555), calibrate (:1942) and verify (:2751) check it. The qualname rule (read_transfer.py:1864) drops only `run.Runner.tracked` and `run._git` (shown by removing it). |
| NOTE-B: a pending fix's continuation was weaker than both re-run rules | FIXED | :1904–1927; `_fresh_review` :737–746; retrodict :1448. The same review at the incident's own commit is refused ("new commit"). A further `run.py` change needs its own review, committed after the pending fix. An unrelated file passes once it is committed after it: code can check freshness, not content. No deadlock: each of these reaches the lock — a refusal inside a fix run, a kill between `fix_pending` and the first mark, a terminal stop inside a fix run, a further fix after an incident (with an absolute review path). |
| NOTE-C: a restored retrodiction could differ from the in-process outcome | FIXED (residual: NOTE-2) | :1506–1520, :764–777, :813–816. With real kills: a failure killed before the candidate's removal is restored as the failure (the removal completes), and the one revision runs. A pass killed before its MD-1 record is an interrupted incident; a pass killed after it is restored, and `discover` runs. An incident killed after its attempt file is restored with its own message and one incident file. |
| NOTE-D: `verify` checked only the MD-1 section | FIXED | :726–735, :2753–2759, :2778; calibrate :1876, lock :2243. The previous flip (`status` alone, its digest recomputed) is now a G0 incident in `verify` (exit 2), and `calibrate` refuses the record. |
| Plan question 5 (`6f5e40c`'s NOTE-3) | RECORDED | Unchanged: a retrodiction interrupted after its ledger still needs a defect re-run. |

## New findings

### SHOULD-1: a kill drops a pre-ledger incident of stage 1 or the barrier

- **Where:**
  - `_recover_interrupted` tests `_ran` (run.py:848–853) before `_incident_written` (:858).
  - `_phase_failure` (:2354–2361) records an `IncidentError` raised before the first ledger as an incident. That covers
    the barrier (:2468–2475) and stage 1's G1, digest and S1-manifest checks (:2387–2391).
  - `_commit_incident` now writes the incident file (:681–683) before the state (:685).
- **Clause:** § Phases, "Interrupted runs" (revision 8): "with its incident written, the incident is restored from the
  incident file". Also: the barrier's digest checks are incidents, and `stage1` and `confirm` never re-run.
- **Scenario** (`test_new_a_barrier_incident_killed_before_its_state_is_dropped`):
  - The stage-1 table names another lock. `confirm` raises the barrier incident and dies after writing
    `incident-confirm-1.json` (which carries the run's id), before the state.
  - `report` withdraws the run as "nothing ran" and deletes the confirm block.
  - With the table restored, `confirm` runs stage 2 to completion (exit 0). In process, the same incident is terminal
    ("stage 2 runs once").
  - Stage 1's S1-manifest incident behaves the same way.
  - The incident file is left as an orphan that no command reads.
- **Cause:** at `7984872` the state was written first, so a kill after it kept the incident. The reordering opened this
  window.
- `verify` and `report` have no mark, so they have the same window. Their G0 and G6 incidents are found again on the
  next run.
- **Fix:** before the `_ran` test, look for a written incident carrying the run's id (or let `_ran` count it), and
  restore it.

### NOTE-1: any recovering command, now `report` too, records a live run as interrupted

- **Where:** `report` recovers at :2790; every model phase and `lock` recover at :999, :1434, :1547, :1872, :2237, :2372
  and :2453. `run.py` has no single-instance lock; the launchers' O_EXCL sentinels are not written yet.
- **Evidence** (`test_new_report_during_a_live_discover`): `report` from a second terminal, 40 forward passes into
  `discover`:
  - writes an incident discovery record and `incident-discover-1.json`, and renders "interrupted";
  - the live run then overwrites the record (status `result`) and the state, leaving an orphan incident file that
    carries the live run's id.
- **Fix:** one O_EXCL run lock, taken by every phase and honoured by the recovery; or have `report` recover in memory only.

### NOTE-2: two restorations differ slightly from the in-process records

- A contract stop killed before its state (:1037–1043; a stop writes no record, by design) becomes an interrupted
  incident. The attempts read `[incident, held]`, not `[stopped, held]`. This is harmless: the contract re-runs either way.
- Recovering a retrodiction incident always rewrites the attempt file (:868, :825–830), even one that already verifies.
  The rewrite drops the run's provenance: `protocol_commit`, `versions`, `design`, `plan`, `configuration`,
  `confirmation_sha256` and `at`.
- **Fix:** rewrite the attempt file only when it does not verify with the run's id.

### NOTE-3: `Runner.load`'s snapshot check is outside the closure

- **Where:** :894 calls `self.snapshot_verifier`, a field default (`rt.verify_snapshot`, read_transfer.py:2094). The
  production guard (:522) fixes the default, but nothing pins its body or `rt.SNAPSHOT_SHA256`. `6f5e40c` pinned both.
- **Evidence:** disabling `verify_snapshot`'s comparison leaves all 84 digests unchanged. A reviewed calibration fix
  could weaken the check of the weights' files unseen.
- **Fix:** add `rt.verify_snapshot` to the roots or to `DISCOVERY_PATH`. Do it before authorization 1, since it changes
  the digests.

### NOTE-4: durability on this platform, and the results state

- The order of `_write_atomic` (temporary file, fsync, `os.replace`, directory fsync) is right, and kills are covered.
- On macOS, `os.fsync` does not flush the drive cache (fsync(2): `F_FULLFSYNC`), so a power loss can still damage a
  record. `_verified` then makes it an interrupted incident (the right fallback), and `_json` makes it a refusal.
- A damaged `results.json` is still a traceback (`test_a_damaged_results_state_is_still_a_traceback`): a
  `JSONDecodeError`, or an `rd.PhaseError`, a class `main` does not catch (:2888). The plan names an unreadable record
  as a refusal (exit 1).
- **Fix:** use `fcntl(F_FULLFSYNC)` where it is available, and catch both in `load_state` as a refusal naming the file.

## Judgment for authorization 0 (contract) and authorization 1 (retrodiction)

- **Contract:** ready. Neither SHOULD-1 nor the NOTEs touch it. It writes its record before its state, and a contract
  record from another run is never restored (verified).
- **Retrodiction:** no BLOCKER, and nothing on the retrodiction's own path. Fix SHOULD-1 first (a few lines in
  `_recover_interrupted`, outside the discovery closure), and NOTE-3 with it:
  - The retrodiction's commit freezes `run.py`.
  - After that, a fix lands only through a reviewed defect re-run before `discover` (with the contract re-run), or
    through a calibration fix that clears a stop or an incident.

## The re-check of revision 9's fixes (`5d3ba13`, 2026-10-16): PASS, no BLOCKER or SHOULD, four NOTEs; source sha256 `38043c8c90f57d197665af092492759bbc90174dccdbeda0e366c9e856f72f68` (verbatim)

# Experiment 102: re-check of the `5d3ba13` fixes

*This is an AI review (Claude), read-only. It is not human validation.*

HEAD reviewed: `5d3ba13` (`5d3ba1333cb6756639700d64ee1a0be298146b07`) on `c004-exp102-design`; `run.py` sha256 `fce891ced7e4…`.

**Verdict: PASS.** No BLOCKER or SHOULD remains.
- SHOULD-1, NOTE-1, NOTE-3 and NOTE-4 are fixed.
- NOTE-2 is fixed for the attempt file; its contract-stop half is recorded in plan revision 9.
- There are four new NOTEs. One is pre-existing. None is on the contract's or the retrodiction's own code path.

## What I ran

Fakes only. A scratch guard refuses `TransformerBridge.boot_transformers` and every model class's `from_pretrained`.
- **The three fake-world test files: 126 passed** (292 s; the 122 from before plus 4 new), with the guard loaded as a plugin.
- **`run.py validate` on the real root:** exit 0. It created nothing: `outputs/experiment-102` is still absent, and `find -newer` is empty.
- **The closure** (the previous re-check's scripts, run on `git archive` copies): 92 digests.
  - They are identical under `PYTHONHASHSEED` 0, 1, 2 and 31337, at a second checkout path, and as `__main__`, and they
    equal the repository's own.
  - Against `a19a00f` (84 digests), 8 were added:
    - `rt.verify_snapshot`, `rt.SNAPSHOT_SHA256` and `rt.snapshot_directory`;
    - `run._write_atomic`, `_replace_durably`, `_full_fsync`, `_fsync_directory` and `_save_durably`.
  - `run.Runner.write_state` and `run.Runner._save` changed; none was removed.
- **Edits:** 16 single edits to a copy of `run.py` (`edit_scenarios6.py`) and 3 to a copy of `read_transfer.py`.
- **The previous re-check's 26 scenarios, unmodified, at HEAD: 21 pass and 5 fail.**
  - Four failures are the intended fixes:
    - NC3: the "dropped fields" list is now empty.
    - Both SHOULD-1 scenarios: `stage1` and `confirm` now refuse ("runs once").
    - The damaged state: now exit 1, not a traceback.
  - The fifth, SA_b2, is a test artifact. It patched `run._write_atomic`, which is now pinned, so `discover` refused on
    its digests before the kill point. Re-injected through `tempfile.mkstemp` (which is not pinned), it passes.
  - `test_new_report_during_a_live_discover` still passes, because it calls `report()` as a method (see NOTE-A).
- **`test_recheck6.py`: 22 new scenarios, all passing.**
- **`test_sweep6.py`: a kill before each of the 115 durable writes of 16 phase variants, then `report`. No anomaly.**
  - A kill is a process death: every later write and removal raises too, so no handler reaches the disk.
  - The variants:
    - contract: held, incident, stop;
    - retrodict: pass, incident, and a defect re-run's failure, which includes the candidate's removal;
    - discover: result, incident;
    - calibrate: both models, and an incident on 160M;
    - stage 1: complete, pre-ledger incident, post-ledger incident;
    - confirm: complete, barrier incident, post-ledger incident.
  - Checked after each recovery:
    - the recovery neither raises nor refuses, and no mark is left;
    - an incident file of the run is never dropped, and incident files equal incident entries;
    - a one-shot phase whose run wrote a ledger or an incident never runs again;
    - a verified record restores the in-process status (a retrodiction pass only beside its MD-1 record);
    - a withdrawn run can be re-run.
- **`test_sweep6_double.py`: kills inside the recovery itself.** For 11 variants: each first kill k, then the
  recovering `report` killed before each of its own writes j, then a clean `report`. All 213 (k, j) pairs equal the
  single-recovery result (status, messages, attempts, incident files).
- **The tree is unchanged:** `git status` is clean, HEAD is unchanged, `outputs/experiment-102` is absent, and the
  ignored `__pycache__` that was already there is untouched.

## Status of every finding of the `a19a00f` re-check

| finding | status | evidence |
|---|---|---|
| SHOULD-1: a kill dropped a pre-ledger incident of stage 1 or the barrier | FIXED | `_recover_interrupted` (run.py:913–924) calls `_incident_written` (:867–887; it matches by run id) before `_ran`. **Twin test:** a barrier incident killed before its state, then restored by `report`, gives a confirm block equal to the in-process run's (status; the entry's phase, type and message). **Sweep:** stage1-pre-ledger and confirm-barrier at k=3 are restored, and a re-run refuses. **Inherent residual:** a kill before the incident file is durable (k=2) withdraws the run. No ledger exists and no prompt ran, and the case cannot be told apart from a kill just before the check. |
| NOTE-1: a recovering command took a live run for an interrupted one | FIXED for commands (residual: NOTE-A) | `exclusive` (:232–247), used in `main` (:2952). **A live run is protected:** a second `run.main(["report"])`, 40 passes into `run.main(["discover"])`, exits 1. It writes no incident and no `report.md`, and the live record stands (L1). **Release:** the lock is freed when a real holder process gets SIGKILL, and the stale `.run.lock` is reused (L3). It is also freed after refusals, incidents and a BaseException through `main` (L4). **No deadlock:** `LOCK_NB`. **No inheritance:** the descriptor is not inheritable, and a child spawned during a command does not keep the lock (L6). **Paths:** `.run.lock` is git-ignored and matches no `DURABLE_PATTERNS` or incident glob; it is not a scientific path. **`validate`:** takes no lock, is not refused while the lock is held, and creates nothing (L5, and on the real root). |
| NOTE-2 (a): a contract stop killed before its state | RECORDED | Plan revision 9's table. The scenario still records `[incident, held]`. |
| NOTE-2 (b): the recovery rewrote a verified retrodiction attempt file | FIXED (residual: NOTE-B) | :933–935 and :940–946 keep a verified record of the run when its incident equals the entry. The attempt file is byte-identical after recovery, whether the kill came before or after the incident file. So are the incident discovery record and its incident file. The equality is sound: both copies hold the same entry after one canonical-JSON round trip, and `_incident_written` strips only `experiment`, `kind` and `content_sha256`, which no entry carries. |
| NOTE-3: the snapshot check was outside the closure | FIXED | Root at :1421. Each of these edits changes exactly its own digest: disabling `verify_snapshot`'s comparison, changing one pin, changing `snapshot_directory`. As for every injectable, the field default stays bound by the production guard (:573–589), which is not pinned. |
| NOTE-4 (a): macOS `fsync` | FIXED | `_full_fsync` (:172–180) calls `fsync`, then `F_FULLFSYNC`: on the file before `os.replace`, and on the directory after it. `F_FULLFSYNC` works on directory descriptors on this APFS volume. A missing attribute or an `OSError` is tolerated (D4). **Cost:** 120 calls over a whole fake pipeline, 3 ms median here; writes are per round, not per prompt. **Same bytes as before:** `write_state` writes exactly what `rr.write_state_atomic` writes (same digest; D1). `_save_durably` writes exactly what `rr.save_durably` writes for three measurement files (both use the `archive/` zip prefix; D2). So no recorded digest changes. **Leftovers:** stray `.part` files are ignored by every glob, by incident numbering and by the durable-record check (D5). |
| NOTE-4 (b): a damaged `results.json` was a traceback | FIXED | `load_state` (:625–633) refuses (exit 1, naming the file) a state that is truncated, has the wrong digest, is not UTF-8, is empty, or has no digest. A legitimate state always verifies, so no valid behaviour changes. **Negligible residual:** valid JSON that is not an object (`[]`, `"x"`) still gives a traceback; the runner never writes one, and an atomic replace cannot produce one. |

**The remaining windows** (sweeps):
- No kill point leaves a state that no command can move forward.
- Outcomes that differ from the in-process path, all by the plan:
  - a contract stop becomes an incident (recorded);
  - a retrodiction pass without its MD-1 record becomes an incident;
  - a post-ledger incident killed before its files becomes an "interrupted" incident, with a generic message;
  - the inherent pre-ledger window above.
- No written incident is ever dropped.
- No one-shot phase runs twice after a ledger or an incident.
- No incident is restored for a run that completed. No run has both a completed record and an incident file.
- A stale incident file from an earlier run never matches a new mark (R1).

## New findings

### NOTE-A: the lock is taken in `main` only; a phase called as a method holds none

- **Where:** `main`, run.py:2952. The phase methods (`contract` :1065, `retrodict` :1500, `discover` :1606, …) take no lock.
- **Plan clause:** § Global constraints, "One command at a time": "so no recovery ever takes a live run for an
  interrupted one". The phases run under launchers written to "101's pattern" (§ One-shot protections). 101's confirm
  launcher called `runner.confirm()` directly (`experiments/101-…/evidence/confirm-2026-10-14/launch_confirm.py:599`).
- **Evidence (L2):**
  - I called `runner.discover()` as a method, and `run.main(["report"])` ran from a second caller 40 passes in.
  - The report was not refused (exit 0). It wrote `incident-discover-1.json` (interrupted, with the live run's id).
  - The live run then overwrote the state.
  - This is `a19a00f`'s NOTE-1, unchanged.
- **Also (by reading):** an `OSError` from `flock` other than `BlockingIOError` (a volume without locks) is a
  traceback, not a refusal.
- **Fix:** before the contract's launcher is written, choose one:
  - have every launcher call `run.main([phase, …], runner=runner)`, and add a tier-A check of the launchers;
  - or take a process-reentrant lock inside the runner's writing phases. This changes the digests of `retrodict` and
    `discover` (they are pinned as written), so it must be done before authorization 1.

### NOTE-B: a pass killed before its MD-1 record is rewritten without its summary or provenance

- **Where:** :933–935, then `_retrodiction_incident(info, incident)` (:889–894), which is called without provenance.
- **Plan clause:** § Phases, "Interrupted runs" (rev. 9): "a phase record that already verifies with the run's id is
  kept, never rewritten".
- **Why the rewrite happens:** a pass stands only beside its MD-1 record, so this attempt file must become an incident.
- **What it loses** (`test_NOTE2_pass_without…`):
  - `summary`, which holds the structural and read-check verdict;
  - `protocol_commit`, `versions`, `design`, `plan`, `configuration`, `confirmation_sha256` and `at`.
- **Fix:** copy the verified file's fields into the rewrite (outcome `incident`, plus the entry), or name this exception
  in the plan. The change is in recovery code, which is outside the closure.

### NOTE-C: the durability helpers are now pinned by the discovery closure

- **Where:** `_md1` reaches `write_state` (:686–693) through `_executor` → `write_ledger`, and it reaches `_save`
  (:1131–1135). The closure therefore now digests `_write_atomic`, `_replace_durably`, `_full_fsync`, `_fsync_directory`
  and `_save_durably`.
  - Before, these went through `rr`, which the closure does not walk.
  - Edits to these helpers change the digests. Edits to the recovery, the lock or `load_state` do not.
- **Consequence:** after authorization 1 records the digests, a later durability fix has these effects:
  - `discover` refuses until a reviewed defect re-run of the retrodiction;
  - after `discover`, no calibration fix may touch these helpers;
  - tests can no longer patch these helpers inside `discover` (this is why SA_b2 changed).
- **Assessment:** this is consistent with the plan's transitive rule. **Decide before authorization 1:** keep it (the
  durability code is frozen with the method), or make these helpers opaque. Making them opaque changes the digests.

### NOTE-D (pre-existing since `3e6b49e`, not from this fix set): a `report` before the freeze blocks the freeze

- **Where:** `report` writes `phases.report` (:2863, :2931–2932), and `freeze` refuses any phase but its own
  (:1037–1039).
- **Evidence (X1):** `report`, then `freeze`, gives exit 1 ("later phases exist"). The only way on is to delete
  `results.json`, which is allowed because no durable record exists yet.
- **Fix:** let `freeze` ignore a `report` block, or keep `report` from writing a state before the freeze.

## Judgment for authorization 0 (contract) and authorization 1 (retrodiction)

- **Contract: ready.**
  - Its record is written first and its mark cleared last.
  - Every kill point of a held contract, an incident and a stop recovers to the plan's outcome. A stop killed before its
    state is an incident (recorded).
  - Settle NOTE-A when its launcher is written: the launcher calls `run.main` or holds `exclusive`.
- **Retrodiction: ready.** There is no BLOCKER or SHOULD.
  - Every kill point of a pass, an incident, and a defect re-run's failure with the candidate's removal recovers once
    and consistently, including when the recovery itself is killed.
  - Its commit freezes the 92 digests, the durability helpers among them. So before authorization 1, decide:
    - NOTE-C;
    - NOTE-A, if the lock moves into the runner;
    - optionally NOTE-B (recovery code, outside the closure).
  - NOTE-D matters only if someone runs `report` before `freeze`.

## The focused check of revision 10's settlement (`e2b8d12`, 2026-10-16): PASS, no BLOCKER or SHOULD, one NOTE; source sha256 `e34fc5b6d4dd14863914905a2ee9c06a4db866c42090b8ecca7e217ea3fd24a6` (verbatim)

# Experiment 102: focused check of `e2b8d12` (plan revision 10's settlement of the four NOTEs)

*This is an AI review (Claude), read-only. It is not human validation.*

HEAD reviewed: `e2b8d12` (`e2b8d12bf0d7210a2081291e05b52b385496b5e8`) on `c004-exp102-design`. Code delta: `git diff 5d3ba13 e2b8d12`.

**Verdict: PASS.** All four NOTEs are settled. I found no BLOCKER and no SHOULD, and one new NOTE (NOTE-E: a launcher's write allow-list must name the lock).

## What I ran (fakes only; re-check 6's `scratch_guard.py` and `conftest.py` copied; `PYTHONDONTWRITEBYTECODE=1`; every world under `--basetemp` in my folder)
- **The three repository test files**, with the guard as a plugin: **128 passed** (the earlier 126 plus 2 new), in 311 s.
- **`run.py validate` on the real root:** exit 0. It created nothing: `outputs/experiment-102` is still absent.
- **The closure** (re-check 6's scripts, run on `git archive` copies): **92 digests**.
  - They are identical under `PYTHONHASHSEED` 0, 1, 2 and 31337, at a second checkout path, and with `run.py` loaded as `__main__`. They equal the repository's own.
  - Against `5d3ba13`: 0 added, 0 removed, 2 changed (`run.Runner.retrodict` and `run.Runner.discover`). Their only source change is the line `@one_at_a_time`.
    `inspect.getsource` unwraps the `functools.wraps` wrapper (probed), so the digest is of the method's own source, decorator line included.
  - If the two were walked instead of shallow, `run.one_at_a_time` and `run.exclusive` would join (143 digests). The shallow rule keeps the lock code out.
- **24 single edits to a copy of HEAD's `run.py`** (`edit_scenarios7.py`): re-check 6's 16 (the `main` edit re-anchored) plus 8 new. 17 leave every digest unchanged. Among them:
  - every calibration-only edit;
  - removing `@one_at_a_time` from `calibrate` or `lock`;
  - making `one_at_a_time` a pass-through, or `exclusive` a no-op;
  - the recovery edits, `_retrodiction_incident` and `freeze`'s `later` list.

  Each of the other 7 changes exactly its own digest: removing the decorator from `discover` or from `retrodict`, and the durability, loader and measurement edits.
- **Re-check 6's `test_recheck6.py`, unmodified, at HEAD: 19 pass, 3 fail.** The three are exactly the intended fixes: the scenarios asserting that a pass loses its summary, that a method call takes no lock, and that a report blocks the freeze.
  - L4 and L6 still pass, but they no longer test the lock. They patch `Runner.report` whole, which now replaces the decorated wrapper, so they never reach it.
- **`test_recheck7.py`: 30 passed.**
  - Re-check 6's 22 scenarios, with five adapted: the three above now assert the fixes, and L4/L6 inject their BaseException or child process inside the locked body.
  - Plus 8 new scenarios: X2, L7–L11, B2 and B3.
- **`test_sweep7.py`** (re-check 6's sweep, unchanged but for the import): 16 variants and 115 kill points, then `report`. No anomaly, and every row is identical to re-check 6's log.
- **`test_sweep7_double.py`:** 11 variants and 213 (k, j) pairs of kills inside the recovery. All equal the single-recovery result, and the rows are identical to re-check 6's.
- **Probes:**
  - `holder.py`: two processes;
  - `fd_probe.py`: 200 refused acquisitions leak no descriptor;
  - `audit_probe.py`: a 101-style write allow-list.
- **The tree is unchanged.** `git status` is clean, HEAD is unchanged, `outputs/experiment-102` is absent, and nothing outside `.git` is newer than my start marker.
  - Inside `.git`: my early plain `git status` calls may have taken and released `index.lock`. The `.git` folder's mtime moved, but `.git/index` keeps its mtime from before this review.

## NOTE status
| NOTE | status | evidence |
|---|---|---|
| A: the lock was taken in `main` only | SETTLED | **Code:** `one_at_a_time` (run.py:252–259) wraps `exclusive` (:233–249) around the whole method, and `flock` failures are caught as `OSError` (:244–246). Decorated: `freeze` :1048, `contract` :1083, `retrodict` :1519, `discover` :1626, `calibrate` :1957, `lock` :2323, `stage1` :2459, `confirm` :2540, `verify` :2822, `report` :2882. `validate` (:1025) is not. `main` (:2978–2988) takes no lock and still maps `PhaseError` to exit 1. **Tests:** L2: `runner.discover()` called as a method; 40 passes in, a CLI `report` exits 1 and a method `report()` raises; nothing is recorded and the record stands. L9: an `flock` `OSError` 45 is a refusal and writes nothing. L11 (this Mac): see below. |
| B: a pass without its MD-1 record lost its summary and provenance | SETTLED | **Code:** `_retrodiction_incident(…, earlier=own)` (:901–910). `kept` (:907) holds every field except `content_sha256`, `outcome`, `error`, `incident` and `run`. `own` is passed only for a verified file that carries the run's id (:949–952). **Tests:** the adapted NOTE2 test: the rewrite loses no field; only `outcome` and `content_sha256` change, and `error` and `incident` are added. B3: the recovering `report`, killed before each of its 5 writes, still ends with the summary and provenance and one incident file. |
| C: the durability helpers are pinned by the closure | SETTLED (as a decision) | **Plan:** operator default O10 (plan:749–752); § Questions, item 1 (:756–758); the closure clause (:482–483). **Code:** `_write_atomic`, `_replace_durably`, `_full_fsync`, `_fsync_directory`, `_save_durably`, `Runner.write_state` and `Runner._save` are still among the 92 digests; the lock and recovery code are not. **Open:** the user still accepts or changes O10 before authorization 1. |
| D: a `report` before the freeze blocked the freeze | SETTLED | **Code:** `later` (:1055) skips `report`; the plan's binding table records it (:134). **Tests:** X1: `report`, then `freeze`, then every phase through `report`, all exit 0. X2: the freeze still refuses ("later phases exist") with a `contract` block, or a lone `verify` block, beside a `report` block, with the confirmation removed so the check is reached. The "already exists" refusal (:1050–1052) comes first. |

## The delta, hunted adversarially (nothing found beyond NOTE-E)
- **Lock first, released on every exit, no nesting:**
  - **L8:** a dead `discover` left its mark, and the lock was held elsewhere. Each of the 10 methods, and `main` for each, refused without calling `load_state`, `_recover_interrupted`, `committed` or `require_committed_code`. No file changed and the mark stayed; after the release, `report` recovered it.
  - **L4:** the lock is released after a BaseException inside the body (both through `main` and by a method call), a refusal and an incident.
  - **Nesting:** no phase calls another phase; there is no `self.<phase>(` anywhere in `run.py`. `discovery_roots` only references `Runner.retrodict` and `Runner.discover`; it never calls them. A nested call refuses (the repository's own test and L8).
- **Two processes (L11, macOS):**
  - A child holding the lock inside a decorated `report`: here, `main` exits 1 and the method raises, and nothing is written.
  - SIGKILL of the child frees the lock.
  - A child whose method returned, but which is still alive, holds nothing.
  - L3 (a raw `flock` holder killed) and L6 (the descriptor is not inheritable; a child spawned inside the body does not keep the lock) also pass.
- **`exclusive` creating the folder before a refusal (L10):** a refused direct `contract()` on a fresh world creates exactly `outputs/experiment-102/` and `.run.lock`. Nothing else changes:
  - `durable_records()` stays empty; it globs the experiment folder (:634–635);
  - `load_state()` starts fresh;
  - `validate` exits 0, stays lock-free (L5), and wrote nothing on the real root;
  - the freeze runs;
  - the repository's "nothing written" assertions all concern experiment-folder files.

  Before this commit, `main` already created both for every CLI phase, so only direct calls differ.
- **NOTE-B's conditions:**
  - The rewrite condition equals `5d3ba13`'s: rewrite unless the file verifies, carries the same run's id, and its `incident` equals the entry.
  - The in-process incident attempt file is still kept byte for byte, whether killed before or after its incident file (both NOTE2 keep tests).
  - No field of another run can be kept. B2: a verified file of another run at the same attempt number keeps nothing.
  - `outcome` is never kept. The kept `summary.verdict.passes: true` sits beside `outcome: "incident"`, as the plan asks. Nothing in `run.py` reads `summary`; it is only written, at :1600.
  - Re-encoding is lossless: `ri.encode_nonfinite` is idempotent on encoded data (by reading).
- **The PLAN pin and the README:**
  - `rt.PLAN` is `{revision 10, dbc7364}` (read_transfer.py:61–62). `dbc7364` is the commit whose plan reads "Plan revision 10" (plan:6), and `docs/` is unchanged from `dbc7364` to `e2b8d12`.
  - `run.py:2`, `run.py:2408`, README:6–7 and README:48–50 agree. No revision-9 or `f7b8fbb` pin remains.
  - `rt.PLAN` is outside the closure, so the bump changed no digest.

## New findings

### NOTE-E: a launcher's write allow-list must now name the lock

- **Where:** `exclusive`'s `mkdir` and `open(".run.lock", "a+")` (run.py:239–240) now run inside every phase method. They sit outside the `try` that turns `flock` failures into refusals (:241–246).
- **Clause:** plan § One-shot protections (:646–651). The phases run under launchers written to 101's pattern, with "write allow-lists". 101's confirm launcher refuses any unlisted repository write with a `PermissionError` (`experiments/101-…/evidence/confirm-2026-10-14/launch_confirm.py:132–180`).
- **Evidence (`audit_probe.py`, on a scratch root):**
  - Under such a list, naming the phase's files but not the lock, `runner.report()` raises `PermissionError` at the lock's `open`. That is a raw `OSError`, not a refusal, and it comes before anything is written.
  - The `os.mkdir` event fires on every call; `Path.mkdir(exist_ok=True)` swallows its refusal when the folder exists.
  - A launcher that itself wraps the call in `run.exclusive` (the previous review's alternative) refuses itself.
  - Both fail closed, before any write.
- **Fix:**
  - Each 102 launcher's allow-list, and its hook self-test, names `os.mkdir` of `outputs/experiment-102` and `open` of `outputs/experiment-102/.run.lock` in mode `a+`.
  - Launchers call the phase method without `exclusive`.
  - Optionally, map an `OSError` from that `mkdir` or `open` to a `PhaseError`. That is lock code, outside the closure; I checked that edits to `exclusive` change no digest.

## Judgment for authorization 0 (contract) and authorization 1 (retrodiction)

**Contract: ready.**
- The run lock now holds however its launcher calls `contract()`, from `main` or as a method.
- Every kill point of a held contract, an incident and a stop recovers exactly as at `5d3ba13`; the sweep rows are identical.
- Name the lock in the launcher's allow-list (NOTE-E).

**Retrodiction: ready.**
- Its commit freezes the 92 digests. `retrodict` and `discover` now include their decorator line, but the lock's own code stays outside the closure, so a later lock fix needs no defect re-run.
- O10 (the durability helpers frozen with the method) is recorded. Accepting or changing it before authorization 1 is the user's decision (§ Questions, item 1).
- A pass killed before its MD-1 record now becomes an incident that keeps its summary and provenance, also when the recovery itself is killed.
- The remaining windows are those re-check 6 listed; they are unchanged.
