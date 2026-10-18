# Experiment 103 implementation reviews

Every review here is an AI review (Claude), not human validation.

## Review of the implementation at `50a5294` (2026-10-17): NOT READY, 2 BLOCKERs, 8 SHOULDs, 8 NOTEs; source sha256 `d9a14ccffdb509b114ec6dadd863b75d8e18f05c7d9dabdd41c9146f3104ff32` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103 implementation review (HEAD `50a5294`, 2026-10-17)

- **Reviewed:** `read_chain.py`, 103's `run.py`, `launch_103.py`, `tests/test_read_chain.py`, `tests/test_experiment_103_runner.py` and `tests/conftest.py`, plus the parts of 102's runner that 103 imports. The reference is design revision 3 (`98ee67a`) and its reviews.
- **Ran:** the two test files (29 passed); `run.py validate` (passed: 53/53 candidates eligible, 7 reserve frames); read-only scripts in `scripts/` here, with model boots and `nn.Module.__call__` refused, on the committed JSON and 102's archives.
- **Not run:** the launcher's `--self-test`, because it rewrites the tracked `evidence/self-test-2026-10-17/self-test.json`. I read the committed result instead (7/7 probes pass). Nothing in the repository was written.

## Verdict: NOT READY (2 BLOCKERs, 8 SHOULDs, 8 NOTEs)

- **Sound:** MD-2's logic, the §6 statistics, the ordered outcome table and the token-sequence guards are correct. Both retrodictions reproduce from the committed numbers.
- **Before `discover`:** fix B1 and B2. Both are certain deviations that cannot be repaired afterwards, because `discover` runs once. S3, S4, S5 and S7 also belong before `discover`, and S2(c) before `contract`.
- **Before `confirm`:** fix S1 and S2. All fixes are local.

## Checked and sound
- **MD-2 (`read_chain.py:51–183`) follows §4 steps 1–5 line by line:**
  - the drops use `R_c(L) := 0`; stages need `Δ ≥ 0.05`, largest first, ties to the lower layer;
  - candidates need attention ≥ 0.1 and are ranked by D1 `s_h`, ties canonical;
  - the top head always joins; later heads join while `Σs < 0.5Δ`, only with `s_h > 0`, up to 3;
  - skips are recorded; only non-skipped stages count toward the cap of 6; 8 heads end the path;
  - `j*` needs D1 ≥ 0.70; the second pass runs only without a `j*`; D2 < 0.60 gives `NOT_REPLICATED`.
- **Committed numbers (`scripts/a1`):**
  - 70M: stages L3 and L5, T₇₀ = {L03.H04}.
  - 160M: stages L3, L7, L11 and L10, coverage 0.81, 0.70, 0.99 and 0.99. The path T₁–T₄ is exactly the diagnostic's four sets.
  - B-1L's layer sums are 0.343, 0.214 and 0.159, so B-1L is drawn from L3. B-DLA and B-TOP coincide with T in both models; B-ATTN is {L05.H07} for 70M and {L11.H00, H05, H10} for 160M.
  - Holm counts are 25; 26/25; 26/26/25, as §6.4 states.
- **102's archives (`scripts/a2`):** the sha256 values match, and `tables()` recomputes attention, `s_h`, `R_c` and `R_t` with a difference of 0.0. The diagnostic's L3 per-frame values equal the archived singletons bit for bit, so the 1e-9 match is attainable.
- **Measures and statistics:**
  - `joint_round` and `measure_c3` install on `one` from `two`'s captured head results, block on `two` from `one`'s, and take shifts against the `ref` `c̄`.
  - Shares, the four `CARRIES` criteria, weak frames (−∞ and a loss), the strict `> 0.10` count, the exact binomial, gatekeeping, the two Holm families and R's per-frame median over 10 sets all match §6.
  - `answer_410` applies rows 1–9 in order; the positive-control suffix goes on rows 5–9 only.
- **Guards:**
  - No phase runs C₃ before `confirm`: `contract`, `retrodict` and `discover` pass `guarded()` (C₃, 102's C and reserve), and the contract also guards D. `confirm` unguards only C₃, so 102's other 33 reserve frames stay guarded.
  - 410M runs D only in `discover`, after a committed, passed MD-2 record whose digests match and with no scientific change since.
  - The launcher's per-phase model allow-lists are right, and `conftest.py` refuses 410M.
- **Freeze (`scripts/a3`):** the fill rule is §3's: with all rows kept, C₃ is the 7 reserve frames plus 113–141. All 60 rows are fresh against 48,245 executed sequences, and none collides with 102's C or reserve.
- **Run once:** `discover` and `confirm` refuse a second run by the state, the record file and the launcher's sentinel. Ledgers are written before the runs, exact-once accounting holds, and records are written atomically.

## BLOCKERs
**B1. G0 is missing from the discovery that runs once: T₄₁₀'s deciding measurements are never saved.**
- **Where:**
  - `run.py:615–639`: `joint_round` only reads `saved`.
  - `run.py:842, 896–898`: one `torch.save` at the end, R0 and R1 only.
  - `run.py:884–891`: the decision is computed in memory, and nothing reloads the file.
  - 102's re-derivation from the saved file (102 `run.py:1240–1245`) and its PROFc-L00 bitwise check (`1221–1222`) were dropped.
- **Design:** §4.6 l.131–132 ("saved and re-derived bit for bit (G0)"); §8 l.280; row 1 of §6.7 lists G0.
- **Impact:** the J1/J2 `c̄` values select `j*`, T₄₁₀ and every locked set, but they survive only as derived per-frame values in the JSON. Neither the integrity review nor `report` can recompute them, and row 1's G0 can never fire. None of this can be repaired after `discover`.
- **Fix:**
  - Store each J-round contrast in `saved["contrasts"][f][tag]` and save after every round, as 102's `_save` did.
  - Reload the file, recompute `tables` and MD-2's decision from it, and compare the canonical JSON; raise an `IncidentError` on any difference.
  - Keep the plain logits, restore the L0 check, and save `retrodict`'s J1 measurements too.

**B2. MD-1's own 2- and 3-head prefixes on the largest stage are never measured.**
- **Where:**
  - `run.py:646–688` measures only `greedy_sets`. No prefix specs exist anywhere.
  - `arms()` (`run.py:702–705`) adds the 3-head set only for a multi-stage T. A single-stage T₄₁₀ (and T₇₀) gets none on C₃, although §6.3 l.216 and §6.6 l.239 report one.
- **Design:** §4.5 l.124–125, revision 3's answer to S-D.
- **Impact:** a 410M `NO_COMPACT_READ`, or a single-head T, can never get the preregistered MD-1 context, because `discover` never re-runs.
- **Fix:** run the top-2 and top-3 prefixes of `rank_candidates(candidates(attention, largest stage layer))` on D, with no force (144 runs, their own ledger). In `arms()`, add the 3-head set of a single-stage T's layer.

## SHOULD
**S1. `confirm` can use up its single run without producing labels** (§5 l.168–171).
- **(a) Refusals become incidents.** `run.py:1016–1038` turns every exception into a per-model incident, including refusals that come before a ledger: `check_runtime` (threads, versions) and the snapshot check in `load`. So a changed dependency version gives all three models `NOT_EVALUABLE_INCIDENT` without a single run. 102 withdrew such refusals instead (102 `run.py:2448–2455`).
- **(b) Interruptions lose the result.**
  - On a `KeyboardInterrupt`, `confirm` returns (`run.py:1034–1035`) without writing `confirm-result.json`.
  - After a kill, `_recover` (`run.py:313–332`) records an incident, `confirm` then refuses (`run.py:996–997`), and `report` has nothing to render.
  - H3 and H4 are lost even when their runs completed and were saved in `confirm/p70.pt` and `p160.pt`. That contradicts §5: "a model's labels stand only if all of its own runs completed".
- **(c) No barrier.** Nothing checks C₃ against all ledgers before `confirm` (G7 l.80–83: "103's own ledgers"; 102 `run.py:2555`).
- **(d) Late reads.** The discovery record is read and `answer` is computed after all runs, outside any `try` (`run.py:1039–1040`).
- **Fix:**
  - Before `_begin`, preflight every model's snapshot, runtime and versions, read the discovery record, and run a G7 barrier.
  - Persist each model's score as it completes.
  - On an interruption, and in `_recover`, write the result from the completed models, with the interrupted one as `NOT_EVALUABLE_INCIDENT`.

**S2. The 410M contract: row 1 is not implemented, and the contract can strand the pipeline** (§6.7 l.245, §5 l.169).
- **(a)** A contract incident can be re-run and never reaches `answer_410` (`run.py:1164`). Either implement row 1 for the contract, or write 102's re-run rule into the design.
- **(b)** A contract that stops or keeps failing leaves no discovery record. `lock` requires one (`run.py:924`), so H3 and H4 can never run, although §5 says they still do.
- **(c)** After a kill that follows the contract's ledger, `_recover` adds no attempt. The next call reuses `a{n}`, and `write_ledger` (`run.py:546`) raises after `_begin` (`run.py:545`), outside the `try`. The running mark stays, the cycle repeats on every call, and the contract can never complete.
- **Fix:** count the attempt in `_recover` and write the ledger inside the `try`. Let `lock` proceed for H3 and H4 with an incident or stop record for 410M, labelled by row 1.

**S3. The re-run policy for `retrodict` is not enforced** (§4.7 l.150–151, §5 l.172–173).
- **(a)** After an incident, `retrodict` re-runs (`run.py:717–718`) with no review, no code change and no cap.
- **(b)** After a pass, no defect re-run exists, yet `discover` binds the code (`run.py:817–822`). A defect found later can only be handled by hand-editing the state.
- **(c)** `run.py:761` and `run.py:786–788` compare only `read_set`. A `NOT_REPLICATED` chain still carries its candidate set (`read_chain.py:181`), so it would pass here and then be dropped by `lock` (`run.py:937–938`). This is latent.
- **(d)** `run.py:803–804` skip a missing diagnostic set silently.
- **Fix:** port 102's `--defect-review`, and end 103 at a second unexplained mismatch. Require `stop is None`, all four 160M sets, and 70M's T₁.

**S4. `discover`'s recovery writes happen in the wrong order** (§5 l.168).
- **The incident path writes the state first** (`run.py:904–906`). A kill before the record leaves neither a record nor a running mark: `discover` refuses (`run.py:825`), and `lock` needs the record (`run.py:924`).
- **A late kill splits the state from the record.** A kill after the result record (`run.py:909–914`) makes `_recover` record an incident while the file says "result", and `lock` and `answer` follow the file. There are no run ids and no `_restored` step, as 102 had.
- **The provenance is wrong.** `_recover` stamps HEAD's provenance on the incident record (`run.py:328–329`).
- **Fix:** write the record first, then the state, and add run ids with restoration as in 102.

**S5. §4.6's robustness map is computed nowhere** (`read_chain.py`, `run.py:674–688`).
- **Design:** the map covers floor 0.03/0.10, attention 0/0.2, coverage 0.3/0.7, joint ±0.1 and stage cap 4/8, with the head cap at 8.
- **Impact:** it can still be derived later from the record, with stage sets only where joints are missing.
- **Fix:** add `md2.robustness_map` and call it in `run_md2`.

**S6. §6.6 is not implemented** (l.234–240).
- There are no bootstrap intervals; `BOOTSTRAP_SEED` only reaches the lock (`run.py:948`).
- `report` (`run.py:1179–1200`) renders only `CARRIES` and the Holm results. It leaves out the shares per arm, leave-one-stage-out, the ratio to all heads of T's layers, the random sets, MD-1's rule (computed at `run.py:686` but never carried forward), the predictions and the baseline outcomes. It also recomputes nothing from `confirm/*.pt`.
- **Fix:** none of this needs a forward pass. Add it before `report`.

**S7. The phase methods are untested.**
- `test_experiment_103_runner.py` has 6 tests, all on pure helpers; 102's runner test file has 56 tests, built on fake-model setups. Nothing tests ledger-before-run, the refusals, `_recover`, the lock/confirm binding, or S1–S4.
- 103's `Runner` also lacks 102's `__post_init__` guard (102 `run.py:585–601`). A fake-model test that keeps the default root would write the real state.
- **Fix:** port 102's fake-model test setup and the guard.

**S8. Some labels differ from §6.7** (l.261–264).
- H4 gives `T70_NOT_EVALUABLE`; the design has `NOT_EVALUABLE_<reason>`.
- H3's row 4 gives `T160_CONFIRMATION_NOT_EVALUABLE`; the row label is `…FOUND_CONFIRMATION_NOT_EVALUABLE`.
- Baseline outcomes are omitted at row 4 (`run.py:1170–1171`), and untested ones are reported as `NOT_BEATS`.
- `preregistration.md` renders an incident discovery as "incident (found)" (`run.py:980`).
- **Fix:** correct the strings or state them in the design, and report untested baselines as `NOT_TESTED`.

## NOTES
- **N1. The launcher's text is stale.** Its docstring and usage (`launch_103.py:1–31`) describe 102: its outputs, its model allow-lists, a `read_transfer.py` hash. Its run record says `"experiment": "102"` (`launch_103.py:255`). The allow-lists in the code are right.
- **N2. G7.** The sources are complete: 005–025, 101 (with its calibration), and all 13 of 102's ledgers. The diagnostic's runs are D only, already covered. But 102's ledgers are not authenticated, although they match the committed accounting digests (I checked 6). `validate` does not rebuild G7, although the design's §5 table lists it.
- **N3. Frames.** 16 candidates reuse earlier names, 12 of them within the all-keep C₃ (115 Dora, 118 Gina, … 139 June). That goes against §3 l.69, "the names are new". The advisory reciprocal flags of l.74–75 are missing for 121 dressed, 124 hired, 138 taught, 145 fed and 148 calmed. G7 is not affected.
- **N4.** `md2.shares` (`read_chain.py:281–282`) divides directly. I checked that `Δc_full = 0` raises `ZeroDivisionError`, which becomes a model incident. Use `ri.ratio`.
- **N5. Cross-checks are missing.** `confirm` does not validate C₃'s structure (36 distinct frames, `p_t = p_c + 1`, the cue ids). `lock` and `confirm` never check the lock's models against the MD-2 and discovery records. `discover` skips `require_unchanged_since(contract)` and the `inputs_sha256` binding that 102 had.
- **N6.** The J-round accounting goes into a pseudo-phase, `state["phases"]["accounting"]` (`run.py:638`). The discovery record has no ledger digests and no G3 maximum.
- **N7. Edge cases are fine.**
  - Identical head sets under different names run separately with distinct tags (70M: R0=R1=R5=R6; 160M: B-1L = B-1L-3).
  - No arm is empty or equal to T, and ALL-LAYERS has 16 heads per stage on 410M.
  - Runtime: `confirm` runs about 3.4k–4.1k prompts. `discover` runs about 17.4k 410M prompts; 102's 12.4k-run 160M discovery took 15 minutes.
- **N8.** `layer_set` fills "MD-1's 3-head prefix" with heads below the attention floor, which MD-1's own prefix does not. State which is meant.
