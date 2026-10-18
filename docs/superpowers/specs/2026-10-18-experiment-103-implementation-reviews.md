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

## Re-check of revision 4 (`5eefadf`) and its implementation (`723e4ea`), 2026-10-18: READY WITH CHANGES, 0 BLOCKERs, 6 SHOULDs, 15 NOTEs; source sha256 `f0ac84c34e856099068d1ae46a49666f9bce0c5f61093752686dbeb3f7f70f6d` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103 implementation re-review (HEAD `723e4ea`; design revision 4 at `5eefadf`), 2026-10-18

## What I reviewed and ran
- **Read:**
  - design revision 4, and its diff from `98ee67a`;
  - the implementation review of `50a5294`;
  - all of `run.py` (1,949 lines), `read_chain.py`, `launch_103.py` (and its diff from `50a5294`), both test files, and the uncommitted `human-linguistic-check.json`;
  - from 102, compared where 103 ports them: `_md1`, `_recover_interrupted`/`_restored`, `retrodict`, `discover`, `confirm`, `_phase_failure` and the post-closure `chain_diagnostic.py`.
- **Ran** (outputs are in this folder):
  - The tier-B tests: 51 passed, 1 skipped (63 s).
  - The pinned-70M rehearsal: passed (119 s). R0 and R1 reproduce 102's archive bit for bit; the tables, G3 and the L0 check hold; it returns T₇₀; C₃'s measure gives the committed singleton.
  - `run.py validate`: exit 0.
    - Pins p70, p160 and p410 verify; 77/77 candidates are eligible; the reserve is [100…112].
    - G7 has 48,245 sequences. 102's ledgers: 12 authenticated, `contract|p160|a1` unauthenticated.
    - The human check is NOT committed: 44 kept, 40 flagged.
  - Scratch scripts:
    - `h1`: the check, row by row.
    - `h2`: the freeze's selection, copied from `Runner.freeze`, run with the pinned tokenizer and the production G7. No model is loaded and nothing is written.
    - `h3` and `h4`: names and verbs.
    - `s1` and `s2`: 11 failure scenarios on TinyPlural worlds rooted in this folder.
- **Not run:** any production phase, the launcher, Pythia-160M or Pythia-410M. Afterwards `git status` was unchanged (only the untracked check), and `outputs/experiment-103/` was still empty.

## Verdict: READY WITH CHANGES (0 BLOCKERs, 6 SHOULDs, 15 NOTEs)
- **Previous findings:** both BLOCKERs are resolved and 13 of the 16 others are too. S1 and S3 are partly resolved; their remainders are new S-2 and S-1. N5's remainder is new S-3.
- **Sound as implemented:**
  - MD-2 (§4); the statistics and labels (§6);
  - G0, the L0 check and G3;
  - the run marks and their recovery; the end of the 410M part; the per-model confirm and the report's recomputation.

  I found no defect that a production run is certain to hit.
- **The order of the fixes:**
  - before the freeze: S-5, and the user's look at the linguistic advisory below;
  - before `retrodict`: S-1 and S-4 (and N-1, N-9, N-10);
  - before `lock`: S-3;
  - for the way `discover` and `confirm` are launched: S-6;
  - before `confirm`: S-2.

## The previous review's findings
| # | status | evidence |
|---|---|---|
| B1 G0 | RESOLVED | `run.py:1155–1162`: R0's slices, `ref`/`two` logits and contrasts are saved. `1171–1197`: R1, with the L0 check at `1194–1195`, then saved. `1126–1132`: each J round's contrasts go to `saved["joint"]` and are saved. `1466–1476`: discover reloads its file and re-derives the record (canonical JSON; `IncidentError` on any difference). `1292–1305`: retrodict does the same for its joint rounds. |
| B2 MD-1 prefixes | RESOLVED | `run.py:989–995`: the 2- and 3-head prefixes on the largest stage, with no fill (`read_chain.py:188–194`). `1210–1211`: round `JM`. `1054–1061`: recorded with D1 and D2. `1104–1107`: `MD1-3`, for a single-stage T too. |
| S1 confirm | PARTLY | (a) The preflight runs before the mark (`run.py:1605–1626`): snapshots, runtime and versions, the discovery record, C₃'s structure, the lock re-derived, the G7 barrier. But a failure or a Ctrl-C after the mark and before a model's ledger still voids models (S-2, N-8). (b) `1654–1663` and `_recover_confirm` (`562–576`). (c) `1625`. (d) The discovery record is read in the preflight (`1614`). |
| S2 contract | RESOLVED | `run.py:915–927`: the third failure writes an incident discovery record and ends the 410M part. `1254–1255`, `1541` and `1514`: retrodict, lock and confirm go on for H3/H4 (tested; scratch `s2`). `514–527`: an interrupted attempt is counted. `881–885`: the ledger is written inside a `try` and withdrawn on failure. |
| S3 retrodict | PARTLY | `run.py:1227–1246`: `--defect-review`; a fix is required except after an interruption; version and thresholds are fixed; the cap is 2. `1326`: `stop is None` is required. `1393–1394`: a missing diagnostic set is a mismatch. But 70M's table mismatches are never counted (S-1). |
| S4 recovery order | RESOLVED | The record before the state (`run.py:1487–1491`, `1496–1499`); run ids (`466–471`); restoration (`551–557`); the incident record under the run's own commit (`558–559`, from `info["base"]`). A minor remainder is N-4. |
| S5 robustness map | RESOLVED | `read_chain.py:197–229`, called at `run.py:1074–1075`: §4.6's ten cells, one rule per cell; an unmeasured cell keeps its stages and paths. |
| S6 reporting | RESOLVED | `run.py:1825–1922`: the scores and the answer are recomputed from `confirm/*.pt` (a refusal on any difference). Bootstrap intervals per arm and share (`read_chain.py:396–414`); LOO; the ALL-LAYERS comparison; the R sets; `MD1-3`; MD-1's rule; the predictions; the discovery's stages, curve, prefixes and map. Minor remainders are N-6 and N-13. |
| S7 tests | RESOLVED | 18 TinyPlural-world tests (`tests/test_experiment_103_runner.py:423–756`) and the `__post_init__` guard (`run.py:287–300`). Gaps are listed in N-14. |
| S8 labels | RESOLVED | `run.py:1779–1795`: the H4 and H3 labels exactly as §6.7. `1812–1820`: baselines from row 4 on, with `NOT_TESTED`. `1584`: an incident renders as "incident (an incident)". |
| N1 | RESOLVED | `launch_103.py:1–31` and `256`. Its self-test evidence is stale (N-10). |
| N2 | RESOLVED | `validate` rebuilds G7 and authenticates 102's ledgers (`run.py:672–693`, `736–747`). |
| N3 | RESOLVED | Design §3 l.75–77 is corrected (20 candidates reuse a name; I verified the count). Flags were added for 121, 124, 145 and 148 (`run.py:152`). |
| N4 | RESOLVED | `read_chain.py:327–332` uses `ri.ratio`; a zero shift gives NaN, tested. |
| N5 | RESOLVED | C₃'s structure (`run.py:699–706`, `1618–1619`); the lock re-derived in confirm (`1615`); `require_unchanged_since(contract)` and `inputs_sha256` in discover (`1421`, `1440`). The cross-digests are still never re-checked (S-3). |
| N6 | RESOLVED | `saved["accounting"]` per round; the discovery record's ledger digests and `g3_max` (`run.py:1477–1480`). |
| N7 | still holds (no action) | For example, 160M's B-1L and `MD1-3` are the same set {L03.H01, L03.H02, L03.H06}, run under separate tags. |
| N8 | RESOLVED | `md1_prefix` has no fill, for `JM` and `MD1-3`. B-1L keeps its fill, as §6.3 states. |

## Checked and sound (new or changed code)
- **MD-2 steps 1–5:**
  - drops with R_c(L) := 0;
  - stages with Δ ≥ 0.05, the largest first, ties to the lower layer;
  - candidates with attention ≥ 0.1, ranked by D1 singleton;
  - a head is added while the coverage is below 0.5, only if its s_h > 0, up to 3 heads;
  - skipped stages are recorded; caps of 6 stages and 8 heads;
  - j* on D1 ≥ 0.70; the second pass only without a j*, filled to 3 positive heads; replication on D2 ≥ 0.60.
- **`J2` measures only the second path's new sets.** `decide` and the run plan use the same medians.
- **Comparison sets and arms:**
  - R: per-layer pools with a fallback, without replacement within a set, one seeded generator;
  - B-1L: the layer with the largest summed top-|T| singletons, ties to the larger drop;
  - B-DLA, B-ATTN and B-TOP, with COINCIDES;
  - LOO, `MD1-3` and ALL-LAYERS.
- **§6:** CARRIES and its two partial labels; weak frames are −∞ and count as losses; the margin is strict (`> 0.10`); the binomial is exact; gatekeeping, then Holm within the decisive and the baseline families; the precondition is 30. `answer_410` applies rows 1–9 in order; the suffix goes on rows 5–9 and on H3's rows 5–9.
- **Retrodiction:** the four 160M sets and MD-1's prefixes are compared with the diagnostic's and round 2's arithmetic, step for step (`chain_diagnostic.py:82–95` vs `run.py:1010–1014`). The 1e-9 match is attainable.
- **Downstream of a stop:** in scratch `s2`, all of these give the right labels and render:
  - BEHAVIOR_ABSENT on 410M, end to end;
  - synthetic NOT_REPLICATED, NO_STAGE and NO_COMPACT_READ records through lock, confirm and report.

  Also, the confirm barrier refuses before the mark (s2 I), and a RuntimeError in one model leaves the others' labels (s2 J).
- **JSON:** every record goes through `encode_nonfinite` (idempotent) and the state through `json_safe`, so `canonical_json(allow_nan=False)` cannot raise. The report's comparison of normalized scores round-trips exactly.
- **Memory and disk:**
  - Logits are kept as `[vocab]` at `p_t` only (`plural_mechanism.py:753`).
  - Discover holds about 0.35 GB of slices, 0.7 GB with the G0 reload, plus 1.6 GB for 410M in fp32.
  - The `.pt` is rewritten about 5 times atomically, needing about 0.7 GB of transient disk. This fits 8 GB of RAM and 11 GiB of disk.

## New findings

### SHOULD
**S-1. A 70M table mismatch in `retrodict` is withdrawn, not counted** (§4.7 l.179–185; §5 l.227–230).
- **Where:** `run.py:1285–1291` match attention, singletons and DLA for 70M before its first ledger (`…|J1`, written at `1203`). `run.py:1313–1315` withdraws and re-raises any error that comes before a ledger.
- **Scenario** (reproduced, `s1` A): a committed DLA value off by 1e-3 raises `MismatchError`.
  - No attempt, incident or attempt file is recorded; `main` prints `INCIDENT` and returns 2.
  - The next `retrodict` is again a "first" attempt, with no review, as often as one likes.
  - 160M's identical check (after 70M's ledgers) is counted. So the rule "a second unexplained mismatch ends 103" can be bypassed for 70M's tables.
- **Fix:** before a ledger, withdraw only non-`MismatchError` errors, so a table mismatch is a recorded `mismatch` attempt. Add a test.

**S-2. An interruption or failure before any confirm ledger spends `confirm` with zero runs** (§5 l.213: "with no ledger of that run, the run is withdrawn (nothing ran)").
- **Where:** `run.py:1636–1662` catches every exception per model, including `self.load` (`1637`), which runs before the model's ledger (`1645`). A `KeyboardInterrupt` marks the current and every later model as incidents, and the result is written (`1663`).
- **Scenario** (`s1` B): Ctrl-C while 70M loads.
  - `confirm-result.json` holds three incidents and every label is `NOT_EVALUABLE_INCIDENT`. No C₃ prompt ran, and `confirm` refuses for good.
  - A kill at the same moment would be withdrawn by `_recover` (`507–509`), so the in-process path is worse than a kill.
  - 102 withdrew a failure before its ledger (`_phase_failure`, 102 `run.py:2448–2455`).
- **Fix:** in the handler, if no `confirm|` ledger exists yet, call `_withdraw(state, "confirm")` and re-raise.
- **Optional design change:** treat a later model whose ledger was never written as not run, rather than as an incident. The current behaviour is per design (§5 l.241).

**S-3. The records' cross-bindings are never re-checked after `discover`** (N5's remainder).
- **Where:** `lock` (`run.py:1527–1545`) and confirm's preflight (`1613–1616`) build and re-derive the lock from `md2-record.json` and `discovery-410m.json`. Neither checks:
  - the discovery's `md2_record_sha256`, `contract_sha256`, `confirmation_sha256` or `inputs_sha256` against the current files and inputs;
  - the MD-2 record's `run` and `attempt` against the state's last retrodiction (only `discover` checks this, `1435`).

  `require_unchanged_since` covers scientific paths only; these records are not scientific paths. Confirm also scores C₃ with `inputs.nouns` (`1617`, `1638`) without checking `inputs_sha256`.
- **Scenario** (`s1` F): `md2-record.json` is edited after discover (160M's R0 set to T) and committed. `lock` returns 0 and binds the edited file; confirm re-derives the same lock and runs it.
- **Fix:** in `lock` and in confirm's preflight, require:
  - the discovery record's digests to equal the files (for a record written by discover; `_maybe_end_410`'s record has none);
  - the MD-2 record's `run` to be the state's last passed attempt's;
  - both records' `confirmation_sha256` to equal the state's;
  - `inputs_sha256` to equal `inputs_digest(inputs)`.

**S-4. The design contradicts itself on `MD2_RETRODICTION_FAILED`.**
- **The two rules:**
  - §4.7 l.174 ("otherwise stop `MD2_RETRODICTION_FAILED`, and 103 ends") and §6.7 l.328 end 103 at the first failure.
  - §5 l.227–230 allows one reviewed fix after a failure and ends 103 at the second.
- **The code follows §5** (`run.py:1220–1225`, `1240–1246`; the log at `1343` says "103 ends unless a reviewed defect fix explains it").
- **Why it matters:** this is the positive-control precondition. The permissive reading lets a code change follow a failed 70M retrodiction.
- **Fix:** state one rule in §4.7 and §6.7 (for example "ends 103 unless one reviewed defect fix (§5) explains it"), or make the code end 103 at the first failure.

**S-5. Two of the design's statements about C₃'s verbs are factually wrong** (§9 l.386–388; §3 l.97–98).
- **§9** says "D includes verbs with animate objects (fed, groomed, hugged, …)".
  - D's 33 verbs are: arranged, baked, bought, brushed, bundled, carried, carved, counted, displayed, dried, folded, gathered, hauled, labeled, lifted, loaded, mixed, packed, painted, piled, rinsed, scrubbed, served, shipped, sliced, sorted, stacked, stored, tasted, tied, trimmed, washed, wrapped.
  - fed, groomed and hugged occur in 102's C and reserve, not in D.
  - Five of C₃'s 33 verbs are D's: baked, bought, packed, sliced, stored.
  - The real difference: D keeps verbs the strict rule would flag (carried, painted, scrubbed, served, washed, …), and C₃ excludes them.
- **§3**'s "Every C₃ verb then takes only inanimate objects" overstates: stirred, packed and bought can take animate objects (see the advisory).
- **Fix:** correct both before the freeze. §9 is the limitation a C₃ failure would be read against.

**S-6. `discover` and `confirm` outlast a foreground tool timeout, and a timeout kill voids 410M** (operational).
- **Estimate:**
  - 102's 160M discover took 14.7 min for about 12.4k runs (its launcher record). 410M costs about 3.5× more per run, and 103's discover runs about 17.4k: R0 144, R1 17,280, J1 ≤ 432, J2 ≤ 432, JM ≤ 144. That is roughly 60–90 min.
  - Confirm runs about 1.0–1.7k runs per model: roughly 10–15 min. 102's confirm took 4.7 min.
- **Scenario:** a foreground Bash call (10-min cap) or a closed terminal kills the process mid-run. `_recover` records an interrupted incident, and the 410M answer is `NOT_EVALUABLE_INCIDENT`; discover never re-runs and confirm runs once.
- **Fix:**
  - Launch both detached (`run_in_background`, or `nohup … &` under `caffeinate -i`) and poll the state.
  - Before discover, estimate the time as the contract's `timing.forward_median` times the run count.
  - In confirm, free the previous model before loading the next (N-8).

### NOTE
- **N-1. Two small crash windows loosen the attempt rules.**
  - (a) `run.py:1321–1323`: `record_incident` writes the state with status `incident` (mark cleared) before status `ended` is written. A kill in between allows a third retrodiction, because `retrodict_kind` trusts `status == "ended"` (`1234`). Fix: set the status before calling `record_incident` (it keeps `ended`), and count mismatches from the attempts.
  - (b) `896–902`: a kill after a contract stop, before its state write, is recovered as `interrupted`, which re-runs with a review only.
- **N-2. `report`, `validate` and `freeze` never settle an interrupted run**, although §5 l.212 says any phase does.
  - After a killed confirm, `report` writes "No confirmation result exists yet." (`s1` E), and the launcher's sentinel refuses a second `confirm` at the same HEAD.
  - `lock` settles it (then refuses).
  - Fix: call `self._recover(state)` at the start of `report`, or document `lock` as the call that settles.
- **N-3. A key collision drops the setup from two records.** `run.py:1332` and `1460` write `"setup": self.setup_record()`, but `**self.provenance()` comes after it and overwrites it with `"setup": self.setup.name` (`423`). So `md2-record.json` and `discovery-410m.json` carry only the name (`s1` F shows `'test'`), not the D ids, split, thresholds, precondition or expected sets. Fix: rename one of the two keys.
- **N-4.** `_maybe_end_410` (`923–924`) stamps HEAD's provenance on the incident discovery record. That includes when `_recover_contract` runs it at a later HEAD. Use the failed attempt's commit.
- **N-5.** For 70M, `match_committed` checks that the expected {L03.H04} was measured (`1373–1376`), not "70M's T_1" (§4.7 l.181). A 70M output whose T_1 is another set is recorded as `mismatch`, not `MD2_RETRODICTION_FAILED` (`s2` K). Both count toward the cap; only the label differs.
- **N-6.** `bootstrap_interval` takes indices 249 and 9750 of the 10,000 sorted medians (`read_chain.py:412–413`). Nearest rank, ⌈pN⌉, gives 249 and 9749. Negligible; state the convention or use `ceil(p·N) − 1`.
- **N-7.** §5 l.231 says an interrupted retrodiction is "never restored". The code restores a completed attempt from its verified attempt file (`533–539`), as §5's general rule (l.214) says. Align the text.
- **N-8. Confirm loads the next model while the previous one is still in memory.** `model` and `ex.model` keep the previous model referenced while the next loads (`1637`, `1645`): 160M plus 410M (an fp16 file, fp32 in memory) on 8 GB. A load failure after the mark voids 410M with none of its runs done (`s1` C; by design, §5). Fix: `del model, ex` and `gc.collect()` at the end of each iteration.
- **N-9.** `retrodict` checks both runtimes before its mark (`1270`), but 160M's snapshot only inside `self.load`, after 70M's joint rounds (`1287`). An environment failure there is an `incident` attempt (`s1` D), which only a committed scientific change can clear. Fix: verify both snapshots before `_begin`.
- **N-10. The launcher's self-test evidence is stale.**
  - `723e4ea` added `retrodiction-a*.json` to the allow-list (`launch_103.py:50–51`; `50a5294` would have refused every attempt file) and a probe for it (`188–189`).
  - The committed `self-test-2026-10-17/self-test.json` predates both: it has 7 probes and none for the attempt file.
  - Re-run `--self-test` and commit it before `retrodict`.
- **N-11. Design wording:**
  - (a) Row 1 (l.318) counts "any incident in a 410M phase (`contract`, …)", but §5 lets the contract re-run after an incident.
  - (b) A G0 failure in `report` (`1849–1854`) is a refusal, not an incident, although row 1 lists G0.
  - (c) `COINCIDES` is reported even when gatekeeping fails (`1819–1820`); state which takes precedence.
  - (d) §4.6 says the plain runs' logits are saved; only the `ref`/`two` logits are (`1156`; all runs' digests are saved).
- **N-12.** `arms()` (`1105`) and `comparison_sets`, `random_same_layer` and `one_layer_baseline` (`read_chain.py:274–310`) use the module's `ATTENTION_MIN`, while `joint_plan` uses the setup's (`982`, `993`). They are equal in production; only a test world mixes the two.
- **N-13. Reporting:**
  - DLA needs 410M's weights, so an integrity review cannot recompute the discovery without loading 410M. Save `ū`, `γ` and `eps` (or the per-frame DLA) in the `.pt`.
  - H4's predicted minimum `rec` (0.75) is printed (`1903–1904`), but no measured minimum is computed.
- **N-14. Test gaps.** No test covers:
  - S-1 (a table mismatch) or S-2 (an interruption before the first confirm ledger);
  - discover's G0, G3 and L0 incidents;
  - the contract's `rebind`;
  - an `MD2_RETRODICTION_FAILED` attempt;
  - `report` after a killed confirm;
  - a stop discovery through lock, confirm and report (I ran these in scratch and they work).
- **N-15.** The 410M contract keeps 102's `BACKWARD_FAILED` stop (`read_transfer.py:2029–2049`), although MD-2 runs no gradient. A 410M backward failure would stop the contract for a reason MD-2 does not need. Low risk.

## The human check's integrity (uncommitted file): FAITHFUL
- **Rows:** 84 (7 reserve frames and 77 candidates). Every text equals `RESERVE_TEXTS` and `CANDIDATES`.
- **Flags:** 40 `flag` rows, which are exactly `AI_FLAGS`, which is the union of the user's three answers (12 + 4 + 22 + the 2 on 179 and 189).
  - Each reason is "AI flag upheld by the user: <AI_FLAGS[n]>".
  - `ai_flag` and `ai_flag_round` equal `AI_FLAGS` and `FLAG_ROUNDS`.
- **Keeps:** 44 `keep` rows, each with an empty reason and no AI flag.
- **Extra keys:** the reserve rows carry `source`. Row 138 carries a `review_note` (the reciprocal reading of "taught"); the validator ignores it.
- **The method field** quotes the three answers verbatim.
- **Not committed yet:** `freeze` refuses until it is committed.
- **The freeze would build exactly the designed C₃.** I copied the selection from `Runner.freeze` (`790–815`) and ran it with the pinned tokenizer and the production G7 (48,245 sequences; no 103 ledgers):
  - **C₃:** 101, 105, 110; then 113, 114, 115, 118, 120, 122, 125, 130, 133, 140, 141, 142, 143, 152, 154, 155, 158, 159, 160; then 166–178 and 180 (36 frames).
  - **Checks:** `check_c3` passes. Of the 144 sequences, none was executed and none is in D. The only overlap with 102's guard is the three reserve frames, which only `confirm` unguards.
  - **Rejected:** 100, 107, 109 and 112 as "not kept in both checks"; the 35 flagged candidates up to 180 as "flagged". The loop stops at 36 frames, before 189.
  - **Spares:** 181–188 (8 kept rows) remain.

## Linguistic advisory (an AI opinion; the user decides)
Measured against the strict rule as the 22 added flags applied it (carried, pulled, removed, soaked, painted, crossed or chained one another), these kept C₃ rows are comparable:
- **Likely:** **113 "stirred"**: "stirred one another (to action)", "stirred the sleepers". This is an ordinary animate object.
- **Borderline:**
  - **118 and 142 "packed"**: "packed the children into the car", like the flagged "carried" and "removed".
  - **125 "climbed"**: "the puppies climbed one another".
  - **158 "sliced"**: "sliced one another" in a fight, like the flagged "chained".
- **Weak:**
  - 105 "bought": players or slaves; "bought one another drinks" is the excluded indirect use.
  - 159 "chopped"; 152 "opened"; 174 "printed" (fingerprinting); 101 and 133 "planted" (a spy).
- **Adjectives:** none has an established "the + adjective" reading for people, like the flagged gifted, guilty or sad. There are rare plural-noun uses (133 tropicals, 167 metallics, 178 organics, 101 lovelies, 105 "a silly") and a nonstandard adverb use of 130 "terrible". All low risk.
- **Consequences:**
  - Even with no new flag, "every C₃ verb takes only inanimate objects" is not literally true (S-5).
  - Flagged rows are replaced from the 8 spares (181–188), so up to 8 more flags fit without a shortfall. Among the spares, 186 "assembled" and 187 "shipped" take animate objects only weakly, in phrasal uses.
  - Any change needs a new committed check before the freeze, and an update to §3 l.69–70.
- Within C₃, packed, planted and rented each occur twice.

## Focused verification of `9c18253` (design revision 5 at `5a313d9`), 2026-10-18: GO (5 SHOULDs resolved, S-5 partly, S-6 deferred as operational; 7 NOTEs V-1 to V-7); source sha256 `11744d6c584f7b4921bc11d84b455774722fbd606b94da78eb8f3186b4fb3a7c` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: verification of `9c18253` (design revision 5 at `5a313d9`) against the re-check of `723e4ea`, 2026-10-18

## What I verified and ran
- **Read:**
  - the design diff from `723e4ea` to `5a313d9`;
  - the code diff from `5a313d9` to `9c18253` (`run.py`, `read_chain.py`, the tests, the launcher and its new self-test);
  - the reviews file;
  - the uncommitted `human-linguistic-check.json`.
- **The recorded re-check is verbatim:** the text in `2026-10-18-experiment-103-implementation-reviews.md` (from l.137) is byte-identical to my `REVIEW.md` (sha256 `f0ac84c3…`, as cited).
- **Ran** (outputs are in the scratch folder `exp103-recheck/`):
  - **The tier-B tests:** 57 passed, 1 skipped (128 s).
  - **The pinned-70M rehearsal:** passed (165 s). It compares 2,736 contrasts bit for bit with 102's archive (R0 144, R1 profile patches 864, R1 head patches 1,728), not 3,888 as the message says. G3, the L0 check, T₇₀ and C₃'s measure also hold.
  - **`run.py validate`:** exit 0. The human check is NOT committed: 39 kept, 45 flagged.
  - **Scratch scripts:**
    - `v1`: the check, row by row.
    - `v2`: `Runner.select_c3` with the pinned tokenizer, the production inputs and G7.
    - `s3`/`s4`: my re-check's failure scenarios replayed at `9c18253`, plus new edge cases, on TinyPlural worlds in scratch.
- **Not run:** any production phase, the launcher, 160M or 410M. `git status` is unchanged (only the untracked check) and `outputs/experiment-103/` is empty.

## Verdict
- **(a)** 5 SHOULDs are resolved; S-5 is partly resolved (one stale count); S-6 is deferred as stated (operational).
  - Of the 15 NOTEs: 11 are resolved and 2 partly (N-6, N-14). N-1 is resolved in part (a); N-1(b), N-12 and N-15 are deferred as stated.
- **(b)** I found no new defect on the single-shot paths: discover, confirm, their recovery and their bindings. There are 7 minor NOTEs (V-1 to V-7).
- **(c)** The human check is faithful to all four answers, and `select_c3` gives exactly the stated C₃.
- **(d)** All tests pass.
- **Go / no-go:** **GO** for committing the human check (fix one word first, V-3), then `freeze`, `contract` and `retrodict`. Before `retrodict`, I recommend landing the small code NOTEs V-1, V-4 and V-5 in one commit, because any change to `src/` or `run.py` after the MD-2 record would force a reviewed defect re-run of `retrodict` and a contract rebind (V-7).

## (a) The re-check's findings
| # | status | evidence |
|---|---|---|
| S-1 | RESOLVED | `run.py:1335`: a `MismatchError` before a ledger is recorded as a counted `mismatch` attempt; other errors are still withdrawn. Design §5 l.248–249. Test `tests/…:828`. Replay (scratch) as expected. |
| S-2 | RESOLVED | `run.py:1708–1710`: with no `confirm|` ledger, the run is withdrawn and the error re-raised. Design §5 l.260–261. Test `:845`. Replay `s3` B′: a Ctrl-C while 70M loads leaves no `confirm` phase and no result, and confirm then runs. An interruption while 160M loads, after 70M completed, still voids 160M and 410M, as §5 l.268–269 states (by design). |
| S-3 | RESOLVED | `check_bindings` (`run.py:1535–1555`) runs in `lock` (`1593`) and in confirm's preflight (`1669`). Discover's block now carries `run` (`1517`, `1525`, `557–563`). Replays: an MD-2 record edited after discover is refused ("bindings differ … md2_record_sha256", `s3` F′), and so is an edited contract (`contract_sha256`, `s3` F2). The incident record of a killed discover passes, then lock and confirm run (`s4`). No repository test covers the refusals (V-6). |
| S-4 | RESOLVED | §4.7 l.189–190, §6.7 l.356–357 and §5 now state one rule. The code is unchanged (it already followed §5). Test `:866`. |
| S-5 | PARTLY | §3 l.103–107 and §9 l.416–419 are corrected, but §9 l.418 still says "5 of its 33 verbs are D's (baked, bought, packed, sliced, stored)". After the fourth answer, C₃'s 33 verbs include neither packed nor sliced; only 3 are D's (baked, bought, stored; script `v2`). See V-2. |
| S-6 | DEFERRED, as stated | Design §14 l.493: discover and confirm are launched detached and polled. Discover is still about 60–90 min (R1 runs 17,280 410M runs); confirm is about 10–15 min. Retrodict took 3.5 min in 102; detaching it too is cheap. |
| N-1 | (a) RESOLVED; (b) DEFERRED, as stated | (a) `run.py:1343`: the status is set before `record_incident`. `1250`: the cap is counted from the attempts. Replay `s3` K: a lost `ended` status still refuses a third attempt. (b) Unchanged. A stop masked as an interruption re-runs with a review only; it recurs and is counted. |
| N-2 | RESOLVED | `run.py:1888–1889`: `report` settles first (test `:607`). Replays: `s3` E′ (a killed confirm) and `s4` (a killed discover with no record) are both settled by `report`. |
| N-3 | RESOLVED | Provenance now carries `setup_name` (`run.py:426`). The full `setup` is in the MD-2 record (`1356`) and in the discovery record (`1487`), verified in scratch records. |
| N-4 | RESOLVED | `run.py:935` uses the failed attempt's commit. |
| N-5 | RESOLVED | `run.py:1394–1400` checks 70M's T₁ (the first greedy set). Test `:866` now ends in `MD2_RETRODICTION_FAILED`. |
| N-6 | PARTLY | `read_chain.py:412`: `tail = (1−0.95)/2 = 0.025000000000000022`, so `ceil(tail·N) − 1` = 250. Nearest rank (⌈pN⌉ = 250) is index 249: the lower bound is now one rank high. The upper bound is right (9749). See V-1. |
| N-7 | RESOLVED | §5 l.250–251. |
| N-8 | RESOLVED | Confirm frees each model and collects (`run.py:1719–1721`). Retrodict frees 70M's model and archive before 160M's (`1332–1333`). R0 now keeps only what MD-2 reads, about 0.13 GB for 410M. The capture path is unchanged (`capture_prompt` always forces `use_attn_result`), and the rehearsal confirms it bit for bit. |
| N-9 | RESOLVED | `run.py:1287–1290`: both snapshots and archives are checked before the mark. |
| N-10 | RESOLVED | `evidence/self-test-2026-10-18/self-test.json`: 8/8 probes, including `retrodiction-a1.json`. |
| N-11 | RESOLVED | (a) Row 1, l.346. (b) l.358–359; the code still refuses, which is the stated policy. (c) l.318. (d) l.163–169. |
| N-12 | DEFERRED, as stated | Equal in production. |
| N-13 | RESOLVED | The DLA inputs are saved (`run.py:1496`; seen in a scratch `.pt`). The report gives the measured minimum `rec` (`1965–1966`). |
| N-14 | PARTLY | Added tests: S-1, S-2, a rebind, two `MD2_RETRODICTION_FAILED` attempts, a stopped discovery end to end, discover's G3 and G0 incidents, and `report` settling a killed confirm. Still missing: the `check_bindings` refusals and an L0-check incident (V-6). |
| N-15 | DEFERRED, as stated | Low risk. |

## (b) New defects on the single-shot paths: none; minor NOTEs
**Checked and sound:**
- **R0's reduced captures.**
  - `tables` and `dla` read the attention at `p_t`, the heads and the last `RESID_POST` at `p_t`.
  - R1 reads `RESID_PRE` at `p_c` and `p_t` and the heads; the J rounds read the heads.
  - All of these are still captured, and nothing reads other positions.
  - `capture_prompt` forces `use_attn_result`, so `three` and `many` take the same forward. The L0 check compares two runs that both use it.
- **`check_bindings`** cannot refuse a normal flow:
  - a discover result or a discover incident (in process or recovered): bindings and `run` present;
  - the 410M part ended by the contract: no `md2_record_sha256`, so the check is skipped.
- **S-2's withdrawal can happen only before any `confirm|` ledger,** so the loop never continues past it, and it matches `_recover`'s withdrawal of a killed run.
- **`select_c3`** keeps the freeze's logic unchanged.

**NOTEs:**
- **V-1 (N-6).** `read_chain.py:412` gives index 250 for the lower bound, where nearest rank gives 249. Use exact arithmetic, for example `tail = (Fraction(1) - Fraction(str(level))) / 2`, then `ceil(tail*N) - 1`. It has no force; fix it before `retrodict` (see V-7).
- **V-2 (S-5).** §9 l.418 should read "3 of its 33 verbs are D's (baked, bought, stored)". This is a documentation fix, and the freeze does not depend on it. Within C₃, mapped (122, 184), planted (101, 133) and rented (143, 160) each occur twice.
- **V-3.** The check's `method` begins "decided in three answers" but records four. Change it to "four" before committing; the freeze binds the file by sha256.
- **V-4.** `render_preregistration` (`run.py:1642`) writes "design revision 4 §6" into `preregistration.md`. Use `DESIGN["revision"]`.
- **V-5.** `saved["dla_inputs"]` is computed after `_begin` and outside the `try` (`run.py:1496`). A failure there would leave a mark with no ledger, which the next phase withdraws, so it is harmless. Move it before `_begin`.
- **V-6.** No test covers the `check_bindings` refusals; `s3` F′/F2 show they work. No test covers an L0-check incident.
- **V-7. Sequencing and wording.**
  - `lock` cannot settle a killed discover that left no record: it requires the committed discovery (`run.py:1581`) before `_recover` (`1585`). `report`, `contract` and `retrodict` can settle it.
  - §5 l.228–229 says "`freeze` loads none"; `freeze` does load the state (`run.py:808`), but it refuses whenever another phase exists.
  - Every code change after the MD-2 record forces a reviewed defect re-run of `retrodict` and a contract rebind. So bundle V-1, V-4 and V-5 before `retrodict`, ideally before `contract`.

## (c) The human check (four answers) and C₃: FAITHFUL
- **Rows:** 84. Every text equals `RESERVE_TEXTS` and `CANDIDATES`.
- **Flags:** 45 `flag` rows, exactly `AI_FLAGS`, which is the union of the four answers (12 + 4 + 22 + 2 + the five new: 113, 118, 125, 142, 158).
  - Each reason is "AI flag upheld by the user: <AI_FLAGS[n]>".
  - `ai_flag` and `ai_flag_round` equal `AI_FLAGS` and `FLAG_ROUNDS`. The five carry the new round "the AI re-check's advisory (likely and borderline), shown 2026-10-18".
- **Keeps:** 39 `keep` rows, each with an empty reason and no flag fields.
- **Extra key:** only 138's harmless `review_note`.
- **Method:** it quotes all four answers verbatim, including "Flag the 5 likely/borderline (Recommended)" and its description. Only the "three answers" wording is off (V-3).
- **`Runner.select_c3`** with the pinned tokenizer and the production G7 (48,245 sequences; 77/77 eligible):
  - **C₃** = 101, 105, 110, 114, 115, 120, 122, 130, 133, 140, 141, 143, 152, 154, 155, 159, 160, 166–178, 180–185. This is exactly the stated set.
  - **Checks:** `check_c3` passes. Of the 144 sequences, none was executed and none is in D. The only overlap with 102's guard is reserve 101, 105 and 110, as before.
  - **Spares:** 186, 187 and 188.
- **Advisory (an AI opinion):** the new rows 181 sipped, 183 wrung and 184 mapped take inanimate objects. 182 scraped and 185 docked are at most weak, like the kept weak rows. I recommend no further flags.

## (d) Tests
- `tests/test_experiment_103_runner.py` and `tests/test_read_chain.py`: 57 passed, 1 skipped (the rehearsal, which needs its switch).
- The rehearsal, run with `NEURAL_DECOMPILER_RUN_PYTHIA_SMOKE=1`, passed.

## Go / no-go
- **Commit the human check: GO,** after changing "three answers" to "four answers" (V-3).
- **`freeze`: GO** once the check is committed. It will build the C₃ above and refuses otherwise. V-2 is a documentation erratum to fix before `lock`.
- **`contract`: GO.** It runs neutral prompts and can be re-run.
- **`retrodict`: GO.** S-1, S-4, N-1(a), N-9 and N-10 are in place.
  - Recommended first: one commit with V-1, V-4 and V-5 (and V-6's tests if wanted). After the MD-2 record, every code change costs a reviewed defect re-run and a rebind.
  - Retrodict is short but can be run detached as well.
- **Before `discover` and `confirm`:** S-6 (a detached launch, polled).
