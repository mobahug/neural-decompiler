# Experiment 105 implementation reviews

Every review here is an AI review (Claude), not human validation.

## Review of design revision 3 (`bbf2ac5`) and the implementation at `151a7a2` (2026-10-19): READY WITH CHANGES, 0 BLOCKERs, 5 SHOULDs, 9 NOTEs (verbatim)

An earlier attempt at this review died on a network error before producing any output. This is the retry.

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 105: design revision 3 (`bbf2ac5`) and implementation (`151a7a2`), AI review

**Verdict: READY WITH CHANGES.** 0 BLOCKERs, 5 SHOULDs, 9 NOTEs.

**What holds:**
- **The design.** Revision 3 addresses the re-check: 15 of its 19 findings fully, 4 in part.
- **The adapter and the gate work on production data, run through 105's own code:**
  - (a) equals 103's record;
  - every key (b) plans exists in the archive;
  - (e) is feasible end to end: the record is equal, DLA aside.
- **Production checks:** `validate` passes, the 17 tests pass, and all 84 candidates are eligible.
- **The scoring paths** ran on production-shaped plans without error.

**What to fix.** No defect would corrupt a measurement. The SHOULDs are:
- a calibration item that misreports unmeasured cells;
- a preregistered descriptive analysis that is missing;
- an inputs binding the design states but the code does not enforce;
- a once-only-run fragility after `discover`'s runs;
- test coverage of the code that runs only after `discover`.

**Timing.** The runner is frozen from `reproduce` on:
- `discover` refuses any scientific change since the reproduction's commit (`run.py:1310`);
- `lock` refuses any since the discovery's (`run.py:1497`);
- `confirm` binds the runner digest (`run.py:1571`).

So apply the changes before `reproduce`; between `reproduce` and `discover` they cost a reviewed `reproduce` re-run. A defect found after `discover` in the lock, confirm or score code has no fix path short of a new protocol version.

## Re-check status (revision 3 against the re-check of revision 2)

| # | status | evidence and remaining gap |
|---|---|---|
| SA | Addressed | §6(e) and `EXCLUDED_70` = {measurements, accounting, runtime, checks}. Verified: 105's narrower measurement set plus 103's joints gives 103's 70M record minus these keys. |
| SB | Addressed | All 84 rows use with/on/through/against/across/toward, and §4 has a particle flag rule. 303 is now "scraped against" and 360 "struggled with"; the particle spares were rewritten. One weak particle reading remains (358, advisory). |
| SC | Partly | 3/3/6/2 per preposition holds (verified). The re-check's second fix, "report descriptive results by preposition", is in neither the design nor the code (S2). The balance is not re-checked after replacements (N3). |
| SD | Addressed | A token-level rule in `candidate_frames` (validate and freeze); the four occupations replaced. Verified it rejects ` dress` and ` she`. All 161 scored-noun form ids lie in the excluded set, and no prefix contains one. The rule is untested at tier B (S5). |
| SE | Addressed | §8's table is crossed with T₂'s outcome; T2_VS_T410 has its readings; NOT_SPECIFIC is reworded; the noun phrase's role is qualified. Not rendered mechanically (N7). |
| SF | Addressed | The metric excludes swap; 3 GiB and 10 GB; `reproduce` included; `kern.memorystatus_level` recorded; memory logged at each of discover's saves. Purgeable pages overlap other categories (N9). |
| N1 | Partly | The design states the counts, existence, tolerance and policy. The code checks existence and equality but asserts no counts, and an in-round G3 or L0 failure becomes an `incident` (N1). |
| N2 | Addressed | §5; `require_unchanged_since(reproduction)` (`run.py:1310`); tested. |
| N3 | Addressed | Staticmethods taken from `__dict__`; `__slots__` plus `__getattr__`; `MD2Setup` has 3 fields. Gate (a) ran through 105's adapter. |
| N4 | Partly | The rehearsal includes `reproduce`, and the known-answer test passes (EXACT, ranks, Spearman 1, 0.4926). The guard assertion tests only the helper (N2). |
| N5 | Addressed | §4; `g7_sequences(inputs, state)`; D's frame ids resolve through the inputs. |
| N6 | Partly | Alternates are numbered n + 100 (`run.py:109`, `910`). The freeze record does not report moves between halves, which §4 promises (N3). |
| N7 | Addressed, with a gap | The definitions match `discovery_summary`. But §5's "unmeasured cells reported as such" is violated (S1). |
| N8 | Addressed | T2_VS_T410 and the `X_…` labels. |
| N9 | Addressed | The m = 4–8 counts verified (exact one-sided tail, α/(m − i)). |
| N10 | Design only | The shift distribution is verified exactly. "The paired analysis reports results by this difference" is not implemented (S2). |
| N11 | Addressed | No over/about/at/past/into/for/in; a flag rule. |
| N12 | Addressed | `gate_410` copies the captures, replacements, G3 and L0 check, and compares G3 values and logits digests. Every key exists in the archive. |
| N13 | Addressed | §4's wording; `family` in `frames-105.json`. Head verbs that repeat: walked ×3; worked, strolled, hiked, stumbled, competed, hurried, cut, climbed and waded ×2. |

## Findings

### SHOULD

**S1. Unmeasured robustness cells are reported as `NO_READ` (`run.py:1444–1446`, rendered at `run.py:1788`).**
- Design §5, calibration item 4: "unmeasured cells reported as such".
- `md2.robustness_map` marks an unmeasured cell with `decision: None` and an `unmeasured` message (`read_chain.py:224–225`). `discovery_summary` maps that to `core_outcome(None)` = `NO_READ` and drops the message.
- **Verified on 103's committed record**, the known-answer input. The coverage-0.3 cell is unmeasured ("the joint patch of ('L07.H02', 'L17.H04') on D1 was not measured"), and 105 reports it as `NO_READ`.
- On D₂ this would read as "MD-2 stops under this rule". §8 tells readers to read H2 against the robustness cells.
- The known-answer test (`tests/test_experiment_105_runner.py:487`) only asserts membership in a set that includes `NO_READ`.
- **Fix:**
  - set `"h2": "UNMEASURED"` when `cell.get("decision") is None`, and carry `cell.get("unmeasured")`;
  - in the known-answer test, assert that the coverage-0.3 cell is `UNMEASURED` and the other 9 are `CORE_SAME`.

**S2. The preregistered paired analysis is not implemented (`report`/`render_result`, `run.py:1733–1818`).**
- **What the design promises:**
  - §3 "Paired comparisons": T₄₁₀, T₁₆₀ and T₇₀ on C₂ against C₄, plus T₂ against T₄₁₀ in both directions; "The report gives the Spearman correlation and the median paired difference".
  - §1 and §12: results by the p_c shift.
- **What exists:**
  - none of it is rendered, and no per-frame table is rendered either;
  - T2_VS_T410's reverse wins are computed only when its test runs, that is when T₂ CARRIES (`run.py:1667–1670`).
- Adding it after `confirm` means rendering with a runner the lock did not bind.
- **Fix, before `reproduce`:**
  - In `report`, load 104's confirm measurements, verified against 104's `confirm-result.json` digests.
  - Recompute each read's per-frame rec with 104's `recoveries` (the C4- tags) and 104's lock names.
  - Pair the frames through `frames-105.json`'s `paired` numbers and `confirmation-104.json`. Note that 186 and 187 are 103's spares and carry 103's id format.
  - Render the Spearman correlation and the median paired difference per read, split by p_c(template 2) − p_c(template 1) and by preposition.
  - Show T₂ − T₄₁₀ in both directions whenever T₂ ≠ T₄₁₀.
  - Alternatively, amend the design to move the paired analysis to a post-closure diagnostic.

**S3. The inputs binding of §11 is not enforced (`run.py:573–589`, `1153–1158`, `1331–1335`).**
- §11 says the digest of D's frames, labels and nouns equals 103's MD-2 record's. 104 checked this in its lock.
- 105 computes `inputs_sha256` only for its own lock (`run.py:1508`) and checks it only at confirm (`run.py:1577`). Neither `reproduce` nor `discover` checks it, and neither record carries it. The nouns define the contrast `discover` measures.
- It holds today: verified equal to `0e830d6e…`.
- **Fix:**
  - in production `records_103()` (or at the start of `reproduce`, `discover` and `lock`), require `run102.inputs_digest(inputs) == records["md2"]["inputs_sha256"]`;
  - add `inputs_sha256` to `reproduction.json` and to discover's `base`.

**S4. A descriptive failure after the discovery's runs would spend D₂ as an incident (`run.py:1377–1386`).**
- `discovery_summary` (about 60 new lines, running on new data) and the record write both run after the `try` block.
- If either raises, the exception leaves `discover` with the run mark and the ledgers on disk. The next phase's `_recover` then writes an interrupted incident (`run.py:1035–1041`), so a completed once-only discovery would become `NOT_EVALUABLE_INCIDENT`.
- **Fix:** guard the summary, e.g. `try: summary = … except Exception as error: summary = {"error": …}`. The summary is recomputable from the record. My probes found no failing input; this is insurance for a run that cannot be repeated.

**S5. The tests do not reach the code that runs only after `discover` (`tests/test_experiment_105_runner.py:142–165`, `275–331`).**
- **The scoring branches.**
  - In the end-to-end world, T₂ = {L02.H02} and T₄₁₀ = {L02.H03}, and nothing carries. All labels are READ_NOT_REPLICATED or X_READ_NOT_TRANSFERRED, and T2_VS_T410 is NOT_TESTED (scratch probe).
  - So these never execute in the suite: `score_model`'s T₂ specificity, members and selection; the T2_VS_T410 test and its reverse wins; the X family's N-BEST and member tests; and `x_label` rows 4–5 on computed scores.
- **The eligibility rules.**
  - Every world test stubs `candidate_frames` (`tests:164`).
  - So §4's rules are covered only by `validate`'s count: the prefix-token rule, the six prepositions, the paired adjective and verb, and the alternates' checks.
- **Why it matters:**
  - `lock` admits no later fix (`run.py:1497`).
  - A crash in `score_model` during `confirm` voids 410M's C₂ labels after its runs (about 12,700) (`run.py:1609`, `1613–1617`).
- I drove these branches with production-shaped plans (scratch `score_probe.py`) and found no defect.
- **Fix: add two tier-B tests.**
  - **(i) The lock and scores.** Run `lock_models` on 103's committed record standing in for D₂, in six cases: T₂ ≠ T₄₁₀, T₂ = T₄₁₀, T₂ ⊂ T₄₁₀, one head, NOT_REPLICATED, and a behavior stop. Feed synthetic shares through `score_model`, `answer`, `render_preregistration` and `render_result`, and assert the labels (e.g. BEATS with 34 wins; NOT_BEATS with 23 reverse wins).
  - **(ii) The eligibility rules.** Run the real `candidate_frames` with the offline tokenizer on adversarial alternates: ` dress`, ` she`, "over", a repeated occupation, the paired verb.

### NOTE

- **N1. Gate (e) classifies in-round failures as incidents (`run.py:1257–1258`, `1132–1133`).**
  - 103's `md2_rounds` raises `IncidentError` on G3 > tolerance and on the L0 check. `reproduce` records that as `incident`, whose re-run needs only a review. §6(e) calls these an environment mismatch, as (b) does.
  - (e) also asserts neither 2,736 nor 288.
  - The record stores the 410M contract's tolerances, not (e)'s `TOLERANCES_70M`.
  - **Fix:** re-raise as `EnvironmentMismatch` when the message starts with "G3:" or "G0: the L0"; assert the counts in production; record (e)'s tolerance. Low likelihood: 102's 70M G3 maximum is 1.09e-6.
- **N2. The rehearsal's assertions are weaker than claimed (`tests:270`, `290–291`, `308–309`).**
  - `runner.guarded(c2=True, d2=False)` tests the helper, not the map `discover` passed to the Executor.
  - "Nothing outside 105's paths" checks only `*.json` files under 102–104's experiment folders, not `outputs/`.
  - **Fix:** spy on the executor's `forbidden`, and snapshot every file. My probe confirmed the property over every file in the end-to-end world.
- **N3. The freeze record omits the D1/D2 halves (`run.py:924–928`).**
  - §4 says a replaced row "can move between D1 and D2. The freeze record reports this."
  - §2's 3/3 balance per half holds only when no row is replaced.
  - **Fix:** write `md1.split_d(D₂ ids)` and the per-half preposition counts into the record, and mark moved rows.
- **N4. The human-check validator is loose (`run.py:843–871`).**
  - §4 records "the question asked … as the check's instructions". The validator requires no `instructions` field, and checks each row's `text` only if it is present.
  - **Fix:** require both, for the rows and the alternates.
- **N5. Multi-word occupations pass in alternates (`run.py:694–698`).**
  - "The tour guide hiked toward {cue} scenic" is eligible, parsed as occupation "tour". The word-level rules see only "tour", though the token-level rule still applies.
  - **Fix:** require the phrase to be exactly a verb plus a preposition.
- **N6. The discovery is not re-derived after `discover` (`run.py:1489–1507`, `1733–1760`).**
  - `lock` uses `discovery-105.json`'s tables as written.
  - With the saved `dla_inputs`, `lock` and `report` could check `discover-p410.pt`'s sha256 and compare `analyse(saved, dla_shim(...))` against the record, with no model, as gate (a) does.
  - §11 also lists a reproduction G0, which nothing implements.
- **N7. §8's CORE_SAME qualification and reading are not rendered (`run.py:1775–1788`).**
  - The qualification applies when |T₂| > 3 or the stages are not {7, 17}. Neither it nor the matching row of §8's readings table is rendered; render the row mechanically.
- **N8. Small state and logging gaps.**
  - When `_recover` restores a discovery incident record, it does not copy `incidents` into the state (`run.py:1042–1043`); 103 did.
  - Memory is logged only in `discover`, as §10 states.
- **N9. Launcher details (`launch_105.py:256–265`, `170–173`).**
  - The sentinel is per (phase, date, HEAD), because the run folder carries the date (inherited from 104). The runner's once-only guards are the real protection.
  - Purgeable pages overlap other `vm_stat` categories (a small overcount).
  - At this review the metric was 1.86 GiB, so the launcher would refuse now; swap was 11.4 of 12.3 GB used.

## Verification results

Scratch files are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-impl-2/`: `gate_a_b.py`, `gate_e.py`, `eligibility.py`, `scored_nouns.py`, `world_probe.py`, `score_probe.py`, `appendix_check.py` and their `.log` files.

**How they ran:**
- No model was loaded; only the tokenizer and the archives, one at a time. Peak RSS was at most 0.8 GB.
- The repository is unchanged: `git status` was clean after every step, including ignored files and mtimes.

**The two required commands:**
- **pytest:** `17 passed in 52.04s` (tier B, all 17 current).
- **validate:** exit 0 in 24 s. Its output: "candidates eligible 84/84; all fresh True; G7 48389 executed sequences; ledgers {'102': 12, '103': 12, '104': 6} authenticated; 104's plans … {'p70': 60, 'p160': 164} sets; the code binding holds (39 files)".

**The adapter:**
- It holds exactly the 9 functions, with the 5 staticmethods taken from `Runner.__dict__`.
- `MD2Setup()` is (18, `md2.THRESHOLDS`, 30). `records_103` binds the version and thresholds to 103's record, and gate (a) pins all three values.
- 103's code reaches only `setup`, `executor` and the 9 functions. A full world run writes no file outside 105's paths.

**Gate (a)**, through 105's `MD2Adapter`, `dla_shim` and `encoded`:
- equal to `discovery-410m.json["md2"]`;
- the keys only the committed record holds are exactly `EXCLUDED_410`.

**Gate (b):**
- 36 runs (8 + 28);
- all 36 contrasts, 36 logits digests and 20 G3 values exist in `discover-p410.pt` (G3 maximum 9.28e-7);
- the 4 L0 sources have logits;
- round 0's capture sites cover every round-1 replacement.

**Gate (e):**
- **Rounds:** all 2,736 contrasts (144 + 2,592) are in 102's archive.
- **G3:** all 864 keys are present, under the same `tagged_key` over D's prompts and the same `g3_value` call.
- **Superset:** the 2,016 extra archived contrasts do not change the tables.
- **Joints:** J1 {L03.H04}, {L03.H04, L05.H07} and JM {L03.H04, L03.H07}, {L03.H04, L03.H07, L03.H02} give 288 joint contrasts, all in 103's archive.
- **Record:** `analyse` equals 103's 70M record minus `EXCLUDED_70`, with DLA taken from the committed table. DLA uses only round 0's slices.

**The known answer:**
- EXACT, CORE_SAME, stages [7, 17];
- identical ranks: singleton 2/7/1, DLA 2/4/1, attention 9/15/14;
- Spearman 1; coverage 0.49260;
- 9 robustness cells CORE_SAME, and the coverage-0.3 cell unmeasured but reported `NO_READ` (S1).

**The candidates:**
- The texts and pairings equal the design appendix (84/84).
- p_c counts: 4: 14, 5: 41, 6: 24, 7: 5.
- The shift p_c(template 2) − p_c(template 1): −3: 1, −2: 15, −1: 23, 0: 24, +1: 7, +2: 2.
- D1 = {303, 304, 305, 307, 308, 309, 310, 315, 316, 318, 321, 322, 323, 324, 325, 326, 333, 334}.
- The prepositions are 3 each per D₂ half, 6 each in C₂ and 2 each among the spares.
- The adversarial alternates were rejected for the right reasons. "tour guide" passes (N5).
- The inputs digest equals 103's.

**The freeze:**
- Order: the paired row, then the alternate (n + 100), then the next spare, with D₂ first.
- Production cannot be sliced: `n_frames` must be 36, and production refuses any test setup.

**Discover:**
- The preconditions are as §5 states.
- The G7 barrier covers D₂ ∪ C₂, including 105's own ledgers.
- The guards are `guarded(c2=True, d2=False)`.
- `dla_inputs` uses the same expression as `dla`.
- G0 reloads the saved measurements.
- **A hard-killed discover** (mark and ledgers on disk, no record) is settled into an incident record with the base and the ledgers' digests. The lock then falls back to D's tables, and `confirm` runs (NOT_EVALUABLE_INCIDENT).

**Lock, scores and report:** six scenarios ran without error.
- The distinct sets numbered 175/171/173/142/8/8.
- T2_VS_T410 came out BEATS (34 wins, reverse 0), COINCIDES, NOT_BEATS (0 wins, reverse 23) and NOT_TESTED.
- 104's 70M and 160M plans are reused verbatim; T₂'s nulls use seeds 20261020 and 20261021.
- No suffix appears.

**Confirm:**
- The preflight bindings and their order are as §7 states.
- The barrier excludes only `confirm|` ledgers; the guards are `guarded(c2=False, d2=True)`.
- The model order is p70, then p410, then p160; the C2- tags are used.

**The launcher:** 104's launcher, plus the preflight and 105's allow-lists. The run lock and the `.part` files fall in allowed paths, and the self-test passed.

## Linguistic advisory (advice only; the user decides)

**Prepositions:** all 84 rows use one of the six, enforced mechanically. The balance holds: 3 of each in D₂'s D1, 3 in its D2, 6 in C₂ and 2 among the spares.

**Likely:**
- 338 (C₂) "The appraiser compared against {cue} genuine": "compared" needs a direct object, so the row reads elliptically, as "compared [it] against two genuine ones" (rule 1).
- 380 (spare) "The kayaker bumped against {cue} shallow": one does not bump against something shallow, and in a kayak context "the shallows" (a noun) is primed (rules 1 and 3).

**Borderline:**
- **Rule 1, the verb or the fit:**
  - 301 (D₂, D2 half) "decorated with": objectless "decorated";
  - 314 (D₂, D2) "garnished with {cue} grated": objectless verb, and "grated" mostly precedes mass nouns;
  - 321 (D₂, D1) "sorted through {cue} faulty" (weak);
  - 329 (D₂, D2) "rummaged through {cue} usable": one rummages through containers, which "usable" does not describe;
  - 350 (C₂) "stumbled against {cue} filled": a bare attributive "filled";
  - 355 (C₂) "the dentist motioned toward {cue} coated": a bare "coated";
  - 362 (C₂) "the trucker backed against {cue} loaded": "backed up against" or "backed into" is the natural phrase;
  - 367 (C₂) "fried with {cue} refined": "refined" suits mass nouns;
  - 373 (spare) "toiled with {cue} heated";
  - 378 (spare) "waded through {cue} crushed": "waded through" takes masses, and "recycler" is rare.
- **Rule 1, an animate object is natural:** 336 (D₂, D2) "raced against {cue} speedy"; weakly, 342 (C₂) "competed against {cue} imported" and 346 (C₂) "ripped" (slang).
- **Rule 3, a noun reading of the adjective:** 345 (C₂) "electric"; 371 (C₂) "synthetic"; 382 (spare) "slick" ("an oil slick"); weakly, 330 (D₂, D2) "organic" and 358 (C₂) "durable".
- **Rule 5, a particle:** 358 (C₂) "the cobbler tapped on": "tapped (heels) on", weak.

**Rules 2, 4 and 6:** nothing likely.
- Rule 2: weak only for the rare occupations 373 "tinsmith" and 378 "recycler".
- Rule 4: no pronoun-plus-predicate reading, since a prepositional object has no complement slot.
- Rule 6: no quantity or time idiom; "through two terrible hours" keeps "two" a determiner.

**Notes on the flags:**
- **Adjective-level flags (345, 371, 330, 358) cannot be cured by a paired alternate**, whose adjective is fixed. Such a row would take a spare and leave the paired analysis. All four adjectives were kept under template 1.
- **The spare budget:** the clean spares are 374, 375, 376, 377, 379, 381, 383 and 384.
- **Priming (not a flag rule):** some occupation and verb combinations prime a scored noun, for example 309 islands, 370 rivers, 374 fields, 377 letters and 383 mirrors. Template 1 had the same, and no prefix token is a scored-noun form.

## Re-check of design revision 4 (`ab4165b`) and the runner, launcher and tests at `43643eb` (2026-10-19): READY, 0 BLOCKERs, 0 SHOULDs, 7 NOTEs (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 105: re-check of the review fixes (`ab4165b` design rev 4, `43643eb` runner, launcher and tests)

**Verdict: READY.** 0 BLOCKERs, 0 SHOULDs, 7 NOTEs.

- All 14 findings are addressed. The new code that runs once, late, did not crash on any edge input I tried, and nothing I found would corrupt a measurement or weaken a preregistered criterion.
- The NOTEs are optional. Four of them touch `run.py` (A, B, D, E). If you apply any of those, do it before `reproduce`:
  - between `reproduce` and `discover`, a change costs a reviewed `reproduce` re-run;
  - from `discover` until `confirm` has run, no change is possible (`lock` refuses changes since the discovery's commit, and `confirm` checks the runner digest the lock binds);
  - after `confirm`, only the render fixes (A, B, E) remain possible, and `report.md` then says it was not rendered by the locked runner.

## Re-check status

| # | status | evidence and remaining gap |
|---|---|---|
| S1 | Addressed | `run.py:234–241` gives `UNMEASURED` with the map's message; used at `:1596`, rendered with the messages at `:2038–2041`. The known-answer test (`tests:555–557`) asserts the coverage-0.3 cell is `UNMEASURED` and the other 9 are `CORE_SAME`. |
| S2 | Addressed, with a rendering gap (NOTE B) | `paired_analysis` `:276–298`; `paired_reads` `:1958–2002`: 104's digests `:1980–1987`, 104's lock `T` `:1988–1991`, 104's `recoveries` (C4- tags) `:1993`, pairing via `paired` and C₄ numbers `:1964–1973`. T₂ against T₄₁₀ both ways, whatever the precondition: `:1841–1846`, rendered `:2066–2070`. Verified on real data (below). |
| S3 | Addressed | `require_inputs` `:729–734`, called in `reproduce` before the run mark (`:1246`), in `discover` with the reproduction binding (`:1491–1493`) and in `lock` (`:1657`). Stored at `:1314`, `:1506`, `:1662`. Test `:608`. |
| S4 | Addressed, with a rendering gap (NOTE A) | The summary is guarded (`:1551–1554`) and H2 is recomputed from the chain (`:1894–1896`). The record write after the guard is robust: `encode_nonfinite` handles every nesting. Test `:635`. |
| S5 | Addressed, small gaps (NOTE G) | Real eligibility test (`:721–746`, marked slow, ran); six production-shaped cases (`:790–848`); readings test (`:851`). |
| N1 | Addressed | `:1417–1423`: the prefixes `"G3:"` and `"G0: the L0"` match 103's raises at `run.py:1209` and `:1211`, and both are `rt.IncidentError`. Counts `:1456–1457`; (e)'s tolerance recorded `:1465`. Only the G3 branch is tested (`:623`). |
| N2 | Addressed | Executor spy plus a snapshot of every file (`tests:312–328`); assertions `:347–350` and `:367–375`. |
| N3 | Addressed | `:1063`, `:1073–1091`; test `:701`. |
| N4 | Addressed | `:981–996`; test `:86`. |
| N5 | Addressed | `:826–830`; "tour guide" is rejected as "(six words)". |
| N6 | Addressed | `lock` `:1658–1660`, `report` `:1932–1933`, `rederive_discovery` `:1686–1697`; test `:656`. |
| N7 | Addressed | `:302–346`, rendered `:2013–2025`. |
| N8 | Addressed | `:1201–1202`; test `:684`. |
| N9 | Addressed | `launch_105.py:166–176`, `:184–186`; `run.py:189–201`. The sentinel is unchanged, as the earlier review accepted. |

## New findings (all NOTEs)

- **A. A failed summary misreports T₂ in the report (`run.py:2027–2031`).**
  - When the S4 path fires, the report prints "T₂ = None (stop None); H1 None." and "H2: None.", even though MD-2 found a read. My probe, with T₂ = {L07.H02, L12.H05, L17.H04, L20.H01}, rendered exactly that.
  - H1's preregistered stage check is then reported nowhere.
  - **Fix:** when `summary` has `error`, render T₂ and the stop from `md2.chain`, H1's check from `md2.stage_layers`, and H2 from `answer.p410.h2`.
- **B. The paired rendering is incomplete (`:2088–2093`).**
  - "By shift" shows only n and the median difference; "by preposition" leaves out the C₄ median. §3 (rev 4) lists the medians on each template for both groupings, and `paired` is saved nowhere else.
  - The "median rec C₂/C₄" there is over the pairs used. That differs from the confirm table's medians (weak frames as −∞, over all 36) and from 104's 0.858, so a reader can confuse them.
  - **Fix:** render `median_c2` and `median_c4` in both groupings, and label them "over the n pairs used".
- **C. The shift distribution in §1 and §12 does not describe the analysed pairs (docs).**
  - The quoted distribution covers 72 pairs, but the paired analysis uses only C₂'s 36: −2: 10, −1: 13, 0: 12, +1: 1, +2: 0.
  - **Fix:** state C₂'s distribution in §1 and §12.
- **D. `validate` never checks the alternates' eligibility (`:964–968`).**
  - Only the freeze runs `candidate_frames` on the alternates (`:1025`). A kept but ineligible alternate silently becomes a spare, and its row leaves the paired analysis. This was already the case before these commits.
  - **Fix:** in `validate`, run `candidate_frames` with the check's alternates and log each alternate's eligibility and reasons.
- **E. The NOT_TESTED reading omits the incident case (`:322`).**
  - With a 410M incident and T₂ ≠ T₄₁₀, the answer is `NOT_TESTED`, but the reading lists only "no T₂, the precondition failed, or T₂ does not carry".
  - **Fix:** add "an incident in 410M's runs".
- **F. A stale docstring (`launch_105.py:1`).** It still says "design revision 3".
- **G. Two paths are untested; no defect found.**
  - No test world drives a "stop" discovery through `lock`'s re-derivation, `confirm` and `report`.
  - Gate (e)'s L0 branch is untested.
  - By inspection both are sound: `analyse` returns before any DLA on BEHAVIOR_ABSENT, and the prefixes match 103's messages.

## Verification

**The two required commands:**
- **pytest:** `33 passed in 97.91s` (tier B 33, slow 1); peak RSS 0.90 GB.
- **validate:** exit 0 in 25.5 s. Its line: "pins, 103's and 104's records verified; the code binding holds (39 files); candidates eligible 84/84; all fresh True; G7 48389 executed sequences; ledgers {'102': 12, '103': 12, '104': 6} authenticated; 104's plans for 70M and 160M: {'p70': 60, 'p160': 164} sets".

**The C₄ cross-check on real data:**
- For p70 {L03.H04}, p410 T₄₁₀ and p160 {L03.H01, L07.H07, L11.H00}, each `.pt` digest verifies against 104's `confirm-result.json`.
- 104's `T` is `S0`; the joint tags are `C4-S0…`.
- The per-frame rec recomputed with `run104.Runner.recoveries` equals 104's committed `score.per_set[S0].rec` in 36/36 frames, maximum absolute difference 0.0.
- The weak lists are equal (all empty). The medians are 0.8606, 0.8576 and 0.8536, as committed.

**`paired_reads` on real data** (in a scratch root with the real C₂ frames, one spare-filled frame (374) and one alternate (449)):
- 35 pairs, unpaired [374].
- NaN, inf and weak rows are excluded and listed.
- All frames weak: n 0, medians and Spearman None, empty groups; it renders without error.
- Constant inputs: Spearman None.
- A tampered or missing 104 file is reported "unavailable" with the reason; a missing 105 score is reported as an incident.
- Spearman with ties gives 0.66689, equal to an independent check.

**`reading`:**
- All 8 rows of §8 are reachable over 200 input combinations.
- The X_READ_NOT_TRANSFERRED split always agrees with T₂'s rows 4–7.
- The qualification applies for |T₂| = 4 or 8, for stage layers [7, 12, 17], [17] or none, and never for CORE_PARTIAL.

**`render_result` on production-shaped plans:** no exception in any of these cases:
- a BEHAVIOR_ABSENT stop (fallback tables);
- a PROFILE_UNDEFINED stop (D₂'s tables);
- a failed summary;
- T₂ found with the precondition failing (the both-ways comparison over 26 frames, T2_VS_T410 NOT_TESTED, row NOT_EVALUABLE);
- a NaN share;
- a 410M incident.

**`rederive_discovery` on 103's record and archive** (gate (a)'s mechanism, through a production Runner):
- equal, in 1.6 s;
- peak RSS 864 MB, driven by the production inputs;
- a 1e-15 change to one singleton is refused.

**Design checks:**
- The appendix equals the runner's rows, 84/84.
- p_c counts are 4: 13, 5: 44, 6: 23, 7: 4, and the 72-pair shifts are −2: 17, −1: 23, 0: 23, +1: 7, +2: 2. Both match the design exactly.
- The inputs digest `0e830d6e…` equals 103's.
- `split_record` on the real frames: 3 of each preposition per half, 6 each in C₂, no moved rows. A spare replacement is recorded correctly.
- A test-world run with an alternate and a spare wrote nothing outside 105's paths.

**Operational, not a code issue:** free, inactive and speculative memory is about 1.3–1.8 GiB, with swap about 11.4 of 12.3 GB used, so the launcher would refuse `reproduce` right now (it needs 3 GiB). Free disk is 11.4 GB, just above the 10 GB bar.

**The repository is unchanged:** `git status --ignored --short` is identical before and after, no file is newer than the baseline, and HEAD is still `43643eb`.

## Linguistic advisory (advice only; the user decides)

- **338 "The appraiser dealt with {cue} genuine": clean.** "Dealt with two genuine paintings" (or "complaints") is natural. "Genuine" has no noun or adverb reading here, and rules 4–6 do not arise.
- **349 "The fisherman struggled against {cue} tangled": borderline, rule 1.** "Struggled against" primes an opponent or a force; "two tangled nets" then reads as being caught in them. "Struggled with" is the natural phrase, and row 360 already uses it. This is the same weak animate-object issue as 336 and 342.
- **371 "The manufacturer sewed with {cue} synthetic": borderline, rule 3.**
  - The sewing context primes the noun "synthetics", more than "dealt with" did. This is adjective-level, so an alternate cannot cure it.
  - Weakly rule 2: a manufacturer is a firm, so "sewed" reads as a figure of speech.
- **380 "The deckhand pressed against {cue} fixed": clean.**
- **Interactions with the other rows:**
  - The preposition balance holds: 6 of each in C₂, 2 of each among the spares, D₂ unchanged at 3 per half.
  - "Struggled" is a new repeated head verb, in 349 and 360, both in C₂ and in different preposition groups. C₂ now has three repeats within the set: competed (342, 351), cut (357, 361) and struggled (349, 360).
  - No row is "likely" to be flagged any more. 380 joins the clean spares: 374–377, 379–381, 383 and 384.

## Scratch files

`/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-impl-3/`:
- `c4_crosscheck.py`;
- `paired_probe.py` (with `paired_root/`);
- `edge_probe.py`;
- `rederive_probe.py`;
- `appendix_inputs_probe.py`;
- `split_probe.py`;
- `world_report_probe.py` (with `world/`);
- a `.log` for each, plus the `status_*.txt` snapshots.

## Review of the NOTE fixes (`fcd3524` design revision 5; `b710470` runner, launcher and tests) (2026-10-19): READY, 0 BLOCKERs, 0 SHOULDs, 1 NOTE (verbatim)

The runner was not changed after this review: its one NOTE concerns the wording of a log line, and the reviewer judged that it does not justify another review cycle.

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 105: re-check of the NOTE fixes (`fcd3524` design rev 5; `b710470` runner, launcher, tests)

**Verdict: READY.** 0 BLOCKERs, 0 SHOULDs, 1 NOTE (optional).

- All seven NOTEs are applied as asked. I found no defect in them.
- No measurement, set, statistic, threshold, guard or once-only rule changed.
- The one new NOTE is about the wording of a single log line. It does not justify another review cycle.

## NOTEs A–G

| NOTE | status | evidence |
|---|---|---|
| A | Done, no defect | `h1_of` (`run.py:241–246`) is used by `discovery_summary` (`:1592`) and by the failed-summary path (`:2047–2052`). **Equivalence:** over 140 grid records (chain missing, None or `{}`; stop set or not; read set None, `[]`, list or tuple; `stage_layers` missing, `[]`, unordered or string layers), none differs from 43643eb's inline H1 in values, key order or the bool `found`. `discovery_summary` is canonically equal old vs new on 103's p410, p70 and p160 records and on two stopped variants. **Rendering:** no exception in 8 shapes (listed under Verification). On found, behavior-stop and NOT_REPLICATED records, the failed path's T₂, H1 and H2 lines equal the summary path's. Test: `tests:655–659`. |
| B | Done, no defect | `render_paired` `:2111–2120` gives both medians overall, by shift and by preposition, each labelled "over the pairs used". The "−∞" sentence is accurate: `md2.guarded` uses `WORST = -inf` (`read_chain.py:316, 344–346`). No exception for: all C₂ weak or all C₄ weak (n 0, medians "—", empty groups render as ": ."); NaN/inf rows; a single pair; constant values; `paired` None; no reads. Test: `tests:587–588`. |
| C | Done, correct | Design `:39–41` and `:641`. Recomputed with the production tokenizer and the committed C₃/C₄ frames: C₂ −2:10, −1:13, 0:12, +1:1, +2:0; D₂ 7/10/11/6/2; all 72 17/23/23/7/2. All match the design. |
| D | Done, nothing changes for the 84 rows | **Order:** the check is read first (`:970–975`); `{}` becomes `None` at `:976`, so with no check or no alternates the call is the old one. **Rows:** `candidate_frames` processes all 84 rows before any alternate (`:828–832`), so the rows' statuses, taken map and frames cannot change. **Checks:** the count is rows-only (`:984–986`); freshness (`:979`) and `check_prompts` (`:977`) now also cover eligible alternates. **Log:** `frames[number]` is read only when eligible, exactly when it was stored (`:869–875`). A fake-runner probe (old vs new) with 4 alternate shapes (eligible fresh, eligible stale, ineligible with a reason, ineligible with no frame and no reason) gave 4 verdict lines and no error. Without a check, the output is identical to the old version. |
| E | Done | `:337`. NOT_TESTED arises only from an incident, a failed precondition or a T₂ that does not carry (`:1925–1931`). With no T₂, the key is absent (probe). Test: `tests:869`. |
| F | Done | `launch_105.py:1`, docstring only. No digest pins the launcher. |
| G | Done, no defect | `as_environment` `:189–193`; except clause `:1442–1446`. I drove `gate_70`, old and new, with 11 raised exceptions: both 103 messages, other incidents, a non-L0 "G0:", a leading space, an empty message, Mismatch/EnvironmentMismatch with and without the prefix, `RuntimeError("G3:…")` and `KeyboardInterrupt`. Results were identical to 43643eb in every case. Matching messages become `EnvironmentMismatch("(e) …")`, with `__cause__` set to the original and the context suppressed. Others propagate as the same object, with the original traceback. Tests: `tests:872–882` and `:884–912`. |

**Design binding.** `DESIGN` (`run.py:76`) names revision 5 and `fcd3524`. Nothing under `docs/` changed between `fcd3524` and `b710470`.

**Nothing else changed.** An AST comparison (docstrings stripped) covered 251 units; 240 are unchanged.
- **Changed:** the module docstring, `DESIGN`, `VERSUS_READINGS`, `validate`, `gate_70`, `discovery_summary`, `render_result` and `render_paired`.
- **Added:** `as_environment` and `h1_of`.
- **Non-render diffs:** these are exactly the `validate` reorder (with the alternates and their log), the `gate_70` except refactor, and the `h1` call in `discover`.
- **Unchanged:** freeze, reproduce, gate (b), discover, lock, `lock_models`, `rederive_discovery`, confirm, `score_model`, `x_label`, `answer`, the paired analysis, the guards, G7 and every constant.
- **Usage:** `VERSUS_READINGS` reaches only `render_result`. The only part of `DESIGN` that any check reads is its path, which is unchanged (`:1261`).

## New finding

- **NOTE 1 (optional), `run.py:979` and `:985–986`.**
  - **What happens:** `validate`'s summary line now mixes two scopes. "candidates eligible" counts the 84 rows only, while "all fresh" also covers the eligible alternates. In my probe, one stale alternate printed "84/84; all fresh False" even though every row was fresh.
  - **Why it is harmless:** the alternate's own line says "eligible, NOT fresh", `validate` writes nothing, and `freeze` judges every frame again.
  - **Fix, only if the runner is touched anyway:** compute `fresh` over the rows only, or label it "all fresh (rows and alternates)".

## Verification

- **pytest:** `36 passed in 95.11s` (tier B 36, slow 1; three new tests). Peak RSS 0.94 GB.
- **validate:** exit 0 in 22.8 s; peak RSS 0.98 GB. Output: "the code binding holds (39 files); candidates eligible 84/84; all fresh True; G7 48389 executed sequences; ledgers {'102': 12, '103': 12, '104': 6} authenticated; … {'p70': 60, 'p160': 164} sets". This is identical to the previous re-check. No 105 human check exists yet, so no alternate lines were printed.
- **render_result shapes tried (NOTE A):** a result with and without `stage_layers`; a BEHAVIOR_ABSENT stop without tables; a NOT_REPLICATED stop with a candidate; an incident with an artificial summary error and no md2; the real incident shape (no section, as before); md2 None; chain None. None raised.
- **A realistic behavior stop** (`{behavior, full_shift, chain}`, the shape 103's `analyse` returns) went cleanly through:
  - `discovery_summary`;
  - the production `lock_models` (103's fallback tables, 8 sets);
  - `answer`;
  - `render_result`, with and without a failed summary.

  The new test's stopped record keeps a found record's extra keys; this probe shows those keys hide nothing.
- **p_c counts:** 4:13, 5:44, 6:23, 7:4. C₂ has 6 of each preposition. Every paired adjective token matches its partner's.
- **The repository is unchanged:**
  - `git status --ignored --short` is identical before and after (36 lines), and HEAD is still `b710470`;
  - no working-tree file is newer than the baseline, and nothing is staged or unstaged;
  - only `.git`'s directory timestamp moved, from git's own refresh during the required `git status` calls.
- **Operational:** free, inactive and speculative memory is 1.43 GiB, with swap at 11.0 of 12.3 GB used. The launcher would refuse `reproduce` now, since it needs 3 GiB. Free disk is 11.08 GB, just above the 10 GB bar.

## Scratch files

`/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-impl-4/`:
- `ast_diff.py`, `unparse_diff.py`
- `note_a_probe.py` (A, E)
- `note_bdg_probe.py` (B, D, G; with `validate_world/`)
- `note_c_probe.py`
- `stop_probe.py`
- the compared versions: `run_43643eb.py`, `run_b710470.py`, `launch_43643eb.py`, `test_43643eb.py`
- a `.log` for each script, `pytest.log`/`.time`, `validate.log`/`.time`, `status_before.txt`/`status_after.txt`

## Review of the memory-floor diff (design revision 6, `12c1d62`; the diff committed as `8ff6b71`) (2026-10-20): GO (verbatim)

The three files were committed exactly as reviewed (blobs `006a409`, `fe6bf00`, `712d0b9`). The NOTEs N1–N4 were applied
to the design's text afterwards (§19, the header and §13); no code changed after the review.

*This is an AI review (Claude), read-only. It is not human validation.*

**Verdict: GO.** The diff needs no changes. Before launching `reproduce`, commit all three files together in one commit and confirm `git status` is clean. The reviewed blobs are `006a409` (launcher), `fe6bf00` (run.py) and `712d0b9` (tests), the same as the diff's index lines. The runner refuses to run while `run.py` is uncommitted, because `run.py` is a scientific path. It does not check the launcher, so the launcher has to go into the same commit. Otherwise the run record's HEAD will not match its `launcher_sha256`.

**Checks**
1. **Scope.** `git diff --stat` shows 3 files, 9 insertions and 9 deletions. A word-level diff shows only the listed changes. In the launcher docstring, revision 5 becomes 6 and "3 GiB" becomes "2.25 GiB (revision 6; …"; the paragraph is re-wrapped but its content is otherwise the same. The other changes are `MEMORY_MIN_BYTES`, the refusal message, the `run.py` docstring, `DESIGN` (revision 6, commit `12c1d62`) and the test docstring. Nothing is staged or untracked, and `git diff --check` is clean.
2. **Constant.** Evaluated from the source: 2,415,919,104, which is exactly 9·2²⁸ (no float rounding). `_preflight` (line 184) refuses when `available_bytes < MEMORY_MIN_BYTES`, so exactly 2.25 GiB passes, which matches "at least". The message reads "< 2.25 GiB". `DISK_MIN_BYTES = 10 * 1000 ** 3` is unchanged. The preflight still runs before the sentinel and the run folder are created, so a refusal uses nothing up. No test or other file refers to the floor.
3. **`DESIGN`.** `run.py` uses it in three places:
   - the definition (line 76);
   - `provenance()` (line 684), which only records it;
   - `DESIGN["path"]` (line 1261), read only on a `reproduce` re-run after an environment mismatch.
   No check reads the revision or the commit. `report` prints the lock's revision as text. `frames-105.json` keeps revision 5 and `fcd3524` from the freeze, and nothing compares that with `DESIGN`: `frames_105()` and `require_frozen()` check commit status, the content digest and the state's sha256, which matches (`acc267ec…`). The test at line 801 builds its value from `run.DESIGN`. `12c1d62` is HEAD and contains the revision 6 title and §19. The test file has 31 tests, one of them run 6 times, so 36 tests, which matches "36 passed" (I did not run them).
4. **Consistency.** §10 and the §19 table agree on 2.25 GiB (3 GiB before), purgeable pages and swap not counted, the 10 GB disk floor unchanged, and the run-record and logging behaviour. The code matches both: `discover` logs memory at every save. The addendum matches §19 on every point: 3 GiB was never reached, 1.26–1.8 GiB for about 13 h, 2.52 GiB after closing apps, the 2.25 GiB proposal, "okey go ahead", and the date 2026-10-20. 103's discovery took 72.5 min by its record (the design says 73), and neither 103's nor 104's launcher had a memory floor. I checked the quotes against the files only, not against the session.
5. **`reproduce` now.**
   - The state shows only `freeze` complete, no ledgers and no attempts. This is attempt 1, on spent data only.
   - At review time, free + inactive + speculative memory was 2.33 GiB and about 21 GiB of disk was free, so the preflight would pass, but only just.
   - After `reproduce`, any change to a scientific path blocks `discover` (`require_unchanged_since`). Do not change the runner again before `discover`.

**Notes** (optional; none blocks `reproduce`, and they can wait for a later revision)
- **N1.** §19 says the process needs "about 2 GB at its peak" and that 2.25 GiB "keeps a margin above … measured needs". That is an estimate: 103's and 104's run records contain no peak memory figure. The code also holds:
  - `Weights.from_model`'s fp32 copies of W_E, W_U and the block-0 MLP (about 0.4 GiB on 410M);
  - a temporary fp64 copy of W_U in `NounSet.build` (about 0.38 GiB).
  The likely peak is therefore about 2.5–3 GB, which is above the floor rather than below it. The floor is a check at launch, not a reserved amount. The decision really rests on 103 and 104 completing on the same code path with no floor. The claim of "similar or worse memory pressure" cannot be checked from the records.
- **N2.** §19 gives 104's confirm as 68 min. Its record says 67.0 min, and its integrity review says "about 67".
- **N3.** §19 names "Chrome, Kap, Godot and every godot-ai MCP server". The addendum names Chrome, Kap, two `tail` processes and the godot-ai MCP servers, with no Godot app.
- **N4.** The design header still says "The user made two choices". §13 still lists the memory thresholds as delegated, but the floor is now user-approved.
- **N5.** Cosmetic: the `:.2f` format prints values between 2.245 and 2.25 GiB as "2.25 GiB < 2.25 GiB". The old 3 GiB message had the same quirk.
