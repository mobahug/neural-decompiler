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
