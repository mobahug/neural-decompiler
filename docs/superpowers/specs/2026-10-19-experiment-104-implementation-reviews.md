# Experiment 104 implementation reviews

Every review here is an AI review (Claude), not human validation.

## Review of the implementation at `a8a0944` (2026-10-19): READY WITH CHANGES, 0 BLOCKERs, 3 SHOULDs, 13 NOTEs; source sha256 `a9a4c73d0e782c718fc40b387bc4c79d7a24edcbd4ebcfa8135b02162b6217fc` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104 implementation review (2026-10-19, HEAD `a8a0944`)

## What I read and ran

**Read**
- The design, revision 3 (`3d79616`; unchanged at HEAD), and the reviews file.
- 104's `run.py` (all 1,317 lines), `evidence/launch_104.py`, `tests/test_experiment_104_runner.py`, the 103 test helpers it imports, and `tests/conftest.py`.
- What 104 calls in the libraries:
  - 103's runner: `one_two_prompts`, `measure_c3`, `candidate_frames`, the G7 and guard code, `_verified`, `check_runtime`, `verify_snapshot`.
  - 102's runner: `Executor`, `exclusive`/`one_at_a_time`, the durable writers, `load_production_inputs`, the git helpers, `jsonable`/`normalized`.
  - `read_chain`, `read_discovery`, `read_transfer` (`prompt_sequences`, `executed_sequences`, `run_patch`), `plural_mechanism` (`capture_prompt`, `run_patched`, `_check_execution`), `capture.py`, `interventions.run_interventions`.
  - TransformerLens's bridge, for any branch that depends on whether hooks are attached.
- The records: 103's committed records and human check, 102's check, and 103's launch records (for timings).

**Ran**
- `pytest tests/test_experiment_104_runner.py tests/test_read_chain.py`: **40 passed** (38.8 s).
- `run.py validate`: **exit 0**, nothing written. Its output: candidates eligible 46/46; spares [186, 187, 188]; G7 48,317 sequences; ledgers authenticated 102: 12 (`contract|p160|a1` not), 103: 11 plus the contract ledger through `raw_prompts` (none unauthenticated); distinct sets p70 60, p410 171, p160 164.
- Scratch scripts, all in this folder. None writes to the repository, loads a model or runs a forward pass:
  - `null_digests.py`: an independent re-implementation of design §4's draw.
  - `probe_plan.py`: the plans on 103's records.
  - `probe_archives.py`: the three archives, loaded one at a time.
  - `probe_check_freeze.py`: the tokenizer only; it replicates the freeze's selection without calling `freeze`.
  - `probe_score_real.py`: the lock, `score`, `answer` and `render_result` on the real plans with synthetic measurements.
  - `probe_fake_world.py`: TinyPlural worlds under this folder.
- After every step, `git status` showed only the untracked human check.
- `outputs/experiment-104/` exists but is empty. It dates from 2026-10-18 21:22, when the launcher's `--self-test` wrote and removed its probe; it did not come from this review.

## Verdict: READY WITH CHANGES (0 BLOCKERs, 3 SHOULDs, 13 NOTEs)

I found nothing that would corrupt the one-shot confirm or bias its answer. I checked each of the following myself rather than assuming it.

- **Design §4, line by line.** The code matches:
  - the pools (N-ALL; N-CUE with attention ≥ 0.1 outside T's layers);
  - enumeration when C(pool, |T|) ≤ n, in canonical lexicographic order;
  - otherwise a fresh generator per (model, null), sequential `randint` draws over the remaining canonical pool, and each set stored sorted;
  - repeats measured once under one key, but every copy counted in the nearest rank;
  - the exact ⌈0.95·n⌉ (`Fraction`);
  - N-BEST (top-|T| by singleton and by DLA over heads not in T, the per-frame maximum);
  - the members T − {h}, and selection B-DLA/B-TOP with `COINCIDES` before `NOT_TESTED`;
  - every descriptive arm.
- **The plans on 103's records equal design §2.**
  - 410M: GREEDY+1..3 = T + L23.H13, + L21.H02, + L22.H11.
  - 160M: T + L10.H09. 70M: T + L05.H07.
  - N-BEST: 410M {L21.H02, L22.H11, L23.H13} (proxy 0.150) and {L22.H11, L23.H11, L23.H13} (0.148); 160M {L09.H03, L10.H09, L11.H07} (0.098); 70M {L05.H07} (0.119).
  - Selection: 410M B-DLA {L07.H02, L17.H04, L23.H13} and B-TOP {L07.H02, L17.H04, L22.H11}; 160M and 70M `COINCIDES`.
  - Shared keys work: 410M's MEMBER-L07.H10 = DLA-TOP2 = SINGLETON-TOP2, measured once.
- **The six pinned null digests reproduce** from my independent code and from 104's `plan_for`.
  - The proxies' 95th percentiles are 0.0015, 0.0107, 0.0129 (N-ALL) and 0.0509, 0.0729, 0.1193 (N-CUE), as design §2 states.
  - All sampled sets are distinct.
  - 103's three file digests equal `LOCK_103_FILES`.
- **The code binding.** All 39 files that 103's discovery `code_sha256` binds equal HEAD, and no module in `src/neural_decompiler` is unbound.
- **The reproduction gate is well-posed.**
  - The archives' sha256 match. Their structure is exactly what `reproduce` reads: `contrasts[f]["MD1|R0|PLAIN|ref/two|-"]` and `plain[f][cue]["slices"]["<head>@p_t"]`, with shape (1, 1, 1, d_model) float32 and contrasts of shape (79,) float64.
  - 103's committed `per_frame` for T recomputes from the archives' plain contrasts and 103's joint contrasts with max |Δ| = **0.0** in all three models. So (c) is the right target, and given (a) and (b) it is exact.
  - The token sequences are identical: the `ref`/`two` labels enter only the ledger keys, and `executed_sequences` parses token ids. The sequence check is true by construction, which is harmless.
  - The captures are passive. Hooks clone and return the activation, both paths run under `use_attn_result=True`, and the only branch in TransformerLens that depends on hook presence is for scaled-residual blocks, not GPT-NeoX. So (a)/(b) are a genuine cross-session check, as the design intends.
- **G7 and the guards.**
  - 103's contract ledger (6 raw prompts) authenticates through `contract-410m.json`. The barrier includes 104's own `reproduce` ledgers.
  - C₄ is guarded in `reproduce`; 102's C and reserve and 103's C₃ are always guarded. C₄ is disjoint from all three (checked).
- **The freeze, replicated.** It gives exactly the user's C₄: 186–188, 190–196, 198–208, 210–224.
  - The spares' frames are identical to 103's own derivation.
  - 103's candidates' eligibility under 104's code equals 103's committed statuses.
- **One-shot robustness.**
  - On the real plans (171 sets for 410M), `score`, `model_answer`, `answer` and `render_result` run without error, including weak frames and a zero-shift frame (non-finite ratios). The stored form round-trips, and the lock's JSON (1.9 MB) round-trips to exactly the re-derivation that confirm's preflight compares.
  - The tests cover withdrawal before the first ledger, kill recovery and G0. A killed `reproduce` recovers as interrupted and re-runs with a review only (my fake world).
- **Runtime and memory.**
  - The runs are 4,392 (70M), 12,384 (410M) and 11,880 (160M), plus 444 for `reproduce`. 103's confirm ran 3,816 runs in 8.2 min (launch record), which puts 104 at about 50, 16 and 3 min: about 70 min, as the design says.
  - Archives load one at a time (peak footprint 1.4 GB in my probe), and one model is resident at a time.

## SHOULD

**S1. A runner fix needed after the lock is written leaves no path forward except editing the state by hand.**
- **Where.** `run.py:815–816` (`reproduce` refuses once `"lock" in state["phases"]` or the lock file exists) and `run.py:935` (`lock` refuses any scientific change since `reproduction.json`'s commit).
- **The failure, demonstrated** (`probe_fake_world.py`, case 1).
  - `reproduce` passes and `lock` writes the lock, uncommitted. The lock's AI integrity review then asks for a runner fix, for example N1's stale text, which confirm compares verbatim.
  - After the fix, `lock` refuses: "scientific paths changed since reproduction.json's commit: [run.py]". `reproduce --defect-review` refuses: "the reproduction may not re-run once the lock is written".
  - The only way on is to edit `results.json` by hand, outside the run policy. Nothing fresh is spent, because the lock is pre-confirm.
- **Fix** (before the freeze), in `reproduce`, replace lines 815–816 with the following:
  ```python
  lock_path = self.file("lock")
  if "confirm" in state["phases"] or (lock_path.exists() and self.tracked(lock_path)):
      raise PhaseError("the reproduction may not re-run once the lock is committed or confirm has started")
  ```
  Then, after the existing `attempts`/`--defect-review`/committed-fix checks and before `_begin`, add:
  ```python
  if "lock" in state["phases"] or lock_path.exists():  # an uncommitted lock, superseded by a re-gated runner
      for name in ("lock", "preregistration"):
          if self.file(name).exists():
              run103._remove_durably(self.file(name))
      state["phases"].pop("lock", None)
      self.write_state(state)
  ```
  The launcher already allows removing those two records. Add a fake-world test: `through(world, "lock")`, then `commit_change(RUNNER_PATH)`, then `reproduce(defect_review=…) == 0`, then `lock() == 0`.

**S2. `report.md` omits preregistered descriptive outputs (design §2 Descriptive and §5 "Reported, with no force").**
- **Where.** `run.py:1255–1293`. `members_margin0` is computed at `run.py:1163` but never rendered.
- **What is missing.**
  - Each null's **per-frame median and maximum** over its sets, and **T's per-frame rank** in each null. Only the 95th-percentile value is shown, plus its median and maximum over frames.
  - The **margin-0 count per member**. This is R-N4, the count that separates "adds a little" from "adds nothing" for L07.H10.
  - Bootstrap intervals for **every** median: `ins` and `blk` have none.
  - **Measured against proxy** for the null sets: only the shown sets have a proxy column.
- **Failure.** The report cannot answer the L07.H10 question, or how T ranks against the nulls, without a post-hoc script. Adding them after the lock means changing the bound runner after the data are seen.
- **Fix** (before `reproduce`, since the reproduction and the lock bind the runner), per model in `render_result`:
  - a per-frame table for N-ALL and N-CUE: the sets' median, `nearest_rank` (the value tested), maximum, and T's rank (1 + the number of null copies with `rec ≥ rec(T)`), from `score["per_set"]` through `names[f"{null}-{i:03d}"]`;
  - one line with `score["members_margin0"]`;
  - `md2.bootstrap_interval` on the guarded `ins` and `blk` columns too, as 103's report did;
  - per null, the median and maximum of the sets' proxies beside the median and maximum of their measured median `rec`.

**S3. C₄ keeps spare 188 ("Norman and Esther **sharpened** {cue} useful"), while the user upheld the flag on 209 for the same verb.**
- **Where.** Design §3 says "the spares carry their 103 decisions". `run.py:693–699` implements this, and `validate_human_check` (`run.py:661–664`) accepts only rows 190–235.
- **The problem.** The upheld 209 flag reads "arguable reciprocal reading ('sharpened one another', figurative)". Under the user's 104 decision, 188 would be flagged. The question showed only rows 190–235, so the user may not have seen this. C₄ is spent once, and the freeze is one-way.
- **Fix: ask the user before the freeze.**
  - **Keep 188:** record in the authorization file that the 103 decision stands despite 209.
  - **Withdraw 188:** amend design §3 ("a spare may be withdrawn by the user's 104 decision") and let the check carry an optional `spares` section. `validate_human_check` would accept {186, 187, 188} there, and `freeze` would honour it. C₄ would then end at 225.

## NOTE

- **N1. Stale revision number.**
  - `run.py:980` renders "Statistics: design revision 2 §5–§6". Confirm compares `preregistration.md` verbatim, so fix it before the lock: use `lock['design']['revision']`, as 103 did.
  - The docstrings of `launch_104.py:1` and the test file also say "revision 2".
- **N2. Rows 1–2 carry no selection verdict** (`run.py:1171–1174`).
  - §2 and §6 give a selection verdict per model, with `COINCIDES` before `NOT_TESTED`. With an incident or a failed precondition, 160M's verdict should still read `COINCIDES` and 410M's `NOT_TESTED`.
  - Fix: return `{"label": …, "selection": {n: "COINCIDES" if plan["selection_coincides"][n] else "NOT_TESTED" for n in plan["selection"]}}` for rows 1–2.
- **N3. The suffix is appended to every value** (`run.py:1209–1212`).
  - My probe shows `COINCIDES_POSITIVE_CONTROL_NOT_EVALUABLE` and `NOT_TESTED_…`. This is the literal reading of §6.
  - Either say so in the lock's rendering, or suffix only `BEATS`/`NOT_BEATS`/`NEEDED`/`NOT_SHOWN_NEEDED`.
- **N4. The inputs digest is not bound.**
  - 103 bound `inputs_sha256` (D's frames, labels and nouns) and checked it in `lock` and `confirm`. 104 never computes it, though it equals 103's today (checked).
  - Add `"inputs_sha256": run102.inputs_digest(inputs)` to the lock, require it to equal `records["md2"]["inputs_sha256"]`, and re-check it in confirm's preflight.
- **N5. `guarded(c4=False)` removes C₄ unconditionally** (`run.py:622–635`). It would un-guard a 102 C or reserve frame, or a 103 C₃ frame, if C₄ shared one. They are disjoint today; assert it in `check_c4`.
- **N6. Ledger authentication is recorded, never enforced** (`run.py:568–608`, `721`). Consider having the freeze and confirm's preflight refuse unless 102 shows exactly `contract|p160|a1` unauthenticated and 103 shows 12/12.
- **N7. An environment mismatch records only booleans** (`run.py:876–881`).
  - Record the maximum |Δ| for (a) and (b) and the first differing frame and cue, for the review.
  - The "committed decision" to go on has no code path. Only a change to the gate can proceed, so pre-state the acceptable route now (for example a tolerance), before any data.
- **N8. `require_review` lacks 103's absolute-path normalization** (`run.py:414–421`). An absolute `--defect-review` path is refused as "not committed after the last attempt". Use repository-relative paths, or port 103's lines 411–416.
- **N9. `validate` does not validate an existing 104 human check** (103's did). My probe shows the uncommitted check passes `validate_human_check` (46 rows, 42 kept).
- **N10. Test gaps.**
  - No test runs `freeze`: the fake worlds write C₄ directly. My simulation covers it on production.
  - Nothing tests the suffix on members and selection, rows 2, 4 and 5, or S1's path.
- **N11. `reproduce` saves no measurements** (`run.py:902`), so its numbers cannot be recomputed without re-running. Consider saving the 148 contrast vectors per model under `outputs/experiment-104/reproduce/` (a few hundred KB).
- **N12. The run count in design §8.** "About 12,700 runs" is 410M's count; in all, confirm makes 28,656 runs, and `reproduce` 444. The minutes are consistent with 103's measured rates.
- **N13. The check's instructions are not 103's.** The human check's `instructions` are the question's wording (the "strict rule"), not the instructions in 103's committed check, although design §3 says "with 103's checker instructions". The record correctly holds what the user was asked. Note the deviation in the design or the authorization.

## Human-check integrity: PASS

- **Rows.** 46 rows, exactly 190–235.
- **Texts.** Every `text` equals `run.CANDIDATES`.
- **Flags.** Exactly {197, 209, 228, 233}, which are `run.AI_FLAGS`' keys. Each has `reason` = "AI flag upheld by the user: <AI_FLAGS[n]>" and `ai_flag` = `AI_FLAGS[n]`.
- **Keeps.** The other 42 rows are `keep` with `reason` "".
- **Fields.** `experiment` "104", `kind`, `checker` (formatted as in 102's and 103's checks) and `date` 2026-10-18 are correct.
- **The method** quotes the user's answer verbatim ("I uphold all 4 ⚑ flags" and its description).
- **The result.** `validate_human_check` passes, and with this record the freeze's selection gives exactly the user's stated C₄.
- **One deviation:** N13.

## Linguistic advisory (an AI opinion; the user decides; nothing here is a flag)

The rule as asked: flag a verb that can take "one another" as an animate object (figurative uses included), or an adjective that reads as a noun or an adverb. The rows are ranked by how closely each kept C₄ row parallels a flag the user upheld in this check.

**Comparable to an upheld flag** (I would raise each with the user):

1. **188 sharpened** (spare): the same verb as 209 (S3).
2. **203 chilled {cue} sparkling.**
   - "Sparkling" has the intensifier use "sparkling clean/white", the pattern of "freezing cold" (233, upheld).
   - It also has a noun use ("still or sparkling?", "a glass of sparkling").
   - "Chilled one another" (frightened) is weaker.
3. **201 shredded:** figurative "shredded one another" (tore apart in argument), parallel to "deflated one another" (197).
4. **219 filled:** the idiom "filled one another in" (briefed), parallel to "straightened one another out" (228). Also "filled one another with dread".

**Arguable:**

- **216 chiseled:** informal "chisel" means to swindle.
- **202 untangled:** a literal animate reading ("untangled one another from the net").
- **220 delivered:** "delivered one another from…"; delivering a baby.
- **224 installed:** "installed one another as officers".
- **196 electric:** a noun use ("the electric" for the supply, "an electric" for a guitar or car). Its verb, "rewired", was kept by the user in 103 (169).

**Probably keep:**

- Verbs:
  - 223 bottled: UK slang, but the user kept 103's 168, "bottled".
  - 198 mended: the user kept 110, "mended".
  - 221 tumbled, 213 laced, 187 shipped, 186 assembled, 210 swallowed, 217 parked, 215 coiled.
- Adjectives:
  - "durable" and "flexible": rare noun uses ("durables").
  - The participles "damaged", "discarded", "unfinished", "flawed" and "hardened": only the generic "the ___" use, unlike 103's flagged "the sad", "the gifted" and "the guilty".

**No concern:** 190, 191, 193, 194, 195, 204, 205, 206, 208, 211, 212, 214, 218, 222.

**Replacements.**
- The kept rows after 224 are 225, 226, 227, 229, 230, 231, 232, 234 and 235 (9). Two of them carry comparable issues:
  - **230 fitted:** a tailor "fits" people.
  - **232 dripping:** the noun "beef dripping", and "dripping wet" (the "freezing cold" pattern).
- So about 7 clean replacements remain. Flagging more than about 7 C₄ rows forces a shortfall and a further batch (design §3).
- Example: flagging 201, 203 and 219 (with 188 kept) makes C₄ = 186–188, 190–196, 198–200, 202, 204–208, 210–218, 220–227. Flagging 188 as well appends 229.

## Re-check of the revision-4 fixes at `41f39e7` (2026-10-19): no blocking defects; GO for the check and `freeze`, GO for `reproduce`, `lock` and `confirm`; 1 SHOULD (R1), 8 NOTEs (R2–R9); text sha256 `c2a238d76100a9a512290d33c48cb8b60eff832cea1acf898aca214189aa24e1` (verbatim)

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104: re-check of the revision-4 fixes (HEAD `41f39e7`, run.py sha256 `3301a983…`)

## Verdict

- **No blocking defects.**
- **(a)** Committing the check file and running `freeze`: **GO**.
- **(b)** The runner for `reproduce`, `lock` and `confirm`: **GO**. I recommend landing the SHOULD (R1) and the cheap NOTEs before `reproduce`. The reproduction and the lock bind the runner, so any later change costs a reviewed re-run of `reproduce`.

## What I checked

**Read**
- Design revision 4 (§3, §5, §6, §8, §9, §14), the implementation review and the authorization record.
- `git diff a8a0944 41f39e7`, all of 104's `run.py`, `launch_104.py` and the test file.
- The helpers 104 uses from 102 and 103: `require_review`, `_remove_durably`, `_git_*`, and `md2`'s `median`, `guarded`, `beats`, `holm` and `bootstrap_interval`.

**Ran** (scripts and outputs are in `…/scratchpad/verify104-rev4/`; `git status` was unchanged after every step)
- `run.py validate`: exit 0. Its output is identical to the assistant's line, including "the 104 check (NOT committed): 7 flags, spares withdrawn [188]".
- `pytest tests/test_experiment_104_runner.py`: 18 passed (51 s).
- Tier A: 670 passed, 427 deselected.
- `verify_check.py`: the check file against the runner and the authorization record.
- `derive_c4.py`: tokenizer only. It replicates the freeze's selection loop with the real helpers, without calling `freeze`. It also covers the inputs digest, the ledger authentication and `check_c4`.
- `null_digests.py`: all six pinned null digests reproduce (70M 47/18 enumerated; 160M and 410M 100/50, all sets distinct). The plans equal design §2.
- `probe_render.py`: `score`, `answer` and `render_result` on 103's real plans, with synthetic data that includes weak and zero-shift frames, a precondition failure and an incident. It recomputes every new descriptive independently.
- `probe_rerun.py`: TinyPlural fake worlds under scratch, cases A–F below.

## Status of each finding

| finding | status |
|---|---|
| S1: re-run after an uncommitted lock | **Addressed**, as the review proposed, plus guards for a committed preregistration, a started confirm, and a lock without any reproduction attempt. Probes A–E below. |
| S2: report descriptives | **Addressed.** Every new descriptive matches my independent recomputation on the real plans. One display nuance (R3). |
| S3 and the linguistic advisory | **Addressed.** 188, 201, 203 and 219 are flagged. `AI_FLAGS` has 7 entries and `SPARE_FLAGS` = {188}. The spares section is validated and honoured. |
| N1: stale revision number | **Partly.** The preregistration now uses `lock['design']['revision']` (run.py:1034) and the test docstring is fixed. `launch_104.py:1` still says "design revision 2". |
| N2: rows 1–2 carry the selection verdict | **Addressed** (run.py:1231–1235). |
| N3: suffix only on tested outcomes | **Addressed** (run.py:1270–1274). |
| N4: inputs digest | **Addressed.** Bound in the lock, checked against 103's MD-2 record in production (run.py:1000–1002), re-checked in confirm (run.py:1118). I verified `0e830d6e07b0…` equals 103's value. |
| N5: C₄ disjoint from the guarded sets | **Addressed** (`check_c4`, run.py:630–633). It passes on the derived C₄. |
| N6: authentication enforced | **Addressed as design §9 states:** confirm's preflight, production only. It is weaker than the review's "exactly" (R5). |
| N7: environment mismatch | **Partly.** The magnitudes are recorded (probe F records 1.0e-12). The first differing frame and cue are not recorded; revision 4 dropped that. The route revision 4 states ("only by a design revision") is not enforced (R1). |
| N8: absolute review paths | **Addressed.** Identical to 103's `require_review`. |
| N9: `validate` checks the 104 check | **Addressed** (verified by running it). |
| N10: test gaps | **Partly.** Rows 1, 2, 4 and 5, the suffix and the S1 path are now tested. No test runs `freeze`, so the spare-withdrawal branch at run.py:728–731 is untested in code. My production replication covers it. |
| N11: `reproduce` saves its measurements | **Addressed** on a pass: the `.pt` is bound by sha256 and the test verifies it. Nothing is saved on a mismatch (R4). |
| N12: runtime | **Addressed.** I checked the arithmetic: 4,392 + 12,384 + 11,880 = 28,656 confirm runs, and 444 for `reproduce`. |
| N13: the check records the question asked | **Addressed.** |

## Adversarial checks of the new code

### `reproduce`'s re-run path

**Can it delete a tracked or committed file?**
- It cannot delete a file in the git index: the guard at run.py:849 refuses if either record is tracked.
- The guard tests the working tree, though (R2). In probe D, a committed lock deleted from the working tree no longer blocked anything: `reproduce` re-ran and `lock` wrote a different lock.

**Does it delete before every refusal check has run?**
- Every gate runs before the removal at run.py:884–887: code, review, committed fix, records, inputs, D's token sequences, the archives' sha256, the guards, the runtime and the snapshots.
- Some failures can still happen after it, before the first ledger: the archive load, `self.load`, `nouns_for`. Such a run is withdrawn. In probe B the lock was gone, the state stayed consistent, `lock` refused, and a re-run with the same review passed.

**A crash between the removal and the run mark (probe A).**
- The state still holds `lock: {status: written}`, and the files are gone.
- `lock` refuses ("scientific paths changed since reproduction.json's commit"), and `confirm` refuses (no committed lock).
- A re-run with the same review passes and drops the stale block.

**Can `lock` or `confirm` run against a stale reproduction?**
- No. `lock` needs the committed, clean `reproduction.json`, no scientific change since its commit, and the last attempt passed with a matching run id.
- `confirm` needs the committed lock binding that file's sha256, and no scientific change since the lock.
- A failed re-run leaves the old `reproduction.json` in place, but the status is no longer `passed`, so `lock` refuses.
- With confirm in the state's phases, both `reproduce` and `lock` refuse (probe E).

### The other new code

- **The lock's new guard** is correct. It refuses on `confirm` or on either record being tracked, before any write.
- **`model_answer` rows 1–2** give the selection verdict as design §6 states: 410M `NOT_TESTED`; 160M and 70M `COINCIDES`.
- **The suffix** applies only to `NEEDED`, `NOT_SHOWN_NEEDED`, `BEATS` and `NOT_BEATS`, never to `COINCIDES`, `NOT_TESTED` or the null outcomes. My probe gives `BEATS_POSITIVE_CONTROL_NOT_EVALUABLE` when 70M has an incident.
- **Confirm's preflight:** the inputs and authentication checks run before `_begin`, so a refusal writes nothing. On production, authentication gives 102: 12 authenticated, `contract|p160|a1` not; 103: 11 by digest, plus `contract|p410|a1` through the raw prompts.
- **`.pt` and `largest_differences`:** the save path is under the launcher's allow-list, and the save precedes the record, which precedes the state. A shape difference in the archive would raise inside the `try` and be recorded as an "incident" rather than an environment mismatch. The archive shapes match, so this is moot.
- **`render_result`:**
  - All descriptives match my recomputation: the per-frame median, 95th (the score's nearest rank) and max; the "T > null" counts over the draws; the top-5 distinct sets with their draw counts and proxies (−∞ for weak frames, ties broken by key); margin-0 (weak frames lose); and the rec/ins/blk intervals on the guarded columns.
  - Nothing crashes on: NaN or inf in weak frames, 70M's 47 and 18 enumerated sets, 70M's empty member family (no margin-0 line), a precondition failure, or a missing model.
  - The bootstrap never sees NaN, because weak frames take −∞ and non-weak frames are finite.
- **The new tests** exercise what they claim. The gaps are in R8.

## New defects and deviations

**SHOULD**

- **R1. An environment mismatch can be re-run with any review (run.py:861).** Only `mismatch` and `passed` need a committed fix, so after `environment_mismatch` a re-run goes ahead with any committed review file.
  - Probe F re-ran after committing only a note: no design or code change.
  - Design revision 4 §8 says it goes on "only by a design revision … reviewed before any re-run". The test at `tests/test_experiment_104_runner.py:395` still encodes revision 3's route.
  - Fix: include `environment_mismatch` among the outcomes that need a committed scientific change (a design revision bumps `DESIGN` in run.py), or require `DESIGN["path"]` in the changed paths. Update the test. Alternatively, amend §8 to match the code.

**NOTE (non-blocking)**

- **R2. The guards test the working tree (run.py:849 and :989).** `exists() and tracked()` lets a committed lock that was deleted or reverted be rewritten (probe D). Nothing fresh is spent.
  - Fix: drop `exists()` (`git ls-files` still lists an unstaged deletion), or check whether the path was ever committed.
  - Minor: on a first run, a stray untracked `preregistration.md` is deleted silently (probe C).
- **R3. Weak frames show raw counts (run.py:1366–1369).** The per-frame "T > null" counts use raw values in weak frames; the probe shows "100/100" on a row marked "(weak)". Design §5 says a weak frame counts as a loss in every count. Render "—" or 0 there.
- **R4. Nothing is saved on a mismatch (run.py:949–950).** Measurements are saved only on a pass. Save the completed models' measurements in the `except` path, bound in the attempt entry. Optionally, have `lock` verify the reproduction `.pt`'s sha256.
- **R5. A missing ledger would pass the authentication check (run.py:1120–1123).** A ledger missing from 102's or 103's state goes unnoticed, which would silently shrink G7. Pin the expected ledger names: 13 for 102 and 12 for 103.
- **R6. Docstring.** `launch_104.py:1` still says "design revision 2".
- **R7. `.gitignore` lacks `outputs/experiment-104/*`.** 103 added its own line in its freeze commit (`13252e5`). Without it, `results.json`, `.run.lock` and the `.pt` files show as untracked. Add the line in the freeze commit.
- **R8. Missing tests.** A fake-world `freeze` with a spares withdrawal; the confirm authentication refusal; the "lock without attempt" and "confirm started" refusals; a withdrawal after the removal.
- **R9. Design wording.** Design §8's "(or of `lock` after a runner fix)" has no path of its own: `lock` refuses after any scientific change (run.py:986), so the only route is a reviewed `reproduce` re-run. That is safer; the text could say so.

## The check file (uncommitted, sha256 `957ae1ca…a962c`)

- **Rows:** 46 rows, exactly 190–235. Every text equals `run.CANDIDATES`. Keeps have an empty reason and no `ai_flag`.
- **Flags:** exactly 197, 201, 203, 209, 219, 228 and 233, equal to `AI_FLAGS`' keys. Each `reason` is "AI flag upheld by the user: " followed by its `AI_FLAGS` text, and each `ai_flag` equals `AI_FLAGS[n]`.
- **Spares:** the section holds only 188, a flag whose `ai_flag` and reason match `SPARE_FLAGS[188]`.
- **The runner's validators:** `validate_human_check` passes (7 flags, 39 keeps), and `withdrawn_spares` returns {188}.
- **Instructions:** they quote the 2026-10-18 question verbatim, matching the authorization record after whitespace normalisation.
- **Method:**
  - It quotes the first answer, "I uphold all 4 ⚑ flags" and its description, verbatim.
  - It quotes the fourth question, the choice "Flag 188, 201, 203, 219 (Recommended)" and its description, verbatim.
  - The advisory list is a paraphrase ("the verb of 209" rather than "the verb of the flagged 209"); it is not claimed as verbatim.
- **C₄ that `freeze` would choose:**
  - 186, 187, 190–196, 198–200, 202, 204–208, 210–218, 220–227, 229.
  - That is 36 frames, equal to design §3. All are fresh against G7's 48,317 sequences, and `check_c4` passes.
  - 188 is rejected as "withdrawn in the 104 check". Without the spares section, C₄ would keep 188 and drop 229.
- **Optional nits, to do before committing if wanted:**
  - Add `ai_flag_round` per flagged row, as 103's check did, so the record shows which flags came from the 2026-10-19 round.
  - The method's sentence "The spares 186–188 carry their decisions in 103's committed check" describes the state before the fourth answer.
  - Linguistically there is nothing new: 227 "synthetic" has a rare noun use, like 196 "electric", which the user kept.

## GO / NO-GO

**(a) Commit the check file and run `freeze`: GO.**
- Add the `.gitignore` line (R7) in the freeze commit.
- The nits above are optional.
- Runner fixes can follow the freeze: no later phase binds the freeze's commit.

**(b) The runner for `reproduce` → `lock` → `confirm`: GO.**
- Required: none.
- Recommended before `reproduce`: R1 (or a matching §8 amendment), then R3, R4, R5, R2, R6 and R8.
- None of these changes confirm's data path or its answer.
- As the run policy says, every record gets an independent AI integrity review before it is committed.

### What was done with the re-check (the assistant, 2026-10-19)

- **R1:** after an environment mismatch, a re-run needs a reviewed design revision committed since that attempt (the design file among the changed paths), as revision 4 §8 states; the test now encodes that route.
- **R2:** the guards ask the index (`git ls-files`), not the working tree; a lock or rendering present before any attempt is refused, and nothing is removed.
- **R3:** a weak frame counts 0 in the report's "T > null" columns.
- **R4:** a failed attempt saves what it measured, bound in its attempt entry; `lock` checks the reproduction's saved measurements.
- **R5:** 102's 13 and 103's 12 ledgers are pinned by name and checked (production) by `validate`, `freeze` and confirm's preflight.
- **R6:** the launcher's docstring names revision 4. **R7:** `.gitignore` covers `outputs/experiment-104/*`.
- **R8:** tests for the freeze's spare withdrawal, the pinned ledgers, the stray-lock and confirm-started refusals, a withdrawal after the removal, and the lock's check of the saved measurements.
- **R9:** not changed in the design: `lock` refuses after any scientific change, so a runner fix always goes through a reviewed `reproduce` re-run (which removes the uncommitted lock); this note records that reading.
- **The check file's nits:** `ai_flag_round` on each flagged row and on spare 188; the method's sentence about the spares now reads as the state after the first answer.
