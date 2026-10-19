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
