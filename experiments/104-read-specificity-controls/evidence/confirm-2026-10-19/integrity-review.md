<!-- The reviewer (an AI subagent) returned its findings as text; the assistant saved its returned text here verbatim. -->

*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 104: integrity review of `confirm` (HEAD `d73568f`)

## Verdict
- **Commit `confirm-result.json` with `evidence/confirm-2026-10-19/`: GO.**
- **Then run `report`: GO.** Run it once, through the launcher, at the commit that adds these files and changes nothing else. Review `report.md` before committing it.
- **No blocking defects.**
  - My own implementation of design §5–§6 reproduces every stored label, count, exact p-value, Holm decision, margin-0 count and the full answer. Floats agree to within 5.5e-16.
  - The runner's own G0 passes for all three models and for the answer.
  - Every record, digest and ledger binds.

## What I checked and ran
- **Where:** all scripts are in `…/scratchpad/verify104-confirm/`, run with `.venv/bin/python -I -B`.
- **Independent scripts:**
  - `task1.py`, `task4a.py`, `lock1.py`, `bind.py`, `statediff.py`, `ledger_g7.py`: json, hashlib and git only.
  - `indep_score.py`: my scorer. It imports no runner, md1, md2 or `neural_decompiler` code. torch is used only for `torch.load(weights_only=True)`, one `.pt` at a time.
  - `compare.py`, `plausibility.py`, `margins.py`: comparisons and descriptive checks.
- **`g0_runner.py`:** the one permitted in-process use of the runner (`Runner.recoveries`, `Runner.score`, `Runner.answer`, `canonical`). It ran under an audit hook that refuses any write, rename, removal or mkdir inside the repository. The hook refused nothing.
- **Not done:** I loaded no model, ran no pytest, ran no runner phase and did not run `report`.
- **The repository is unchanged:**
  - All 32,715 files outside `.git` and `.venv` have the same paths, sizes and mtimes as at the start.
  - HEAD is still `d73568f`, and `git status` shows the same two untracked paths.
  - `.git/index` was last written at 09:46:07Z, before my first command (about 09:47Z).
  - No file in `.venv` is newer than my baseline.

## 1. `confirm-result.json`
- **`content_sha256` `e3200a2f…` verifies** with my own canonical JSON. The file is exactly canonical JSON plus a newline.
- **Provenance:**
  - `protocol_commit` `d73568fe96c0…` = HEAD.
  - `design` is {path, revision 4, `70e7642`}; its blob `b6c24711…` is unchanged.
  - `scope` equals the lock's, `versions` equal the lock's and 103's, and `setup_name` is production.
- **`lock_sha256` `81a8d9d5…`** equals the working file, the HEAD blob and the digest the lock review approved.
- **Runtimes:** cpu, float32, 4 threads and `deterministic_algorithms` false for all three models. They are identical to 103's confirm runtimes.
- **Measurements:** each `.pt` file's sha256 equals the record (`42b7e2ec…` p70, `d833a89f…` p410, `4c421cd5…` p160).
- **Accounting:**
  - planned = executed = manifest size: 4,392 / 12,384 / 11,880;
  - `void` is [];
  - each `accounting.sha256` equals sha256(canonical(sorted(manifest))), so the executed keys are exactly the manifest.
- **`incidents`** is {}.
- **`run` (`787bbe66…`) cannot be checked against the state.** The state keeps no run id once confirm completes: `run.py:1082` stores it under `running`, and `run.py:1213` pops it. Neither the launcher record nor the log carries it. This is a NOTE, not a defect.
- **`at` (08:39:23Z) is the preflight time,** not the write time: `base` is built at `run.py:1171–1172`; the file was written at 09:46:00Z.

## 2. Independent recomputation (design §5–§6)
- **What my scorer implements:**
  - Δc = exact mean (`math.fsum`) of the contrast minus the plain `ref` mean;
  - ins, blk and rec = ½(ins + blk);
  - weak frames (Δc_full > −1) take −∞ in medians and lose every count;
  - the 30-frame precondition;
  - `CARRIES` and its sub-labels;
  - the nulls' per-frame values: the ⌈0.95n⌉-th smallest over all draws, repeats included (computed in integers), and N-BEST's per-frame maximum;
  - the margin sign test (wins only above 0.10) with an exact `Fraction` binomial tail at n = 36;
  - Holm at 1/40, gated on the precondition and `CARRIES`;
  - the member and selection families, with `COINCIDES` before `NOT_TESTED`;
  - rows 1–7, the suffix rule, the prefixes and the margin-0 counts.
- **Named sets:** I resolved each set's key from the plan's own head lists. The result equals the lock's `names` map exactly.

| model | quantity | mine | runner |
|---|---|---|---|
| 410M | CARRIES (rec / ins / blk, frames ≥ 0.5) | 0.8576 / 0.9504 / 0.7913, 36/36 | same (largest difference 1.1e-16) |
| 410M | N-ALL / N-CUE / N-BEST wins, p | 36, 36, 36; each p = 1/2³⁶; Holm T, T, T | same |
| 410M | members L07.H02 / L07.H10 / L17.H04 | 35 (p = 37/2³⁶) / 18 (p ≈ 0.566, median difference 0.0989) / 36; Holm T, F, T | same |
| 410M | selection B-DLA / B-TOP | 10 (p ≈ 0.998) / 11 (p ≈ 0.994); Holm F, F | same |
| 410M | margin-0 counts | 36 / 36 / 36 | same |
| 160M | CARRIES | 0.8536 / 0.9532 / 0.7792, 36/36 | same |
| 160M | nulls | 36 / 36 / 36; Holm T, T, T | same |
| 160M | members L03.H01 / L07.H07 / L11.H00 | 36 / 36 / 33 (p = 7807/2³⁶); all NEEDED | same |
| 160M | selection | COINCIDES, COINCIDES | same |
| 70M | CARRIES | 0.8606 / 0.8834 / 0.8287, 36/36 | same |
| 70M | nulls | 36 / 36 / 36; members NONE; selection COINCIDES | same |
| all | answer | `READ_SET_SPECIFIC`, `T160_READ_SET_SPECIFIC`, `T70_READ_SET_SPECIFIC`; no suffix (70M carries) | identical, canonically |

- **Float agreement:**
  - 4,298 of 6,480 (p70), 9,227 of 18,468 (p410) and 11,132 of 17,712 (p160) per-set values are bit-identical; the rest differ by at most 5.5e-16;
  - medians, null values and median differences differ by at most 2.7e-16.
  - The differences come from torch's summation order versus `fsum`, and from md1's ½(a + 1 − b) versus my ½(a + (1 − b)).
- **Nothing sits near a threshold:**
  - The closest per-frame difference to the 0.10 margin is 160M L11.H00 at 0.1001 (5e-5 away). That is ten orders of magnitude above the float discrepancy, and it cannot change a label (33 wins against a requirement of 25).
- **G0 (the runner's own code):** `Runner.score(Runner.recoveries(saved))` equals the stored score, canonically, for p70, p410 and p160. `Runner.answer` equals the stored answer.
- **§7's Holm counts confirmed:** m = 1 needs 25 wins; m = 2 needs 26 and 25; m = 3 needs 26, 26 and 25. The one-sided p is 0.0144 at 25, 0.00567 at 26 and 0.00197 at 27.

## 3. The measurements
- **Frames and tags:** each `.pt` holds exactly the lock's 36 frames, and each frame holds exactly the tags the lock's sets imply: 122, 344 and 330 per frame (2 plain plus INS/BLK for each of 60, 171 and 164 sets).
- **Values:** every tensor is float64 of length 79, with zero non-finite entries.
- **No weak frame:** Δc_full ranges over [−5.83, −1.35] for 70M, [−9.22, −4.97] for 410M and [−7.04, −3.89] for 160M.

**Measured against design §2 and §7 (no force):**

| prediction | 410M | 160M | 70M |
|---|---|---|---|
| T median rec (0.85 / 0.85 / 0.87) | 0.858 (min 0.750) | 0.854 (min 0.762) | 0.861 (min 0.788) |
| N-ALL per-frame 95th (proxy 0.002 / 0.011 / 0.013, "up to ~2×") | median 0.0032, max 0.0062 | 0.0139, max 0.031 | **0.0295, max 0.078: a miss (2.3× at the median, 6× at the max), no force** |
| N-CUE per-frame 95th (0.051 / 0.073 / 0.119) | 0.047, max 0.072 | 0.063, max 0.096 | 0.109, max 0.253 |
| N-BEST (proxies 0.150 / 0.148; 0.098; 0.119) | S 0.099, D 0.134; per-frame value median 0.134, max 0.243 | 0.095, max 0.158 | 0.109, max 0.253 (C₃: 0.132) |
| §7: "N-BEST perhaps up to ~0.3" | holds | holds | holds |
| §7: a loss needs ≥ 6 of N-ALL's (≥ 3 of N-CUE's) draws at ≥ 0.40 | no draw reaches 0.40 in any frame (largest single draw 0.063 / 0.076) | none (0.090 / 0.141) | none |
| members (C₃-based) | T−L17.H04 0.342 (≈ 0.35); T−L07.H02 0.535 (0.48–0.50); T−L07.H10 0.756 (0.73–0.77) | 0.447 / 0.501 / 0.717 (C₃ {0.407, 0.534, 0.729} in rank order) | — |
| selection (410M `NOT_BEATS`, C₃ 8 and 9 wins) | 10 and 11 wins | COINCIDES | COINCIDES |

- **T beats every null draw in every frame,** in every model.
- **The smallest per-frame gap between T and N-BEST** is 0.507 (410M), 0.610 (160M) and 0.612 (70M).

## 4. The state (`outputs/experiment-104/results.json`)
- **Digest:** `state_sha256` verifies and the file is canonical. Its file sha256, `ea423f31…`, equals the post-confirm backup in the scratchpad.
- **Phases:**
  - freeze complete;
  - reproduce passed (one attempt, run `58703c35…`);
  - lock written at `093a841`;
  - confirm `complete`, with all three models complete, no `running` mark, and measurements, accounting and scores canonically equal to the result's.
- **Ledgers:** `confirm|p70`, `confirm|p410` and `confirm|p160` have no duplicates. Each, as a sorted key set, equals its lock manifest.
- **Every confirm key is a C₄ prompt:**
  - its frame is a C₄ frame, and its cue and token match that frame's `sg` (581) or `pl` (767);
  - its sequence is one of C₄'s 72;
  - INS keys sit on `ref`, BLK keys on `two`, and PLAIN keys on their own prompt.
- **Confirm changed nothing else in the state.** Removing the confirm block and the three confirm ledgers rebuilds, byte for byte, the post-lock state the lock review recorded (sha256 `242f5d16…`).
- **G7 barrier, from the state and launcher record:**
  - The barrier runs at `run.py:1169`, before `_begin` at `run.py:1173`, and raises `PhaseError` on any overlap (`read_transfer.py:1144–1149`).
  - The launcher's first write after `.run.lock` is the state's running mark, then the `confirm|p70` ledger, and the run exits 0. So the barrier passed.
  - The pre-confirm state held no confirm ledgers.
  - My own partial check: C₄'s 72 sequences and 36 texts share nothing with 103's C₃ (36 frames) or with 102's C (36) and reserve (40).

## 5. The launcher's run record
- **Exit and timing:** exit 0 at head `d73568f`, from 08:38:59Z to 09:46:00Z.
- **Model loads:** exactly 70M@`e93a9faa…`, then 410M@`c4fc8d58…`, then 160M@`582159a2…`, each once. They equal `allowed_models` and the runner's pins.
- **Writes, all allowed, nothing refused:**
  - `.run.lock`;
  - `results.json`, eight times through `.part` files and renames;
  - each `.pt`, then `confirm-result.json`, then the final state.
  - The order is: mark → ledger → `.pt` → state, for each model in turn, then the result, then the final state. Records come before the state, and each model was persisted as it completed (design §8).
- **Digests:** the launcher `361ee344…`, `run.py` `d203b150…` (= the lock's `runner_sha256`) and 103's runner `83df4d78…` all equal the HEAD blobs.
- **Sentinel:** it matches the record's start time and head. It is the only sentinel and this is the only run record, so there was exactly one launch.
- **Model times:** about 3 min for 70M, 46 min for 410M and 18 min for 160M; about 67 min in all, against the design's estimate of about 70.
- **The run log** (`scratchpad/confirm-104.log`) shows three weight loads, the line "confirm complete; the 410M answer: READ_SET_SPECIFIC; wrote confirm-result.json", and exit 0.

## 6. The adversarial reading

**What 104 establishes:**
- **A prospective replication.** It is preregistered, on 36 new frames.
  - T₄₁₀: rec 0.858, ins 0.950, blk 0.791, with rec ≥ 0.75 in every frame. My own bootstrap of the median, with my own random generator, gives [0.842, 0.873]. C₃ gave 0.850 / 0.945 / 0.755.
  - T₁₆₀ and T₇₀ replicate likewise.
- **Interventional (causal, in the patching sense).**
  - Installing T's head outputs at p_t from the `two` run recovers about 95 % of the shift; blocking them removes about 79 %.
  - This is a claim about these outputs at this position as joint mediators of this contrast, in this template.
  - It covers total effects. It says nothing about paths, about direct versus indirect effects, or about how the heads compute.
- **Concentration relative to disjoint head sets.** No random, cue-attending or best-ranked disjoint triple reaches 0.25 in any frame.
- **Members:**
  - 410M: L07.H02 and L17.H04 are each needed; removing them costs a median 0.30 and 0.51.
  - 160M: all three heads are needed (0.41, 0.35 and 0.13).
- **Predictions:** §2's predictions are met everywhere except the 70M N-ALL level, which has no force.

**Is `READ_SET_SPECIFIC` justified?**
- **As preregistered, yes,** with the widest possible margin: 36/36 wins and p = 2⁻³⁶ for each null.
- **N-ALL and N-CUE carry almost no information,** as §7 said. Their per-frame 95th percentiles are at most 0.006 and 0.072, against T ≥ 0.75, and no draw reached 0.40 anywhere.
- **The claim rests on N-BEST (§10), and N-BEST is a weak test.**
  - T contains the top two heads of both rankings: DLA-TOP2 = SINGLETON-TOP2 = {L07.H02, L17.H04}.
  - N-BEST is therefore drawn from ranks about 3–6, whose D1 singletons are small. Its pass followed from how steeply D1's singleton values fall; on C₄ it even measured below its proxies (0.099 and 0.134 against 0.150 and 0.148).
  - N-BEST was also chosen on D1, not on C₄; a disjoint triple searched for on C₄ was never tested. U-OUT's 0.225 suggests none would come close, but joint patching is not monotone, so that is not a strict bound.
- **So "set-specific" means "concentrated in T relative to disjoint triples".** That is worth having: it closes 103's Q1 weakness, where the control was a single forced set. But it does not tell T apart from nearby alternatives. The tests that do (members and selection, which share T's heads) gave a mixed answer.

**L07.H10 (`NOT_SHOWN_NEEDED`, 18/36 at the 0.10 margin):**
- **Descriptively** (margin-0 was reported with no force; the rest is post hoc):
  - removing it lowers rec in 36/36 frames, by 0.018–0.192 (median 0.099);
  - 8 frames lie within ±0.02 of the margin;
  - there would be 21 wins at a 0.08 margin and 30 at 0.05;
  - my bootstrap of the median difference is [0.073, 0.129], which straddles 0.10.
- **Reading:** the head's contribution is consistently positive and about the size of the margin.
  - `NOT_SHOWN_NEEDED` means "not shown to exceed 0.10". It does not mean "unnecessary".
  - A margin-0 or 0.05-margin sign test must not be cited as showing it is needed; that would need a new preregistration on fresh frames.
  - Its contribution inside T (about 0.10) is more than ten times its D1 singleton (0.009). This hints at non-additivity, but joint patching does not test composition.

**Selection `NOT_BEATS` and what it means for MD-2:**
- **The results:** B-DLA {L07.H02, L17.H04, L23.H13} has median rec 0.799; B-TOP {L07.H02, L17.H04, L22.H11} has 0.791.
  - T beats them by more than 0.10 in only 10 and 11 frames.
  - T exceeds them at margin 0 in 30 and 31 frames (post hoc, no force), by a median of about 0.06.
  - At a 0.05 margin there would be only 20 wins each.
- **Reading:**
  - The rankings' top three need only D1's tables and come within about 0.06 of T. MD-2's one distinctive choice, L07.H10 instead of a late head, adds a small, consistent gain below the margin.
  - "MD-2 is not shown to select better" is the right reading. It does not mean the rankings are as good; descriptively they are slightly worse.
  - On 160M and 70M the rankings coincide with T, so MD-2 found exactly the ranking sets there.
  - Across the three models, MD-2's shown advantage over cheap rankings is nil to small. Its stage logic and stopping rule are untested by 104.

**Confounds:**
- **The template.** Since p_t = p_c + 1, "cue-attending" means previous-token attention. N-CUE shows that T's heads are not interchangeable with other previous-token heads; that is real but expected.
- **The verbs.** C₄, like C₃, uses concrete verbs with inanimate plural objects; D's verbs differ (§10). T was found on D and holds on both sets outside D with nearly the same medians. That says nothing about other templates.
- **The measure.** About 21 % of the shift survives blocking T. rec exceeds 1 in some frames (T reaches 1.04 in 160M; descriptive arms reach 1.28 in 70M); medians are robust to this. The closest frame to the weak threshold is −1.35 (70M).
- **The descriptive arms** (median rec, then ins / blk, no force):
  - **410M:**
    - U-OUT (381 heads) 0.225 (0.324 / 0.115); U-CUE (97 heads) 0.216; ALL-LAYERS (32 heads) 0.851 (T exceeds it in 24/36 frames); B-ATTN 0.082;
    - GREEDY+1/+2/+3: 0.902, 0.903, 0.936;
    - DLA-TOP1–6: 0.490, 0.756, 0.799, 0.902, 0.930, 0.959;
    - SINGLETON-TOP1–6: 0.490, 0.756, 0.791, 0.831, 0.836, 0.863.
  - **160M:**
    - U-OUT 0.171; U-CUE 0.107; ALL-LAYERS 0.901 (above T in 35/36 frames); B-ATTN 0.140; GREEDY+1 0.920;
    - DLA-TOP1–6: 0.139, 0.502, 0.854, 0.920, 0.952, 0.961;
    - SINGLETON-TOP1–6: 0.341, 0.717, 0.854, 0.920, 0.952, 0.961.
  - **70M:**
    - U-OUT 0.175; U-CUE 0.112; ALL-LAYERS 0.911 (at or above T in 31/36 frames); B-ATTN 0.109; GREEDY+1 0.948;
    - DLA-TOP1–6: 0.861 (= T), 0.948, 0.980, 0.988, 0.987, 0.969;
    - SINGLETON-TOP1–6: 0.861, 0.948, 0.939, 0.955, 0.977, 1.005.
  - **Reading:** redundancy among other heads' outputs at p_t is low, even with late, possibly relaying heads included. But T is neither complete nor unique: adding heads raises rec, and in the smaller models T's layers add about 0.05 more.

**Supported claims:**
- S-410, S-160 and S-70: each read carries the effect and beats random, cue-attending and best-ranked disjoint head sets of equal size by more than 0.10 in 36/36 frames.
- M-410: L07.H02 and L17.H04 are `NEEDED`; L07.H10 is `NOT_SHOWN_NEEDED` at the 0.10 margin.
- M-160: all three heads are `NEEDED`.
- SEL-410: `NOT_BEATS` for both rankings.
- SEL-160 and SEL-70: `COINCIDES`.

**Not supported:**
- that T is the model's algorithm, or that it is minimal, unique or complete;
- that the heads read the cue position (no position test);
- that heads outside T have no causal role;
- that L07.H10 is unnecessary, or that it is needed;
- that MD-2 selects better than the rankings;
- any composition between the heads;
- specificity against MLPs or the residual stream;
- anything beyond this template, this behavior and Pythia-deduped.

## Required (blocking) fixes
None.

## Recommended (non-blocking)
1. **Back up the git-ignored outputs durably,** outside `/private/tmp`: `outputs/experiment-104/` (ignored by `.gitignore:37`), meaning the three confirm `.pt` files, `results.json` and `reproduce-a1.pt`. The only copies are in `outputs/` and in the temporary `scratchpad/backup-exp104-postconfirm-20261019T124629`, whose digests I verified identical. G0 and `report` depend on these bytes.
2. **Commit exactly the reviewed bytes,** touching no scientific path and not rewriting history. In the commit message, cite:
   - the run id `787bbe66…`, which has no second witness (`run.py:1082`, `run.py:1213`);
   - the window 08:38:59Z–09:46:00Z;
   - the state digests before and after confirm (`242f5d16…` / `ea423f31…`);
   - the `.pt` digests.

   In future runners, keep the completed run id in the phase block.
3. **Run `report` once, through the launcher.**
   - `report()` checks neither committed code nor unchanged scientific paths (`run.py:1321–1354`), and it has no sentinel (`launch_104.py:221`). So confirm that `run.py` is still `d203b150…` before running it.
   - It loads the `.pt` files with `weights_only=False` (`run.py:1341`) after checking their sha256, which is acceptable.
   - Give `report.md` its own review before committing it.
4. **Write the final report §6 asks for (design line 239).** `report.md` does not answer Q1–Q3; the final report must, using the readings above. It should also:
   - compare the member results with §2's C₃-based predictions, not with the lock's proxies (the lock review's note);
   - record the 70M N-ALL prediction miss, and N-BEST-SINGLETON measuring below its proxy on 410M;
   - mark every margin-0 or 0.05-margin count as post hoc, with no force.
5. **State the run window from the launcher record,** not from the result's `at`, which is the preflight time.

## Digests of the reviewed bytes
- `confirm-result.json`: file `447a210ba4b0c94783d354396339ca19fd704ebce28ac5b90c67509412497a83` (content `e3200a2f…`)
- `evidence/confirm-2026-10-19/run-confirm-2026-10-19T083859.076862Z.json`: `0afd375808cb2d0ca2b99d3363cc19b824574790d1c7b420c3c10a78bf7be7b1`
- `evidence/confirm-2026-10-19/confirm-d73568fe96c0.sentinel`: `4bc086a9e6086e1e83775e52be4db199ffda1312761e9028f664e1c78e91b663`
- The state, uncommitted: `ea423f311023b35c9023a0d96683f9848fa5f087f7f3f3d0a414a1e5c6de511c`

---

**What the assistant did with this review (2026-10-19).**
- Committed the result and this folder with exactly the reviewed bytes. All four digests were re-checked before the commit and match.
- Copied the git-ignored outputs durably outside the repository and outside `/private/tmp`, to `/Users/gaborhorvath-ulenius/myprojects/neural-decompiler-backups/experiment-104/`. The copy holds the three confirm `.pt` files, `results.json` and `reproduce-a1.pt`.
- The commit message cites the run id, the window, the state digests and the `.pt` digests.
- Ran `report` once through the launcher after re-checking `run.py`'s sha256 `d203b150…`. Its output goes to its own review together with the final report, which answers Q1–Q3 with this review's readings and its notes 4–5.
