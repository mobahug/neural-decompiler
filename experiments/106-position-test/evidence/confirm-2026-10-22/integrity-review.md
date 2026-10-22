# Experiment 106: the AI integrity review of the confirmation (verbatim)

An AI review (a Claude subagent), not human validation, of `confirm-result.json` and this folder's run record and sentinel,
before their commit. Its report (received 2026-10-22T06:49:23.939Z) follows unchanged (only the harness's two-space indentation is removed);
the assistant's dispositions follow it.

---

**Verdict: PASS WITH NOTES.** I found 0 BLOCKERs, 0 SHOULD-FIXes and 6 NOTEs. Nothing should stop the commit of `confirm-result.json` and `evidence/confirm-2026-10-22/` as they are.

**How I checked.** This is an independent AI integrity review by a separate Claude agent. It is not human validation.
- **Scripts.** I wrote five read-only scripts in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/integrity106-confirm/`:
  - `guard.py`: an audit hook that refuses every write outside that folder, plus a patch that refuses any model load (`TransformerBridge.boot_transformers` and `load_model`).
  - `check_1_record.py`: items 1, 6 and 7, using the stdlib and git only.
  - `check_2_exec.py`: items 2 and 3, using the runner's helpers.
  - `check_4_independent.py`: item 4, my own code with no runner import.
  - `check_5_bytecode.py`: the bytecode caches.
  - Each script's output is in the same folder as `check_*_output.txt`.
- **How they ran.** All ran as `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -I -B`, with TMPDIR set inside the scratch folder.
- **What did not happen.** No model load was attempted. No runner phase or launcher ran. No write was refused. All git calls used `--no-optional-locks`.
- **Nothing changed.** A before/after snapshot of every relevant file's sha256, mtime and birth time is identical (`baseline-before.txt` and `baseline-after.txt` in the same folder). `git status` is still exactly the two untracked paths.

## Items 1–8

**1. Record integrity: OK.**
- **Digest and format.**
  - `content_sha256` `0af831594692…` recomputes with my own canonical JSON (sorted keys, compact separators, `ensure_ascii=False`, `allow_nan=False`).
  - The file is exactly the canonical JSON plus a newline (file sha256 `ad49ae36…`).
  - It has no non-finite values and no `*_nonfinite` markers.
- **Lock binding.**
  - `lock_sha256` `efc915a1…` equals the lock file and the HEAD blob.
  - The lock's own content digest `0af05815…` verifies.
- **Commit and design.**
  - `protocol_commit` equals HEAD `affa06ee85b76b85be5280820e28ad1168751538`.
  - `design` is {revision 4, commit 8ccad6d, path}.
  - scope, versions and setup "production" equal the lock's.
  - runtimes (cpu, float32, 4 threads) equal explore's.
- **Run and incidents.** `run` `4bcc9b51…` equals results.json `phases.confirm.run`. `incidents` and `split_incidents` are both `{}`.
- **No scientific change since the lock.**
  - Between 398c021 and affa06e only the lock, the md and the two lock-evidence files changed.
  - No tracked file is modified. The only untracked files are the record and the two evidence files.
  - The last commit touching src/ or any of the five runners is 63a087b.
  - The design file is unchanged: blob `dec15467…`, sha256 `a498b3c3…`.
  - `lock.files` (5 files), `runner_sha256` and all 42 module digests still match the files.

**2. Execution: OK.**
- **Ledgers and accounting.** For each model, the ledger `confirm|<tag>` equals `confirm_model`'s ordered keys exactly. Sorted, it equals the lock manifest: 792, 1440 and 1440 keys, with no repeats.
  - The accounting shows planned = executed = 792 / 1440 / 1440 and `void: []`.
  - Its sha256 equals the ledger digest and the lock's `manifest_sha256` (`1de69e12…`, `8bfc1597…`, `4dd85c84…`).
  - Under 102's Executor semantics (every key claimed once; `finish` requires done ∪ void to equal the ledger, with the counts adding up), this means every key ran exactly once and nothing else ran.
- **Saved contrasts.** Each .pt file holds exactly the 72 C₆ frame ids and one contrast per ledger key: 792 / 1440 / 1440 tensors of 79 float64 values, all finite.
- **Identity check.** Every frame × T head × cue has an entry (144 / 432 / 432). All are finite.
  - The maxima are 1.80e-6 / 2.10e-6 / 3.37e-6, against tolerances of 1e-3 / 0.0304 / 0.0475.
- **Attention rows.** Every layer and both cues are present, shaped [heads, p_t+1]. All values are finite and non-negative, and each row sums to 1 within 2.3e-7.
- **Measurements.** Each record sha256 equals its .pt file. There are no void runs.
- **G7 freshness, checked as the lock review did.**
  - Before confirm, the 288 C₆ sequences (4 cues × 72 frames) are fresh against the 48,605 spent G7 sequences plus 106's 84 own sequences. For the own sequences I used the ledgers of the pre-confirm state backup.
  - Each confirm ledger ran exactly the 144 one/two prompts.
  - Confirm's forbidden set keeps C₆'s 144 three/many prompts and all 13 spares guarded, and lifts only the 144 one/two prompts.
  - Nothing confirm ran was in G7 or in 106's earlier ledgers.
  - A re-run's barrier would now refuse.

**3. G0 (with the runner's own code, as `report` does): OK.**
- `Runner.score_model` on each .pt reproduces the record's score exactly in canonical form, and the identity maximum and the void runs (none) re-derive.
- `answer_of` and `holm_family` reproduce `answer` and `holm` exactly.
- The report's other checks also pass now:
  - `rederive_exploration` passes (2.0 s);
  - `_verified(confirm)` holds;
  - the lock's sha256 equals `result.lock_sha256`.

**4. Independent recomputation from the design's definitions: OK, no discrepancy.**
- **How I computed it.**
  - Positions come from the token lists in frames-106.json (p_c = len(prefix), p_t = p_c+1 or p_c+2, p_m = p_c+1).
  - c̄ is the mean over the 79 nouns, and Δc_full = c̄(two) − c̄(one).
  - ins = Δc(INS)/Δc_full, blk = 1 − Δc(BLK)/Δc_full and rec = ½(ins+blk). Weak frames are those with Δc_full > −1 nat, and they take the worst value in guarded medians.
  - att = ½(A_one + A_two); T's value is the mean over its heads; shares are s_c = att_c/(1−att_m) and s_b = att_b/(1−att_c).
  - The bootstrap is my own implementation of the design's procedure: `torch.Generator().manual_seed(20261017)`, 10,000 resamples, nearest rank. The binomial p and Holm are exact.
- **Agreement.**
  - Per-frame values match the record within 2.2e-16.
  - Every arm's ins/blk/rec median, and every interval, matches within 1.1e-16 (2 arms at d1; 7 or 16 at d2).
  - Every count and label is identical.
- **Weak frames and precondition.** There is no weak frame at either distance. The Δc_full ranges (d1 / d2) are:
  - p70: [−6.07, −1.86] / [−5.68, −2.19];
  - p160: [−6.59, −3.03] / [−6.62, −3.62];
  - p410: [−7.93, −4.51] / [−8.39, −4.83].
  - So the precondition holds at 36 ≥ ⌈30n/36⌉ = 30 at both distances in all three models.
- **Source label.**
  - rec_cue − rec_mid > 0.10 in 36/36 frames in every model. The smallest margins are 0.673, 0.462 and 0.399; none is within 0.02 of 0.10.
  - The reverse direction wins 0/36. The exact p-values are 2^-36 = 1/68719476736 and 1.
  - Guarded median rec_cue is 0.809 / 0.730 / 0.572, all ≥ 0.30, so the label is CUE_READ (threshold ⌈0.75n⌉ = 27).
- **Carries.** The label is CARRIES at d1 and at d2 for all three models, and the unscaled and scaled versions agree at n = 36.
- **Cue qualifier, from T's mean attention.**
  - The median of s_c(d2) − s_b(d1) is 0.388 / 0.455 / 0.419, all ≥ 0.10.
  - The median of att_c − att_m is 0.519 / 0.775 / 0.378, all > 0.
  - The leftovers are d1 0.325 / 0.121 / 0.346 and d2 0.860 / 0.955 / 0.836, all ≥ 0.02.
  - So the qualifier is content in all three models.
- **Relay qualifier.** It recomputes as "value" in all three models; it is descriptive only (see N3).
- **Paired d2 − d1 differences (n = 36).**
  - rec(T): −0.010 [−0.025, 0.002], −0.075 [−0.093, −0.064], −0.073 [−0.084, −0.063].
  - rec_cue: −0.025 [−0.041, −0.003], −0.112 [−0.145, −0.091], −0.169 [−0.184, −0.150].
- **Holm at 1/40.** All three cue-over-mid tests pass and all three mid-over-cue tests fail. The 27/36 tail is 0.001967, below 0.025/6.

**5. Labels against the predictions: OK.**
- **The labels.** All three models are CUE_READ with qualifier content, CARRIES_AT_DISTANCE and d1_control CARRIES, so `qualified_by_d1` is false.
- **The predictions.** The lock predicted CUE_READ (content) and CARRIES_AT_DISTANCE for each model.
  - `prediction_met` is true. It compares the label, as design §6 states.
  - The predicted qualifier, content, also equals the observed one. This is not a recorded field, so the report should state it.
  - `distance_prediction_met` is true.
  - H0 holds in all three models, including 70M at d2.
  - H1 holds, with d1 rec(T) medians of 0.864 / 0.871 / 0.847 (the prediction said near 0.85–0.87).
- **E₆ medians against C₆ (descriptive).** Each is rec(T) / rec_cue / rec_mid, predicted → observed:
  - p70: 0.854 / 0.839 / 0.021 → 0.848 / 0.809 / 0.016;
  - p160: 0.804 / 0.743 / 0.010 → 0.785 / 0.730 / 0.006;
  - p410: 0.776 / 0.618 / 0.005 → 0.786 / 0.572 / 0.005.
- **Per-head results don't change the reading.**
  - 160M L11.H00 is "undefined" because its d1 leftover is 0.0033 (it gives 0.997 of its attention to the cue at d1). Per-head qualifiers have no force. T's qualifier uses T's mean attention, whose leftover is 0.121. Both other 160M heads are individually content (share differences 0.541 and 0.251; att_c − att_m 0.751 and 0.632).
  - In 410M all three heads are content. L07.H10 still gives 0.366 of its attention to " very" (att_c − att_m only 0.058), and it carries little at d2 (whole 0.018). L17.H04's whole is 0.417, of which the cue part is 0.202.
- **What the labels establish.**
  - *Localization:* T itself is 103's d1 localization and is not re-tested here. Within T's output at p_t at distance 2, the effect comes from the cue's position, mostly through the cue's value (cueV ≈ cue: 0.838 / 0.733 / 0.563). It does not come from " very" (≤ 0.016) or from the prefix (≈ 0).
  - *Prediction:* the preregistered label, qualifier and distance label from E₆ recurred on 36 fresh frames in all three models.
  - *Causality:* install and block patching of T's outputs, and of their source parts, is interventional evidence that the cue-sourced component carries most of the one→two shift through T on these prompts.
- **What they do not establish.**
  - That heads outside T have no role, or that this is the model's algorithm.
  - That the parts add up. Design §9 says they need not, and here cue + mid + self + prefix is 0.83 / 0.74 / 0.68 against wholes of 0.85 / 0.78 / 0.79.
  - That "content" means attraction to the cue rather than avoidance of the verb at offset 2. §9 says these cannot be told apart, and the query also changes between the two forms.
  - Any generalization beyond " very", this template, gradable adjectives, C₆'s kind of rows and the three Pythia-deduped models.
  - The attention qualifier is a descriptive rule on attention weights, not a causal test.

**6. Run record: OK.**
- **Phase and versions.** phase confirm, argv ["confirm"], exit 0, head affa06e (full hash), 06:22:00.066Z → 06:31:36.855Z. Python 3.12.13, torch 2.14.0, 4 threads.
- **Model loads.** Exactly 70M (e93a9faa…), 160M (582159a2…) and 410M (c4fc8d58…), in that order, equal to `allowed_models`. These are the same revisions as the explore and reproduce run records.
- **Preflight.**
  - Memory: 2,501,754,880 bytes (2.330 GiB ≥ 2.25 GiB), which equals the recorded free + inactive + speculative pages × 16,384.
  - Disk: 13.60 GB free, against the 10 GB floor.
  - Swap: 2.25 GB in use, recorded.
- **Writes.** 25 allowed writes and none refused:
  - `.run.lock`;
  - eight results.json writes, each a `.part` file and a rename;
  - the three .pt files;
  - confirm-result.json.
  - Their order shows each model's ledger written before its runs, and the record written before the final state.
- **Digests.** `launcher_sha256` is `574f05c5…`, matching the file, the HEAD blob and the explore/reproduce records; this closes lock review N5. The run.py, position_test.py and 103–105 runner digests equal the lock's.
- **Sentinel.** `confirm-affa06ee85b7.sentinel` contains "confirm launched at 2026-10-22T06:22:00.065993Z on affa06ee…".
- **The refused first launch left nothing behind.**
  - The refused launch at 06:19:19Z exited 1 in the launcher's preflight. That check runs before HEAD is read, before the folder is created and before the sentinel.
  - The evidence folder was born at 06:22:00Z and holds exactly one sentinel and one record. There is exactly one confirm evidence folder.
  - The pre-confirm backup (06:19:13Z) is the post-lock state `0e4d5888…`.
  - No wrapper or launcher process is still running.

**7. Local state: OK.**
- results.json is canonical and its `state_sha256` `ec0cdde4…` verifies.
- Compared with the pre-confirm backup, the only differences are:
  - `phases.confirm` added (status complete, the run id, no running mark);
  - ledgers `confirm|p70`, `confirm|p160` and `confirm|p410` added.
  - Nothing else differs.
- The state's model blocks and scores equal the record's.
- The post-confirm backup equals the current results.json and all three .pt files.
- The explore .pt files, reproduce-a1.pt and 103's three archives still equal their records' sha256.

**8. Commit and report dependencies: nothing blocks.**
- **Bytecode caches (closes lock review N7).** All 44 `__pycache__` files that Python would load are byte-for-byte equivalent to fresh compiles of the clean committed sources: src/, the 102–106 runners and the launcher. I compared the unmarshalled code objects with fresh compiles.
- **What the report needs to stay unchanged:**
  - the lock, frames-106.json and exploration-106.json, committed and clean;
  - confirm-result.json;
  - the confirm, explore and 103 .pt files.
- **Commit scope.** Commit only the record, the evidence folder and this review, with no scientific path.
- **Do not relaunch confirm.** After the commit HEAD changes, so a new launch would add a new sentinel and a refused (exit 1) run record to the evidence folder before the runner's "confirm runs once" refusal. No model would load.

## Findings (all NOTEs)

- **N1 (NOTE, operational): keep a durable copy of the confirm .pt files.**
  - *Why:* confirm is once-only and the report's G0 depends on these files. They are git-ignored.
  - *Where they are now:* only in `outputs/experiment-106/confirm/` and in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/backup-exp106-postconfirm-20261022T063152/`. /private/tmp is cleared at reboot.
  - *Fix:* before the report and before any cleanup or reboot, copy the three files and results.json to a location outside /private/tmp. Check them against the recorded sha256 (`9f1b9ebc…`, `1d0aa262…`, `00888509…`), and never touch `outputs/experiment-106/`.
- **N2 (NOTE): the refused first launch has no trace in the repository.**
  - *Why:* this is by design, since a preflight refusal spends nothing. It is recorded only in the scratchpad log `confirm-106.log` (2.06 GiB < 2.25 GiB).
  - *Also unrecorded:* the wrapper that waited for headroom, `wait_then_confirm2.sh`, takes its threshold as an argument, and that value is not recorded.
  - *Fix:* state the refusal, and that the launcher's own preflight then measured 2,501,754,880 bytes, in the commit message or in this review's dispositions.
- **N3 (NOTE): `relay_qualifier` reads "value" in all three models, but no model is RELAY_READ.**
  - *Why it doesn't matter for the labels:* design §6 applies this qualifier only to RELAY_READ. Here it is a ratio of near-zero medians: rec_midV 0.017 / 0.008 / 0.005 against rec_mid 0.016 / 0.006 / 0.005. The answer's qualifier is correctly the cue qualifier.
  - *The risk:* the report renders the field verbatim, so a reader may take it as a finding.
  - *Fix:* say in the write-up that it has no meaning for a CUE_READ model. No code change.
- **N4 (NOTE, carried from lock review N3): the user check's deviation is not in the qualifier.**
  - *Why:* every answer's `checked` string is the standard qualifier. The user answered a narrower restatement of rules 3–5, which is recorded in user-check.json `deviation`.
  - *Fix:* state the deviation beside the qualifier in the report write-up and in the commit message.
- **N5 (NOTE, interpretation): the read is weaker at distance 2 in 160M and 410M.**
  - The paired rec(T) difference is about −0.07 and rec_cue's is −0.11 / −0.17, with intervals that exclude 0. 70M's rec(T) is unchanged (its interval includes 0).
  - In 410M a T-self part of 0.100 appears, which is §9's two-step caveat for a multi-layer T.
  - *Fix:* in the write-up, say "carried at distance 2" (CARRIES_AT_DISTANCE), not "unchanged". Present H4's per-head results as descriptive only.
- **N6 (NOTE, limits of this review): two things here rest on the runner's own checks.**
  - The split replacements cannot be re-derived from the saved data without model weights, which I did not load. Their correctness rests on two things:
    - the reproduction gate: the all-sources split matched the whole patch within 1e-3 nat, and prefixV and R_m(0) reproduced the plain contrasts bit for bit;
    - confirm's identity check, at ≤ 3.4e-6.
  - The saved contrasts are consistent with that: the prefix part is about 0, and cueV is about equal to cue.
  - I did not hash the model snapshot folders. The runner verified them before its mark.
  - *Fix:* none needed; state this scope in the report.

Earlier lock notes are now closed: N5 (the launcher digest matches), N6 (confirm ran with 2.33 GiB and 13.6 GB free, with no incident) and N7 (the bytecode caches verified).

## Key verified values

| | p70 {L03.H04} | p160 {L03.H01, L07.H07, L11.H00} | p410 {L07.H02, L07.H10, L17.H04} |
|---|---|---|---|
| label / qualifier | CUE_READ / content | CUE_READ / content | CUE_READ / content |
| distance label; d1 control | CARRIES_AT_DISTANCE; CARRIES | same | same |
| prediction met: label / qualifier / distance | yes / yes / yes | yes / yes / yes | yes / yes / yes |
| d2 rec, T-whole [95 % CI] | 0.848 [0.830, 0.860] | 0.785 [0.770, 0.806] | 0.786 [0.763, 0.799] |
| d2 rec, T-cue [95 % CI] | 0.809 [0.796, 0.829] | 0.730 [0.698, 0.749] | 0.572 [0.557, 0.595] |
| d2 rec, T-mid / T-self | 0.016 / 0.005 | 0.006 / 0.007 | 0.005 / 0.100 |
| d1 rec, T-whole [95 % CI] | 0.864 [0.844, 0.885] | 0.871 [0.851, 0.890] | 0.847 [0.842, 0.860] |
| T attention at d2: to cue / to " very" | 0.658 / 0.140 | 0.826 / 0.045 | 0.532 / 0.164 |
| wins cue − mid > 0.10 (mid − cue) | 36/36 (0) | 36/36 (0) | 36/36 (0) |
| p (cue over mid); Holm at 1/40 | 2^-36 ≈ 1.46e-11; pass | same | same |
| precondition, d1 / d2 (threshold 30) | 36 / 36 | 36 / 36 | 36 / 36 |
| identity max (tolerance) | 1.80e-6 (1e-3) | 2.10e-6 (0.0304) | 3.37e-6 (0.0475) |
| void runs; keys planned = executed | 0; 792 | 0; 1440 | 0; 1440 |
| .pt sha256 | 9f1b9ebc… | 1d0aa262… | 00888509… |

Other digests:
- confirm-result.json: file `ad49ae36…`, content `0af83159…`
- run record: `d3c6d205…`
- sentinel: `c28b5f61…`
- lock: `efc915a1…`
- results.json: state `ec0cdde4…` (pre-confirm `0e4d5888…`)
- run id: `4bcc9b5178024c0baa089543d4ee7476`

---

## Dispositions (by the assistant)

| note | disposition |
|---|---|
| N1. Keep a durable copy of the confirm .pt files | applied before the report: the three confirm files, the explore files, `reproduce-a1.pt` and `results.json` are copied to `/Users/gaborhorvath-ulenius/myprojects/neural-decompiler-backups/experiment-106/` (outside the repository and outside /private/tmp, next to 104's and 105's copies); every copy's sha256 equals the source's (confirm `9f1b9ebc…`, `1d0aa262…`, `00888509…`); `outputs/experiment-106/` is untouched |
| N2. The refused first launch has no trace in the repository | recorded here and in the commit message: the first launch, at 06:19:19Z, was refused by the launcher's preflight (free, inactive and speculative memory 2.06 GiB < 2.25 GiB) before its sentinel, so it spent nothing. The assistant then ran a wrapper that waited for headroom and launched once: first with a threshold of 2.5 GiB (stopped by the assistant before it launched anything, when the measure hovered near 2.25 GiB), then with 2,469,606,196 bytes (2.3 GiB, just above the launcher's floor) and 11 GB of disk. It launched at 06:22:00Z, when its own measure read 2,505,850,880 bytes; the launcher's preflight then measured 2,501,754,880 bytes and 13.60 GB of disk free (this folder's run record) |
| N3. `relay_qualifier` reads "value" but no model is RELAY_READ | the final report says that the relay qualifier has no meaning for a CUE_READ model (design §6 applies it to RELAY_READ only; here it is a ratio of near-zero medians) |
| N4. The user check's deviation is not in the qualifier | the commit message and the final report state the deviation beside the qualifier |
| N5. The read is weaker at distance 2 in 160M and 410M | the final report says "carried at distance 2" (CARRIES_AT_DISTANCE), not "unchanged", gives the paired differences, and presents the per-head results and the 410M self part as descriptive only |
| N6. Two things rest on the runner's own checks | the final report states this review's scope: the split replacements are not re-derived without the model weights; they rest on the reproduction gate and on confirm's identity check (≤ 3.4e-6) |
