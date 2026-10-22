# Experiment 106: the AI integrity review of the rendered report (verbatim)

An AI review (a Claude subagent), not human validation, of `report.md` and this folder's run record, before their
commit. Its report (received 2026-10-22T07:06:33.181Z) follows unchanged (only the harness's two-space indentation is removed); the
assistant's dispositions follow it. `report.md` is the locked runner's rendering and is not edited.

---

**Verdict: PASS WITH NOTES.** 0 BLOCKERs, 0 SHOULD-FIXes, 6 NOTEs. `report.md` and `evidence/report-2026-10-22/` can be committed as they are.
- `report.md` is exactly what the locked runner renders. It must not be hand-edited.
- All six notes are about how a reader could take the report. Each fix belongs in the write-up (the final report and the commit message), not in `report.md`.

**How I checked.** This is an independent AI review (a separate Claude agent), not human validation.
- **Scripts.** All are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/integrity106-report/`:
  - `guard.py`: an audit hook that refuses every write outside that folder. It also makes any model load raise, by patching `TransformerBridge.boot_transformers`, `neural_decompiler.models.load_model` and transformers' `PreTrainedModel` and `_BaseAutoModelClass` `from_pretrained`.
  - `snapshot.py`: before and after snapshots.
  - `rerender.py`: the body of `report()` using the runner's own helpers, without the run lock and without the write.
  - `independent.py`: my own stdlib parse of `report.md`, checked against the records.
  - The outputs are `rerender-output.json`, `independent-output.txt`, `rerendered-report.md` and `baseline-before.json` / `baseline-after.json`.
- **How they ran.** Every script ran as `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -I -B`, with TMPDIR set inside the scratch folder.
- **What did not happen.**
  - No write was refused and no model load was attempted.
  - The 133 subprocesses were all `git --no-optional-locks ls-files --error-unmatch` or `diff --quiet`.
  - No runner phase or launcher ran.
- **Nothing changed.**
  - The before and after snapshots are identical: sha256, size, mtime and birth time of 27 files, 7 directory listings, git status and HEAD.
  - `.git/index` was last written at 06:50:41Z, the HEAD commit, so none of my calls touched it.

## Items

**1. Run record: OK.**
- **Basics.**
  - Phase `report`, argv `["report"]`, exit 0.
  - head `4d1a374be1921d8173df94a37abeb38c4e9f5b6f`, which is the committed confirmation.
  - `preflight` null, `allowed_models` {}, `model_loads` [], `refused` [].
  - Python 3.12.13, torch 2.14.0, 4 threads.
- **Timing.** It ran from 06:50:47.202Z to 06:51:10.718Z, not "about 07:00Z". That is 6 s after the HEAD commit at 06:50:41Z. If the commit message gives times, use the record's.
- **Writes.** There are exactly 3 allowed writes:
  - opening `outputs/experiment-106/.run.lock`;
  - opening `experiments/106-position-test/.report.md.vsccn6p5.part`;
  - `os.rename` (the audit event `os.replace` raises) of that `.part` file to `report.md`.
  - There was no results.json write, and no `.part` file is left anywhere.
- **Digests.**
  - `launcher_sha256` `574f05c5…` equals the file and the HEAD blob.
  - `run_py_sha256` `f4591cc9…` equals the file, the HEAD blob and the lock's `runner_sha256`.
  - The digests of position_test.py (`f6adc81d…`) and of the 105, 104 and 103 runners (`a713796b…`, `d203b150…`, `83df4d78…`) equal the lock's module digests.
- **Files.** `report.md` and the run record were both created at 06:51:10Z. There is one run record and, as designed for report, no sentinel.

**2. `report.md` equals the runner's rendering: OK.**
- **Byte comparison.** My re-render is 16,021 bytes and byte-identical to the file (sha256 `3314356f…`).
- **The runner's own strings.** The header and footer strings are literally in `Runner.report`'s source, and that file's hash is bound by the lock. `report()` writes only `report.md`: one `_write_atomic`, with no `write_state` and no `_begin`.
- **The G0 checks inside `report()` all hold.**
  - `_verified(confirm)` holds.
  - The lock's sha256 `efc915a1…` equals `result.lock_sha256`.
  - The frames and the exploration are committed and clean.
  - `rederive_exploration` passes.
  - For each model, `score_model` on the saved .pt reproduces the stored score exactly in canonical form.
  - The identity maxima re-derive (1.80e-6 / 2.10e-6 / 3.37e-6), and so does the void list (empty; all 72 frame ids are present).
  - `answer_of` and `holm_family` reproduce `answer` and `holm` exactly.
  - The 36 C₆ rows equal the lock's, and the precondition is 30 in both the lock and the setup.
  - The state has no running marks, so `_recover` is a no-op.
- **Rendering from the stored scores.** It differs only in key order and table-row order, because canonical JSON sorts keys. No value differs.
- **Lock-bound files.** The lock's five `files` digests match the files: frames `56bc4722…`, user_check `0b34de95…`, check `82f11e87…`, reproduction `1a06894e…`, exploration `3554be11…`. `report()` itself does not re-check these.

**3. Content: OK.** I parsed `report.md` independently of the runner.
- **Label table.** For each model it shows:
  - CUE_READ, content, CARRIES_AT_DISTANCE, d1 control CARRIES;
  - predicted "CUE_READ (content)", which is the lock's prediction;
  - met True, which equals the predicted label matching the observed one;
  - the C₆ string, which equals `lock.checked` and the runner's `CHECKED["user"]`.
  - All of these match `confirm-result.json`.
- **Bullets and tables.**
  - All 10 bullets per model equal the stored score dicts.
  - All 45 table rows (18 / 18 / 9) equal the stored medians and 95 % intervals at 3 decimals.
- **Other lines.**
  - The Holm line equals `result.holm`.
  - The E₆ lines equal the exploration's predictions, which equal the lock's, and its round-2 heads.
  - The scope line equals the lock's scope.
  - The footer's runner-digest line and its three caveat sentences are present.
  - There is no Incidents section, and `incidents` and `split_incidents` are both {}.
- **Support.** I found no claim in `report.md` that the records do not support. Risks of misreading are N1–N6.

**4. Local state and files: OK.**
- **results.json.**
  - `state_sha256` `ec0cdde4…` verifies with my own canonical JSON, and the file is canonical JSON plus a newline.
  - It is byte-identical (`0144567a…`) to `neural-decompiler-backups/experiment-106/results-after-confirm.json`, so the report phase changed nothing.
  - It has no report entry and no running mark, and its confirm run id equals the record's.
- **Measurement files.** All are unchanged and equal their records' pins and the backups. Their mtimes all predate the run.
  - Confirm .pt files: `9f1b9ebc…`, `1d0aa262…`, `00888509…`.
  - Explore .pt files: `1764ca78…`, `9eded010…`, `d7794d2a…`.
  - `reproduce-a1.pt`: `f580276a…`.
  - 103's archives: `ebad5e8f…`, `cf648d6d…`, `ae8ba32f…`.
- **git status.** It shows exactly `report.md`, the report run record and `evidence/final-report-2026-10-22.md`. No tracked file is modified.
  - The final-report file was created at 06:54:40Z, after the run, and is not among the run's writes. I did not review it.
- **Bytecode caches.** No `__pycache__` file changed after 05:39:49Z, so the confirm review's check of all 44 caches still covers this run.

## Findings (all NOTEs)

- **N1. The relay qualifier reads "value" in every CUE_READ model.**
  - *Evidence:* `report.md` lines 22, 57 and 92 show it for p160, p410 and p70.
    - It is a ratio of near-zero medians: rec_midV 0.008 / 0.005 / 0.017 against rec_mid 0.006 / 0.005 / 0.016.
    - Design §6 applies this qualifier to RELAY_READ only. `qualifier_of` ignores it, so the label table correctly says content.
  - *Fix:* say in the write-up that it has no meaning for a CUE_READ model. This carries over confirm review N3.
- **N2. The user check's recorded deviation is not in `report.md`.**
  - *Evidence:* the heading and every row carry the lock's string "C₆ checked by the user, from the rows the AI check kept…".
    - `user-check.json` `deviation` records that the user answered a narrower restatement of rules 3–5 (a chat message and a question form).
    - It also records that whether the user read the committed sheet is not known.
    - The word "deviation" appears nowhere in `report.md`.
  - *Fix:* state the deviation beside the qualifier in the final report and in the report commit message. This carries over lock review N3 and confirm review N4.
- **N3. The §9 limits on "content" are absent.**
  - *Evidence:* the footer covers the not-the-algorithm caveat and the source-split caveat, but not §9's limits on "content":
    - with one inserted word, attraction to the cue cannot be told apart from avoiding the verb at offset 2;
    - the query also changes between the forms.
    - "content" is the headline qualifier, and design §8 lifts the previous-token limit only "within the limit of §9".
  - *Fix:* state both limits next to "content" in the write-up.
- **N4. "met" compares the label only, and the medians are not side by side.**
  - *Evidence:* the met column is `prediction_met` (label equality, as design §6 says).
    - The predicted qualifier also matches, but that is not a recorded field.
    - `distance_prediction_met` is true in the record but is not rendered.
    - The E₆ medians sit only in the E₆ section's dicts. E₆ → C₆ for rec(T) / rec_cue / rec_mid:
      - p70: 0.854 / 0.839 / 0.021 → 0.848 / 0.809 / 0.016;
      - p160: 0.804 / 0.743 / 0.010 → 0.785 / 0.730 / 0.006;
      - p410: 0.776 / 0.618 / 0.005 → 0.786 / 0.572 / 0.005.
  - *Fix:* in the write-up, say that "met" is the label, add the qualifier and distance-label matches, and give this comparison as descriptive.
- **N5. Descriptive rows are not marked as such in the tables.**
  - *Evidence:* the per-head rows (Lxx.Hyy-whole / cue / mid) and the d1 T-cue row sit beside the T arms that carry labels, with no "descriptive" mark. At d1 the cue is the previous token (design §5.4).
    - 160M's L11.H00 is "undefined" (median d1 leftover 0.0033 < 0.02), while T's qualifier is content.
    - In 410M, L07.H10's whole is only 0.018, and it gives 0.366 of its attention to " very".
    - The per-head wholes do not add up to T's: in 160M they sum to 0.647 against 0.785.
    - 410M's T-self is 0.100, which is §9's two-step caveat for a multi-layer T.
    - For 160M and 410M the paired d2 − d1 rec(T) is −0.075 and −0.073, with intervals that exclude 0.
  - *Fix:* present these as descriptive (H4, no force) with §9's caveats, and write "carried at distance 2", not "unchanged" (confirm review N5).
- **N6 (presentation). Model order and formatting.**
  - *Evidence:*
    - The sections run p160, p410, p70 (sorted keys), not the design's 70M → 160M → 410M order.
    - Dicts print as Python reprs: `'via': None`, and p as '1/68719476736' (= 2^-36).
    - Tiny negative values print as -0.000.
    - None of this changes a value.
  - *Fix:* none in `report.md`. Use model order in the write-up.

**Scope.** `report()` recomputes everything from the saved measurements. Without the weights it cannot re-derive the measurements themselves, which rest on the confirm run and its review (identity ≤ 3.4e-6 and the reproduction gate).

## Digests verified (sha256)

- **Report phase:**
  - `report.md`: `3314356ff16093960fbee98fa8e023e95f4828d94a8472ec3861e1c30ae7155f` (equals the re-render)
  - run record: `d92726acc14371e515a72df438d28aceb3eb37088ef5948c8bede526086fc640`
- **Code:**
  - launcher: `574f05c52e6ce46b89c72e890cd6f2bdd9f9907ef3a63c6cfdccc52bdbc58fe3`
  - run.py: `f4591cc90929ce10c74bee37b87c4609372a384014690cb7dafedd5ff057fa08` (equals the lock's `runner_sha256`)
  - position_test.py: `f6adc81d…`
- **Records:**
  - lock: file `efc915a1…`, content `0af05815…`
  - confirm-result.json: file `ad49ae36…`, content `0af83159…`
  - exploration `3554be11…`, frames `56bc4722…`, user-check `0b34de95…`, linguistic-check `82f11e87…`, reproduction `1a06894e…`
- **Local state:** results.json `0144567a…` (state `ec0cdde4…`), equal to the post-confirm backup.
- **Measurements:**
  - confirm .pt: p70 `9f1b9ebc…`, p160 `1d0aa262…`, p410 `00888509…`
  - explore .pt: p70 `1764ca78…`, p160 `9eded010…`, p410 `d7794d2a…`
  - reproduce-a1.pt: `f580276a…`
  - 103's archives: p70 `ebad5e8f…`, p160 `cf648d6d…`, p410 `ae8ba32f…`
- **HEAD:** `4d1a374be1921d8173df94a37abeb38c4e9f5b6f`

---

## Dispositions (by the assistant)

| note | disposition |
|---|---|
| N1. The relay qualifier reads "value" in every CUE_READ model | the final report (`final-report-2026-10-22.md`) says it has no meaning for a CUE_READ model |
| N2. The user check's deviation is not in `report.md` | the final report states the deviation beside the qualifier; so does the commit message |
| N3. §9's limits on "content" are absent | the final report states both: verb avoidance at offset 2 is not told apart from attraction to the cue, and the query changes between the forms |
| N4. "met" compares the label only | the final report says that "met" is the label (design §6), that the predicted qualifier equals the observed one and that `distance_prediction_met` is true, and gives the E₆ → C₆ medians side by side as descriptive |
| N5. Descriptive rows are not marked in the tables | the final report presents the per-head rows as H4, descriptive, with §9's caveats, and says "carried at distance 2", not "unchanged" |
| N6. Model order and formatting | no change to `report.md`; the final report uses the order 70M, 160M, 410M |

The run record gives the report phase's time as 06:50:47Z to 06:51:10Z.
