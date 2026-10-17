# Experiment 102 freeze (2026-10-17): integrity review

*An AI review (Claude, the operator), not human validation.*

The freeze ran once through `evidence/launch_102.py` at `b5703f1` (exit 0; `run-freeze-*.json`, `production.log`): no
model was loaded, torch ran on 4 threads, and the only repository writes were the run lock, `confirmation-v1.json`
(through its temporary file) and the results state.

Checked against the committed human check (`30856c4`) and plan § The freeze:
- `selected` holds 36 candidates: 38, 40, 42, 45–47, 51, 52, 54, 56, 57, 59–72, 75–79, 90, 91, 94, 97–99. They are
  exactly the first 36 kept candidates in order; none of the 17 flagged candidates is selected; the frames' numbers
  equal `selected`.
- The reserve holds 40 frames; the file's content digest verifies; the results state records the file's sha256 and only
  the `freeze` phase.

**A launcher defect, found in this run and fixed before any model phase.** The run record lists two refused
`os.remove` events on `probe-source` and `probe-link` at the repository root. They came from `filelock`'s import-time
probe, which links two files inside a `tempfile.TemporaryDirectory`; its cleanup removes them by names relative to a
directory descriptor, and the hook resolved those names against the working directory instead. The probe caught the
refusal (it only decides whether `filelock` hardens a link). No repository file was created or removed, and the freeze's
output depends only on the tokenizer and the committed inputs. The hook now resolves each event's paths through its
directory descriptor (101's approach), and its self-test covers this case.
