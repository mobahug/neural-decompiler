# Experiment 102: Does an Explicit Read-Discovery Procedure Transfer Blind to Pythia-160M?

**Status (2026-10-15): implemented, not run.** No phase has run; no model has been loaded for 102 except in tests on
fakes. Design [revision 5](../../docs/superpowers/specs/2026-10-15-experiment-102-blind-read-discovery-transfer-design.md)
(`6f22c20`, proposed, not decided: §14 awaits the user) and plan
[revision 10](../../docs/superpowers/plans/2026-10-15-experiment-102-blind-read-discovery-transfer-plan.md) (`dbc7364`),
after three AI plan reviews, three AI implementation reviews and six AI re-checks of the fixes (the sixth passed)
([verbatim](../../docs/superpowers/plans/2026-10-15-experiment-102-implementation-reviews.md)). Every review cited is an
AI review, not human validation; the human expert review recommended before the freeze has not taken place.

102 tests whether MD-1, a fixed procedure that found 70M's read (C004's variable), finds a read in Pythia-160M on spent
data alone, and whether that read passes the same causal battery on 36 fresh frames, with specificity controls and
simple baselines (MD, PC1, LDA, GRAD, equal-length and footprint-matched edits, naive head selections). It also runs
C004's Level-4 battery on 70M with 011's read, with MD-1's own 70M read as a positive control.

## Code

- **`src/neural_decompiler/read_discovery.py`** (`md1`): MD-1's decision logic and round specifications, pure.
- **`src/neural_decompiler/read_transfer.py`** (`rt`): the model configurations, pins and snapshot digests, each model's
  reads, the k-general geometry, the literal arm table, every arm's edit, the baselines, the freeze and G7, the
  sanctioned entry points (`run_arm`, `run_patch`, `grad_at_sites`, `run_tokens`), the contract's measurements,
  calibration, PS, PT, the statistics, the labels and the 160M verdict. It calls 24 pinned modules and edits none.
- **`run.py`**: the phases below. Every model-running phase writes its round's ledger before any prompt runs, accounts
  for every key exactly once, and refuses C and reserve prompts (and 160M's D before `discover`) by token sequence.
- **Tests:** `tests/test_read_discovery.py`, `tests/test_read_transfer.py` (tier A); `tests/test_experiment_102_runner.py`
  (tier B, TinyPlural worlds); `tests/test_read_transfer_pythia.py` (tier C: 70M on spent prompts only);
  `tests/test_pythia_160m_contract.py` (only under authorization 0, with `NEURAL_DECOMPILER_RUN_160M_CONTRACT=1`).
  `tests/conftest.py` refuses any 160M load in a test session without that variable.

## Phases (each only when the user separately authorizes it)

| phase | authorization | writes | who commits |
|---|---|---|---|
| `validate` | none (no model) | nothing | — |
| `freeze` | none (tokenizer only) | `confirmation-v1.json` | the operator, after review |
| `contract` | **0** | `contract-v1.json` (160M on neutral prompts only) | the operator, after review |
| `retrodict` | **1** | `md1-record.json` on a pass | **the user** |
| `discover` | **2** | `discovery-160m.json` (a result, a stop or an incident) | **the user**, after the integrity review |
| `verify` | none (weights only, no forward pass) | nothing; re-derives `--record md1` or `--record discovery` from its saved measurements (the integrity review's tool) | — |
| `calibrate` | **3** | `calibration-p70.json`, `calibration-p160.json` | the operator, after review |
| `lock` | none (weights only) | `preregistration-lock.json`, `preregistration.md` | **the user** |
| `stage1` | **4** | `stage1-table.json` | **the user** |
| `confirm` | **5** | `confirm-result.json`; the measurements (in `outputs/experiment-102/`) | — |
| `report` | none | `report.md` | — |

Every attempt and incident also leaves a file here (`retrodiction-a<n>.json`, `incident-<phase>-<n>.json`); with any of
them, the runner refuses to start from a missing `outputs/experiment-102/results.json`. Every phase that writes a record
refuses uncommitted changes under `src/` or to `run.py`. Run one command at a time: every phase but `validate` holds an
exclusive lock on `outputs/experiment-102/.run.lock` while it runs (a launcher calling a phase method holds it too), and
a second command refuses. A run that dies (a kill,
a power loss) is recovered by the next command: restored from what it recorded, or recorded as an incident.

Before any phase: restore `outputs/experiment-020/results.json` from 023's committed archive (see
`experiments/023-block0-completion/evidence/archive/`); `validate` checks every input it needs. Run with the
repository's `.venv`, `HF_HUB_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`.

## The human linguistic check (before the freeze; operator default O4)

The freeze refuses until `human-linguistic-check.json` is committed. The user, or a person the user names, checks
every candidate that could enter C (60 candidates for 36 slots) in one pass, using
[`human-linguistic-check.template.json`](human-linguistic-check.template.json): `keep` or `flag` (with a reason) for each,
with the checker's name and the date. C is the first 36 kept, eligible candidates in this order. The AI flags are an AI
judgment, advisory only; if every firm and arguable flag were upheld, 43 candidates would remain.

| # | text | AI flag (advisory) |
|---|---|---|
| 37 | Nate and Olive fed {cue} sick | arguable: a noun reading ('the sick') — design §15 |
| 38 | Phil and Rosa chose {cue} bland |  |
| 39 | Ron and Sue grew {cue} lush | noun reading ('lush') — design §15 |
| 40 | Tim and Vicky calmed {cue} angry |  |
| 41 | Adam and Betty drew {cue} quick | adverb reading ('drew one quick') — design §15 |
| 42 | Clare and Doug wrote {cue} funny |  |
| 43 | Dean and Ellen sang {cue} slow | adverb reading ('sang one slow') — design §15 |
| 44 | Fred and Gwen told {cue} odd | reciprocal or other reading ('told one…') — design §15 |
| 45 | Hugh and Iris heard {cue} strange |  |
| 46 | Jake and Karen made {cue} simple |  |
| 47 | Lisa and Matt bought {cue} decent |  |
| 48 | Neil and Olga found {cue} real | adverb reading ('found one real…') — design §15 |
| 49 | Paul and Rita adopted {cue} lost | arguable: 'lost' as a noun or participle reading — design §15 |
| 50 | Ray and Sally picked {cue} early | adverb reading ('picked one early') — design §15 |
| 51 | Sam and Tina ate {cue} stale |  |
| 52 | Ted and Una hired {cue} smart |  |
| 53 | Vince and Wendy met {cue} nice | reciprocal reading ('met one…') — design §15 |
| 54 | Alan and Bea fed {cue} cute |  |
| 55 | Carl and Dina drew {cue} pretty | arguable: adverb reading ('pretty …') — design §15 |
| 56 | Eric and Flora fixed {cue} torn |  |
| 57 | Gary and Helen trained {cue} keen |  |
| 58 | Ian and Jill chased {cue} fast | noun reading ('fast') — design §15; its verb 'chased' is 111's (operator's note) |
| 59 | Ken and Laura cleaned {cue} worn |  |
| 60 | Leo and Mona scrubbed {cue} stained |  |
| 61 | Abe and Cara loaded {cue} bulky |  |
| 62 | Bart and Della rinsed {cue} muddy |  |
| 63 | Cody and Erin wiped {cue} dusty |  |
| 64 | Drew and Fiona baked {cue} tasty |  |
| 65 | Evan and Gail swept {cue} sandy |  |
| 66 | Frank and Hazel roasted {cue} hot |  |
| 67 | Glen and Ida raised {cue} lively |  |
| 68 | Hal and Joy rescued {cue} loyal |  |
| 69 | Ike and Kay crossed {cue} icy |  |
| 70 | Jay and Lena climbed {cue} rocky |  |
| 71 | Kirk and Mae hired {cue} bald |  |
| 72 | Lars and Nora planted {cue} slender |  |
| 75 | Otto and Ruth kept {cue} cracked |  |
| 76 | Pat and Rhea sanded {cue} scratched |  |
| 77 | Reed and Sky stacked {cue} folded |  |
| 78 | Sid and Tara tied {cue} rolled |  |
| 79 | Toby and Vera fixed {cue} twisted |  |
| 90 | Heath and Rae replaced {cue} dim |  |
| 91 | Ivan and Sage painted {cue} spotted |  |
| 94 | Lane and Wren hushed {cue} noisy |  |
| 97 | Owen and Paige adopted {cue} playful |  |
| 98 | Rhys and Tessa hosted {cue} grateful |  |
| 99 | Sean and Ursula designed {cue} elegant |  |
| 100 | Troy and Viola trained {cue} handsome |  |
| 101 | Victor and Wanda planted {cue} lovely |  |
| 102 | Wyatt and Xena interviewed {cue} hopeful | noun reading ('hopefuls') — plan review 3 |
| 103 | Zeke and Amber spent {cue} sunny | arguable: 'spent' invites a money or duration reading — plan review 3 |
| 104 | Brian and Clara spent {cue} rainy | arguable: 'spent' invites a money or duration reading — plan review 3 |
| 105 | Colin and Daisy bought {cue} silly |  |
| 106 | Derek and Elise hired {cue} tough | noun reading ('hired two toughs') — plan review 3 |
| 107 | Felix and Gemma fed {cue} tame |  |
| 108 | George and Hilda visited {cue} elderly | noun reading ('the elderly'), and 'visited one another' — plan review 3 |
| 109 | Henry and Irene scrubbed {cue} filthy |  |
| 110 | Isaac and Julia mended {cue} ragged |  |
| 111 | Jason and Kelly chased {cue} greedy | reciprocal reading ('chased one another') — plan review 3 |
| 112 | Keith and Linda calmed {cue} restless |  |
