*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of the retrodiction (`md2-record.json`, `retrodiction-a1.json`, `evidence/retrodict-2026-10-18/`; HEAD `0b279e8`), 2026-10-18

## What I checked
- **Read:** the MD-2 record, the attempt file, the state, the run record, the sentinel and the two new `.pt` files. For comparison: 102's committed `md1-record.json`, `discovery-160m.json` and `post-closure-2026-10-17/chain_diagnostic.json`, and 102's git-ignored archives (`retrodict-p70-a1.pt`, `discover-p160.pt`).
- **Script `m1`** (read-only; `nn.Module.__call__` refused):
  - it recomputes both models' MD-2 records with the runner's own `analyse`, from 102's archive plus the new `.pt`;
  - it recomputes 70M's DLA from the pinned 70M weights (the model is loaded, but no forward pass runs);
  - for 160M it uses the record's DLA table, checked against 102's committed one;
  - it re-checks every match with plain arithmetic of its own.
- **Script `m2`:** re-derives §6.3's comparison sets and arms with code written independently of `read_chain`.
- **Script `m3`:** evaluates discover's preconditions.
- **Not loaded:** 160M and 410M. **Afterwards:** `git status` is unchanged.

## Verdict: GO
- Every check passes, and every recomputation is **bit-exact**: the largest difference is 0.0 throughout.
- Commit `md2-record.json`, `retrodiction-a1.json` and `evidence/retrodict-2026-10-18/`, then launch `discover`. Launch it detached and poll it.

## (1) Digests, run and ledgers
- **Digests:** the content digests of the MD-2 record and of the attempt file verify, and both files are canonical JSON. The state's digest verifies.
- **Run, attempt and commit agree:**
  - The record's `run` (`cd86b9b2…`), `attempt` 1 and `protocol_commit` `0b279e86e2f7…` equal the state's retrodict block: `status` `passed`, one attempt `{first, passed, run cd86b9b2…, commit 0b279e8…}`, no running mark.
  - The record's `attempts` field equals the state's.
  - The attempt file (outcome `passed`, the same run and commit) carries the record's chains and checks exactly.
- **Ledgers:** `retrodict|p70|a1|J1` (144), `|p70|a1|JM` (144), `|p160|a1|J1` (288) and `|p160|a1|JM` (144).
  - Each holds exactly the expected keys (the record's first-pass sets and MD-1 prefixes × 36 frames × install/block), with no repeats.
  - Accounting is exact once (planned = executed, nothing void), and each accounting digest equals the ledger's digest.
  - **There is no J2 ledger:** both first passes found j* (70M at j = 1, 160M at j = 3).

## (2) G0, recomputed independently
- **Measurements:**
  - The new `.pt` sha256 values equal the record's (`retrodict-p70-a1.pt` `04b7bca5…`, `retrodict-p160-a1.pt` `0281cda3…`). Each holds `joint` and `accounting`, and the accounting equals the record's.
  - The archives' sha256 values equal the record's and 102's committed records (`c9ff9105…`, `a8648020…`).
- **70M's DLA,** recomputed from the pinned weights, equals the record bit for bit, and 102's committed table with a difference of 0.0.
- **160M's DLA** in the record equals 102's committed table (difference 0.0).
- **The analysis matches:** for both models, the runner's `analyse` on 102's archive plus the new `.pt` equals the record in canonical JSON. That covers:
  - behavior, the profiles and drops, attention and singletons;
  - the stages, the filled stages, the first and second passes and the greedy curve;
  - `per_frame`, MD-1's prefixes, the chain, the robustness map;
  - the comparison sets, the arms, the stage layers and `md1_accepts_layer`.

  Only the post-analysis fields are left out: `checks`, `measurements`, `accounting` and `runtime`.

## (3) The checks, recomputed independently
- **70M:**
  - T₁ = {L03.H04}. Its joint recovery equals its committed singleton on all 36 frames (largest difference 0.0).
  - The stages are L3 (Δ 0.844, coverage 0.98) and L5 (Δ 0.133); T₇₀ = {L03.H04} (D1 0.829, D2 0.825).
- **160M's four diagnostic sets** match per frame with a difference of 0 on every frame. Their D1 medians are 0.3386 (L3), 0.6963 (L3+L7), 0.8136 (L3+L7+L11) and 0.8899 (chain4), as the diagnostic records them. T₁₆₀ = {L03.H01, L07.H07, L11.H00} (j = 3; D1 0.8136, D2 0.8109).
- **MD-1's prefixes** (70M: L03.H04+H07 and L03.H04+H07+H02; 160M: L03.H01+H06 and L03.H01+H06+H02) equal 102's round 2 on every frame (difference 0).
- **Attention, `singleton_d1` and DLA** equal 102's records for both models: the same heads, the same `None`s, difference 0.

## (4) Bindings
- **Code:** `code_sha256` (39 files) equals `code_digests()` and the HEAD blobs of every listed file. It covers exactly every `src/neural_decompiler/*.py` plus both runners.
- **Rules:** `version` is `MD-2 v1`; `thresholds` equals `md2.THRESHOLDS`; `setup` is the production setup record; `setup_name` is `production`.
- **Inputs and C₃:** `inputs_sha256` equals `inputs_digest` of the production inputs. `confirmation_sha256` equals the committed C₃ and the state (`84f9908d…`).
- **Design and versions:** `design` is revision 5 / `5a313d9`; `versions` equal 020's reference.

## (5) Comparison sets and arms (§6.3), re-derived with independent code
- **70M:**
  - T = {L03.H04}; B-ATTN = {L05.H07}; B-DLA and B-TOP coincide with T. As a single stage, it has no B-1L and no LOO.
  - `MD1-3` = {L03.H02, L03.H04, L03.H07}; ALL-LAYERS = the 8 heads of L3.
  - MD-1's own rule accepts L3 (Δ 0.844, R_c 0.977).
  - The R sets draw from {L03.H02, L03.H07}, the only other heads of L3 with attention ≥ 0.1.
- **160M:**
  - B-1L = {L03.H01, L03.H02, L03.H06} (layer 3); B-ATTN = {L11.H00, L11.H05, L11.H10}; B-DLA and B-TOP coincide.
  - LOO-L03 = {L07.H07, L11.H00}, LOO-L07 = {L03.H01, L11.H00}, LOO-L11 = {L03.H01, L07.H07}.
  - `MD1-3` = {L03.H01, L03.H02, L03.H06}, the same set as B-1L under its own tag.
  - ALL-LAYERS = 36 heads.
  - Every R set takes L07.H03 at L7, the only other head of L7 with attention ≥ 0.1.
- **Both models:** the 10 random sets, redrawn by §6.3 with one `torch.Generator` seeded 20261017, equal the record. So do the full arm lists.

## (6) The run record
- `head` is `0b279e8…`; exit 0; 15:46:48 → 15:47:50.
- `model_loads` are exactly 70M (`e93a9faa…`), then 160M (`582159a2…`), the pinned revisions. `refused` is `[]`.
- **Allowed writes:**
  - six state writes: the mark, the four ledgers and the final state;
  - three saves of each `.pt` (after J1, after JM, and final);
  - the MD-2 record, then the attempt file, then the state (the record comes before the state);
  - the run lock.

  Every write is a `.part` file and its rename.
- `launcher_sha256`, `run_py_sha256` and `read_chain_sha256` equal HEAD's blobs.
- One sentinel: `retrodict-0b279e86e2f7.sentinel`.

## Discover's preconditions
Once these records are committed:
- The MD-2 record has status `passed`, and its attempt and run are the state's last.
- `code_sha256` equals `code_digests()`, and version and thresholds are unchanged.
- **Unchanged since the MD-2 record** (`0b279e8`): nothing has changed so far. The commit of these records changes no scientific path.
- **Unchanged since the contract** (`13252e5`): only the contract record and its evidence have changed, which are not scientific paths.
- **Other state:**
  - the contract is complete, with the last attempt's run;
  - `inputs_sha256` matches;
  - C₃ is frozen and committed;
  - there is no `discover` phase and no discovery file;
  - no 410M ledger holds a D prompt;
  - G3 is 1e-4.
- `require_committed_code` finds nothing uncommitted. **Discover will pass its preflight.**

## Remark (no action)
The attempt file's `kind` is `first`: its `**entry` overrides the descriptive "a retrodiction attempt", as in 102's attempt files. This is cosmetic.

## GO / NO-GO
- **Commit `md2-record.json`, `retrodiction-a1.json` and `evidence/retrodict-2026-10-18/`: GO.**
- **Launch `discover`: GO,** once they are committed and HEAD holds only non-scientific changes since `0b279e8`. Discover runs once, about 1 h (55–70 min; at most about 1 h 40 min).
  - Run it through the launcher, **detached** (`run_in_background`, or `nohup` under `caffeinate -i`), with power connected.
  - Poll the state; never use a foreground tool call with a timeout.
  - Run no other 103 phase meanwhile (the run lock would refuse it anyway).
  - An interruption makes the 410M answer `NOT_EVALUABLE_INCIDENT`.
