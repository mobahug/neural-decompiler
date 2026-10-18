*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of the blind 410M discovery `discovery-410m.json` (HEAD `c49984d`), 2026-10-18

## What I checked
- **Read:**
  - the discovery record (uncommitted; file sha256 `f46cecb4…`);
  - the state;
  - `evidence/discover-2026-10-18/` (the run record and the sentinel);
  - the saved measurements `outputs/experiment-103/measurements/discover-p410.pt` (172 MB; its sha256 equals the record's `3b135725…`).
- **Script `d1`** (`nn.Module.__call__` and `load_model` refused; no model loaded):
  - it recomputes the whole MD-2 section from the saved file with the runner's own `analyse`;
  - DLA comes from the saved `dla_inputs`, through stand-ins (`ln_final_w` = γ, `eps`, `dw` = ū[None], `scorable` = [0]). These reproduce ū and γ bit for bit (both float64).
- **Script `d2`:** re-derives every decision with independent code from the record's own tables, and evaluates lock's preconditions without writing.
- **Afterwards:** `git status` is unchanged.

## Verdict: GO
- Every check passes, and the G0 recomputation is **bit-exact**.
- Commit `discovery-410m.json` with `evidence/discover-2026-10-18/`, then run `lock`.
- Two notes for the readers of the result (N-1, N-2) concern interpretation, not integrity.

## (1) Digests, base and state
- **Digests:** the content digest verifies, the file is canonical JSON, and the state's digest verifies.
- **The state agrees:** its `discover` block is `{status result, stop null, run 81b73781…}`, and the run equals the record's. `protocol_commit` is `c49984da6b46…`.
- **The base binds the committed files:**
  - `contract_sha256`, `md2_record_sha256` and `confirmation_sha256` equal the files, which are committed and clean;
  - `inputs_sha256` equals `inputs_digest(production inputs)`;
  - `code_sha256` (39 files) equals `code_digests()`, the HEAD blobs and the MD-2 record's digests;
  - `tolerances` equal the contract's; `runtime` equals 020's reference (4 threads);
  - `setup` is the production record; `setup_name` is `production`; `design` is revision 5 / `5a313d9`; `versions` equal the reference.
- **Ledgers:** `discover|p410|R0` 144, `R1` 17,280, `J1` 360 and `JM` 72.
  - Each is exact once (planned = executed, nothing void, no repeated key).
  - Each ledger's digest equals both the record's `ledgers` entry and its accounting sha.
  - There is no J2 ledger, because the first pass found j*.

## (2) G0 and the decisions, recomputed
- **G0:** `analyse(discover-p410.pt)` equals the record's MD-2 section in canonical JSON. Only `measurements`, `ledgers`, `accounting` and `g3_max` are left out, and the file's accounting equals the record's.
- **Behavior:** 36/36 frames are non-weak.
- **The profile:** R_c (keys sorted lexicographically in the JSON; I read them numerically) is near 1 through L7, drops at L7 (0.988 → 0.705), at L17 (0.580 → 0.168), and slightly at L21–L23.
- **Drops and stages:** the drops equal R_c(l) − R_c(l+1), with R_c(24) := 0. The stages with Δ ≥ 0.05, largest first, are L17 0.4128, L7 0.2835, L23 0.0598, L21 0.0569 and L22 0.0523. The next drop, L15 0.0494, is below the floor.
- **Stage heads** (attention ≥ 0.1, ranked by D1 singleton):
  - L17: candidates {H04 0.489, H00 −0.0004}, so the stage is {L17.H04}.
  - L7: H02 0.1396 gives a coverage of 0.4924, below 0.5, so H10 (0.0092) is added, for 0.5251; the stage is {L07.H02, L07.H10}.
  - L23: {L23.H13}; L21: {L21.H02} (coverage 0.700); L22: {L22.H11}.
  - All of these equal the record.
- **Coverage above 1** (L17 1.185 = 0.489/0.413; L22 1.125) is consistent arithmetic. Coverage divides a median of head-output patches at `p_t` by a difference of medians of residual patches at `p_c`, so nothing bounds it by 1. §4.4 handles it: the top head always joins, and no further head is added once coverage ≥ 0.5. This is not a defect.
- **The greedy path and the decision:** the path is T₁ {L17.H04}, then adding L7, then L23, then L21, then L22 (6 heads, at most 8).
  - The curve on D1 is 0.489, 0.792, 0.831, 0.878, 0.927.
  - **j* = 2: T = {L07.H02, L07.H10, L17.H04}**, with D1 0.7918 ≥ 0.70 and D2 0.8067 ≥ 0.60. It is found in pass 1, with 2 stages.
- **MD-1's prefixes:** L17 has only 2 candidates (H04 and H00), so there is no 3-prefix. The 2-prefix {L17.H04, L17.H00} gives D1 0.4885 (`JM`, 72 runs).
- **Robustness map:**
  - Nine cells give T. The joint +0.1 cell gives T plus L23.H13.
  - **Coverage 0.3 is unmeasured, rightly:** L07.H02 alone (0.1396 ≥ 0.3 × 0.2835 = 0.085) would make the second set {L07.H02, L17.H04}, which was never measured. The cell reports its stages and paths.
- **Comparison sets (§6.3),** re-derived with independent code:
  - **B-1L's layer:** L17 sums 0.4888 over its top 3 (filled by D1 singleton) and L7 sums 0.1486, so the layer is L17 and B-1L = {L17.H00, L17.H04, L17.H15}. L17.H15 is filled from below the attention floor, as §6.3 says.
  - B-DLA = {L07.H02, L17.H04, L23.H13}; B-TOP = {L07.H02, L17.H04, L22.H11}; B-ATTN = {L23.H10, L23.H11, L23.H13}. None coincides with T; the partial overlaps are tested as they are.
  - The 10 R sets, redrawn with seed 20261017, equal the record.
  - There is no `MD1-3` arm, because L17 has fewer than 3 candidates.
- **Arms:** T, R0–R9, B-1L, B-ATTN, B-DLA, B-TOP, LOO-L07 {L17.H04}, LOO-L17 {L07.H02, L07.H10} and ALL-LAYERS (32 heads of L7 and L17). `stage_layers` is [[17, 0.4128], [7, 0.2835]], and `md1_accepts_layer` is absent (multi-stage).

## (3) G3, L0 and logits
- **G3:** 3,456 values (every profile patch), none missing. The maximum is 1.5255e-6, equal to `g3_max`; all are ≤ 1e-4. I predicted about 1.3e-6.
- **The L0 check,** verified from the saved digests: for all 72 L00 patches at `p_c`, the patched run's logits digest equals its source plain run's logits digest and the saved logits.
- **Saved logits:** only the `ref`/`two` plain runs hold logits (36 + 36). Their slices number 457 each (24 × (2 + 16 + 1) + 1); `three`/`many` keep one slice. There are 17,424 logits digests (R0 + R1).

## (4) The run record
- `head` is `c49984d…`; exit 0; 15:54:44.8 → 17:07:17.0, **1 h 12 min 32 s** (my estimate was 55–70 min, at most 1 h 40 min).
- `model_loads` are exactly [`pythia-410m-deduped` @ `c4fc8d58…`]; `refused` is `[]`.
- **Allowed writes:** the run lock; 6 state writes (the mark, the 4 ledgers, the final state); 5 saves of `discover-p410.pt` (after R0, R1, J1 and JM, and the final one); the discovery record. Each is a `.part` file and its rename.
- The code hashes equal HEAD's blobs. One sentinel: `discover-c49984da6b46.sentinel`.

## (5) Only D ran; nothing guarded
- Every key of the four discover ledgers decodes to the 36 D frames, with cue ids 581, 767, 1264 and 1142.
- The 144 executed sequences are exactly D's, and none of them is guarded (C₃, 102's C or reserve).
- The only other 410M ledger is the contract's (neutral prompts).

## (6) Lock's preconditions
Evaluated now, with nothing written:
- `check_bindings` passes, and so does `check_c3`.
- No scientific path has changed since the MD-2 record's commit, and none is uncommitted.
- `lock_models` gives:
  - p70: T {L03.H04}, 14 arms, 1,080 keys;
  - p160: T {L03.H01, L07.H07, L11.H00}, 18 arms, 1,368 keys;
  - p410: T {L07.H02, L07.H10, L17.H04}, 18 arms, 1,368 keys.
  - In all, 3,816 confirm runs.
- **Confirm's runtime:** discover took 0.244 s per run, so about 9–10 min (410M about 5.5 min). Launch it detached.

## Notes for interpretation (no integrity issue; the frozen rules produced them)
- **N-1. The R control is a single fixed set.**
  - Outside T, the attention-≥-0.1 pools are exactly 2 heads at L7 (L07.H09, L07.H13) for 2 draws, and 1 head at L17 (L17.H00) for 1 draw.
  - So every draw is forced, and all 10 R sets are {L07.H09, L07.H13, L17.H00}. Their D1 singletons are about −0.0003 to −0.0004.
  - `BEATS_RANDOM_SAME_LAYER` for 410M therefore compares T with the other cue-attending heads of T's layers, not with a random sample.
  - This is §6.3 as frozen (in 160M too, L7's draw was always L07.H03). The report should say so beside the label.
- **N-2. T's third head is marginal.** L07.H10's D1 singleton is 0.0092. It joined only because H02 alone covered 0.4924 of Δ₇, just under the 0.5 rule. Without it, T would be {L07.H02, L17.H04}, the unmeasured coverage-0.3 cell. The read is "two stages, carried mostly by L17.H04 (0.489) and L07.H02 (0.140)". For context, MD-1's own rule would have stopped at L17 (Δ 0.413 < 0.5, not concentrated).

## GO / NO-GO
- **Commit `discovery-410m.json` and `evidence/discover-2026-10-18/`: GO.**
- **Run `lock`: GO.** Then review and commit the lock and `preregistration.md` before `confirm`, which runs once, detached.
