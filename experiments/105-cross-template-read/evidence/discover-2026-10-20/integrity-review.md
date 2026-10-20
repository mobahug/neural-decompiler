# Experiment 105: the AI integrity review of the blind 410M discovery on D₂ (2026-10-20), verbatim

The review covered `discovery-105.json`, this folder's launcher run record and sentinel, the git-ignored measurements
`outputs/experiment-105/measurements/discover-p410.pt` (sha256 `55ce171d…`) and the state, at HEAD `2ef0768`.
Everything was committed as reviewed.

*This is an AI review (Claude), read-only. It is not human validation.*

## 1. Verdict: COMMIT (as is)

Commit `discovery-105.json` with the two files in `evidence/discover-2026-10-20/`. I recomputed every part of the record on my own, and nothing differs:
- G0, including lock's own `rederive_discovery`;
- MD-2's decision, through an independent re-implementation from the raw `.pt`;
- the summary and calibration;
- the ledgers and accounting;
- the bindings, the launcher record, blindness and the git state.

There are no blockers and nothing to fix in the record. The notes below are about how to read it and how to commit it.

## 2. What the discovery found

- **Label:** `MD2_FOUND`. T₂ = {L07.H02, L07.H10, L07.H13, L17.H04}.
- **Path:** two stages, pass 1, j* = 2. Joint recovery is 0.8176 on D1 (needs ≥ 0.70) and 0.8351 on D2 (needs ≥ 0.60).
- **Behavior:** Δc_full ≤ −1 nat in 36 of 36 frames (range −9.08 to −3.79).
- **H1 holds:** the stage layers are exactly [7, 17] (Δ₁₇ 0.3901, Δ₇ 0.3650).
- **H2 is `CORE_SAME`:** EXACT is False, |T₂| = 4, shared with T₄₁₀ = {L07.H02, L07.H10, L17.H04}.
- **The §8 qualification applies:** |T₂| = 4 > 3, so the reading is "the two heads are in T₂, among other stages or heads". The stage layers are {7, 17}.
- **Calibration, D₂ against D:**
  - singleton ranks: L07.H02 2/2, L07.H10 6/7, L17.H04 1/1;
  - DLA ranks: 2/2, 3/4, 1/1;
  - attention ranks: 12/9, 15/15, 14/14;
  - Spearman over 384 heads: singleton 0.594, DLA 0.849; top-10 overlap 7 and 9;
  - drops at L7: 0.365 against 0.283; at L17: 0.390 against 0.413;
  - L07.H02 covers 0.374 of Δ₇ on D₂ (0.4926 on D);
  - robustness: 8 cells give T₂ itself (`CORE_SAME`) and 2 are `UNMEASURED`.

**Adversarial note on reading `CORE_SAME`:**
- **L07.H13 has about zero effect on D₂.**
  - D1 singleton +0.000204: rank 51 of 384, 0.06 % of Δ₇. It is positive in only 11 of 18 frames (range −0.0021 to +0.0010).
  - DLA −2.5e-6 (rank 217). Attention 0.133, just over the 0.1 floor.
  - On D it was −0.00028 (rank 346).
  - In 103 it was one of the three heads of the forced same-layer control set {L07.H09, L07.H13, L17.H00}. That set's median rec on C₃ was −0.0011.
- **It entered through the coverage rule.**
  - Δ₇ grew from 0.283 to 0.365 while L07.H02's singleton stayed at about 0.137.
  - So L07.H02 and L07.H10 together cover 0.4115, under the 0.5 rule (0.525 on D), and any candidate with a positive singleton is then added.
  - EXACT = False is therefore a threshold effect, not a measured role for L07.H13.
- **The two robustness cells that would settle it are UNMEASURED.**
  - The attention-0.2 cell needs T₄₁₀'s own joint; on D this cell returned T₄₁₀.
  - The coverage-0.3 cell needs the core {L07.H02, L17.H04} alone.
  - So nothing here shows whether a stricter floor would have given EXACT.
- **CORE_SAME is close to implied by the singleton ranking.** L17.H04 and L07.H02 rank 1 and 2 on both templates, and each tops its stage. The finding is that the two dominant heads are stable across frames, not that MD-2 returns the same read.
- **§12's adjacency limit applies unchanged.** Both heads could be previous-token heads.

## 3. Findings (all notes; none changes the record)

- **N1, the reading.** Report `CORE_SAME` with the qualification and N0's numbers. Do not call it "the same read", and do not claim T₄₁₀ would be found under a stricter floor (that is unmeasured). Fix: none to the record.
- **N2, what follows for the lock and confirm.**
  - T₂ − {L07.H13} = T₄₁₀ = `X:T`. So `MEMBER-L07.H13` and T2_VS_T410 compare the same pair, measured once by `plan_arms`.
  - Expect `NOT_SHOWN_NEEDED` and `NOT_BEATS`. Those outcomes test L07.H13, not frame invariance.
  - With m = 4, the other members need 26, 26 and 26 wins, where m = 3 would need 26, 26 and 25.
  - H3's T2_VS_T410 prediction falls under "otherwise no prediction".
  - For the lock review, computed from D₂'s tables: T₄₁₀'s N-BEST is {L22.H11, L23.H11, L23.H13} by both singleton and DLA. T₂'s N-BEST is {L13.H12, L22.H11, L23.H11, L23.H13} by both. B-DLA is T₄₁₀ ∪ {L22.H11}.
  - Fix: none (fixed by the design). The lock review should confirm the dedup.
- **N3, the calibration's scope.** As §5 specifies, it ranks only T₄₁₀'s heads, so L07.H13 has no rank in the record; its numbers are in the adversarial note above. Fix: none.
- **N4, the design binding.** Revision 6 is bound at `12c1d62`. HEAD's text differs only by the doc corrections in `522a487` (header, §13, §19); §3, §5 and §8 are unchanged. Fix: none.
- **N5, how to commit.**
  - Use one commit with the record, the two evidence files and this review verbatim as `evidence/discover-2026-10-20/integrity-review.md`.
  - Touch no scientific path (`src/` or the four runners). Do not re-save the `.pt` or `results.json`.
  - Lock's preconditions then hold. The run id is the state's. The frames and reproduction digests match. `rederive_discovery` passes (I ran it). `reproduce-a1.pt` verifies (`cd3905c4…`). There is no scientific change since `2ef0768`.

## 4. Verification numbers

1. **G0**
   - `.pt` sha256 `55ce171d…` equals `md2.measurements.sha256`.
   - `analyse` with `dla_shim` gives the record's `md2` minus `EXCLUDED_410`, compared with `canonical(encoded(·))`. The only missing keys are those four.
   - `Runner.rederive_discovery(record, D₂)` passes.
   - My own code reproduces, within 1e-12 relative:
     - Δc_full, R_c, R_t and the drops;
     - the 384 singletons, attention medians and DLA values (DLA max difference 0.0);
     - the four joint curves and the per-frame values.
2. **The decision, re-implemented**
   - Stages with Δ ≥ 0.05: 17, 7, 23 and 15.
   - L17: L17.H04 alone (coverage 1.22).
   - L7: L07.H02, L07.H10, L07.H13, with cumulative coverage 0.374, 0.4115, 0.4121.
   - Path joints (D1/D2): {L17.H04} 0.4777/0.4786; T₂ 0.8176/0.8351; then 0.8532 and 0.8931.
   - The 10 robustness cells equal the record's. The split equals `md1.split_d` and `frames-105.json`. The thresholds equal `md2.THRESHOLDS` and 103's.
3. **The summary.** Every rank, both Spearman values, both overlaps, r_c, the drops, the coverage and the per-cell H2 match. `discovery_summary` reproduces the stored block exactly.
4. **Ledgers**
   - Exactly R0 (144), R1 (17,280: 3,456 profiles and 13,824 heads on D1's 18 frames) and J1 (288): 17,712 unique keys.
   - Each digest equals the record's ledgers and accounting entries. Planned = executed and `void` is empty.
   - The keys equal the specs, in order. There is no J2 or JM (L17 has a single candidate).
   - All keys parse against D₂ alone: exactly D₂'s 144 sequences, and no C₂ sequence. The forbidden map held all of C₂ and none of D₂.
   - G3: 3,456 values, max 1.81e-6 ≤ 1e-4.
5. **Bindings.**
   - The frames, reproduction, contract, md2 record, runner and inputs digests equal the files, which are committed and clean.
   - The inputs digest also recomputes from the production inputs.
   - The 39 code files equal 103's and the disk.
   - `protocol_commit` is `2ef0768…`, and the content digest verifies.
   - The state shows `result` with run `21061538…` and no running mark.
6. **Launcher**
   - Phase `discover`, exit 0, 49.4 minutes.
   - Memory 2.396 GiB ≥ 2.25 GiB; disk 22.89 GB ≥ 10 GB.
   - It loaded only 410M, at `c4fc8d58…`.
   - 11 opens and 10 renames, all inside 105's paths. `refused` is empty.
7. **Blindness**
   - G7's 48,389 earlier sequences (equal to the freeze's count) do not overlap D₂ ∪ C₂. They still do not with 105's 3,060 reproduce keys added, which name D frames only.
   - No earlier key names an `np-prep-105` frame.
8. **Git.** Only the 3 untracked files are present. No tracked or staged change, no scientific diff, and no repository file newer than the run.

**Process**
- No model was loaded.
- An audit hook was installed before every runner import; it refused 0 operations in each of the 4 scripts.
- Peak memory was 0.48 GiB for G0, and 1.97 GB at most where the production inputs loaded.
- Scripts are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-discover/`.
