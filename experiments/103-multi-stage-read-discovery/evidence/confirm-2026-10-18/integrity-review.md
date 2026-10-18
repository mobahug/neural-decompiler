*This is an AI review (Claude), read-only. It is not human validation.*

# Experiment 103: integrity review of the confirmation result `confirm-result.json` (HEAD `ebcae3d`), 2026-10-18

## What I checked
- **Read:** the result (uncommitted), the state, `evidence/confirm-2026-10-18/` (the run record and the sentinel), the three saved measurement files, and the committed lock, C₃ and discovery.
- **Script `k1`** (read-only; no model loaded):
  - it recomputes every score with the runner's own `measured_from_contrasts` and `score()`, and the answer with `answer()`;
  - it recomputes them again with **my own implementation of §6**, written from the design text: shares, weak frames as −∞, the four CARRIES criteria, the sign test with an exact binomial, R's per-frame median, gatekeeping and Holm, the labels and the suffix;
  - it checks the measurements for sanity, and checks the guard.
- **Afterwards:** `git status` is unchanged. I did not run `report`.

## Verdict: GO
- Every check passes, and both recomputations equal the record exactly.
- Commit `confirm-result.json` with `evidence/confirm-2026-10-18/`, then run `report`.
- The result: **410M `MULTI_STAGE_READ_TRANSFERS`; H3 `T160_MULTI_STAGE_READ_TRANSFERS`; H4 `T70_CARRIES`.** What the labels do and do not establish is set out below.

## (1) Digests, bindings, state and ledgers
- **Digest:** the content digest verifies, and the file is canonical JSON.
- **Bindings:** `lock_sha256` equals the committed, clean lock. `protocol_commit` is `ebcae3dd8264…`; `design` is revision 5 / `5a313d9`; the scope is right; `incidents` is {}.
- **The state's confirm block:** `status` complete, no running mark, all three models complete. Each model's persisted score, measurements and accounting equal the record's.
- **The ledgers** (`confirm|p70` 1,080, `confirm|p160` 1,368, `confirm|p410` 1,368):
  - each holds exactly the lock's `arm_keys`, in the frames' order, and its sorted keys equal the lock's manifest;
  - no key repeats;
  - accounting is planned = executed with nothing void, and each accounting digest equals the ledger's (= `manifest_sha256`);
  - the three `.pt` sha256 values equal the record's.

## (2) G0, recomputed twice
- **The runner's code:** `measured_from_contrasts` reproduces the saved `full` and `shifts` exactly. `score()` equals each recorded score in canonical JSON, and `answer()` equals the recorded answer.
- **My own §6 implementation** gives the same labels, medians, counts, wins, exact p values and Holm decisions, and the same answer. That includes the baseline outcomes: `COINCIDES` for p70's and p160's B-DLA and B-TOP; `BEATS` for every model's B-ATTN; `NOT_BEATS` for p410's B-DLA and B-TOP.

| model | non-weak | CARRIES: rec / ins / blk (frames ≥ 0.5) | R | B-1L | baselines (no force) |
|---|---|---|---|---|---|
| p70, T {L03.H04} | 36/36 | 0.869 / 0.893 / 0.835 (36) | 36/36, Holm ✓ | — | B-ATTN 36/36 BEATS |
| p160, T {L03.H01, L07.H07, L11.H00} | 36/36 | 0.853 / 0.948 / 0.770 (36) | 36/36 ✓ | 36/36 ✓ | B-ATTN BEATS |
| p410, T {L07.H02, L07.H10, L17.H04} | 36/36 | 0.850 / 0.945 / 0.755 (36) | 36/36 ✓ | 36/36 ✓ | B-ATTN BEATS; B-DLA 8/36 and B-TOP 9/36, NOT_BEATS |

## (3) Sanity of the measurements
- **Full shifts:** Δc_full is ≤ −1 in every frame (70M −6.98 to −2.11; 160M −6.93 to −4.43; 410M −9.22 to −5.31). No frame is weak, and no value is non-finite.
- **T's per-frame recovery:** rec ranges over 0.611–0.999 (70M), 0.701–0.928 (160M) and 0.698–0.943 (410M). Shares slightly above 1 occur (ins up to 1.10 in 70M; blk up to 1.10): some patches overshoot the full shift. This is plausible and harmless.
- **Identical head sets are bit-identical:** their contrast vectors match on every frame and in both directions:
  - p160's B-1L and `MD1-3` (both {L03.H01, L03.H02, L03.H06});
  - p410's R0–R9 (one forced set);
  - p70's R groups ({L03.H02} × 4, {L03.H07} × 6).
- **The comparison arms** (median rec):

| arm | p70 | p160 | p410 |
|---|---|---|---|
| T | 0.869 | 0.853 | 0.850 |
| ALL-LAYERS | 0.883 | 0.891 | 0.847 |
| median per-frame T − ALL-LAYERS | −0.008 | −0.034 | −0.000 |
| MD1-3 | 0.870 | 0.417 (= B-1L) | — |
| B-1L | — | 0.417 | 0.475 |
| B-ATTN | 0.132 | 0.141 | 0.083 |
| B-DLA | = T | = T | 0.778 |
| B-TOP | = T | = T | 0.771 |
| R (per-frame median) | −0.000 | 0.012 | −0.001 |

  Leave-one-stage-out:
  - 160M: without L3 0.407, without L7 0.534, without L11 0.729.
  - 410M: without L7 ({L17.H04}) 0.473, without L17 ({L07.H02, L07.H10}) 0.350.

## (4) The guard
- Every confirm key decodes to C₃'s 36 frames, with cues 581 and 767 only.
- The 72 executed sequences are exactly C₃'s `one`/`two` sequences. Reserve 101, 105 and 110 (102's ids) appear here and only here.
- No executed sequence is in confirm's guard (102's C and its other reserve) or in D, and there are no other confirm ledgers.

## (5) The run record
- `head` is `ebcae3d…`; exit 0; 17:16:02 → 17:24:16 (**8 min 14 s**).
- `model_loads` are exactly 70M (`e93a9faa…`), then 160M (`582159a2…`), then 410M (`c4fc8d58…`). `refused` is `[]`.
- **Allowed writes:** the run lock; 8 state writes (the mark, three ledgers, three per-model saves, the final state); one save of each model's `.pt`; the result. Each is a `.part` file and its rename.
- One sentinel: `confirm-ebcae3dd8264.sentinel`.

## For the report: what the labels establish, and what they do not
- **What they establish**, within the scope string (MD-2 v1; coordinated one/two noun-number agreement; one template; Pythia-70M/160M → 410M-deduped; joint head-output patching at the target position):
  - **H1:** MD-2, frozen before any 410M task prompt, found a read in a model it had never seen.
  - **H2:** on 36 frames that no model had run, that 3-head, two-stage set {L07.H02, L07.H10, L17.H04} recovers a median 0.85 of the number shift, and ≥ 0.70 in every frame. It holds both ways (sufficiency 0.95, necessity 0.76).
  - **Specificity:** it beats the comparison sets in every frame, and it equals all 32 heads of its two layers (median per-frame difference −0.0003).
  - **Both stages matter:** dropping either stage costs about 0.38–0.50.
  - **H3** replicates 102's post hoc 160M chain prospectively, on fresh frames. **H4** holds.
- **What they do not establish:**
  - **R is weak for 410M.** All 10 sets are one forced set {L07.H09, L07.H13, L17.H00}, the other cue-attending heads of T's layers, whose effect is about 0. `BEATS_RANDOM_SAME_LAYER` says that T, not every attending head, carries the effect; it is not a random-sample control. For 70M, R is in effect {L03.H07}, but H4 does not use it. Only 160M's R is genuinely random (at L3 and L11).
  - **MD-2's selection is not shown to beat simple rankings.** On 410M, B-DLA ({L07.H02, L17.H04, L23.H13}, 0.778) and B-TOP ({L07.H02, L17.H04, L22.H11}, 0.771) share T's two main heads. T exceeds them by more than 0.10 in only 8 and 9 frames (median per-frame differences +0.065 and +0.057). This is the baseline family (no force), but it agrees with N-2: T's third head, L07.H10 (D1 singleton 0.009), is marginal. The finding is "two cue-reading heads at two depths, L17.H04 and L07.H02", which a DLA or singleton ranking also surfaces. What MD-2 adds is a stopping rule and a stage structure, not a better set.
  - **B-1L contains L17.H04.** So `BEATS_1L` shows that L7's heads add more than 0.10 over the best single-layer triple; it does not show that the stages compose. There is no claim of composition, and joint patching does not test dependence between heads.
  - **"Read" is correlational:** attention from the target to the cue, with no position test.
  - **Predictions** (no force): H4 predicted rec 0.83, ins 0.86, blk 0.80 and a minimum of 0.75. It measured 0.869, 0.893 and 0.835, but its **minimum was 0.611, below the predicted 0.75**. H3 predicted 0.81, 0.92 and 0.70, and measured 0.853, 0.948 and 0.770.
  - **Bootstrap 95 % intervals of T's median rec:** 70M [0.839, 0.895], 160M [0.820, 0.872], 410M [0.825, 0.863].
  - **Generality:** one template, one behavior and one model family (Pythia-deduped, up to 410M). C₃'s verbs are not D's distribution (§9). This is one blind transfer, not a law about larger models.

## GO / NO-GO
- **Commit `confirm-result.json` and `evidence/confirm-2026-10-18/`: GO.**
- **Run `report`: GO.** It settles no mark (none exists), recomputes every score and the answer from the saved contrasts as I did, and renders `report.md`. Its integrity review should check that the bootstrap intervals and the R notes above appear.
