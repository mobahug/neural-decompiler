# Experiment 103: report

Scope: MD-2 v1; coordinated one/two noun-number agreement; one template; developed on Pythia-70M/160M-deduped → Pythia-410M-deduped blind; joint head-output patching at the target position; the read-discovery recipe, not the model's algorithm; no claim of composition between the heads

**The 410M answer:** `MULTI_STAGE_READ_TRANSFERS`

- H3 (160M, prospective replication): `T160_MULTI_STAGE_READ_TRANSFERS`
- H4 (70M, the positive control): `T70_CARRIES`
- Baseline family (no force): {'p160': {'B-ATTN': 'BEATS', 'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}, 'p410': {'B-ATTN': 'BEATS', 'B-DLA': 'NOT_BEATS', 'B-TOP': 'NOT_BEATS'}, 'p70': {'B-ATTN': 'BEATS', 'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}}

## The 410M discovery (blind)

- Outcome: result (['L07.H02', 'L07.H10', 'L17.H04']); behavior 36/36 non-weak D frames.
- Stage L17: Δ 0.413, heads ['L17.H04'], coverage 1.185.
- Stage L07: Δ 0.283, heads ['L07.H02', 'L07.H10'], coverage 0.525.
- Stage L23: Δ 0.060, heads ['L23.H13'], coverage 0.866.
- Stage L21: Δ 0.057, heads ['L21.H02'], coverage 0.700.
- Stage L22: Δ 0.052, heads ['L22.H11'], coverage 1.125.
- Greedy (pass 1) ['L17.H04']: D1 0.489, D2 0.481.
- Greedy (pass 1) ['L07.H02', 'L07.H10', 'L17.H04']: D1 0.792, D2 0.807.
- Greedy (pass 1) ['L07.H02', 'L07.H10', 'L17.H04', 'L23.H13']: D1 0.830, D2 0.842.
- Greedy (pass 1) ['L07.H02', 'L07.H10', 'L17.H04', 'L21.H02', 'L23.H13']: D1 0.878, D2 0.891.
- Greedy (pass 1) ['L07.H02', 'L07.H10', 'L17.H04', 'L21.H02', 'L22.H11', 'L23.H13']: D1 0.927, D2 0.933.
- MD-1's 2-head prefix ['L17.H04', 'L17.H00']: D1 0.488, D2 0.481.
- Robustness map: stage_floor 0.03: ['L07.H02', 'L07.H10', 'L17.H04']; stage_floor 0.1: ['L07.H02', 'L07.H10', 'L17.H04']; attention_min 0.0: ['L07.H02', 'L07.H10', 'L17.H04']; attention_min 0.2: ['L07.H02', 'L07.H10', 'L17.H04']; coverage 0.3: needs unmeasured joints; coverage 0.7: ['L07.H02', 'L07.H10', 'L17.H04']; joint -0.1: ['L07.H02', 'L07.H10', 'L17.H04']; joint 0.1: ['L07.H02', 'L07.H10', 'L17.H04', 'L23.H13']; max_stages 4: ['L07.H02', 'L07.H10', 'L17.H04']; max_stages 8: ['L07.H02', 'L07.H10', 'L17.H04']

## p70: T = ['L03.H04'] (stage layers [[3, 0.8442003951194255]])

- Precondition: 36/36 non-weak frames (threshold 30).

- CARRIES: `CARRIES`; median rec 0.869, ins 0.893, blk 0.835; frames with rec ≥ 0.5: 36/36.
- Decisive comparisons: {'R': {'wins': 36, 'p': '1/68719476736'}}; Holm: {'R': True}.
- Baselines (no force): {'B-ATTN': {'wins': 36, 'p': '1/68719476736'}}; Holm: {'B-ATTN': True}; coincides: {'B-ATTN': False, 'B-DLA': True, 'B-TOP': True}.

- Predictions (no force): {'median_rec': 0.83, 'median_ins': 0.86, 'median_blk': 0.8, 'minimum_rec': 0.75}; measured minimum rec over the non-weak frames 0.611.
- MD-1's own rule on T's layer: accepts it.

| arm | heads | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|
| ALL-LAYERS | L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07 | 0.883 [0.849, 0.905] | 0.903 [0.881, 0.938] | 0.846 [0.820, 0.885] |
| B-ATTN | L05.H07 | 0.132 [0.115, 0.143] | 0.133 [0.116, 0.144] | 0.128 [0.113, 0.143] |
| MD1-3 | L03.H02, L03.H04, L03.H07 | 0.870 [0.837, 0.892] | 0.894 [0.874, 0.923] | 0.834 [0.799, 0.860] |
| R0 | L03.H02 | -0.001 [-0.002, 0.000] | 0.000 [-0.001, 0.001] | -0.001 [-0.004, 0.001] |
| R1 | L03.H02 | -0.001 [-0.002, 0.000] | 0.000 [-0.001, 0.001] | -0.001 [-0.004, 0.001] |
| R2 | L03.H07 | -0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.004] | -0.000 [-0.001, 0.000] |
| R3 | L03.H07 | -0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.004] | -0.000 [-0.001, 0.000] |
| R4 | L03.H07 | -0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.004] | -0.000 [-0.001, 0.000] |
| R5 | L03.H02 | -0.001 [-0.002, 0.000] | 0.000 [-0.001, 0.001] | -0.001 [-0.004, 0.001] |
| R6 | L03.H02 | -0.001 [-0.002, 0.000] | 0.000 [-0.001, 0.001] | -0.001 [-0.004, 0.001] |
| R7 | L03.H07 | -0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.004] | -0.000 [-0.001, 0.000] |
| R8 | L03.H07 | -0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.004] | -0.000 [-0.001, 0.000] |
| R9 | L03.H07 | -0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.004] | -0.000 [-0.001, 0.000] |
| T | L03.H04 | 0.869 [0.839, 0.895] | 0.893 [0.863, 0.922] | 0.835 [0.803, 0.870] |

- rec(T) against all heads of T's layers: medians 0.869 and 0.883; median per-frame difference -0.008.

## p160: T = ['L03.H01', 'L07.H07', 'L11.H00'] (stage layers [[3, 0.4200027869052685], [7, 0.291235670443938], [11, 0.14780967863427183]])

- Precondition: 36/36 non-weak frames (threshold 30).

- CARRIES: `CARRIES`; median rec 0.853, ins 0.948, blk 0.770; frames with rec ≥ 0.5: 36/36.
- Decisive comparisons: {'R': {'wins': 36, 'p': '1/68719476736'}, 'B-1L': {'wins': 36, 'p': '1/68719476736'}}; Holm: {'B-1L': True, 'R': True}.
- Baselines (no force): {'B-ATTN': {'wins': 36, 'p': '1/68719476736'}}; Holm: {'B-ATTN': True}; coincides: {'B-1L': False, 'B-ATTN': False, 'B-DLA': True, 'B-TOP': True}.

- Predictions (no force): {'median_rec': 0.81, 'median_ins': 0.92, 'median_blk': 0.7}; measured minimum rec over the non-weak frames 0.701.

| arm | heads | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|
| ALL-LAYERS | L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L11.H00, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11 | 0.891 [0.873, 0.902] | 0.964 [0.960, 0.972] | 0.810 [0.781, 0.841] |
| B-1L | L03.H01, L03.H02, L03.H06 | 0.417 [0.378, 0.428] | 0.600 [0.555, 0.682] | 0.192 [0.154, 0.252] |
| B-ATTN | L11.H00, L11.H05, L11.H10 | 0.141 [0.131, 0.147] | 0.142 [0.132, 0.149] | 0.139 [0.133, 0.143] |
| LOO-L03 | L07.H07, L11.H00 | 0.407 [0.384, 0.436] | 0.566 [0.510, 0.600] | 0.254 [0.226, 0.292] |
| LOO-L07 | L03.H01, L11.H00 | 0.534 [0.501, 0.551] | 0.728 [0.682, 0.795] | 0.313 [0.288, 0.347] |
| LOO-L11 | L03.H01, L07.H07 | 0.729 [0.682, 0.742] | 0.826 [0.804, 0.839] | 0.634 [0.541, 0.656] |
| MD1-3 | L03.H01, L03.H02, L03.H06 | 0.417 [0.378, 0.428] | 0.600 [0.555, 0.682] | 0.192 [0.154, 0.252] |
| R0 | L03.H02, L07.H03, L11.H11 | 0.018 [0.016, 0.024] | 0.032 [0.025, 0.041] | 0.004 [0.002, 0.006] |
| R1 | L03.H04, L07.H03, L11.H08 | 0.013 [0.010, 0.018] | 0.025 [0.019, 0.035] | -0.000 [-0.002, 0.003] |
| R2 | L03.H08, L07.H03, L11.H07 | 0.022 [0.015, 0.025] | 0.033 [0.024, 0.037] | 0.010 [0.007, 0.015] |
| R3 | L03.H00, L07.H03, L11.H03 | 0.006 [0.003, 0.011] | 0.014 [0.009, 0.020] | -0.001 [-0.003, 0.000] |
| R4 | L03.H10, L07.H03, L11.H05 | 0.011 [0.008, 0.015] | 0.024 [0.017, 0.030] | -0.000 [-0.002, 0.001] |
| R5 | L03.H00, L07.H03, L11.H10 | 0.010 [0.007, 0.015] | 0.019 [0.015, 0.026] | 0.002 [0.001, 0.003] |
| R6 | L03.H00, L07.H03, L11.H07 | 0.018 [0.014, 0.023] | 0.026 [0.019, 0.036] | 0.009 [0.006, 0.013] |
| R7 | L03.H10, L07.H03, L11.H09 | 0.013 [0.011, 0.018] | 0.027 [0.019, 0.034] | 0.003 [0.001, 0.004] |
| R8 | L03.H10, L07.H03, L11.H03 | 0.009 [0.006, 0.013] | 0.021 [0.013, 0.027] | -0.002 [-0.003, 0.001] |
| R9 | L03.H11, L07.H03, L11.H05 | 0.012 [0.010, 0.015] | 0.023 [0.018, 0.032] | 0.000 [-0.001, 0.002] |
| T | L03.H01, L07.H07, L11.H00 | 0.853 [0.820, 0.872] | 0.948 [0.936, 0.958] | 0.770 [0.685, 0.791] |

- rec(T) against all heads of T's layers: medians 0.853 and 0.891; median per-frame difference -0.034.

## p410: T = ['L07.H02', 'L07.H10', 'L17.H04'] (stage layers [[17, 0.41275723350002325], [7, 0.2834551855054851]])

- Precondition: 36/36 non-weak frames (threshold 30).

- CARRIES: `CARRIES`; median rec 0.850, ins 0.945, blk 0.755; frames with rec ≥ 0.5: 36/36.
- Decisive comparisons: {'R': {'wins': 36, 'p': '1/68719476736'}, 'B-1L': {'wins': 36, 'p': '1/68719476736'}}; Holm: {'B-1L': True, 'R': True}.
- Baselines (no force): {'B-DLA': {'wins': 8, 'p': '8588592195/8589934592'}, 'B-ATTN': {'wins': 36, 'p': '1/68719476736'}, 'B-TOP': {'wins': 9, 'p': '17169619305/17179869184'}}; Holm: {'B-ATTN': True, 'B-TOP': False, 'B-DLA': False}; coincides: {'B-1L': False, 'B-ATTN': False, 'B-DLA': False, 'B-TOP': False}.


| arm | heads | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|
| ALL-LAYERS | L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L07.H12, L07.H13, L07.H14, L07.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H04, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15 | 0.847 [0.823, 0.866] | 0.945 [0.921, 0.959] | 0.749 [0.741, 0.780] |
| B-1L | L17.H00, L17.H04, L17.H15 | 0.475 [0.460, 0.492] | 0.657 [0.608, 0.688] | 0.300 [0.281, 0.332] |
| B-ATTN | L23.H10, L23.H11, L23.H13 | 0.083 [0.077, 0.089] | 0.080 [0.077, 0.089] | 0.084 [0.078, 0.093] |
| B-DLA | L07.H02, L17.H04, L23.H13 | 0.778 [0.761, 0.797] | 0.935 [0.903, 0.948] | 0.639 [0.594, 0.702] |
| B-TOP | L07.H02, L17.H04, L22.H11 | 0.771 [0.742, 0.787] | 0.908 [0.885, 0.924] | 0.644 [0.611, 0.709] |
| LOO-L07 | L17.H04 | 0.473 [0.460, 0.493] | 0.655 [0.606, 0.686] | 0.299 [0.280, 0.335] |
| LOO-L17 | L07.H02, L07.H10 | 0.350 [0.311, 0.380] | 0.538 [0.489, 0.597] | 0.134 [0.104, 0.150] |
| R0 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R1 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R2 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R3 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R4 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R5 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R6 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R7 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R8 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| R9 | L07.H09, L07.H13, L17.H00 | -0.001 [-0.002, -0.000] | 0.000 [-0.000, 0.001] | -0.003 [-0.004, -0.002] |
| T | L07.H02, L07.H10, L17.H04 | 0.850 [0.825, 0.863] | 0.945 [0.920, 0.955] | 0.755 [0.741, 0.774] |

- rec(T) against all heads of T's layers: medians 0.850 and 0.847; median per-frame difference -0.000.

No label says that a head has no causal role. "Read" means a head that attends from the target to the cue: correlational evidence of reading, with no position test. Every review of this run is an AI review unless a human is named.
