# Experiment 105: report

Scope: 105 v1; MD-2 v1 (frozen) blind on Pythia-410M-deduped over a second sentence frame (a prepositional object); 103's reads (T410, T160, T70) across frames; the cue directly before the adjective (held fixed by the frozen code); coordinated one/two noun-number agreement; joint head-output patching at the target position; invariance of the localization to the sentence frame, not a general number read; not the model's algorithm; no claim of composition between the heads

**410M:** discovery `MD2_FOUND`; H2 `CORE_SAME` (exact False); T₄₁₀ across frames `X_READ_TRANSFERS`; T₂ `T2_READ_SET_SPECIFIC`; T2_VS_T410 `NOT_BEATS`.

- 160M: `T160_READ_SET_SPECIFIC`; members {'L03.H01': 'NEEDED', 'L07.H07': 'NEEDED', 'L11.H00': 'NEEDED'}.
- 70M: `T70_READ_SET_SPECIFIC`.

## The preregistered reading (design §8, chosen mechanically)

- Row: T₄₁₀ on C₂ `X_READ_TRANSFERS`, H2 and T₂ `CORE_SAME`.
- Reading: The read found on template 1 carries the effect on template 2, beyond the best other heads; and MD-2, blind, picks its two needed heads again. The localization is invariant to the frame (the subject, the verb, and the noun phrase's role, which is a prepositional object in every row), with adjacency, cue and adjective held fixed.
- Qualification of CORE_SAME (|T₂| = 4, stage layers [7, 17]): the two heads are in T₂, among other stages or heads.
- T2_VS_T410 `NOT_BEATS`: The transferred read is not shown to do worse than MD-2's template-2 read.

## The discovery on D₂ (410M)

- T₂ = ['L07.H02', 'L07.H10', 'L07.H13', 'L17.H04'] (stop None); H1 {'found': True, 'stage_layers': [7, 17], 'stages_are_7_and_17': True}.
- H2: {'candidate_overlap': None, 'exact': False, 'outcome': 'CORE_SAME', 'shared_with_t410': ['L07.H02', 'L07.H10', 'L17.H04'], 'size': 4}.

- Ranks (D₂ / D): {'attention': {'d': {'L07.H02': 9, 'L07.H10': 15, 'L17.H04': 14}, 'd2': {'L07.H02': 12, 'L07.H10': 15, 'L17.H04': 14}}, 'dla': {'d': {'L07.H02': 2, 'L07.H10': 4, 'L17.H04': 1}, 'd2': {'L07.H02': 2, 'L07.H10': 3, 'L17.H04': 1}}, 'singleton_d1': {'d': {'L07.H02': 2, 'L07.H10': 7, 'L17.H04': 1}, 'd2': {'L07.H02': 2, 'L07.H10': 6, 'L17.H04': 1}}}.
- Spearman D₂ vs D: {'dla': 0.8491943221874128, 'singleton_d1': 0.5943731167285999}; top-10 overlap {'dla': 9, 'singleton_d1': 7}.
- The first core head's coverage of its stage's Δ on D₂: {'coverage': 0.3740576192849334, 'head': 'L07.H02', 'layer': 7}.
- Drops D₂ [-0.00106435549426398, 0.0031059541687742387, 0.00023815609255717352, 0.0010935798357502025, 0.0008252013985965423, 0.003172649158778351, 0.0012472935720352352, 0.365035689035915, 0.0026904654953087137, 0.0014384508833151788, 0.012714230391585923, 0.0003024314399128203, 0.013670766757757913, 0.040211052323796626, 0.0019325367255630388, 0.05510286286543786, -0.0022552649500630073, 0.39006685957294995, -0.0003840733312877598, 0.003030248057147966, 0.0010257952387626446, 0.0042647445328506395, 0.04250652980699324, 0.06002819642182547]; D [-0.000742265158151012, 0.0026944028495722305, -0.0007242540173365564, 0.00041544591121411845, 0.0003265247078583222, 0.009684400213326505, 0.00013633278753499845, 0.2834551855054851, -0.003011630996760939, -0.009288480879517502, 0.026912750274822095, 0.0008886453780782011, 0.02997938951116652, 0.027511051808488007, 0.001245102127445774, 0.04941180002841983, 0.000804163444737549, 0.41275723350002325, -0.00016859602857599576, -0.0009472066884058383, -0.00025897801004742815, 0.05688842275166578, 0.05225901081740286, 0.059771550161554166].
- H2 by robustness cell: [('stage_floor', 0.03, 'CORE_SAME'), ('stage_floor', 0.1, 'CORE_SAME'), ('attention_min', 0.0, 'CORE_SAME'), ('attention_min', 0.2, 'UNMEASURED'), ('coverage', 0.3, 'UNMEASURED'), ('coverage', 0.7, 'CORE_SAME'), ('joint', -0.1, 'CORE_SAME'), ('joint', 0.1, 'CORE_SAME'), ('max_stages', 4, 'CORE_SAME'), ('max_stages', 8, 'CORE_SAME')].

- Unmeasured cells: [('attention_min', 0.2, '"the joint patch of (\'L07.H02\', \'L07.H10\', \'L17.H04\') on D1 was not measured"'), ('coverage', 0.3, '"the joint patch of (\'L07.H02\', \'L17.H04\') on D1 was not measured"')].

## p70

- Precondition 36/36; answer {'carries': 'CARRIES', 'label': 'T70_READ_SET_SPECIFIC', 'members': 'NONE', 'nulls': {'BEATS_BEST_OTHER_HEADS': 'BEATS', 'BEATS_CUE_ATTENDING_HEADS': 'BEATS', 'BEATS_RANDOM_HEADS': 'BEATS'}, 'selection': {'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}}.

| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| T | L03.H04 | 0.829 | 0.888 [0.875, 0.917] | 0.895 [0.881, 0.919] | 0.880 [0.865, 0.911] |
| ALL-LAYERS | L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07 | 0.838 | 0.881 [0.872, 0.907] | 0.891 [0.875, 0.913] | 0.879 [0.865, 0.903] |
| B-ATTN | L05.H07 | 0.119 | 0.135 [0.131, 0.140] | 0.138 [0.134, 0.144] | 0.130 [0.126, 0.137] |
| B-DLA | L03.H04 | 0.829 | 0.888 [0.875, 0.917] | 0.895 [0.881, 0.919] | 0.880 [0.865, 0.911] |
| B-TOP | L03.H04 | 0.829 | 0.888 [0.875, 0.917] | 0.895 [0.881, 0.919] | 0.880 [0.865, 0.911] |
| DLA-TOP1 | L03.H04 | 0.829 | 0.888 [0.875, 0.917] | 0.895 [0.881, 0.919] | 0.880 [0.865, 0.911] |
| DLA-TOP2 | L03.H04, L05.H07 | 0.948 | 1.000 [0.990, 1.007] | 1.007 [1.001, 1.009] | 0.997 [0.979, 1.008] |
| DLA-TOP3 | L01.H05, L03.H04, L05.H07 | 0.959 | 1.004 [0.999, 1.013] | 1.013 [1.006, 1.017] | 1.002 [0.991, 1.013] |
| DLA-TOP4 | L01.H03, L01.H05, L03.H04, L05.H07 | 0.972 | 1.006 [1.001, 1.016] | 1.013 [1.004, 1.017] | 1.007 [0.997, 1.019] |
| DLA-TOP5 | L01.H03, L01.H05, L02.H03, L03.H04, L05.H07 | 0.975 | 1.001 [0.997, 1.012] | 1.004 [1.002, 1.011] | 1.002 [0.994, 1.014] |
| DLA-TOP6 | L01.H03, L01.H05, L02.H03, L02.H07, L03.H04, L05.H07 | 0.956 | 0.995 [0.991, 1.004] | 1.000 [0.996, 1.005] | 0.996 [0.989, 1.006] |
| GREEDY+1 | L03.H04, L05.H07 | 0.948 | 1.000 [0.990, 1.007] | 1.007 [1.001, 1.009] | 0.997 [0.979, 1.008] |
| N-BEST-DLA | L05.H07 | 0.119 | 0.135 [0.131, 0.140] | 0.138 [0.134, 0.144] | 0.130 [0.126, 0.137] |
| N-BEST-SINGLETON | L05.H07 | 0.119 | 0.135 [0.131, 0.140] | 0.138 [0.134, 0.144] | 0.130 [0.126, 0.137] |
| SINGLETON-TOP1 | L03.H04 | 0.829 | 0.888 [0.875, 0.917] | 0.895 [0.881, 0.919] | 0.880 [0.865, 0.911] |
| SINGLETON-TOP2 | L03.H04, L05.H07 | 0.948 | 1.000 [0.990, 1.007] | 1.007 [1.001, 1.009] | 0.997 [0.979, 1.008] |
| SINGLETON-TOP3 | L00.H05, L03.H04, L05.H07 | 0.961 | 0.996 [0.992, 1.002] | 1.008 [1.002, 1.011] | 0.991 [0.982, 0.997] |
| SINGLETON-TOP4 | L00.H05, L01.H03, L03.H04, L05.H07 | 0.974 | 0.997 [0.995, 1.006] | 1.008 [1.003, 1.013] | 0.993 [0.983, 1.005] |
| SINGLETON-TOP5 | L00.H05, L01.H03, L01.H05, L03.H04, L05.H07 | 0.985 | 1.009 [1.001, 1.013] | 1.012 [1.008, 1.018] | 1.001 [0.995, 1.016] |
| SINGLETON-TOP6 | L00.H05, L01.H03, L01.H05, L03.H00, L03.H04, L05.H07 | 0.992 | 1.009 [1.002, 1.012] | 1.011 [1.006, 1.017] | 1.001 [0.996, 1.016] |
| U-CUE | L00.H01, L00.H04, L00.H05, L00.H06, L00.H07, L01.H01, L01.H03, L01.H05, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H07, L05.H03, L05.H04, L05.H07 | 0.158 | 0.134 [0.118, 0.145] | 0.139 [0.115, 0.149] | 0.137 [0.125, 0.142] |
| U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L03.H00, L03.H01, L03.H02, L03.H03, L03.H05, L03.H06, L03.H07, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07 | 0.173 | 0.140 [0.127, 0.151] | 0.144 [0.131, 0.154] | 0.144 [0.130, 0.149] |

## p410

- Precondition 36/36; answer {'discovery': 'MD2_FOUND', 'h2': {'candidate_overlap': None, 'exact': False, 'outcome': 'CORE_SAME', 'shared_with_t410': ['L07.H02', 'L07.H10', 'L17.H04'], 'size': 4}, 't2': {'carries': 'CARRIES', 'label': 'READ_SET_SPECIFIC', 'members': {'L07.H02': 'NEEDED', 'L07.H10': 'NOT_SHOWN_NEEDED', 'L07.H13': 'NOT_SHOWN_NEEDED', 'L17.H04': 'NEEDED'}, 'nulls': {'BEATS_BEST_OTHER_HEADS': 'BEATS', 'BEATS_CUE_ATTENDING_HEADS': 'BEATS', 'BEATS_RANDOM_HEADS': 'BEATS'}, 'selection': {'B-DLA': 'NOT_BEATS', 'B-TOP': 'NOT_BEATS'}}, 't2_label': 'T2_READ_SET_SPECIFIC', 't2_vs_t410': 'NOT_BEATS', 'x_label': {'carries': 'CARRIES', 'label': 'X_READ_TRANSFERS', 'members': {'L07.H02': 'NEEDED', 'L07.H10': 'NOT_SHOWN_NEEDED', 'L17.H04': 'NEEDED'}}}.

| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| T | L07.H02, L07.H10, L07.H13, L17.H04 | 0.628 | 0.821 [0.802, 0.842] | 0.932 [0.912, 0.939] | 0.732 [0.686, 0.772] |
| X:T | L07.H02, L07.H10, L17.H04 | 0.628 | 0.822 [0.801, 0.841] | 0.932 [0.913, 0.940] | 0.731 [0.687, 0.772] |
| ALL-LAYERS | L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L07.H12, L07.H13, L07.H14, L07.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H04, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15 | 0.628 | 0.819 [0.800, 0.837] | 0.933 [0.911, 0.939] | 0.731 [0.683, 0.770] |
| B-ATTN | L23.H05, L23.H10, L23.H11, L23.H13 | 0.083 | 0.083 [0.076, 0.090] | 0.081 [0.076, 0.089] | 0.085 [0.077, 0.089] |
| B-DLA | L07.H02, L07.H10, L17.H04, L22.H11 | 0.683 | 0.861 [0.834, 0.877] | 0.949 [0.936, 0.959] | 0.791 [0.744, 0.823] |
| B-TOP | L07.H02, L17.H04, L22.H11, L23.H13 | 0.715 | 0.777 [0.735, 0.807] | 0.936 [0.909, 0.961] | 0.630 [0.529, 0.680] |
| DLA-TOP1 | L17.H04 | 0.478 | 0.493 [0.471, 0.526] | 0.701 [0.663, 0.716] | 0.279 [0.250, 0.341] |
| DLA-TOP2 | L07.H02, L17.H04 | 0.614 | 0.694 [0.653, 0.715] | 0.870 [0.846, 0.899] | 0.502 [0.445, 0.582] |
| DLA-TOP3 | L07.H02, L07.H10, L17.H04 | 0.628 | 0.822 [0.801, 0.841] | 0.932 [0.913, 0.940] | 0.731 [0.687, 0.772] |
| DLA-TOP4 | L07.H02, L07.H10, L17.H04, L22.H11 | 0.683 | 0.861 [0.834, 0.877] | 0.949 [0.936, 0.959] | 0.791 [0.744, 0.823] |
| DLA-TOP5 | L07.H02, L07.H10, L17.H04, L22.H11, L23.H13 | 0.728 | 0.905 [0.882, 0.917] | 0.981 [0.964, 0.989] | 0.843 [0.780, 0.869] |
| DLA-TOP6 | L07.H02, L07.H10, L17.H04, L22.H11, L23.H11, L23.H13 | 0.767 | 0.930 [0.909, 0.939] | 0.989 [0.985, 1.000] | 0.887 [0.820, 0.906] |
| GREEDY+1 | L07.H02, L07.H10, L07.H13, L17.H04, L23.H13 | 0.673 | 0.870 [0.840, 0.877] | 0.964 [0.948, 0.972] | 0.780 [0.733, 0.812] |
| GREEDY+2 | L07.H02, L07.H10, L07.H13, L15.H04, L15.H06, L17.H04, L23.H13 | 0.682 | 0.900 [0.881, 0.914] | 0.969 [0.962, 0.985] | 0.837 [0.797, 0.864] |
| MEMBER-L07.H02 | L07.H10, L07.H13, L17.H04 | 0.492 | 0.532 [0.520, 0.566] | 0.744 [0.713, 0.759] | 0.317 [0.285, 0.364] |
| MEMBER-L07.H10 | L07.H02, L07.H13, L17.H04 | 0.614 | 0.692 [0.652, 0.714] | 0.871 [0.845, 0.898] | 0.500 [0.446, 0.579] |
| MEMBER-L07.H13 | L07.H02, L07.H10, L17.H04 | 0.628 | 0.822 [0.801, 0.841] | 0.932 [0.913, 0.940] | 0.731 [0.687, 0.772] |
| MEMBER-L17.H04 | L07.H02, L07.H10, L07.H13 | 0.150 | 0.320 [0.298, 0.352] | 0.548 [0.472, 0.648] | 0.087 [0.054, 0.130] |
| N-BEST-DLA | L13.H12, L22.H11, L23.H11, L23.H13 | 0.148 | 0.146 [0.138, 0.157] | 0.178 [0.164, 0.187] | 0.119 [0.109, 0.125] |
| N-BEST-SINGLETON | L13.H12, L22.H11, L23.H11, L23.H13 | 0.148 | 0.146 [0.138, 0.157] | 0.178 [0.164, 0.187] | 0.119 [0.109, 0.125] |
| SINGLETON-TOP1 | L17.H04 | 0.478 | 0.493 [0.471, 0.526] | 0.701 [0.663, 0.716] | 0.279 [0.250, 0.341] |
| SINGLETON-TOP2 | L07.H02, L17.H04 | 0.614 | 0.694 [0.653, 0.715] | 0.870 [0.846, 0.899] | 0.502 [0.445, 0.582] |
| SINGLETON-TOP3 | L07.H02, L17.H04, L22.H11 | 0.670 | 0.728 [0.693, 0.754] | 0.895 [0.866, 0.916] | 0.576 [0.490, 0.636] |
| SINGLETON-TOP4 | L07.H02, L17.H04, L22.H11, L23.H13 | 0.715 | 0.777 [0.735, 0.807] | 0.936 [0.909, 0.961] | 0.630 [0.529, 0.680] |
| SINGLETON-TOP5 | L07.H02, L17.H04, L22.H11, L23.H11, L23.H13 | 0.753 | 0.813 [0.759, 0.834] | 0.953 [0.936, 0.971] | 0.672 [0.555, 0.715] |
| SINGLETON-TOP6 | L07.H02, L07.H10, L17.H04, L22.H11, L23.H11, L23.H13 | 0.767 | 0.930 [0.909, 0.939] | 0.989 [0.985, 1.000] | 0.887 [0.820, 0.906] |
| U-CUE | L00.H00, L00.H04, L00.H05, L00.H06, L00.H09, L00.H10, L00.H13, L01.H01, L01.H02, L01.H05, L01.H06, L01.H07, L01.H09, L01.H10, L01.H12, L02.H01, L02.H02, L02.H03, L02.H05, L02.H06, L02.H07, L02.H09, L02.H11, L02.H13, L02.H14, L02.H15, L03.H00, L03.H01, L03.H06, L03.H09, L03.H11, L03.H12, L03.H14, L04.H01, L04.H02, L04.H03, L04.H04, L04.H06, L04.H07, L04.H08, L04.H09, L04.H11, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H07, L05.H08, L05.H10, L05.H11, L05.H13, L05.H14, L05.H15, L06.H13, L08.H01, L08.H02, L08.H12, L08.H15, L09.H08, L10.H01, L10.H11, L12.H02, L12.H05, L13.H02, L13.H12, L14.H04, L15.H04, L15.H06, L15.H13, L18.H04, L19.H03, L19.H09, L20.H04, L20.H06, L21.H07, L22.H02, L22.H06, L22.H07, L22.H08, L22.H10, L22.H11, L23.H05, L23.H06, L23.H10, L23.H11, L23.H12, L23.H13, L23.H15 | 0.168 | 0.286 [0.234, 0.307] | 0.409 [0.348, 0.483] | 0.120 [0.114, 0.136] |
| U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L00.H08, L00.H09, L00.H10, L00.H11, L00.H12, L00.H13, L00.H14, L00.H15, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L01.H08, L01.H09, L01.H10, L01.H11, L01.H12, L01.H13, L01.H14, L01.H15, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L02.H08, L02.H09, L02.H10, L02.H11, L02.H12, L02.H13, L02.H14, L02.H15, L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L03.H12, L03.H13, L03.H14, L03.H15, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L04.H08, L04.H09, L04.H10, L04.H11, L04.H12, L04.H13, L04.H14, L04.H15, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07, L05.H08, L05.H09, L05.H10, L05.H11, L05.H12, L05.H13, L05.H14, L05.H15, L06.H00, L06.H01, L06.H02, L06.H03, L06.H04, L06.H05, L06.H06, L06.H07, L06.H08, L06.H09, L06.H10, L06.H11, L06.H12, L06.H13, L06.H14, L06.H15, L07.H00, L07.H01, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H11, L07.H12, L07.H14, L07.H15, L08.H00, L08.H01, L08.H02, L08.H03, L08.H04, L08.H05, L08.H06, L08.H07, L08.H08, L08.H09, L08.H10, L08.H11, L08.H12, L08.H13, L08.H14, L08.H15, L09.H00, L09.H01, L09.H02, L09.H03, L09.H04, L09.H05, L09.H06, L09.H07, L09.H08, L09.H09, L09.H10, L09.H11, L09.H12, L09.H13, L09.H14, L09.H15, L10.H00, L10.H01, L10.H02, L10.H03, L10.H04, L10.H05, L10.H06, L10.H07, L10.H08, L10.H09, L10.H10, L10.H11, L10.H12, L10.H13, L10.H14, L10.H15, L11.H00, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11, L11.H12, L11.H13, L11.H14, L11.H15, L12.H00, L12.H01, L12.H02, L12.H03, L12.H04, L12.H05, L12.H06, L12.H07, L12.H08, L12.H09, L12.H10, L12.H11, L12.H12, L12.H13, L12.H14, L12.H15, L13.H00, L13.H01, L13.H02, L13.H03, L13.H04, L13.H05, L13.H06, L13.H07, L13.H08, L13.H09, L13.H10, L13.H11, L13.H12, L13.H13, L13.H14, L13.H15, L14.H00, L14.H01, L14.H02, L14.H03, L14.H04, L14.H05, L14.H06, L14.H07, L14.H08, L14.H09, L14.H10, L14.H11, L14.H12, L14.H13, L14.H14, L14.H15, L15.H00, L15.H01, L15.H02, L15.H03, L15.H04, L15.H05, L15.H06, L15.H07, L15.H08, L15.H09, L15.H10, L15.H11, L15.H12, L15.H13, L15.H14, L15.H15, L16.H00, L16.H01, L16.H02, L16.H03, L16.H04, L16.H05, L16.H06, L16.H07, L16.H08, L16.H09, L16.H10, L16.H11, L16.H12, L16.H13, L16.H14, L16.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15, L18.H00, L18.H01, L18.H02, L18.H03, L18.H04, L18.H05, L18.H06, L18.H07, L18.H08, L18.H09, L18.H10, L18.H11, L18.H12, L18.H13, L18.H14, L18.H15, L19.H00, L19.H01, L19.H02, L19.H03, L19.H04, L19.H05, L19.H06, L19.H07, L19.H08, L19.H09, L19.H10, L19.H11, L19.H12, L19.H13, L19.H14, L19.H15, L20.H00, L20.H01, L20.H02, L20.H03, L20.H04, L20.H05, L20.H06, L20.H07, L20.H08, L20.H09, L20.H10, L20.H11, L20.H12, L20.H13, L20.H14, L20.H15, L21.H00, L21.H01, L21.H02, L21.H03, L21.H04, L21.H05, L21.H06, L21.H07, L21.H08, L21.H09, L21.H10, L21.H11, L21.H12, L21.H13, L21.H14, L21.H15, L22.H00, L22.H01, L22.H02, L22.H03, L22.H04, L22.H05, L22.H06, L22.H07, L22.H08, L22.H09, L22.H10, L22.H11, L22.H12, L22.H13, L22.H14, L22.H15, L23.H00, L23.H01, L23.H02, L23.H03, L23.H04, L23.H05, L23.H06, L23.H07, L23.H08, L23.H09, L23.H10, L23.H11, L23.H12, L23.H13, L23.H14, L23.H15 | 0.163 | 0.277 [0.237, 0.299] | 0.424 [0.342, 0.476] | 0.116 [0.103, 0.126] |
| X:ALL-LAYERS | L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L07.H12, L07.H13, L07.H14, L07.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H04, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15 | 0.628 | 0.819 [0.800, 0.837] | 0.933 [0.911, 0.939] | 0.731 [0.683, 0.770] |
| X:MEMBER-L07.H02 | L07.H10, L17.H04 | 0.491 | 0.532 [0.521, 0.565] | 0.743 [0.713, 0.759] | 0.317 [0.285, 0.366] |
| X:MEMBER-L07.H10 | L07.H02, L17.H04 | 0.614 | 0.694 [0.653, 0.715] | 0.870 [0.846, 0.899] | 0.502 [0.445, 0.582] |
| X:MEMBER-L17.H04 | L07.H02, L07.H10 | 0.150 | 0.319 [0.300, 0.353] | 0.551 [0.473, 0.648] | 0.086 [0.055, 0.130] |
| X:N-BEST-DLA | L22.H11, L23.H11, L23.H13 | 0.139 | 0.134 [0.130, 0.140] | 0.157 [0.149, 0.163] | 0.113 [0.107, 0.120] |
| X:N-BEST-SINGLETON | L22.H11, L23.H11, L23.H13 | 0.139 | 0.134 [0.130, 0.140] | 0.157 [0.149, 0.163] | 0.113 [0.107, 0.120] |
| X:U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L00.H08, L00.H09, L00.H10, L00.H11, L00.H12, L00.H13, L00.H14, L00.H15, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L01.H08, L01.H09, L01.H10, L01.H11, L01.H12, L01.H13, L01.H14, L01.H15, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L02.H08, L02.H09, L02.H10, L02.H11, L02.H12, L02.H13, L02.H14, L02.H15, L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L03.H12, L03.H13, L03.H14, L03.H15, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L04.H08, L04.H09, L04.H10, L04.H11, L04.H12, L04.H13, L04.H14, L04.H15, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07, L05.H08, L05.H09, L05.H10, L05.H11, L05.H12, L05.H13, L05.H14, L05.H15, L06.H00, L06.H01, L06.H02, L06.H03, L06.H04, L06.H05, L06.H06, L06.H07, L06.H08, L06.H09, L06.H10, L06.H11, L06.H12, L06.H13, L06.H14, L06.H15, L07.H00, L07.H01, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H11, L07.H12, L07.H13, L07.H14, L07.H15, L08.H00, L08.H01, L08.H02, L08.H03, L08.H04, L08.H05, L08.H06, L08.H07, L08.H08, L08.H09, L08.H10, L08.H11, L08.H12, L08.H13, L08.H14, L08.H15, L09.H00, L09.H01, L09.H02, L09.H03, L09.H04, L09.H05, L09.H06, L09.H07, L09.H08, L09.H09, L09.H10, L09.H11, L09.H12, L09.H13, L09.H14, L09.H15, L10.H00, L10.H01, L10.H02, L10.H03, L10.H04, L10.H05, L10.H06, L10.H07, L10.H08, L10.H09, L10.H10, L10.H11, L10.H12, L10.H13, L10.H14, L10.H15, L11.H00, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11, L11.H12, L11.H13, L11.H14, L11.H15, L12.H00, L12.H01, L12.H02, L12.H03, L12.H04, L12.H05, L12.H06, L12.H07, L12.H08, L12.H09, L12.H10, L12.H11, L12.H12, L12.H13, L12.H14, L12.H15, L13.H00, L13.H01, L13.H02, L13.H03, L13.H04, L13.H05, L13.H06, L13.H07, L13.H08, L13.H09, L13.H10, L13.H11, L13.H12, L13.H13, L13.H14, L13.H15, L14.H00, L14.H01, L14.H02, L14.H03, L14.H04, L14.H05, L14.H06, L14.H07, L14.H08, L14.H09, L14.H10, L14.H11, L14.H12, L14.H13, L14.H14, L14.H15, L15.H00, L15.H01, L15.H02, L15.H03, L15.H04, L15.H05, L15.H06, L15.H07, L15.H08, L15.H09, L15.H10, L15.H11, L15.H12, L15.H13, L15.H14, L15.H15, L16.H00, L16.H01, L16.H02, L16.H03, L16.H04, L16.H05, L16.H06, L16.H07, L16.H08, L16.H09, L16.H10, L16.H11, L16.H12, L16.H13, L16.H14, L16.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15, L18.H00, L18.H01, L18.H02, L18.H03, L18.H04, L18.H05, L18.H06, L18.H07, L18.H08, L18.H09, L18.H10, L18.H11, L18.H12, L18.H13, L18.H14, L18.H15, L19.H00, L19.H01, L19.H02, L19.H03, L19.H04, L19.H05, L19.H06, L19.H07, L19.H08, L19.H09, L19.H10, L19.H11, L19.H12, L19.H13, L19.H14, L19.H15, L20.H00, L20.H01, L20.H02, L20.H03, L20.H04, L20.H05, L20.H06, L20.H07, L20.H08, L20.H09, L20.H10, L20.H11, L20.H12, L20.H13, L20.H14, L20.H15, L21.H00, L21.H01, L21.H02, L21.H03, L21.H04, L21.H05, L21.H06, L21.H07, L21.H08, L21.H09, L21.H10, L21.H11, L21.H12, L21.H13, L21.H14, L21.H15, L22.H00, L22.H01, L22.H02, L22.H03, L22.H04, L22.H05, L22.H06, L22.H07, L22.H08, L22.H09, L22.H10, L22.H11, L22.H12, L22.H13, L22.H14, L22.H15, L23.H00, L23.H01, L23.H02, L23.H03, L23.H04, L23.H05, L23.H06, L23.H07, L23.H08, L23.H09, L23.H10, L23.H11, L23.H12, L23.H13, L23.H14, L23.H15 | 0.163 | 0.277 [0.236, 0.298] | 0.423 [0.341, 0.477] | 0.115 [0.102, 0.126] |

- T₄₁₀ across frames: CARRIES {'label': 'CARRIES', 'median_rec': 0.8219263541526316, 'median_ins': 0.9322776745461168, 'median_blk': 0.7308830327237161, 'count': 36, 'n': 36}; N-BEST {'test': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.6902389801809601}, 'holm': {'BEATS_BEST_OTHER_HEADS': True}}; members {'tests': {'L07.H02': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.2569173936921233}, 'L07.H10': {'wins': 22, 'n': 36, 'p': '1043612431/8589934592', 'median_difference': 0.12174164402913212}, 'L17.H04': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.4988299908435214}}, 'holm': {'L07.H02': True, 'L17.H04': True, 'L07.H10': False}}; margin-0 {'L07.H02': 36, 'L07.H10': 36, 'L17.H04': 36}.
- T₂: {'carries': {'label': 'CARRIES', 'median_rec': 0.8210930373122074, 'median_ins': 0.9319931233018255, 'median_blk': 0.7317273049455125, 'count': 36, 'n': 36}, 'specificity': {'tests': {'BEATS_RANDOM_HEADS': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.8155873752721845}, 'BEATS_CUE_ATTENDING_HEADS': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.7721056240838688}, 'BEATS_BEST_OTHER_HEADS': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.68033082931261}}, 'holm': {'BEATS_BEST_OTHER_HEADS': True, 'BEATS_CUE_ATTENDING_HEADS': True, 'BEATS_RANDOM_HEADS': True}}, 'members': {'tests': {'L07.H02': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.2576398622249211}, 'L07.H10': {'wins': 21, 'n': 36, 'p': '1739600251/8589934592', 'median_difference': 0.12295557603532742}, 'L07.H13': {'wins': 0, 'n': 36, 'p': '1', 'median_difference': -0.0005182186590980686}, 'L17.H04': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.4995059882313829}}, 'holm': {'L07.H02': True, 'L17.H04': True, 'L07.H10': False, 'L07.H13': False}}, 'selection': {'tests': {'B-DLA': {'wins': 0, 'n': 36, 'p': '1', 'median_difference': -0.03717924132123002}, 'B-TOP': {'wins': 9, 'n': 36, 'p': '17169619305/17179869184', 'median_difference': 0.039407879320352335}}, 'holm': {'B-TOP': False, 'B-DLA': False}}, 'members_margin0': {'L07.H02': 36, 'L07.H10': 36, 'L07.H13': 13, 'L17.H04': 36}}; T2_VS_T410 {'coincides': False, 'descriptive': {'frames': 36, 't2_minus_t410_above_margin': 0, 't410_minus_t2_above_margin': 0, 'median_difference': -0.0005182186590980686}, 'test': {'wins': 0, 'n': 36, 'p': '1', 'median_difference': -0.0005182186590980686}, 'holm': {'T2_VS_T410': False}, 'reverse_wins': 0}.
- T₂ against T₄₁₀ on C₂, both directions (descriptive, 36 non-weak frames): T₂ − T₄₁₀ > 0.1 in 0, T₄₁₀ − T₂ > 0.1 in 0; median difference -0.001.

## p160

- Precondition 36/36; answer {'carries': 'CARRIES', 'label': 'T160_READ_SET_SPECIFIC', 'members': {'L03.H01': 'NEEDED', 'L07.H07': 'NEEDED', 'L11.H00': 'NEEDED'}, 'nulls': {'BEATS_BEST_OTHER_HEADS': 'BEATS', 'BEATS_CUE_ATTENDING_HEADS': 'BEATS', 'BEATS_RANDOM_HEADS': 'BEATS'}, 'selection': {'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}}.

| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| T | L03.H01, L07.H07, L11.H00 | 0.689 | 0.895 [0.876, 0.913] | 0.954 [0.947, 0.970] | 0.835 [0.809, 0.853] |
| ALL-LAYERS | L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L11.H00, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11 | 0.709 | 0.921 [0.909, 0.931] | 0.965 [0.959, 0.975] | 0.883 [0.867, 0.902] |
| B-ATTN | L11.H00, L11.H05, L11.H10 | 0.148 | 0.134 [0.124, 0.142] | 0.131 [0.123, 0.140] | 0.138 [0.125, 0.144] |
| B-DLA | L03.H01, L07.H07, L11.H00 | 0.689 | 0.895 [0.876, 0.913] | 0.954 [0.947, 0.970] | 0.835 [0.809, 0.853] |
| B-TOP | L03.H01, L07.H07, L11.H00 | 0.689 | 0.895 [0.876, 0.913] | 0.954 [0.947, 0.970] | 0.835 [0.809, 0.853] |
| DLA-TOP1 | L11.H00 | 0.146 | 0.132 [0.123, 0.140] | 0.130 [0.122, 0.138] | 0.135 [0.123, 0.141] |
| DLA-TOP2 | L03.H01, L11.H00 | 0.485 | 0.565 [0.533, 0.603] | 0.733 [0.667, 0.776] | 0.374 [0.334, 0.409] |
| DLA-TOP3 | L03.H01, L07.H07, L11.H00 | 0.689 | 0.895 [0.876, 0.913] | 0.954 [0.947, 0.970] | 0.835 [0.809, 0.853] |
| DLA-TOP4 | L03.H01, L07.H07, L10.H09, L11.H00 | 0.760 | 0.942 [0.932, 0.959] | 0.981 [0.973, 0.992] | 0.902 [0.884, 0.922] |
| DLA-TOP5 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00 | 0.777 | 0.967 [0.959, 0.977] | 0.988 [0.982, 0.998] | 0.950 [0.937, 0.959] |
| DLA-TOP6 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00, L11.H07 | 0.788 | 0.971 [0.963, 0.980] | 0.992 [0.985, 1.000] | 0.957 [0.941, 0.965] |
| GREEDY+1 | L03.H01, L07.H07, L10.H09, L11.H00 | 0.760 | 0.942 [0.932, 0.959] | 0.981 [0.973, 0.992] | 0.902 [0.884, 0.922] |
| MEMBER-L03.H01 | L07.H07, L11.H00 | 0.351 | 0.370 [0.341, 0.386] | 0.475 [0.464, 0.523] | 0.242 [0.210, 0.298] |
| MEMBER-L07.H07 | L03.H01, L11.H00 | 0.485 | 0.565 [0.533, 0.603] | 0.733 [0.667, 0.776] | 0.374 [0.334, 0.409] |
| MEMBER-L11.H00 | L03.H01, L07.H07 | 0.543 | 0.774 [0.751, 0.794] | 0.847 [0.824, 0.887] | 0.684 [0.657, 0.721] |
| N-BEST-DLA | L09.H03, L10.H09, L11.H07 | 0.098 | 0.078 [0.075, 0.087] | 0.107 [0.099, 0.122] | 0.047 [0.042, 0.054] |
| N-BEST-SINGLETON | L09.H03, L10.H09, L11.H07 | 0.098 | 0.078 [0.075, 0.087] | 0.107 [0.099, 0.122] | 0.047 [0.042, 0.054] |
| SINGLETON-TOP1 | L03.H01 | 0.339 | 0.435 [0.383, 0.456] | 0.598 [0.541, 0.654] | 0.229 [0.193, 0.267] |
| SINGLETON-TOP2 | L03.H01, L07.H07 | 0.543 | 0.774 [0.751, 0.794] | 0.847 [0.824, 0.887] | 0.684 [0.657, 0.721] |
| SINGLETON-TOP3 | L03.H01, L07.H07, L11.H00 | 0.689 | 0.895 [0.876, 0.913] | 0.954 [0.947, 0.970] | 0.835 [0.809, 0.853] |
| SINGLETON-TOP4 | L03.H01, L07.H07, L10.H09, L11.H00 | 0.760 | 0.942 [0.932, 0.959] | 0.981 [0.973, 0.992] | 0.902 [0.884, 0.922] |
| SINGLETON-TOP5 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00 | 0.777 | 0.967 [0.959, 0.977] | 0.988 [0.982, 0.998] | 0.950 [0.937, 0.959] |
| SINGLETON-TOP6 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00, L11.H07 | 0.788 | 0.971 [0.963, 0.980] | 0.992 [0.985, 1.000] | 0.957 [0.941, 0.965] |
| U-CUE | L00.H00, L00.H01, L00.H04, L00.H05, L00.H06, L00.H08, L00.H10, L00.H11, L01.H00, L01.H01, L01.H02, L01.H06, L01.H07, L01.H09, L01.H10, L01.H11, L02.H00, L02.H01, L02.H04, L02.H07, L02.H08, L02.H09, L02.H10, L04.H04, L04.H05, L04.H09, L05.H03, L05.H08, L06.H00, L08.H03, L09.H03, L10.H01, L10.H09 | 0.111 | 0.089 [0.074, 0.098] | 0.137 [0.111, 0.160] | 0.032 [0.023, 0.043] |
| U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L00.H08, L00.H09, L00.H10, L00.H11, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L01.H08, L01.H09, L01.H10, L01.H11, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L02.H08, L02.H09, L02.H10, L02.H11, L03.H00, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L04.H08, L04.H09, L04.H10, L04.H11, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07, L05.H08, L05.H09, L05.H10, L05.H11, L06.H00, L06.H01, L06.H02, L06.H03, L06.H04, L06.H05, L06.H06, L06.H07, L06.H08, L06.H09, L06.H10, L06.H11, L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H08, L07.H09, L07.H10, L07.H11, L08.H00, L08.H01, L08.H02, L08.H03, L08.H04, L08.H05, L08.H06, L08.H07, L08.H08, L08.H09, L08.H10, L08.H11, L09.H00, L09.H01, L09.H02, L09.H03, L09.H04, L09.H05, L09.H06, L09.H07, L09.H08, L09.H09, L09.H10, L09.H11, L10.H00, L10.H01, L10.H02, L10.H03, L10.H04, L10.H05, L10.H06, L10.H07, L10.H08, L10.H09, L10.H10, L10.H11, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11 | 0.133 | 0.138 [0.118, 0.155] | 0.212 [0.202, 0.256] | 0.047 [0.030, 0.063] |

## Paired comparisons with C₄ (design §3; descriptive, no force)

- 35 pairs of a C₂ frame and its C₄ frame (the same adjective token); unpaired (spare-filled) C₂ frames: [374]. A pair with either frame weak is excluded.


### p70: L03.H04

- 35 pairs used (excluded none); Spearman 0.483. Over the 35 pairs used: median rec C₂ 0.889, C₄ 0.860; median paired difference (C₂ − C₄) 0.035. These medians are over the pairs used, not the confirm table's medians over every frame (a weak frame counts there as −∞).
- By the cue's shift p_c(C₂) − p_c(C₄), over the pairs used: -3: n 2, median rec C₂ 0.931, C₄ 0.884, difference 0.047; -2: n 4, median rec C₂ 0.887, C₄ 0.839, difference 0.038; -1: n 16, median rec C₂ 0.899, C₄ 0.857, difference 0.054; 0: n 11, median rec C₂ 0.873, C₄ 0.862, difference 0.029; 1: n 1, median rec C₂ 0.874, C₄ 0.909, difference -0.036; 2: n 1, median rec C₂ 0.864, C₄ 0.812, difference 0.052.
- By preposition, over the pairs used: across: n 6, median rec C₂ 0.873, C₄ 0.843, difference 0.034; against: n 6, median rec C₂ 0.941, C₄ 0.861, difference 0.066; on: n 6, median rec C₂ 0.893, C₄ 0.846, difference 0.051; through: n 6, median rec C₂ 0.908, C₄ 0.876, difference 0.054; toward: n 5, median rec C₂ 0.917, C₄ 0.927, difference 0.007; with: n 6, median rec C₂ 0.856, C₄ 0.848, difference 0.012.

| C₂ row | C₄ frame | shift | preposition | rec C₂ | rec C₄ | difference | excluded (weak) |
|---|---|---|---|---|---|---|---|
| 337 | 186 | -1 | on | 0.853 | 0.795 | 0.058 |  |
| 338 | 187 | 0 | with | 0.825 | 0.816 | 0.010 |  |
| 339 | 190 | -2 | on | 0.918 | 0.811 | 0.106 |  |
| 340 | 191 | 0 | through | 0.952 | 0.979 | -0.028 |  |
| 341 | 192 | -1 | through | 0.891 | 0.822 | 0.069 |  |
| 442 | 193 | -1 | against | 0.941 | 1.018 | -0.077 |  |
| 343 | 194 | -1 | toward | 0.934 | 0.927 | 0.007 |  |
| 344 | 195 | -1 | on | 0.927 | 0.848 | 0.079 |  |
| 445 | 196 | 0 | with | 0.825 | 0.788 | 0.036 |  |
| 347 | 199 | -1 | through | 0.886 | 0.822 | 0.064 |  |
| 348 | 200 | 0 | on | 0.873 | 0.845 | 0.029 |  |
| 449 | 202 | -3 | against | 0.941 | 0.861 | 0.080 |  |
| 450 | 204 | -1 | against | 1.019 | 0.853 | 0.166 |  |
| 351 | 205 | 1 | with | 0.874 | 0.909 | -0.036 |  |
| 352 | 206 | -1 | against | 1.026 | 0.860 | 0.165 |  |
| 353 | 207 | -1 | against | 0.876 | 0.892 | -0.016 |  |
| 354 | 208 | -2 | across | 0.889 | 0.830 | 0.059 |  |
| 455 | 210 | -1 | toward | 0.905 | 0.932 | -0.027 |  |
| 356 | 211 | -1 | toward | 0.931 | 0.929 | 0.002 |  |
| 357 | 212 | -1 | across | 0.863 | 0.801 | 0.062 |  |
| 458 | 213 | -1 | on | 0.881 | 0.890 | -0.009 |  |
| 359 | 214 | 0 | on | 0.905 | 0.862 | 0.044 |  |
| 360 | 215 | -2 | with | 0.844 | 0.849 | -0.005 |  |
| 361 | 216 | -2 | through | 0.885 | 0.868 | 0.017 |  |
| 462 | 217 | 2 | against | 0.864 | 0.812 | 0.052 |  |
| 363 | 218 | 0 | through | 0.979 | 0.909 | 0.071 |  |
| 364 | 220 | 0 | across | 0.877 | 0.842 | 0.035 |  |
| 365 | 221 | -1 | toward | 0.917 | 0.867 | 0.050 |  |
| 366 | 222 | 0 | across | 0.861 | 0.955 | -0.094 |  |
| 467 | 223 | 0 | with | 0.868 | 0.848 | 0.020 |  |
| 368 | 224 | 0 | across | 0.870 | 0.863 | 0.007 |  |
| 369 | 225 | 0 | through | 0.925 | 0.883 | 0.043 |  |
| 370 | 226 | -1 | across | 0.876 | 0.843 | 0.034 |  |
| 471 | 227 | -3 | with | 0.921 | 0.907 | 0.013 |  |
| 372 | 229 | -1 | toward | 0.892 | 0.828 | 0.064 |  |

### p410: L07.H02, L07.H10, L17.H04

- 35 pairs used (excluded none); Spearman -0.143. Over the 35 pairs used: median rec C₂ 0.822, C₄ 0.862; median paired difference (C₂ − C₄) -0.051. These medians are over the pairs used, not the confirm table's medians over every frame (a weak frame counts there as −∞).
- By the cue's shift p_c(C₂) − p_c(C₄), over the pairs used: -3: n 2, median rec C₂ 0.847, C₄ 0.841, difference 0.006; -2: n 4, median rec C₂ 0.813, C₄ 0.879, difference -0.066; -1: n 16, median rec C₂ 0.805, C₄ 0.853, difference -0.057; 0: n 11, median rec C₂ 0.831, C₄ 0.865, difference -0.054; 1: n 1, median rec C₂ 0.851, C₄ 0.829, difference 0.022; 2: n 1, median rec C₂ 0.887, C₄ 0.907, difference -0.020.
- By preposition, over the pairs used: across: n 6, median rec C₂ 0.804, C₄ 0.870, difference -0.063; against: n 6, median rec C₂ 0.842, C₄ 0.872, difference -0.027; on: n 6, median rec C₂ 0.832, C₄ 0.843, difference -0.014; through: n 6, median rec C₂ 0.806, C₄ 0.880, difference -0.064; toward: n 5, median rec C₂ 0.803, C₄ 0.854, difference -0.063; with: n 6, median rec C₂ 0.826, C₄ 0.844, difference -0.045.

| C₂ row | C₄ frame | shift | preposition | rec C₂ | rec C₄ | difference | excluded (weak) |
|---|---|---|---|---|---|---|---|
| 337 | 186 | -1 | on | 0.752 | 0.893 | -0.141 |  |
| 338 | 187 | 0 | with | 0.754 | 0.842 | -0.088 |  |
| 339 | 190 | -2 | on | 0.850 | 0.834 | 0.016 |  |
| 340 | 191 | 0 | through | 0.853 | 0.917 | -0.064 |  |
| 341 | 192 | -1 | through | 0.655 | 0.906 | -0.251 |  |
| 442 | 193 | -1 | against | 0.807 | 0.895 | -0.089 |  |
| 343 | 194 | -1 | toward | 0.822 | 0.890 | -0.069 |  |
| 344 | 195 | -1 | on | 0.755 | 0.819 | -0.064 |  |
| 445 | 196 | 0 | with | 0.790 | 0.846 | -0.056 |  |
| 347 | 199 | -1 | through | 0.786 | 0.829 | -0.043 |  |
| 348 | 200 | 0 | on | 0.856 | 0.865 | -0.009 |  |
| 449 | 202 | -3 | against | 0.842 | 0.797 | 0.045 |  |
| 450 | 204 | -1 | against | 0.841 | 0.892 | -0.051 |  |
| 351 | 205 | 1 | with | 0.851 | 0.829 | 0.022 |  |
| 352 | 206 | -1 | against | 0.881 | 0.841 | 0.041 |  |
| 353 | 207 | -1 | against | 0.817 | 0.851 | -0.034 |  |
| 354 | 208 | -2 | across | 0.749 | 0.923 | -0.173 |  |
| 455 | 210 | -1 | toward | 0.803 | 0.866 | -0.063 |  |
| 356 | 211 | -1 | toward | 0.801 | 0.764 | 0.037 |  |
| 357 | 212 | -1 | across | 0.781 | 0.853 | -0.072 |  |
| 458 | 213 | -1 | on | 0.834 | 0.853 | -0.019 |  |
| 359 | 214 | 0 | on | 0.831 | 0.829 | 0.002 |  |
| 360 | 215 | -2 | with | 0.801 | 0.870 | -0.069 |  |
| 361 | 216 | -2 | through | 0.825 | 0.888 | -0.063 |  |
| 462 | 217 | 2 | against | 0.887 | 0.907 | -0.020 |  |
| 363 | 218 | 0 | through | 0.767 | 0.873 | -0.106 |  |
| 364 | 220 | 0 | across | 0.789 | 0.874 | -0.086 |  |
| 365 | 221 | -1 | toward | 0.865 | 0.818 | 0.048 |  |
| 366 | 222 | 0 | across | 0.868 | 0.922 | -0.054 |  |
| 467 | 223 | 0 | with | 0.880 | 0.750 | 0.130 |  |
| 368 | 224 | 0 | across | 0.820 | 0.865 | -0.045 |  |
| 369 | 225 | 0 | through | 0.873 | 0.842 | 0.031 |  |
| 370 | 226 | -1 | across | 0.835 | 0.862 | -0.027 |  |
| 471 | 227 | -3 | with | 0.852 | 0.886 | -0.034 |  |
| 372 | 229 | -1 | toward | 0.782 | 0.854 | -0.072 |  |

### p160: L03.H01, L07.H07, L11.H00

- 35 pairs used (excluded none); Spearman 0.148. Over the 35 pairs used: median rec C₂ 0.896, C₄ 0.856; median paired difference (C₂ − C₄) 0.035. These medians are over the pairs used, not the confirm table's medians over every frame (a weak frame counts there as −∞).
- By the cue's shift p_c(C₂) − p_c(C₄), over the pairs used: -3: n 2, median rec C₂ 0.865, C₄ 0.867, difference -0.001; -2: n 4, median rec C₂ 0.861, C₄ 0.811, difference 0.040; -1: n 16, median rec C₂ 0.903, C₄ 0.861, difference 0.032; 0: n 11, median rec C₂ 0.911, C₄ 0.864, difference 0.038; 1: n 1, median rec C₂ 0.864, C₄ 0.762, difference 0.102; 2: n 1, median rec C₂ 0.924, C₄ 0.851, difference 0.074.
- By preposition, over the pairs used: across: n 6, median rec C₂ 0.912, C₄ 0.861, difference 0.049; against: n 6, median rec C₂ 0.913, C₄ 0.869, difference 0.037; on: n 6, median rec C₂ 0.923, C₄ 0.876, difference 0.035; through: n 6, median rec C₂ 0.874, C₄ 0.854, difference 0.022; toward: n 5, median rec C₂ 0.875, C₄ 0.842, difference 0.022; with: n 6, median rec C₂ 0.867, C₄ 0.824, difference 0.030.

| C₂ row | C₄ frame | shift | preposition | rec C₂ | rec C₄ | difference | excluded (weak) |
|---|---|---|---|---|---|---|---|
| 337 | 186 | -1 | on | 0.900 | 0.865 | 0.035 |  |
| 338 | 187 | 0 | with | 0.870 | 0.832 | 0.038 |  |
| 339 | 190 | -2 | on | 0.934 | 0.801 | 0.133 |  |
| 340 | 191 | 0 | through | 0.770 | 0.923 | -0.153 |  |
| 341 | 192 | -1 | through | 0.891 | 0.816 | 0.075 |  |
| 442 | 193 | -1 | against | 0.916 | 0.842 | 0.074 |  |
| 343 | 194 | -1 | toward | 0.864 | 0.842 | 0.022 |  |
| 344 | 195 | -1 | on | 0.896 | 0.923 | -0.028 |  |
| 445 | 196 | 0 | with | 0.881 | 0.807 | 0.074 |  |
| 347 | 199 | -1 | through | 0.836 | 0.822 | 0.014 |  |
| 348 | 200 | 0 | on | 0.921 | 0.887 | 0.034 |  |
| 449 | 202 | -3 | against | 0.880 | 0.871 | 0.008 |  |
| 450 | 204 | -1 | against | 0.911 | 0.866 | 0.044 |  |
| 351 | 205 | 1 | with | 0.864 | 0.762 | 0.102 |  |
| 352 | 206 | -1 | against | 0.894 | 1.039 | -0.145 |  |
| 353 | 207 | -1 | against | 0.954 | 0.924 | 0.030 |  |
| 354 | 208 | -2 | across | 0.864 | 0.807 | 0.057 |  |
| 455 | 210 | -1 | toward | 0.839 | 0.856 | -0.017 |  |
| 356 | 211 | -1 | toward | 0.918 | 0.902 | 0.016 |  |
| 357 | 212 | -1 | across | 0.913 | 0.851 | 0.061 |  |
| 458 | 213 | -1 | on | 0.936 | 0.908 | 0.028 |  |
| 359 | 214 | 0 | on | 0.924 | 0.845 | 0.079 |  |
| 360 | 215 | -2 | with | 0.837 | 0.815 | 0.022 |  |
| 361 | 216 | -2 | through | 0.857 | 0.900 | -0.043 |  |
| 462 | 217 | 2 | against | 0.924 | 0.851 | 0.074 |  |
| 363 | 218 | 0 | through | 0.916 | 0.886 | 0.031 |  |
| 364 | 220 | 0 | across | 0.911 | 0.871 | 0.040 |  |
| 365 | 221 | -1 | toward | 0.875 | 0.826 | 0.050 |  |
| 366 | 222 | 0 | across | 0.927 | 0.791 | 0.137 |  |
| 467 | 223 | 0 | with | 0.876 | 0.864 | 0.012 |  |
| 368 | 224 | 0 | across | 0.883 | 0.904 | -0.021 |  |
| 369 | 225 | 0 | through | 0.925 | 0.819 | 0.106 |  |
| 370 | 226 | -1 | across | 0.926 | 0.887 | 0.039 |  |
| 471 | 227 | -3 | with | 0.851 | 0.862 | -0.011 |  |
| 372 | 229 | -1 | toward | 0.906 | 0.769 | 0.138 |  |

Rendered by the runner with sha256 `a713796be1309683f037bdddde72e0b7ac67d59e217c3370a1ff4baa833958e8`; the lock binds `a713796be1309683f037bdddde72e0b7ac67d59e217c3370a1ff4baa833958e8` (the same runner).

No label says that a head outside a read has no causal role, or that a read is the model's algorithm. "Read" means attention from the adjective to the cue directly before it: correlational, with no position test, and 105 cannot tell a number-reading head from a previous-token head. Every review of this run is an AI review unless a human is named.
