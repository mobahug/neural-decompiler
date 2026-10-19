# Experiment 104: report

Scope: 104 v2; the reads MD-2 v1 locked in 103 (no new discovery); coordinated one/two noun-number agreement; one template; Pythia-70M/160M/410M-deduped; joint head-output patching at the target position; specificity of each read as a set against random, cue-attending and best-ranked other heads, each head's necessity within its read, and selection against DLA and singleton rankings; not the model's algorithm; no claim of composition between the heads

**The 410M answer:** `READ_SET_SPECIFIC`; members {'L07.H02': 'NEEDED', 'L07.H10': 'NOT_SHOWN_NEEDED', 'L17.H04': 'NEEDED'}; selection {'B-DLA': 'NOT_BEATS', 'B-TOP': 'NOT_BEATS'}.

- 160M: `T160_READ_SET_SPECIFIC`; members {'L03.H01': 'NEEDED', 'L07.H07': 'NEEDED', 'L11.H00': 'NEEDED'}; selection {'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}.
- 70M: `T70_READ_SET_SPECIFIC`; selection {'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}.

## p70: T = ['L03.H04']

- Precondition 36/36; answer {'carries': 'CARRIES', 'label': 'T70_READ_SET_SPECIFIC', 'members': 'NONE', 'nulls': {'BEATS_BEST_OTHER_HEADS': 'BEATS', 'BEATS_CUE_ATTENDING_HEADS': 'BEATS', 'BEATS_RANDOM_HEADS': 'BEATS'}, 'selection': {'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}}.

- CARRIES: `CARRIES`; median rec 0.861, ins 0.883, blk 0.829; frames ≥ 0.5: 36/36.
- specificity: wins/p/median difference {'BEATS_RANDOM_HEADS': (36, '1/68719476736', '0.834'), 'BEATS_CUE_ATTENDING_HEADS': (36, '1/68719476736', '0.757'), 'BEATS_BEST_OTHER_HEADS': (36, '1/68719476736', '0.757')}; Holm {'BEATS_BEST_OTHER_HEADS': True, 'BEATS_CUE_ATTENDING_HEADS': True, 'BEATS_RANDOM_HEADS': True}.
- members: wins/p/median difference {}; Holm {}.
- selection: wins/p/median difference {}; Holm {}.
- N-ALL per-frame value (non-weak frames): median 0.029, max 0.078.
- N-CUE per-frame value (non-weak frames): median 0.109, max 0.253.
- N-BEST per-frame value (non-weak frames): median 0.109, max 0.253.

| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| T | L03.H04 | 0.829 | 0.861 [0.845, 0.883] | 0.883 [0.874, 0.915] | 0.829 [0.794, 0.859] |
| N-BEST-SINGLETON | L05.H07 | 0.119 | 0.109 [0.097, 0.133] | 0.109 [0.100, 0.136] | 0.111 [0.098, 0.132] |
| N-BEST-DLA | L05.H07 | 0.119 | 0.109 [0.097, 0.133] | 0.109 [0.100, 0.136] | 0.111 [0.098, 0.132] |
| B-DLA | L03.H04 | 0.829 | 0.861 [0.845, 0.883] | 0.883 [0.874, 0.915] | 0.829 [0.794, 0.859] |
| B-TOP | L03.H04 | 0.829 | 0.861 [0.845, 0.883] | 0.883 [0.874, 0.915] | 0.829 [0.794, 0.859] |
| ALL-LAYERS | L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07 | 0.838 | 0.911 [0.884, 0.936] | 0.912 [0.893, 0.935] | 0.890 [0.865, 0.917] |
| B-ATTN | L05.H07 | 0.119 | 0.109 [0.097, 0.133] | 0.109 [0.100, 0.136] | 0.111 [0.098, 0.132] |
| DLA-TOP1 | L03.H04 | 0.829 | 0.861 [0.845, 0.883] | 0.883 [0.874, 0.915] | 0.829 [0.794, 0.859] |
| DLA-TOP2 | L03.H04, L05.H07 | 0.948 | 0.948 [0.926, 0.968] | 0.991 [0.973, 1.008] | 0.906 [0.877, 0.932] |
| DLA-TOP3 | L01.H05, L03.H04, L05.H07 | 0.959 | 0.980 [0.952, 0.996] | 1.002 [0.982, 1.016] | 0.957 [0.925, 0.982] |
| DLA-TOP4 | L01.H03, L01.H05, L03.H04, L05.H07 | 0.972 | 0.988 [0.961, 1.003] | 0.999 [0.989, 1.014] | 0.983 [0.952, 1.000] |
| DLA-TOP5 | L01.H03, L01.H05, L02.H03, L03.H04, L05.H07 | 0.975 | 0.987 [0.965, 1.000] | 0.987 [0.981, 0.999] | 0.988 [0.971, 1.010] |
| DLA-TOP6 | L01.H03, L01.H05, L02.H03, L02.H07, L03.H04, L05.H07 | 0.956 | 0.969 [0.957, 0.982] | 0.981 [0.964, 0.994] | 0.969 [0.930, 0.992] |
| GREEDY+1 | L03.H04, L05.H07 | 0.948 | 0.948 [0.926, 0.968] | 0.991 [0.973, 1.008] | 0.906 [0.877, 0.932] |
| SINGLETON-TOP1 | L03.H04 | 0.829 | 0.861 [0.845, 0.883] | 0.883 [0.874, 0.915] | 0.829 [0.794, 0.859] |
| SINGLETON-TOP2 | L03.H04, L05.H07 | 0.948 | 0.948 [0.926, 0.968] | 0.991 [0.973, 1.008] | 0.906 [0.877, 0.932] |
| SINGLETON-TOP3 | L00.H05, L03.H04, L05.H07 | 0.961 | 0.939 [0.923, 0.967] | 0.995 [0.986, 1.008] | 0.901 [0.854, 0.919] |
| SINGLETON-TOP4 | L00.H05, L01.H03, L03.H04, L05.H07 | 0.974 | 0.955 [0.929, 0.976] | 0.999 [0.988, 1.010] | 0.916 [0.866, 0.942] |
| SINGLETON-TOP5 | L00.H05, L01.H03, L01.H05, L03.H04, L05.H07 | 0.985 | 0.977 [0.964, 0.993] | 1.007 [0.999, 1.014] | 0.960 [0.925, 0.979] |
| SINGLETON-TOP6 | L00.H05, L01.H03, L01.H05, L03.H00, L03.H04, L05.H07 | 0.992 | 1.005 [0.994, 1.015] | 1.020 [1.008, 1.025] | 0.994 [0.984, 1.005] |
| U-CUE | L00.H01, L00.H04, L00.H05, L00.H06, L00.H07, L01.H01, L01.H03, L01.H05, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H07, L05.H03, L05.H04, L05.H07 | 0.158 | 0.112 [0.093, 0.154] | 0.129 [0.099, 0.191] | 0.106 [0.072, 0.130] |
| U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L03.H00, L03.H01, L03.H02, L03.H03, L03.H05, L03.H06, L03.H07, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07 | 0.173 | 0.175 [0.156, 0.200] | 0.210 [0.172, 0.270] | 0.158 [0.124, 0.174] |

N-ALL: the five distinct sets with the largest measured median rec (47 distinct of 47 draws):

| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| 1 | L05.H07 | 0.119 | 0.109 [0.097, 0.133] | 0.109 [0.100, 0.136] | 0.111 [0.098, 0.132] |
| 1 | L01.H05 | 0.011 | 0.021 [0.015, 0.030] | 0.033 [0.017, 0.046] | 0.013 [0.008, 0.019] |
| 1 | L03.H00 | 0.007 | 0.018 [0.005, 0.033] | 0.018 [0.007, 0.037] | 0.007 [0.002, 0.020] |
| 1 | L01.H03 | 0.013 | 0.011 [0.007, 0.021] | 0.020 [0.016, 0.039] | 0.000 [-0.002, 0.004] |
| 1 | L00.H04 | 0.003 | 0.006 [0.002, 0.007] | 0.007 [0.002, 0.012] | 0.005 [0.001, 0.007] |

N-CUE: the five distinct sets with the largest measured median rec (18 distinct of 18 draws):

| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| 1 | L05.H07 | 0.119 | 0.109 [0.097, 0.133] | 0.109 [0.100, 0.136] | 0.111 [0.098, 0.132] |
| 1 | L01.H05 | 0.011 | 0.021 [0.015, 0.030] | 0.033 [0.017, 0.046] | 0.013 [0.008, 0.019] |
| 1 | L01.H03 | 0.013 | 0.011 [0.007, 0.021] | 0.020 [0.016, 0.039] | 0.000 [-0.002, 0.004] |
| 1 | L00.H04 | 0.003 | 0.006 [0.002, 0.007] | 0.007 [0.002, 0.012] | 0.005 [0.001, 0.007] |
| 1 | L02.H00 | 0.006 | 0.005 [0.004, 0.008] | 0.013 [0.011, 0.019] | -0.002 [-0.004, 0.000] |

| frame | text | T rec | N-ALL median / 95th / max | T > N-ALL | N-CUE median / 95th / max | T > N-CUE | N-BEST |
|---|---|---|---|---|---|---|---|
| coordinated-adjective-103-186 | Lloyd and Roland assembled {cue} robust | 0.795 | -0.000 / 0.046 / 0.183 | 47/47 | 0.006 / 0.183 / 0.183 | 18/18 | 0.183 |
| coordinated-adjective-103-187 | Duncan and Byron shipped {cue} genuine | 0.816 | 0.000 / 0.039 / 0.122 | 47/47 | 0.002 / 0.122 / 0.122 | 18/18 | 0.122 |
| coordinated-adjective-104-190 | Barnaby and Cornelia unpacked {cue} expensive | 0.811 | 0.000 / 0.078 / 0.149 | 47/47 | 0.005 / 0.149 / 0.149 | 18/18 | 0.149 |
| coordinated-adjective-104-191 | Desmond and Eloise sealed {cue} unused | 0.979 | -0.000 / 0.014 / 0.038 | 47/47 | -0.001 / 0.038 / 0.038 | 18/18 | 0.038 |
| coordinated-adjective-104-192 | Ferdinand and Henrietta stacked {cue} damaged | 0.822 | 0.000 / 0.029 / 0.143 | 47/47 | 0.001 / 0.143 / 0.143 | 18/18 | 0.143 |
| coordinated-adjective-104-193 | Horace and Jeremiah polished {cue} imported | 1.018 | -0.009 / 0.020 / 0.253 | 47/47 | -0.039 / 0.253 / 0.253 | 18/18 | 0.253 |
| coordinated-adjective-104-194 | Katrina and Marianne folded {cue} woven | 0.927 | -0.000 / 0.017 / 0.154 | 47/47 | -0.003 / 0.154 / 0.154 | 18/18 | 0.154 |
| coordinated-adjective-104-195 | Leopold and Nathaniel brewed {cue} homemade | 0.848 | 0.000 / 0.033 / 0.047 | 47/47 | 0.005 / 0.044 / 0.044 | 18/18 | 0.044 |
| coordinated-adjective-104-196 | Winston and Sebastian rewired {cue} electric | 0.788 | 0.000 / 0.025 / 0.162 | 47/47 | 0.003 / 0.162 / 0.162 | 18/18 | 0.162 |
| coordinated-adjective-104-198 | Cassius and Valentina mended {cue} ripped | 0.996 | -0.001 / 0.050 / 0.127 | 47/47 | -0.002 / 0.127 / 0.127 | 18/18 | 0.127 |
| coordinated-adjective-104-199 | Felicity and Gilbert recycled {cue} discarded | 0.822 | -0.000 / 0.023 / 0.118 | 47/47 | -0.001 / 0.054 / 0.054 | 18/18 | 0.054 |
| coordinated-adjective-104-200 | Juliet and Kenneth sanded {cue} unfinished | 0.845 | 0.000 / 0.036 / 0.097 | 47/47 | 0.006 / 0.097 / 0.097 | 18/18 | 0.097 |
| coordinated-adjective-104-202 | Nicola and Oswald untangled {cue} tangled | 0.861 | 0.000 / 0.034 / 0.081 | 47/47 | 0.003 / 0.081 / 0.081 | 18/18 | 0.081 |
| coordinated-adjective-104-204 | Solomon and Veronica emptied {cue} filled | 0.853 | 0.000 / 0.022 / 0.102 | 47/47 | -0.000 / 0.102 / 0.102 | 18/18 | 0.102 |
| coordinated-adjective-104-205 | Yvette and Augustus baked {cue} layered | 0.909 | 0.000 / 0.015 / 0.027 | 47/47 | 0.003 / 0.019 / 0.019 | 18/18 | 0.007 |
| coordinated-adjective-104-206 | Clarence and Edmund welded {cue} reinforced | 0.860 | -0.000 / 0.027 / 0.112 | 47/47 | 0.001 / 0.103 / 0.103 | 18/18 | 0.103 |
| coordinated-adjective-104-207 | Gregory and Isaiah glued {cue} flawed | 0.892 | 0.000 / 0.020 / 0.062 | 47/47 | 0.004 / 0.062 / 0.062 | 18/18 | 0.062 |
| coordinated-adjective-104-208 | Josephine and Lawrence varnished {cue} painted | 0.830 | -0.000 / 0.069 / 0.180 | 47/47 | -0.004 / 0.180 / 0.180 | 18/18 | 0.180 |
| coordinated-adjective-104-210 | Penelope and Raymond swallowed {cue} coated | 0.932 | 0.000 / 0.024 / 0.111 | 47/47 | -0.001 / 0.111 / 0.111 | 18/18 | 0.111 |
| coordinated-adjective-104-211 | Cyrus and Wendell ironed {cue} colorful | 0.929 | -0.000 / 0.034 / 0.070 | 47/47 | 0.001 / 0.070 / 0.070 | 18/18 | 0.070 |
| coordinated-adjective-104-212 | Franklin and Abraham stapled {cue} dotted | 0.801 | 0.001 / 0.026 / 0.104 | 47/47 | 0.003 / 0.104 / 0.104 | 18/18 | 0.104 |
| coordinated-adjective-104-213 | Harrison and Bridget laced {cue} durable | 0.890 | 0.000 / 0.041 / 0.076 | 47/47 | 0.008 / 0.076 / 0.076 | 18/18 | 0.076 |
| coordinated-adjective-104-214 | Imogen and Dominic boiled {cue} fibrous | 0.862 | 0.000 / 0.025 / 0.087 | 47/47 | 0.006 / 0.087 / 0.087 | 18/18 | 0.087 |
| coordinated-adjective-104-215 | Jonathan and Geraldine coiled {cue} flexible | 0.849 | 0.000 / 0.046 / 0.092 | 47/47 | 0.009 / 0.092 / 0.092 | 18/18 | 0.092 |
| coordinated-adjective-104-216 | Leonora and Kathleen chiseled {cue} hardened | 0.868 | -0.000 / 0.011 / 0.141 | 47/47 | -0.000 / 0.141 / 0.141 | 18/18 | 0.141 |
| coordinated-adjective-104-217 | Montgomery and Nicholas parked {cue} loaded | 0.812 | 0.000 / 0.053 / 0.130 | 47/47 | 0.005 / 0.130 / 0.130 | 18/18 | 0.130 |
| coordinated-adjective-104-218 | Patricia and Benedict laundered {cue} luxurious | 0.909 | 0.000 / 0.047 / 0.152 | 47/47 | 0.006 / 0.152 / 0.152 | 18/18 | 0.152 |
| coordinated-adjective-104-220 | Victoria and Kimberly delivered {cue} polished | 0.842 | 0.000 / 0.008 / 0.139 | 47/47 | 0.002 / 0.139 / 0.139 | 18/18 | 0.139 |
| coordinated-adjective-104-221 | Agatha and Natalie tumbled {cue} porous | 0.867 | -0.000 / 0.016 / 0.100 | 47/47 | 0.002 / 0.100 / 0.100 | 18/18 | 0.100 |
| coordinated-adjective-104-222 | Charlotte and Philippa cataloged {cue} pristine | 0.955 | 0.000 / 0.036 / 0.119 | 47/47 | 0.002 / 0.119 / 0.119 | 18/18 | 0.119 |
| coordinated-adjective-104-223 | Douglas and Stephanie bottled {cue} refined | 0.848 | 0.000 / 0.039 / 0.106 | 47/47 | 0.001 / 0.106 / 0.106 | 18/18 | 0.106 |
| coordinated-adjective-104-224 | Eleanor and Beverly installed {cue} seamless | 0.863 | 0.000 / 0.006 / 0.142 | 47/47 | 0.000 / 0.142 / 0.142 | 18/18 | 0.142 |
| coordinated-adjective-104-225 | Georgina and Mildred melted {cue} shredded | 0.883 | 0.000 / 0.033 / 0.096 | 47/47 | 0.006 / 0.096 / 0.096 | 18/18 | 0.096 |
| coordinated-adjective-104-226 | Isabella and Pamela dammed {cue} swollen | 0.843 | 0.000 / 0.030 / 0.126 | 47/47 | 0.004 / 0.126 / 0.126 | 18/18 | 0.126 |
| coordinated-adjective-104-227 | Jeffrey and Sylvia knotted {cue} synthetic | 0.907 | 0.000 / 0.030 / 0.086 | 47/47 | 0.007 / 0.086 / 0.086 | 18/18 | 0.086 |
| coordinated-adjective-104-229 | Ralph and Norma repotted {cue} trimmed | 0.828 | 0.000 / 0.012 / 0.182 | 47/47 | 0.001 / 0.182 / 0.182 | 18/18 | 0.182 |

## p410: T = ['L07.H02', 'L07.H10', 'L17.H04']

- Precondition 36/36; answer {'carries': 'CARRIES', 'label': 'READ_SET_SPECIFIC', 'members': {'L07.H02': 'NEEDED', 'L07.H10': 'NOT_SHOWN_NEEDED', 'L17.H04': 'NEEDED'}, 'nulls': {'BEATS_BEST_OTHER_HEADS': 'BEATS', 'BEATS_CUE_ATTENDING_HEADS': 'BEATS', 'BEATS_RANDOM_HEADS': 'BEATS'}, 'selection': {'B-DLA': 'NOT_BEATS', 'B-TOP': 'NOT_BEATS'}}.

- CARRIES: `CARRIES`; median rec 0.858, ins 0.950, blk 0.791; frames ≥ 0.5: 36/36.
- specificity: wins/p/median difference {'BEATS_RANDOM_HEADS': (36, '1/68719476736', '0.855'), 'BEATS_CUE_ATTENDING_HEADS': (36, '1/68719476736', '0.813'), 'BEATS_BEST_OTHER_HEADS': (36, '1/68719476736', '0.729')}; Holm {'BEATS_BEST_OTHER_HEADS': True, 'BEATS_CUE_ATTENDING_HEADS': True, 'BEATS_RANDOM_HEADS': True}.
- members: wins/p/median difference {'L07.H02': (35, '37/68719476736', '0.301'), 'L07.H10': (18, '19448653009/34359738368', '0.099'), 'L17.H04': (36, '1/68719476736', '0.506')}; Holm {'L17.H04': True, 'L07.H02': True, 'L07.H10': False}.
- selection: wins/p/median difference {'B-DLA': (10, '17146083485/17179869184', '0.057'), 'B-TOP': (11, '17082536771/17179869184', '0.063')}; Holm {'B-TOP': False, 'B-DLA': False}.
- members, margin-0 counts (frames with rec(T) − rec(T − {h}) > 0, weak frames lose; no force): {'L07.H02': 36, 'L07.H10': 36, 'L17.H04': 36}.
- N-ALL per-frame value (non-weak frames): median 0.003, max 0.006.
- N-CUE per-frame value (non-weak frames): median 0.047, max 0.072.
- N-BEST per-frame value (non-weak frames): median 0.134, max 0.243.

| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| T | L07.H02, L07.H10, L17.H04 | 0.638 | 0.858 [0.842, 0.873] | 0.950 [0.917, 0.974] | 0.791 [0.749, 0.826] |
| N-BEST-SINGLETON | L21.H02, L22.H11, L23.H13 | 0.150 | 0.099 [0.094, 0.104] | 0.120 [0.109, 0.125] | 0.079 [0.076, 0.083] |
| N-BEST-DLA | L22.H11, L23.H11, L23.H13 | 0.148 | 0.134 [0.126, 0.139] | 0.153 [0.141, 0.160] | 0.113 [0.110, 0.122] |
| MEMBER-L07.H02 | L07.H10, L17.H04 | 0.498 | 0.535 [0.508, 0.565] | 0.728 [0.691, 0.743] | 0.377 [0.324, 0.419] |
| MEMBER-L07.H10 | L07.H02, L17.H04 | 0.629 | 0.756 [0.726, 0.796] | 0.895 [0.863, 0.936] | 0.631 [0.564, 0.699] |
| MEMBER-L17.H04 | L07.H02, L07.H10 | 0.149 | 0.342 [0.298, 0.405] | 0.551 [0.490, 0.629] | 0.121 [0.085, 0.166] |
| B-DLA | L07.H02, L17.H04, L23.H13 | 0.680 | 0.799 [0.759, 0.836] | 0.937 [0.907, 0.956] | 0.678 [0.619, 0.749] |
| B-TOP | L07.H02, L17.H04, L22.H11 | 0.687 | 0.791 [0.761, 0.826] | 0.920 [0.886, 0.950] | 0.675 [0.636, 0.753] |
| ALL-LAYERS | L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L07.H12, L07.H13, L07.H14, L07.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H04, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15 | 0.636 | 0.851 [0.844, 0.871] | 0.948 [0.914, 0.972] | 0.791 [0.745, 0.822] |
| B-ATTN | L23.H10, L23.H11, L23.H13 | 0.090 | 0.082 [0.075, 0.088] | 0.081 [0.076, 0.087] | 0.085 [0.077, 0.091] |
| DLA-TOP1 | L17.H04 | 0.489 | 0.490 [0.468, 0.539] | 0.675 [0.636, 0.702] | 0.334 [0.293, 0.394] |
| DLA-TOP2 | L07.H02, L17.H04 | 0.629 | 0.756 [0.726, 0.796] | 0.895 [0.863, 0.936] | 0.631 [0.564, 0.699] |
| DLA-TOP3 | L07.H02, L17.H04, L23.H13 | 0.680 | 0.799 [0.759, 0.836] | 0.937 [0.907, 0.956] | 0.678 [0.619, 0.749] |
| DLA-TOP4 | L07.H02, L07.H10, L17.H04, L23.H13 | 0.690 | 0.902 [0.887, 0.911] | 0.977 [0.958, 0.989] | 0.847 [0.797, 0.875] |
| DLA-TOP5 | L07.H02, L07.H10, L17.H04, L22.H11, L23.H13 | 0.748 | 0.930 [0.924, 0.946] | 0.991 [0.976, 1.001] | 0.896 [0.852, 0.927] |
| DLA-TOP6 | L07.H02, L07.H10, L17.H04, L22.H11, L23.H11, L23.H13 | 0.786 | 0.959 [0.946, 0.969] | 0.997 [0.990, 1.003] | 0.929 [0.891, 0.956] |
| GREEDY+1 | L07.H02, L07.H10, L17.H04, L23.H13 | 0.690 | 0.902 [0.887, 0.911] | 0.977 [0.958, 0.989] | 0.847 [0.797, 0.875] |
| GREEDY+2 | L07.H02, L07.H10, L17.H04, L21.H02, L23.H13 | 0.729 | 0.903 [0.889, 0.913] | 0.977 [0.961, 0.989] | 0.850 [0.799, 0.875] |
| GREEDY+3 | L07.H02, L07.H10, L17.H04, L21.H02, L22.H11, L23.H13 | 0.788 | 0.936 [0.925, 0.950] | 0.993 [0.978, 1.001] | 0.900 [0.858, 0.927] |
| SINGLETON-TOP1 | L17.H04 | 0.489 | 0.490 [0.468, 0.539] | 0.675 [0.636, 0.702] | 0.334 [0.293, 0.394] |
| SINGLETON-TOP2 | L07.H02, L17.H04 | 0.629 | 0.756 [0.726, 0.796] | 0.895 [0.863, 0.936] | 0.631 [0.564, 0.699] |
| SINGLETON-TOP3 | L07.H02, L17.H04, L22.H11 | 0.687 | 0.791 [0.761, 0.826] | 0.920 [0.886, 0.950] | 0.675 [0.636, 0.753] |
| SINGLETON-TOP4 | L07.H02, L17.H04, L22.H11, L23.H13 | 0.739 | 0.831 [0.802, 0.869] | 0.957 [0.923, 0.979] | 0.726 [0.688, 0.801] |
| SINGLETON-TOP5 | L07.H02, L17.H04, L21.H02, L22.H11, L23.H13 | 0.779 | 0.836 [0.803, 0.873] | 0.959 [0.927, 0.980] | 0.732 [0.690, 0.810] |
| SINGLETON-TOP6 | L07.H02, L17.H04, L21.H02, L22.H11, L23.H11, L23.H13 | 0.817 | 0.863 [0.818, 0.904] | 0.972 [0.957, 0.984] | 0.772 [0.724, 0.840] |
| U-CUE | L00.H00, L00.H04, L00.H05, L00.H09, L00.H10, L00.H13, L00.H15, L01.H01, L01.H03, L01.H05, L01.H06, L01.H07, L01.H09, L01.H10, L01.H12, L02.H01, L02.H02, L02.H05, L02.H07, L02.H09, L02.H13, L02.H14, L03.H00, L03.H01, L03.H06, L03.H07, L03.H09, L03.H10, L03.H12, L03.H14, L03.H15, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L04.H09, L04.H10, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07, L05.H08, L05.H10, L05.H11, L05.H13, L05.H14, L05.H15, L06.H13, L08.H01, L08.H02, L08.H12, L08.H15, L09.H08, L09.H12, L10.H01, L10.H11, L12.H02, L12.H05, L12.H11, L13.H02, L13.H12, L14.H04, L15.H06, L15.H09, L15.H10, L15.H13, L16.H07, L18.H04, L19.H03, L19.H09, L20.H04, L20.H06, L21.H02, L21.H07, L21.H13, L22.H01, L22.H02, L22.H03, L22.H07, L22.H08, L22.H10, L22.H11, L23.H05, L23.H06, L23.H10, L23.H11, L23.H12, L23.H13, L23.H15 | 0.197 | 0.216 [0.206, 0.256] | 0.311 [0.278, 0.392] | 0.124 [0.108, 0.131] |
| U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L00.H08, L00.H09, L00.H10, L00.H11, L00.H12, L00.H13, L00.H14, L00.H15, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L01.H08, L01.H09, L01.H10, L01.H11, L01.H12, L01.H13, L01.H14, L01.H15, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L02.H08, L02.H09, L02.H10, L02.H11, L02.H12, L02.H13, L02.H14, L02.H15, L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L03.H12, L03.H13, L03.H14, L03.H15, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L04.H08, L04.H09, L04.H10, L04.H11, L04.H12, L04.H13, L04.H14, L04.H15, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07, L05.H08, L05.H09, L05.H10, L05.H11, L05.H12, L05.H13, L05.H14, L05.H15, L06.H00, L06.H01, L06.H02, L06.H03, L06.H04, L06.H05, L06.H06, L06.H07, L06.H08, L06.H09, L06.H10, L06.H11, L06.H12, L06.H13, L06.H14, L06.H15, L07.H00, L07.H01, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H11, L07.H12, L07.H13, L07.H14, L07.H15, L08.H00, L08.H01, L08.H02, L08.H03, L08.H04, L08.H05, L08.H06, L08.H07, L08.H08, L08.H09, L08.H10, L08.H11, L08.H12, L08.H13, L08.H14, L08.H15, L09.H00, L09.H01, L09.H02, L09.H03, L09.H04, L09.H05, L09.H06, L09.H07, L09.H08, L09.H09, L09.H10, L09.H11, L09.H12, L09.H13, L09.H14, L09.H15, L10.H00, L10.H01, L10.H02, L10.H03, L10.H04, L10.H05, L10.H06, L10.H07, L10.H08, L10.H09, L10.H10, L10.H11, L10.H12, L10.H13, L10.H14, L10.H15, L11.H00, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11, L11.H12, L11.H13, L11.H14, L11.H15, L12.H00, L12.H01, L12.H02, L12.H03, L12.H04, L12.H05, L12.H06, L12.H07, L12.H08, L12.H09, L12.H10, L12.H11, L12.H12, L12.H13, L12.H14, L12.H15, L13.H00, L13.H01, L13.H02, L13.H03, L13.H04, L13.H05, L13.H06, L13.H07, L13.H08, L13.H09, L13.H10, L13.H11, L13.H12, L13.H13, L13.H14, L13.H15, L14.H00, L14.H01, L14.H02, L14.H03, L14.H04, L14.H05, L14.H06, L14.H07, L14.H08, L14.H09, L14.H10, L14.H11, L14.H12, L14.H13, L14.H14, L14.H15, L15.H00, L15.H01, L15.H02, L15.H03, L15.H04, L15.H05, L15.H06, L15.H07, L15.H08, L15.H09, L15.H10, L15.H11, L15.H12, L15.H13, L15.H14, L15.H15, L16.H00, L16.H01, L16.H02, L16.H03, L16.H04, L16.H05, L16.H06, L16.H07, L16.H08, L16.H09, L16.H10, L16.H11, L16.H12, L16.H13, L16.H14, L16.H15, L17.H00, L17.H01, L17.H02, L17.H03, L17.H05, L17.H06, L17.H07, L17.H08, L17.H09, L17.H10, L17.H11, L17.H12, L17.H13, L17.H14, L17.H15, L18.H00, L18.H01, L18.H02, L18.H03, L18.H04, L18.H05, L18.H06, L18.H07, L18.H08, L18.H09, L18.H10, L18.H11, L18.H12, L18.H13, L18.H14, L18.H15, L19.H00, L19.H01, L19.H02, L19.H03, L19.H04, L19.H05, L19.H06, L19.H07, L19.H08, L19.H09, L19.H10, L19.H11, L19.H12, L19.H13, L19.H14, L19.H15, L20.H00, L20.H01, L20.H02, L20.H03, L20.H04, L20.H05, L20.H06, L20.H07, L20.H08, L20.H09, L20.H10, L20.H11, L20.H12, L20.H13, L20.H14, L20.H15, L21.H00, L21.H01, L21.H02, L21.H03, L21.H04, L21.H05, L21.H06, L21.H07, L21.H08, L21.H09, L21.H10, L21.H11, L21.H12, L21.H13, L21.H14, L21.H15, L22.H00, L22.H01, L22.H02, L22.H03, L22.H04, L22.H05, L22.H06, L22.H07, L22.H08, L22.H09, L22.H10, L22.H11, L22.H12, L22.H13, L22.H14, L22.H15, L23.H00, L23.H01, L23.H02, L23.H03, L23.H04, L23.H05, L23.H06, L23.H07, L23.H08, L23.H09, L23.H10, L23.H11, L23.H12, L23.H13, L23.H14, L23.H15 | 0.191 | 0.225 [0.196, 0.268] | 0.324 [0.277, 0.409] | 0.115 [0.104, 0.127] |

N-ALL: the five distinct sets with the largest measured median rec (100 distinct of 100 draws):

| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| 1 | L04.H11, L21.H10, L23.H11 | 0.037 | 0.034 [0.032, 0.039] | 0.034 [0.031, 0.038] | 0.035 [0.031, 0.039] |
| 1 | L07.H09, L12.H14, L15.H06 | 0.001 | 0.007 [0.004, 0.009] | 0.016 [0.009, 0.022] | -0.003 [-0.003, -0.002] |
| 1 | L00.H06, L08.H11, L13.H12 | 0.004 | 0.007 [0.004, 0.009] | 0.010 [0.007, 0.015] | 0.002 [0.001, 0.003] |
| 1 | L02.H04, L05.H12, L05.H14 | 0.004 | 0.004 [0.003, 0.005] | 0.008 [0.006, 0.009] | 0.001 [0.000, 0.002] |
| 1 | L02.H02, L03.H09, L21.H05 | 0.000 | 0.002 [0.001, 0.003] | 0.005 [0.003, 0.007] | -0.001 [-0.001, -0.000] |

N-CUE: the five distinct sets with the largest measured median rec (50 distinct of 50 draws):

| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| 1 | L05.H03, L20.H06, L23.H13 | 0.052 | 0.048 [0.044, 0.053] | 0.048 [0.044, 0.050] | 0.051 [0.046, 0.055] |
| 1 | L05.H01, L09.H12, L23.H13 | 0.052 | 0.048 [0.043, 0.053] | 0.048 [0.046, 0.053] | 0.048 [0.044, 0.052] |
| 1 | L00.H00, L05.H00, L23.H13 | 0.051 | 0.047 [0.043, 0.051] | 0.044 [0.039, 0.049] | 0.049 [0.046, 0.053] |
| 1 | L00.H13, L19.H03, L23.H11 | 0.038 | 0.037 [0.033, 0.040] | 0.038 [0.034, 0.041] | 0.035 [0.032, 0.039] |
| 1 | L00.H04, L20.H04, L23.H11 | 0.037 | 0.036 [0.031, 0.038] | 0.034 [0.031, 0.037] | 0.035 [0.032, 0.040] |

| frame | text | T rec | N-ALL median / 95th / max | T > N-ALL | N-CUE median / 95th / max | T > N-CUE | N-BEST |
|---|---|---|---|---|---|---|---|
| coordinated-adjective-103-186 | Lloyd and Roland assembled {cue} robust | 0.893 | -0.000 / 0.002 / 0.018 | 100/100 | 0.002 / 0.044 / 0.046 | 50/50 | 0.110 |
| coordinated-adjective-103-187 | Duncan and Byron shipped {cue} genuine | 0.842 | 0.000 / 0.005 / 0.032 | 100/100 | 0.003 / 0.033 / 0.037 | 50/50 | 0.111 |
| coordinated-adjective-104-190 | Barnaby and Cornelia unpacked {cue} expensive | 0.834 | -0.000 / 0.003 / 0.029 | 100/100 | 0.001 / 0.051 / 0.054 | 50/50 | 0.127 |
| coordinated-adjective-104-191 | Desmond and Eloise sealed {cue} unused | 0.917 | -0.000 / 0.001 / 0.023 | 100/100 | 0.001 / 0.038 / 0.041 | 50/50 | 0.102 |
| coordinated-adjective-104-192 | Ferdinand and Henrietta stacked {cue} damaged | 0.906 | 0.000 / 0.004 / 0.017 | 100/100 | 0.002 / 0.048 / 0.050 | 50/50 | 0.095 |
| coordinated-adjective-104-193 | Horace and Jeremiah polished {cue} imported | 0.895 | -0.000 / 0.001 / 0.039 | 100/100 | 0.001 / 0.048 / 0.048 | 50/50 | 0.141 |
| coordinated-adjective-104-194 | Katrina and Marianne folded {cue} woven | 0.890 | -0.000 / 0.002 / 0.038 | 100/100 | 0.000 / 0.045 / 0.048 | 50/50 | 0.137 |
| coordinated-adjective-104-195 | Leopold and Nathaniel brewed {cue} homemade | 0.819 | 0.000 / 0.006 / 0.030 | 100/100 | 0.002 / 0.040 / 0.043 | 50/50 | 0.140 |
| coordinated-adjective-104-196 | Winston and Sebastian rewired {cue} electric | 0.846 | -0.000 / 0.004 / 0.048 | 100/100 | 0.001 / 0.057 / 0.059 | 50/50 | 0.134 |
| coordinated-adjective-104-198 | Cassius and Valentina mended {cue} ripped | 0.790 | -0.000 / 0.003 / 0.039 | 100/100 | 0.000 / 0.046 / 0.049 | 50/50 | 0.140 |
| coordinated-adjective-104-199 | Felicity and Gilbert recycled {cue} discarded | 0.829 | -0.000 / 0.004 / 0.033 | 100/100 | 0.002 / 0.047 / 0.047 | 50/50 | 0.124 |
| coordinated-adjective-104-200 | Juliet and Kenneth sanded {cue} unfinished | 0.865 | -0.000 / 0.002 / 0.031 | 100/100 | 0.000 / 0.037 / 0.040 | 50/50 | 0.117 |
| coordinated-adjective-104-202 | Nicola and Oswald untangled {cue} tangled | 0.797 | -0.000 / 0.005 / 0.039 | 100/100 | 0.000 / 0.037 / 0.040 | 50/50 | 0.127 |
| coordinated-adjective-104-204 | Solomon and Veronica emptied {cue} filled | 0.892 | -0.001 / 0.006 / 0.047 | 100/100 | 0.001 / 0.055 / 0.076 | 50/50 | 0.151 |
| coordinated-adjective-104-205 | Yvette and Augustus baked {cue} layered | 0.829 | -0.000 / 0.004 / 0.037 | 100/100 | -0.000 / 0.051 / 0.056 | 50/50 | 0.151 |
| coordinated-adjective-104-206 | Clarence and Edmund welded {cue} reinforced | 0.841 | 0.000 / 0.002 / 0.063 | 100/100 | 0.001 / 0.072 / 0.072 | 50/50 | 0.180 |
| coordinated-adjective-104-207 | Gregory and Isaiah glued {cue} flawed | 0.851 | 0.000 / 0.002 / 0.028 | 100/100 | 0.001 / 0.037 / 0.039 | 50/50 | 0.112 |
| coordinated-adjective-104-208 | Josephine and Lawrence varnished {cue} painted | 0.923 | -0.000 / 0.003 / 0.040 | 100/100 | -0.000 / 0.043 / 0.054 | 50/50 | 0.135 |
| coordinated-adjective-104-210 | Penelope and Raymond swallowed {cue} coated | 0.866 | -0.000 / 0.002 / 0.039 | 100/100 | 0.000 / 0.041 / 0.042 | 50/50 | 0.128 |
| coordinated-adjective-104-211 | Cyrus and Wendell ironed {cue} colorful | 0.764 | 0.000 / 0.003 / 0.032 | 100/100 | 0.002 / 0.045 / 0.048 | 50/50 | 0.124 |
| coordinated-adjective-104-212 | Franklin and Abraham stapled {cue} dotted | 0.853 | -0.000 / 0.004 / 0.040 | 100/100 | 0.002 / 0.053 / 0.055 | 50/50 | 0.161 |
| coordinated-adjective-104-213 | Harrison and Bridget laced {cue} durable | 0.853 | 0.000 / 0.006 / 0.030 | 100/100 | 0.002 / 0.051 / 0.052 | 50/50 | 0.136 |
| coordinated-adjective-104-214 | Imogen and Dominic boiled {cue} fibrous | 0.829 | -0.000 / 0.005 / 0.038 | 100/100 | 0.002 / 0.053 / 0.054 | 50/50 | 0.152 |
| coordinated-adjective-104-215 | Jonathan and Geraldine coiled {cue} flexible | 0.870 | -0.000 / 0.003 / 0.032 | 100/100 | 0.001 / 0.040 / 0.043 | 50/50 | 0.115 |
| coordinated-adjective-104-216 | Leonora and Kathleen chiseled {cue} hardened | 0.888 | -0.000 / 0.002 / 0.031 | 100/100 | -0.000 / 0.040 / 0.043 | 50/50 | 0.129 |
| coordinated-adjective-104-217 | Montgomery and Nicholas parked {cue} loaded | 0.907 | -0.000 / 0.004 / 0.051 | 100/100 | 0.002 / 0.050 / 0.053 | 50/50 | 0.119 |
| coordinated-adjective-104-218 | Patricia and Benedict laundered {cue} luxurious | 0.873 | -0.000 / 0.002 / 0.028 | 100/100 | 0.001 / 0.054 / 0.055 | 50/50 | 0.150 |
| coordinated-adjective-104-220 | Victoria and Kimberly delivered {cue} polished | 0.874 | 0.000 / 0.004 / 0.021 | 100/100 | 0.001 / 0.037 / 0.040 | 50/50 | 0.119 |
| coordinated-adjective-104-221 | Agatha and Natalie tumbled {cue} porous | 0.818 | -0.000 / 0.002 / 0.032 | 100/100 | 0.001 / 0.043 / 0.044 | 50/50 | 0.135 |
| coordinated-adjective-104-222 | Charlotte and Philippa cataloged {cue} pristine | 0.922 | -0.000 / 0.002 / 0.036 | 100/100 | 0.001 / 0.042 / 0.043 | 50/50 | 0.132 |
| coordinated-adjective-104-223 | Douglas and Stephanie bottled {cue} refined | 0.750 | -0.001 / 0.005 / 0.055 | 100/100 | -0.000 / 0.069 / 0.073 | 50/50 | 0.243 |
| coordinated-adjective-104-224 | Eleanor and Beverly installed {cue} seamless | 0.865 | 0.000 / 0.003 / 0.042 | 100/100 | 0.001 / 0.053 / 0.054 | 50/50 | 0.138 |
| coordinated-adjective-104-225 | Georgina and Mildred melted {cue} shredded | 0.842 | -0.000 / 0.004 / 0.043 | 100/100 | 0.000 / 0.056 / 0.060 | 50/50 | 0.154 |
| coordinated-adjective-104-226 | Isabella and Pamela dammed {cue} swollen | 0.862 | -0.000 / 0.002 / 0.032 | 100/100 | 0.001 / 0.047 / 0.049 | 50/50 | 0.124 |
| coordinated-adjective-104-227 | Jeffrey and Sylvia knotted {cue} synthetic | 0.886 | -0.000 / 0.002 / 0.036 | 100/100 | 0.001 / 0.056 / 0.058 | 50/50 | 0.138 |
| coordinated-adjective-104-229 | Ralph and Norma repotted {cue} trimmed | 0.854 | -0.000 / 0.003 / 0.043 | 100/100 | 0.000 / 0.051 / 0.056 | 50/50 | 0.158 |

## p160: T = ['L03.H01', 'L07.H07', 'L11.H00']

- Precondition 36/36; answer {'carries': 'CARRIES', 'label': 'T160_READ_SET_SPECIFIC', 'members': {'L03.H01': 'NEEDED', 'L07.H07': 'NEEDED', 'L11.H00': 'NEEDED'}, 'nulls': {'BEATS_BEST_OTHER_HEADS': 'BEATS', 'BEATS_CUE_ATTENDING_HEADS': 'BEATS', 'BEATS_RANDOM_HEADS': 'BEATS'}, 'selection': {'B-DLA': 'COINCIDES', 'B-TOP': 'COINCIDES'}}.

- CARRIES: `CARRIES`; median rec 0.854, ins 0.953, blk 0.779; frames ≥ 0.5: 36/36.
- specificity: wins/p/median difference {'BEATS_RANDOM_HEADS': (36, '1/68719476736', '0.840'), 'BEATS_CUE_ATTENDING_HEADS': (36, '1/68719476736', '0.791'), 'BEATS_BEST_OTHER_HEADS': (36, '1/68719476736', '0.751')}; Holm {'BEATS_BEST_OTHER_HEADS': True, 'BEATS_CUE_ATTENDING_HEADS': True, 'BEATS_RANDOM_HEADS': True}.
- members: wins/p/median difference {'L03.H01': (36, '1/68719476736', '0.410'), 'L07.H07': (36, '1/68719476736', '0.349'), 'L11.H00': (33, '7807/68719476736', '0.133')}; Holm {'L03.H01': True, 'L07.H07': True, 'L11.H00': True}.
- selection: wins/p/median difference {}; Holm {}.
- members, margin-0 counts (frames with rec(T) − rec(T − {h}) > 0, weak frames lose; no force): {'L03.H01': 36, 'L07.H07': 36, 'L11.H00': 36}.
- N-ALL per-frame value (non-weak frames): median 0.014, max 0.031.
- N-CUE per-frame value (non-weak frames): median 0.063, max 0.096.
- N-BEST per-frame value (non-weak frames): median 0.095, max 0.158.

| set | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| T | L03.H01, L07.H07, L11.H00 | 0.689 | 0.854 [0.832, 0.871] | 0.953 [0.931, 0.970] | 0.779 [0.704, 0.812] |
| N-BEST-SINGLETON | L09.H03, L10.H09, L11.H07 | 0.098 | 0.095 [0.084, 0.112] | 0.136 [0.122, 0.161] | 0.048 [0.042, 0.055] |
| N-BEST-DLA | L09.H03, L10.H09, L11.H07 | 0.098 | 0.095 [0.084, 0.112] | 0.136 [0.122, 0.161] | 0.048 [0.042, 0.055] |
| MEMBER-L03.H01 | L07.H07, L11.H00 | 0.351 | 0.447 [0.412, 0.458] | 0.616 [0.564, 0.655] | 0.269 [0.231, 0.293] |
| MEMBER-L07.H07 | L03.H01, L11.H00 | 0.485 | 0.501 [0.469, 0.539] | 0.679 [0.633, 0.728] | 0.308 [0.263, 0.344] |
| MEMBER-L11.H00 | L03.H01, L07.H07 | 0.543 | 0.717 [0.695, 0.745] | 0.832 [0.805, 0.856] | 0.629 [0.549, 0.660] |
| B-DLA | L03.H01, L07.H07, L11.H00 | 0.689 | 0.854 [0.832, 0.871] | 0.953 [0.931, 0.970] | 0.779 [0.704, 0.812] |
| B-TOP | L03.H01, L07.H07, L11.H00 | 0.689 | 0.854 [0.832, 0.871] | 0.953 [0.931, 0.970] | 0.779 [0.704, 0.812] |
| ALL-LAYERS | L03.H00, L03.H01, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H07, L07.H08, L07.H09, L07.H10, L07.H11, L11.H00, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11 | 0.709 | 0.901 [0.884, 0.916] | 0.965 [0.958, 0.981] | 0.845 [0.816, 0.863] |
| B-ATTN | L11.H00, L11.H05, L11.H10 | 0.148 | 0.140 [0.135, 0.148] | 0.142 [0.136, 0.148] | 0.141 [0.134, 0.150] |
| DLA-TOP1 | L11.H00 | 0.146 | 0.139 [0.134, 0.146] | 0.139 [0.135, 0.145] | 0.140 [0.132, 0.147] |
| DLA-TOP2 | L03.H01, L11.H00 | 0.485 | 0.501 [0.469, 0.539] | 0.679 [0.633, 0.728] | 0.308 [0.263, 0.344] |
| DLA-TOP3 | L03.H01, L07.H07, L11.H00 | 0.689 | 0.854 [0.832, 0.871] | 0.953 [0.931, 0.970] | 0.779 [0.704, 0.812] |
| DLA-TOP4 | L03.H01, L07.H07, L10.H09, L11.H00 | 0.760 | 0.920 [0.887, 0.931] | 0.975 [0.965, 0.997] | 0.853 [0.786, 0.890] |
| DLA-TOP5 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00 | 0.777 | 0.952 [0.938, 0.964] | 0.984 [0.968, 0.997] | 0.922 [0.879, 0.941] |
| DLA-TOP6 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00, L11.H07 | 0.788 | 0.961 [0.945, 0.972] | 0.993 [0.986, 1.004] | 0.924 [0.896, 0.947] |
| GREEDY+1 | L03.H01, L07.H07, L10.H09, L11.H00 | 0.760 | 0.920 [0.887, 0.931] | 0.975 [0.965, 0.997] | 0.853 [0.786, 0.890] |
| SINGLETON-TOP1 | L03.H01 | 0.339 | 0.341 [0.320, 0.410] | 0.521 [0.497, 0.596] | 0.145 [0.115, 0.182] |
| SINGLETON-TOP2 | L03.H01, L07.H07 | 0.543 | 0.717 [0.695, 0.745] | 0.832 [0.805, 0.856] | 0.629 [0.549, 0.660] |
| SINGLETON-TOP3 | L03.H01, L07.H07, L11.H00 | 0.689 | 0.854 [0.832, 0.871] | 0.953 [0.931, 0.970] | 0.779 [0.704, 0.812] |
| SINGLETON-TOP4 | L03.H01, L07.H07, L10.H09, L11.H00 | 0.760 | 0.920 [0.887, 0.931] | 0.975 [0.965, 0.997] | 0.853 [0.786, 0.890] |
| SINGLETON-TOP5 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00 | 0.777 | 0.952 [0.938, 0.964] | 0.984 [0.968, 0.997] | 0.922 [0.879, 0.941] |
| SINGLETON-TOP6 | L03.H01, L07.H07, L09.H03, L10.H09, L11.H00, L11.H07 | 0.788 | 0.961 [0.945, 0.972] | 0.993 [0.986, 1.004] | 0.924 [0.896, 0.947] |
| U-CUE | L00.H00, L00.H01, L00.H04, L00.H05, L00.H06, L00.H08, L00.H10, L00.H11, L01.H00, L01.H01, L01.H02, L01.H06, L01.H07, L01.H09, L01.H10, L01.H11, L02.H00, L02.H01, L02.H04, L02.H07, L02.H08, L02.H09, L02.H10, L04.H04, L04.H05, L04.H09, L05.H03, L05.H08, L06.H00, L08.H03, L09.H03, L10.H01, L10.H09 | 0.111 | 0.107 [0.100, 0.117] | 0.165 [0.157, 0.173] | 0.042 [0.019, 0.058] |
| U-OUT | L00.H00, L00.H01, L00.H02, L00.H03, L00.H04, L00.H05, L00.H06, L00.H07, L00.H08, L00.H09, L00.H10, L00.H11, L01.H00, L01.H01, L01.H02, L01.H03, L01.H04, L01.H05, L01.H06, L01.H07, L01.H08, L01.H09, L01.H10, L01.H11, L02.H00, L02.H01, L02.H02, L02.H03, L02.H04, L02.H05, L02.H06, L02.H07, L02.H08, L02.H09, L02.H10, L02.H11, L03.H00, L03.H02, L03.H03, L03.H04, L03.H05, L03.H06, L03.H07, L03.H08, L03.H09, L03.H10, L03.H11, L04.H00, L04.H01, L04.H02, L04.H03, L04.H04, L04.H05, L04.H06, L04.H07, L04.H08, L04.H09, L04.H10, L04.H11, L05.H00, L05.H01, L05.H02, L05.H03, L05.H04, L05.H05, L05.H06, L05.H07, L05.H08, L05.H09, L05.H10, L05.H11, L06.H00, L06.H01, L06.H02, L06.H03, L06.H04, L06.H05, L06.H06, L06.H07, L06.H08, L06.H09, L06.H10, L06.H11, L07.H00, L07.H01, L07.H02, L07.H03, L07.H04, L07.H05, L07.H06, L07.H08, L07.H09, L07.H10, L07.H11, L08.H00, L08.H01, L08.H02, L08.H03, L08.H04, L08.H05, L08.H06, L08.H07, L08.H08, L08.H09, L08.H10, L08.H11, L09.H00, L09.H01, L09.H02, L09.H03, L09.H04, L09.H05, L09.H06, L09.H07, L09.H08, L09.H09, L09.H10, L09.H11, L10.H00, L10.H01, L10.H02, L10.H03, L10.H04, L10.H05, L10.H06, L10.H07, L10.H08, L10.H09, L10.H10, L10.H11, L11.H01, L11.H02, L11.H03, L11.H04, L11.H05, L11.H06, L11.H07, L11.H08, L11.H09, L11.H10, L11.H11 | 0.133 | 0.171 [0.154, 0.185] | 0.275 [0.232, 0.317] | 0.066 [0.030, 0.082] |

N-ALL: the five distinct sets with the largest measured median rec (100 distinct of 100 draws):

| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| 1 | L02.H03, L03.H08, L10.H09 | 0.069 | 0.060 [0.049, 0.066] | 0.082 [0.062, 0.092] | 0.039 [0.034, 0.042] |
| 1 | L05.H06, L08.H04, L09.H03 | 0.017 | 0.024 [0.015, 0.036] | 0.045 [0.039, 0.062] | -0.003 [-0.004, 0.001] |
| 1 | L05.H04, L06.H08, L09.H03 | 0.018 | 0.024 [0.015, 0.035] | 0.044 [0.036, 0.063] | -0.003 [-0.005, -0.000] |
| 1 | L03.H00, L07.H01, L09.H03 | 0.014 | 0.017 [0.007, 0.025] | 0.036 [0.020, 0.051] | -0.005 [-0.010, 0.001] |
| 1 | L07.H03, L07.H05, L10.H07 | 0.008 | 0.013 [0.009, 0.020] | 0.026 [0.020, 0.041] | -0.001 [-0.004, 0.001] |

N-CUE: the five distinct sets with the largest measured median rec (50 distinct of 50 draws):

| draws | heads | proxy | median rec [95 % CI] | median ins [95 % CI] | median blk [95 % CI] |
|---|---|---|---|---|---|
| 1 | L00.H08, L09.H03, L10.H09 | 0.088 | 0.076 [0.071, 0.084] | 0.118 [0.106, 0.129] | 0.037 [0.026, 0.048] |
| 1 | L04.H09, L06.H00, L10.H09 | 0.073 | 0.066 [0.057, 0.075] | 0.094 [0.084, 0.111] | 0.036 [0.030, 0.040] |
| 1 | L01.H01, L01.H02, L10.H09 | 0.074 | 0.062 [0.053, 0.066] | 0.082 [0.066, 0.089] | 0.039 [0.031, 0.044] |
| 1 | L01.H09, L02.H01, L10.H09 | 0.071 | 0.060 [0.050, 0.066] | 0.080 [0.066, 0.096] | 0.036 [0.032, 0.041] |
| 1 | L00.H08, L02.H01, L10.H09 | 0.072 | 0.055 [0.045, 0.062] | 0.072 [0.055, 0.088] | 0.034 [0.032, 0.040] |

| frame | text | T rec | N-ALL median / 95th / max | T > N-ALL | N-CUE median / 95th / max | T > N-CUE | N-BEST |
|---|---|---|---|---|---|---|---|
| coordinated-adjective-103-186 | Lloyd and Roland assembled {cue} robust | 0.865 | 0.000 / 0.011 / 0.061 | 100/100 | 0.004 / 0.063 / 0.070 | 50/50 | 0.085 |
| coordinated-adjective-103-187 | Duncan and Byron shipped {cue} genuine | 0.832 | 0.000 / 0.013 / 0.062 | 100/100 | 0.001 / 0.066 / 0.080 | 50/50 | 0.095 |
| coordinated-adjective-104-190 | Barnaby and Cornelia unpacked {cue} expensive | 0.801 | 0.001 / 0.021 / 0.062 | 100/100 | 0.006 / 0.071 / 0.107 | 50/50 | 0.104 |
| coordinated-adjective-104-191 | Desmond and Eloise sealed {cue} unused | 0.923 | -0.000 / 0.005 / 0.029 | 100/100 | 0.001 / 0.032 / 0.037 | 50/50 | 0.033 |
| coordinated-adjective-104-192 | Ferdinand and Henrietta stacked {cue} damaged | 0.816 | 0.000 / 0.015 / 0.049 | 100/100 | 0.003 / 0.062 / 0.081 | 50/50 | 0.082 |
| coordinated-adjective-104-193 | Horace and Jeremiah polished {cue} imported | 0.842 | -0.000 / 0.026 / 0.075 | 100/100 | -0.008 / 0.087 / 0.127 | 50/50 | 0.146 |
| coordinated-adjective-104-194 | Katrina and Marianne folded {cue} woven | 0.842 | -0.001 / 0.025 / 0.085 | 100/100 | -0.003 / 0.086 / 0.107 | 50/50 | 0.125 |
| coordinated-adjective-104-195 | Leopold and Nathaniel brewed {cue} homemade | 0.923 | 0.000 / 0.009 / 0.023 | 100/100 | 0.003 / 0.021 / 0.036 | 50/50 | 0.031 |
| coordinated-adjective-104-196 | Winston and Sebastian rewired {cue} electric | 0.807 | 0.001 / 0.031 / 0.041 | 100/100 | 0.007 / 0.048 / 0.072 | 50/50 | 0.102 |
| coordinated-adjective-104-198 | Cassius and Valentina mended {cue} ripped | 0.798 | 0.000 / 0.017 / 0.062 | 100/100 | 0.003 / 0.071 / 0.120 | 50/50 | 0.132 |
| coordinated-adjective-104-199 | Felicity and Gilbert recycled {cue} discarded | 0.822 | -0.001 / 0.012 / 0.038 | 100/100 | -0.001 / 0.045 / 0.057 | 50/50 | 0.064 |
| coordinated-adjective-104-200 | Juliet and Kenneth sanded {cue} unfinished | 0.887 | 0.001 / 0.013 / 0.028 | 100/100 | 0.006 / 0.035 / 0.048 | 50/50 | 0.053 |
| coordinated-adjective-104-202 | Nicola and Oswald untangled {cue} tangled | 0.871 | -0.000 / 0.020 / 0.063 | 100/100 | 0.001 / 0.064 / 0.074 | 50/50 | 0.123 |
| coordinated-adjective-104-204 | Solomon and Veronica emptied {cue} filled | 0.866 | -0.001 / 0.029 / 0.056 | 100/100 | 0.001 / 0.059 / 0.090 | 50/50 | 0.112 |
| coordinated-adjective-104-205 | Yvette and Augustus baked {cue} layered | 0.762 | 0.001 / 0.025 / 0.090 | 100/100 | 0.007 / 0.096 / 0.120 | 50/50 | 0.118 |
| coordinated-adjective-104-206 | Clarence and Edmund welded {cue} reinforced | 1.039 | -0.004 / 0.014 / 0.041 | 100/100 | -0.018 / 0.048 / 0.050 | 50/50 | 0.072 |
| coordinated-adjective-104-207 | Gregory and Isaiah glued {cue} flawed | 0.924 | 0.000 / 0.006 / 0.046 | 100/100 | 0.003 / 0.051 / 0.058 | 50/50 | 0.056 |
| coordinated-adjective-104-208 | Josephine and Lawrence varnished {cue} painted | 0.807 | -0.000 / 0.026 / 0.073 | 100/100 | 0.002 / 0.064 / 0.098 | 50/50 | 0.140 |
| coordinated-adjective-104-210 | Penelope and Raymond swallowed {cue} coated | 0.856 | -0.001 / 0.008 / 0.085 | 100/100 | -0.005 / 0.087 / 0.103 | 50/50 | 0.113 |
| coordinated-adjective-104-211 | Cyrus and Wendell ironed {cue} colorful | 0.902 | 0.000 / 0.007 / 0.033 | 100/100 | 0.006 / 0.031 / 0.049 | 50/50 | 0.028 |
| coordinated-adjective-104-212 | Franklin and Abraham stapled {cue} dotted | 0.851 | -0.000 / 0.022 / 0.076 | 100/100 | 0.006 / 0.074 / 0.141 | 50/50 | 0.136 |
| coordinated-adjective-104-213 | Harrison and Bridget laced {cue} durable | 0.908 | 0.000 / 0.011 / 0.058 | 100/100 | 0.001 / 0.058 / 0.083 | 50/50 | 0.092 |
| coordinated-adjective-104-214 | Imogen and Dominic boiled {cue} fibrous | 0.845 | 0.000 / 0.017 / 0.042 | 100/100 | 0.002 / 0.039 / 0.069 | 50/50 | 0.085 |
| coordinated-adjective-104-215 | Jonathan and Geraldine coiled {cue} flexible | 0.815 | -0.000 / 0.012 / 0.072 | 100/100 | 0.002 / 0.070 / 0.116 | 50/50 | 0.124 |
| coordinated-adjective-104-216 | Leonora and Kathleen chiseled {cue} hardened | 0.900 | -0.001 / 0.018 / 0.057 | 100/100 | 0.000 / 0.062 / 0.076 | 50/50 | 0.098 |
| coordinated-adjective-104-217 | Montgomery and Nicholas parked {cue} loaded | 0.851 | 0.000 / 0.009 / 0.064 | 100/100 | 0.002 / 0.065 / 0.076 | 50/50 | 0.077 |
| coordinated-adjective-104-218 | Patricia and Benedict laundered {cue} luxurious | 0.886 | 0.000 / 0.006 / 0.070 | 100/100 | 0.002 / 0.069 / 0.074 | 50/50 | 0.084 |
| coordinated-adjective-104-220 | Victoria and Kimberly delivered {cue} polished | 0.871 | 0.001 / 0.010 / 0.070 | 100/100 | 0.002 / 0.071 / 0.076 | 50/50 | 0.085 |
| coordinated-adjective-104-221 | Agatha and Natalie tumbled {cue} porous | 0.826 | 0.001 / 0.010 / 0.047 | 100/100 | 0.004 / 0.047 / 0.083 | 50/50 | 0.083 |
| coordinated-adjective-104-222 | Charlotte and Philippa cataloged {cue} pristine | 0.791 | 0.001 / 0.025 / 0.057 | 100/100 | 0.003 / 0.060 / 0.076 | 50/50 | 0.097 |
| coordinated-adjective-104-223 | Douglas and Stephanie bottled {cue} refined | 0.864 | 0.000 / 0.020 / 0.070 | 100/100 | 0.000 / 0.068 / 0.080 | 50/50 | 0.119 |
| coordinated-adjective-104-224 | Eleanor and Beverly installed {cue} seamless | 0.904 | -0.000 / 0.008 / 0.049 | 100/100 | 0.001 / 0.051 / 0.057 | 50/50 | 0.068 |
| coordinated-adjective-104-225 | Georgina and Mildred melted {cue} shredded | 0.819 | 0.001 / 0.025 / 0.090 | 100/100 | 0.003 / 0.082 / 0.101 | 50/50 | 0.134 |
| coordinated-adjective-104-226 | Isabella and Pamela dammed {cue} swollen | 0.887 | 0.000 / 0.013 / 0.026 | 100/100 | 0.003 / 0.031 / 0.039 | 50/50 | 0.060 |
| coordinated-adjective-104-227 | Jeffrey and Sylvia knotted {cue} synthetic | 0.862 | 0.000 / 0.013 / 0.043 | 100/100 | 0.001 / 0.046 / 0.082 | 50/50 | 0.095 |
| coordinated-adjective-104-229 | Ralph and Norma repotted {cue} trimmed | 0.769 | 0.000 / 0.023 / 0.081 | 100/100 | -0.000 / 0.083 / 0.138 | 50/50 | 0.158 |

No label says that a head outside T has no causal role, or that T is the model's algorithm. "Read" means previous-token attention to the cue: correlational, with no position test. Every review of this run is an AI review unless a human is named.
