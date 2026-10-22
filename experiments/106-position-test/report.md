# Experiment 106: report

Scope: 106 v1; coordinated one/two noun-number agreement on Pythia-70M/160M/410M-deduped; 103's frozen reads (T70, T160, T410); the cue directly before the adjective (distance 1) against one inserted word, " very" (distance 2); joint head-output patching at the target, whole and split by source position (the cue, the inserted word, the target, the prefix; joint and value only); where the read heads take the cue's information from at distance 2, not the model's algorithm; no claim beyond the inserted word, the template and the three models

## Labels (design §6; C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory))

| model | label | qualifier | whole read at d2 | d1 control | predicted from E₆ | met | C₆'s check |
|---|---|---|---|---|---|---|---|
| p160 | `CUE_READ` | content | CARRIES_AT_DISTANCE | CARRIES | CUE_READ (content) | True | C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory) |
| p410 | `CUE_READ` | content | CARRIES_AT_DISTANCE | CARRIES | CUE_READ (content) | True | C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory) |
| p70 | `CUE_READ` | content | CARRIES_AT_DISTANCE | CARRIES | CUE_READ (content) | True | C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory) |

Holm over the sign tests: {'holm': {'p160:CUE_OVER_MID': True, 'p160:MID_OVER_CUE': False, 'p410:CUE_OVER_MID': True, 'p410:MID_OVER_CUE': False, 'p70:CUE_OVER_MID': True, 'p70:MID_OVER_CUE': False}, 'p': {'p160:CUE_OVER_MID': '1/68719476736', 'p160:MID_OVER_CUE': '1', 'p410:CUE_OVER_MID': '1/68719476736', 'p410:MID_OVER_CUE': '1', 'p70:CUE_OVER_MID': '1/68719476736', 'p70:MID_OVER_CUE': '1'}}.

## p160

- Precondition: {'d1': 36, 'd2': 36, 'threshold': 30, 'd1_met': True, 'd2_met': True}.
- d1 carries: {'label': 'CARRIES', 'median_rec': 0.8705334789620931, 'median_ins': 0.9524657636280985, 'median_blk': 0.7898277601956009, 'count': 36, 'n': 36}.
- d2 carries: {'label': 'CARRIES', 'median_rec': 0.7846405398180514, 'median_ins': 0.9226969100834925, 'median_blk': 0.6534639833964823, 'count': 36, 'n': 36}.
- Source: {'label': 'CUE_READ', 'via': None, 'threshold': 27, 'n': 36, 'median_cue': 0.729522900323018, 'median_mid': 0.0057563805023670145, 'nonweak_medians': {'cue': 0.729522900323018, 'mid': 0.0057563805023670145, 'self': 0.006464319152463843, 'prefix': -7.203040948924877e-05, 'whole': 0.7846405398180514}, 'cue_over_mid': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.7244008739095109}, 'mid_over_cue': {'wins': 0, 'n': 36, 'p': '1', 'median_difference': -0.7244008739095109}}.
- Cue qualifier: {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.7754587648674919, 'median_share_cue_minus_share_offset2': 0.4550346839781322, 'median_cue_minus_offset2_raw': 0.7755594567108801, 'median_leftover_d1': 0.1205930809179942, 'median_leftover_d2': 0.9547762817968533}.
- Relay qualifier: {'qualifier': 'value', 'nonweak_median_mid_value': 0.008074126624461608, 'nonweak_median_mid': 0.0057563805023670145, 'median_mid_minus_cue_attention': -0.7754587648674919, 'mid_over_cue': False}.
- Each head's cue qualifier (descriptive): {'L03.H01': {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.7509366907179356, 'median_share_cue_minus_share_offset2': 0.540789489387553, 'median_cue_minus_offset2_raw': 0.7906062086112797, 'median_leftover_d1': 0.08762341737747192, 'median_leftover_d2': 0.9265819117426872}, 'L07.H07': {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.6318127647973597, 'median_share_cue_minus_share_offset2': 0.2511075743993515, 'median_cue_minus_offset2_raw': 0.5695380074903369, 'median_leftover_d1': 0.202996164560318, 'median_leftover_d2': 0.9377003232948482}, 'L11.H00': {'qualifier': 'undefined', 'n': 36, 'median_cue_minus_mid': 0.9721957765387117, 'median_share_cue_minus_share_offset2': 0.7327731033217928, 'median_cue_minus_offset2_raw': 0.9746654511052526, 'median_leftover_d1': 0.0033196955919265747, 'median_leftover_d2': 0.9998176671324188}}.
- Paired d2 − d1: {'T-whole': {'n': 36, 'median': -0.07520642685691264, 'interval': [-0.09344786504616664, -0.06390916956348835]}, 'T-cue': {'n': 36, 'median': -0.11148140571488402, 'interval': [-0.14508400602794003, -0.09090604138793873]}}.

| distance | arm | median rec [95 % CI] | median ins | median blk |
|---|---|---|---|---|
| d1 | T-whole | 0.871 [0.851, 0.890] | 0.952 | 0.790 |
| d1 | T-cue | 0.842 [0.830, 0.864] | 0.950 | 0.749 |
| d2 | T-whole | 0.785 [0.770, 0.806] | 0.923 | 0.653 |
| d2 | T-cue | 0.730 [0.698, 0.749] | 0.883 | 0.586 |
| d2 | T-mid | 0.006 [0.003, 0.007] | 0.009 | 0.001 |
| d2 | T-self | 0.006 [0.005, 0.010] | 0.012 | 0.001 |
| d2 | T-prefix | -0.000 [-0.000, 0.000] | -0.000 | 0.000 |
| d2 | T-cueV | 0.733 [0.692, 0.745] | 0.870 | 0.580 |
| d2 | T-midV | 0.008 [0.004, 0.012] | 0.015 | 0.000 |
| d2 | L03.H01-whole | 0.315 [0.296, 0.356] | 0.507 | 0.130 |
| d2 | L03.H01-cue | 0.316 [0.298, 0.362] | 0.511 | 0.133 |
| d2 | L03.H01-mid | -0.000 [-0.000, -0.000] | -0.000 | 0.000 |
| d2 | L07.H07-whole | 0.211 [0.186, 0.246] | 0.336 | 0.088 |
| d2 | L07.H07-cue | 0.150 [0.134, 0.173] | 0.246 | 0.048 |
| d2 | L07.H07-mid | 0.005 [0.003, 0.006] | 0.009 | 0.000 |
| d2 | L11.H00-whole | 0.121 [0.117, 0.128] | 0.121 | 0.121 |
| d2 | L11.H00-cue | 0.118 [0.112, 0.123] | 0.118 | 0.118 |
| d2 | L11.H00-mid | 0.000 [0.000, 0.000] | 0.000 | 0.000 |

- Attention at d1 (to the cue; to the offset-2 position): {'cue': {'L03.H01': 0.9123765826225281, 'L07.H07': 0.797003835439682, 'L11.H00': 0.9966803044080734, 'T': 0.8794069190820057}, 'offset2': {'L03.H01': 0.03388277906924486, 'L07.H07': 0.10426115244626999, 'L11.H00': 0.00021294583314102056, 'T': 0.04638161739512725}}.
- Attention at d2 (to the cue; to the inserted word): {'cue': {'L03.H01': 0.8283534646034241, 'L07.H07': 0.6963305622339249, 'L11.H00': 0.9758665859699249, 'T': 0.8257220536470413}, 'mid': {'L03.H01': 0.07341808825731277, 'L07.H07': 0.062299676705151796, 'L11.H00': 0.00018233286758118084, 'T': 0.045223718203146746}}.

## p410

- Precondition: {'d1': 36, 'd2': 36, 'threshold': 30, 'd1_met': True, 'd2_met': True}.
- d1 carries: {'label': 'CARRIES', 'median_rec': 0.847169232000637, 'median_ins': 0.9629870139295631, 'median_blk': 0.7800262849995403, 'count': 36, 'n': 36}.
- d2 carries: {'label': 'CARRIES', 'median_rec': 0.7860877057179056, 'median_ins': 0.9757621320247946, 'median_blk': 0.5995224644530057, 'count': 36, 'n': 36}.
- Source: {'label': 'CUE_READ', 'via': None, 'threshold': 27, 'n': 36, 'median_cue': 0.5723124370865323, 'median_mid': 0.00532413631959483, 'nonweak_medians': {'cue': 0.5723124370865323, 'mid': 0.00532413631959483, 'self': 0.10011997043462309, 'prefix': -1.6673722736476604e-05, 'whole': 0.7860877057179056}, 'cue_over_mid': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.5642334799482163}, 'mid_over_cue': {'wins': 0, 'n': 36, 'p': '1', 'median_difference': -0.5642334799482163}}.
- Cue qualifier: {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.3775928527271996, 'median_share_cue_minus_share_offset2': 0.41932120079211627, 'median_cue_minus_offset2_raw': 0.45968624084101367, 'median_leftover_d1': 0.34590746959050495, 'median_leftover_d2': 0.8362206375071157}.
- Relay qualifier: {'qualifier': 'value', 'nonweak_median_mid_value': 0.005359610787426389, 'nonweak_median_mid': 0.00532413631959483, 'median_mid_minus_cue_attention': -0.3775928527271996, 'mid_over_cue': False}.
- Each head's cue qualifier (descriptive): {'L07.H02': {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.6829495523124933, 'median_share_cue_minus_share_offset2': 0.5233273028066167, 'median_cue_minus_offset2_raw': 0.6954135047271848, 'median_leftover_d1': 0.23455025255680084, 'median_leftover_d2': 0.9291404709219933}, 'L07.H10': {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.05760955810546875, 'median_share_cue_minus_share_offset2': 0.5818294218934563, 'median_cue_minus_offset2_raw': 0.39932802552357316, 'median_leftover_d1': 0.3205968737602234, 'median_leftover_d2': 0.6341202184557915}, 'L17.H04': {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.34640103951096535, 'median_share_cue_minus_share_offset2': 0.19088784728501496, 'median_cue_minus_offset2_raw': 0.3051942512392998, 'median_leftover_d1': 0.45545942336320877, 'median_leftover_d2': 0.9712498001754284}}.
- Paired d2 − d1: {'T-whole': {'n': 36, 'median': -0.07307043747198938, 'interval': [-0.08425756756706054, -0.06305908576144048]}, 'T-cue': {'n': 36, 'median': -0.16943964609228152, 'interval': [-0.18421729693114408, -0.14977086124129307]}}.

| distance | arm | median rec [95 % CI] | median ins | median blk |
|---|---|---|---|---|
| d1 | T-whole | 0.847 [0.842, 0.860] | 0.963 | 0.780 |
| d1 | T-cue | 0.731 [0.709, 0.770] | 0.913 | 0.586 |
| d2 | T-whole | 0.786 [0.763, 0.799] | 0.976 | 0.600 |
| d2 | T-cue | 0.572 [0.557, 0.595] | 0.864 | 0.299 |
| d2 | T-mid | 0.005 [0.005, 0.007] | 0.008 | 0.003 |
| d2 | T-self | 0.100 [0.085, 0.116] | 0.186 | 0.030 |
| d2 | T-prefix | -0.000 [-0.000, 0.000] | -0.000 | 0.000 |
| d2 | T-cueV | 0.563 [0.547, 0.576] | 0.899 | 0.255 |
| d2 | T-midV | 0.005 [0.005, 0.007] | 0.009 | 0.002 |
| d2 | L07.H02-whole | 0.344 [0.294, 0.388] | 0.648 | 0.036 |
| d2 | L07.H02-cue | 0.339 [0.285, 0.384] | 0.639 | 0.032 |
| d2 | L07.H02-mid | 0.000 [0.000, 0.001] | 0.001 | 0.000 |
| d2 | L07.H10-whole | 0.018 [0.013, 0.025] | 0.034 | 0.001 |
| d2 | L07.H10-cue | 0.014 [0.010, 0.020] | 0.027 | -0.001 |
| d2 | L07.H10-mid | 0.001 [0.001, 0.002] | 0.000 | 0.002 |
| d2 | L17.H04-whole | 0.417 [0.394, 0.443] | 0.599 | 0.219 |
| d2 | L17.H04-cue | 0.202 [0.170, 0.236] | 0.332 | 0.077 |
| d2 | L17.H04-mid | 0.004 [0.003, 0.005] | 0.006 | 0.002 |

- Attention at d1 (to the cue; to the offset-2 position): {'cue': {'L07.H02': 0.7654497474431992, 'L07.H10': 0.6794031262397766, 'L17.H04': 0.5445405766367912, 'T': 0.6540925304094951}, 'offset2': {'L07.H02': 0.071178138256073, 'L07.H10': 0.032063649501651525, 'L17.H04': 0.0855468176305294, 'T': 0.06743460257227223}}.
- Attention at d2 (to the cue; to the inserted word): {'cue': {'L07.H02': 0.76035937666893, 'L07.H10': 0.4310346767306328, 'L17.H04': 0.39685212820768356, 'T': 0.532149538397789}, 'mid': {'L07.H02': 0.07085952907800674, 'L07.H10': 0.3658797815442085, 'L17.H04': 0.02875019982457161, 'T': 0.16377936249288422}}.

## p70

- Precondition: {'d1': 36, 'd2': 36, 'threshold': 30, 'd1_met': True, 'd2_met': True}.
- d1 carries: {'label': 'CARRIES', 'median_rec': 0.8640627011015627, 'median_ins': 0.9047265553006172, 'median_blk': 0.819938989895445, 'count': 36, 'n': 36}.
- d2 carries: {'label': 'CARRIES', 'median_rec': 0.8481879531914249, 'median_ins': 0.9030835871163392, 'median_blk': 0.7922510361302424, 'count': 36, 'n': 36}.
- Source: {'label': 'CUE_READ', 'via': None, 'threshold': 27, 'n': 36, 'median_cue': 0.8093552202553354, 'median_mid': 0.016338076679717373, 'nonweak_medians': {'cue': 0.8093552202553354, 'mid': 0.016338076679717373, 'self': 0.005355290611503777, 'prefix': 0.0004141260282402581, 'whole': 0.8481879531914249}, 'cue_over_mid': {'wins': 36, 'n': 36, 'p': '1/68719476736', 'median_difference': 0.7927040704112394}, 'mid_over_cue': {'wins': 0, 'n': 36, 'p': '1', 'median_difference': -0.7927040704112394}}.
- Cue qualifier: {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.518644955009222, 'median_share_cue_minus_share_offset2': 0.3877163188713486, 'median_cue_minus_offset2_raw': 0.5442866832017899, 'median_leftover_d1': 0.3251293897628784, 'median_leftover_d2': 0.8602684959769249}.
- Relay qualifier: {'qualifier': 'value', 'nonweak_median_mid_value': 0.01716809108753037, 'nonweak_median_mid': 0.016338076679717373, 'median_mid_minus_cue_attention': -0.518644955009222, 'mid_over_cue': False}.
- Each head's cue qualifier (descriptive): {'L03.H04': {'qualifier': 'content', 'n': 36, 'median_cue_minus_mid': 0.518644955009222, 'median_share_cue_minus_share_offset2': 0.3877163188713486, 'median_cue_minus_offset2_raw': 0.5442866832017899, 'median_leftover_d1': 0.3251293897628784, 'median_leftover_d2': 0.8602684959769249}}.
- Paired d2 − d1: {'T-whole': {'n': 36, 'median': -0.009547741424932865, 'interval': [-0.025115116185265518, 0.0015125422027973956]}, 'T-cue': {'n': 36, 'median': -0.024648772881100955, 'interval': [-0.04086041438369886, -0.002792999100949267]}}.

| distance | arm | median rec [95 % CI] | median ins | median blk |
|---|---|---|---|---|
| d1 | T-whole | 0.864 [0.844, 0.885] | 0.905 | 0.820 |
| d1 | T-cue | 0.837 [0.813, 0.859] | 0.893 | 0.770 |
| d2 | T-whole | 0.848 [0.830, 0.860] | 0.903 | 0.792 |
| d2 | T-cue | 0.809 [0.796, 0.829] | 0.887 | 0.742 |
| d2 | T-mid | 0.016 [0.013, 0.024] | 0.027 | 0.005 |
| d2 | T-self | 0.005 [0.004, 0.006] | 0.005 | 0.005 |
| d2 | T-prefix | 0.000 [-0.000, 0.001] | 0.001 | 0.000 |
| d2 | T-cueV | 0.838 [0.815, 0.847] | 0.869 | 0.819 |
| d2 | T-midV | 0.017 [0.012, 0.022] | 0.031 | 0.003 |

- Attention at d1 (to the cue; to the offset-2 position): {'cue': {'L03.H04': 0.6748706102371216, 'T': 0.6748706102371216}, 'offset2': {'L03.H04': 0.11421262286603451, 'T': 0.11421262286603451}}.
- Attention at d2 (to the cue; to the inserted word): {'cue': {'L03.H04': 0.6584897488355637, 'T': 0.6584897488355637}, 'mid': {'L03.H04': 0.1397315040230751, 'T': 0.1397315040230751}}.

## E₆ (exploration, descriptive; its distance-2 sentences had the AI gradability check only)

- p160: predictions {'count_threshold': 15, 'distance_label': 'CARRIES_AT_DISTANCE', 'frames': 19, 'median_rec_T': 0.8037954446920546, 'median_rec_cue': 0.7429749390786717, 'median_rec_mid': 0.010335101138276404, 'precondition_threshold': 16, 'qualifier': 'content', 'source_label': 'CUE_READ'}; second-round heads ['L11.H10', 'L11.H05', 'L08.H03', 'L11.H11', 'L11.H03', 'L11.H08', 'L10.H01', 'L09.H03', 'L11.H09', 'L11.H06', 'L04.H04', 'L01.H07', 'L03.H08', 'L02.H04', 'L02.H08', 'L02.H00', 'L03.H04', 'L07.H10', 'L01.H11', 'L00.H01', 'L01.H02', 'L05.H08', 'L00.H05', 'L06.H04', 'L02.H09', 'L01.H00', 'L11.H07', 'L03.H02', 'L00.H04', 'L03.H06', 'L00.H00', 'L05.H03'].
- p410: predictions {'count_threshold': 15, 'distance_label': 'CARRIES_AT_DISTANCE', 'frames': 19, 'median_rec_T': 0.7763487597109485, 'median_rec_cue': 0.6179794019771472, 'median_rec_mid': 0.005366191621835881, 'precondition_threshold': 16, 'qualifier': 'content', 'source_label': 'CUE_READ'}; second-round heads ['L23.H13', 'L23.H05', 'L23.H10', 'L22.H02', 'L23.H12', 'L23.H11', 'L23.H06', 'L23.H15', 'L22.H08', 'L22.H07', 'L20.H04', 'L12.H02', 'L02.H07', 'L05.H14', 'L21.H07', 'L19.H03', 'L15.H06', 'L10.H01', 'L04.H09', 'L05.H01', 'L00.H10', 'L13.H12', 'L22.H11', 'L03.H09', 'L01.H07', 'L14.H04', 'L05.H04', 'L23.H14', 'L05.H11', 'L08.H01', 'L03.H06', 'L05.H13'].
- p70: predictions {'count_threshold': 15, 'distance_label': 'CARRIES_AT_DISTANCE', 'frames': 19, 'median_rec_T': 0.8537726389662852, 'median_rec_cue': 0.8388748884519727, 'median_rec_mid': 0.02125820691982172, 'precondition_threshold': 16, 'qualifier': 'content', 'source_label': 'CUE_READ'}; second-round heads ['L05.H07', 'L05.H04', 'L01.H05', 'L01.H03', 'L00.H06', 'L02.H01', 'L01.H00', 'L00.H01', 'L01.H01', 'L02.H03', 'L00.H04', 'L02.H02', 'L02.H00', 'L03.H07', 'L02.H04', 'L02.H05'].

Rendered by the runner with sha256 `f4591cc90929ce10c74bee37b87c4609372a384014690cb7dafedd5ff057fa08`; the lock binds `f4591cc90929ce10c74bee37b87c4609372a384014690cb7dafedd5ff057fa08` (the same runner).

No label says that a head outside a read has no causal role, or that a read is the model's algorithm. The source split assigns a head's output at the target to its key positions linearly; its parts' effects are measured downstream and need not sum to the whole. Every review of this run is an AI review unless a human is named; C₆'s linguistic check is stated with every label.
