# Experiment 104: preregistration (rendered from the lock)

Lock content sha256: `beddecf4b742649810ed7da16f4cb433977e8b132a30300e7be78acb47ca9ce0`; protocol commit `093a841697c207ca5200ccd716eae7264438d635`; design revision 4.

Scope: 104 v2; the reads MD-2 v1 locked in 103 (no new discovery); coordinated one/two noun-number agreement; one template; Pythia-70M/160M/410M-deduped; joint head-output patching at the target position; specificity of each read as a set against random, cue-attending and best-ranked other heads, each head's necessity within its read, and selection against DLA and singleton rankings; not the model's algorithm; no claim of composition between the heads

## p160

- T = ['L03.H01', 'L07.H07', 'L11.H00'].
- N-ALL: 100 sets from a pool of 141; N-CUE: 50 sets from a pool of 33.
- N-BEST: singleton ['L09.H03', 'L10.H09', 'L11.H07'], DLA ['L09.H03', 'L10.H09', 'L11.H07'].
- Members: {'L03.H01': ['L07.H07', 'L11.H00'], 'L07.H07': ['L03.H01', 'L11.H00'], 'L11.H00': ['L03.H01', 'L07.H07']}.
- Selection: {'B-DLA': ['L03.H01', 'L07.H07', 'L11.H00'], 'B-TOP': ['L03.H01', 'L07.H07', 'L11.H00']} (coincides {'B-DLA': True, 'B-TOP': True}).
- 164 distinct sets; manifest 11880 keys (sha256 `35454cdb7481862dbd934d464710fbbd7fdc7f00e27e5d82cf5d1eb957e7068f`).

## p410

- T = ['L07.H02', 'L07.H10', 'L17.H04'].
- N-ALL: 100 sets from a pool of 381; N-CUE: 50 sets from a pool of 97.
- N-BEST: singleton ['L21.H02', 'L22.H11', 'L23.H13'], DLA ['L22.H11', 'L23.H11', 'L23.H13'].
- Members: {'L07.H02': ['L07.H10', 'L17.H04'], 'L07.H10': ['L07.H02', 'L17.H04'], 'L17.H04': ['L07.H02', 'L07.H10']}.
- Selection: {'B-DLA': ['L07.H02', 'L17.H04', 'L23.H13'], 'B-TOP': ['L07.H02', 'L17.H04', 'L22.H11']} (coincides {'B-DLA': False, 'B-TOP': False}).
- 171 distinct sets; manifest 12384 keys (sha256 `ff6a489c6e14951a6866ddbbd9db32ed28cc7cc42095fb22bd0ea9de5b8c424e`).

## p70

- T = ['L03.H04'].
- N-ALL: 47 sets from a pool of 47; N-CUE: 18 sets from a pool of 18.
- N-BEST: singleton ['L05.H07'], DLA ['L05.H07'].
- Members: {}.
- Selection: {'B-DLA': ['L03.H04'], 'B-TOP': ['L03.H04']} (coincides {'B-DLA': True, 'B-TOP': True}).
- 60 distinct sets; manifest 4392 keys (sha256 `089a033955c9ec54d78c3afac9ca0ff814494473f22ff266f7975666d69dcb40`).

Statistics: design revision 4 §5–§6, bound by the lock's digest.
