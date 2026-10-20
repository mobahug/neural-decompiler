# Experiment 105: preregistration (rendered from the lock)

Lock content sha256: `0fd82f5dbc5dcf2fd2666f42e2baefa1eb0e55bb22d73a0e57297ef85f3e1123`; protocol commit `1a9a11a779d04764244f346525dd74378657dce9`; design revision 6.

Scope: 105 v1; MD-2 v1 (frozen) blind on Pythia-410M-deduped over a second sentence frame (a prepositional object); 103's reads (T410, T160, T70) across frames; the cue directly before the adjective (held fixed by the frozen code); coordinated one/two noun-number agreement; joint head-output patching at the target position; invariance of the localization to the sentence frame, not a general number read; not the model's algorithm; no claim of composition between the heads

## p410

- T₂ = ['L07.H02', 'L07.H10', 'L07.H13', 'L17.H04'] (MD-2 found a read on D₂).
- T₄₁₀'s arms (tables: D2): N-BEST singleton ['L22.H11', 'L23.H11', 'L23.H13'], DLA ['L22.H11', 'L23.H11', 'L23.H13']; members {'L07.H02': ['L07.H10', 'L17.H04'], 'L07.H10': ['L07.H02', 'L17.H04'], 'L17.H04': ['L07.H02', 'L07.H10']}.
- T₂'s plan: N-ALL 100 sets (pool 380), N-CUE 50 sets (pool 89); N-BEST singleton ['L13.H12', 'L22.H11', 'L23.H11', 'L23.H13'], DLA ['L13.H12', 'L22.H11', 'L23.H11', 'L23.H13']; members {'L07.H02': ['L07.H10', 'L07.H13', 'L17.H04'], 'L07.H10': ['L07.H02', 'L07.H13', 'L17.H04'], 'L07.H13': ['L07.H02', 'L07.H10', 'L17.H04'], 'L17.H04': ['L07.H02', 'L07.H10', 'L07.H13']}; selection {'B-DLA': ['L07.H02', 'L07.H10', 'L17.H04', 'L22.H11'], 'B-TOP': ['L07.H02', 'L17.H04', 'L22.H11', 'L23.H13']} (coincides {'B-DLA': False, 'B-TOP': False}); T2_VS_T410 {'coincides': False}.
- 174 distinct sets; manifest 12600 keys (sha256 `5bc198cc9017ea33b193e179364803022763a62b1201a95e7d587e360b129441`).

## p70

- 104's plan, verbatim: T = ['L03.H04']; 60 distinct sets; manifest 4392 keys (sha256 `17bc9ec86c9fc82a992ca92eb82d9b8169a23f0ea2c5c9684f6306c0d8eeb1fb`).

## p160

- 104's plan, verbatim: T = ['L03.H01', 'L07.H07', 'L11.H00']; 164 distinct sets; manifest 11880 keys (sha256 `6b3a416c0111f3b6fb7273059ad030ba1cf72560411daea84efa55c4991d367e`).

Statistics and outcomes: design revision 6 §7–§8, bound by the lock's digest and the protocol commit.
