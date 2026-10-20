# Paper II figures

Every plotted value comes from a committed record, read with `git show <commit>:<path>` by `figure_data.py`, which
writes `figure-data.json` with each record's path, commit and blob sha256 and each value set's key path.
`make_figures.py` draws the figures from that file alone. No value is computed beyond:
- selecting per-frame values from the records;
- joining C₂ and C₄ frames by the records' own pairing (`frames-105.json`'s `paired` numbers and
  `confirmation-104.json`'s numbers);
- the medians and counts printed on the figures, taken over the plotted per-frame values. They equal the records'
  medians: 0.850, 0.858 and 0.822; −0.051, +0.035 and +0.035; 26, 7 and 8 of 35; and F3's 0.86/0.82, 0.53/0.53,
  0.76/0.69 and 0.34/0.32 (C₄/C₂), equal to the `medians` blocks of 104's and 105's `confirm-result.json`.

To rebuild, from the repository root:

    .venv/bin/python research/paper-ii/figures/figure_data.py
    .venv/bin/python research/paper-ii/figures/make_figures.py

| figure | what it shows | records (path @ commit) |
|---|---|---|
| F1 `F1-read-across-sets` | 410M's blind read T₄₁₀ per frame on C₃ (103), C₄ (104) and C₂ (105), with one preregistered comparator per set: the forced same-layer control R (103; B-1L not shown) or the best-ranked disjoint heads N-BEST (104, 105; N-ALL and N-CUE not shown) | `experiments/103-multi-stage-read-discovery/confirm-result.json` @ `1a19d0c`; `experiments/104-read-specificity-controls/confirm-result.json` @ `ab10ec0`; `experiments/105-cross-template-read/confirm-result.json` @ `24b0b46`; the locks @ `d73568f` and `d67befe` for the set names |
| F2 `F2-consumption-profiles` | the cue-position consumption profile R_c(l) on the discovery frames: 410M on D (103) and on D₂ (105); 160M and 70M on D (103's MD-2 record) | `experiments/103-multi-stage-read-discovery/discovery-410m.json` @ `759d4ef`; `experiments/105-cross-template-read/discovery-105.json` @ `1a9a11a`; `experiments/103-multi-stage-read-discovery/md2-record.json` @ `c49984d` |
| F3 `F3-members` | 410M: T₄₁₀ and T₄₁₀ − {h} per frame on C₄ and C₂ | 104's and 105's `confirm-result.json` and locks, as for F1 |
| F4 `F4-paired-frames` | each read's recovery on a C₂ frame against its paired C₄ frame (35 pairs) | 104's and 105's `confirm-result.json` and locks; `experiments/105-cross-template-read/frames-105.json` @ `d073751`; `experiments/104-read-specificity-controls/confirmation-104.json` @ `daebe73` |

**Palette.** The validated first three categorical slots (blue `#2a78d6`, orange `#eb6834`, aqua `#1baf7a`) and a
neutral gray `#8a8984` for comparators. All pairs pass the CVD and normal-vision checks (worst all-pairs CVD ΔE 9.2,
normal-vision 24.0). Aqua is below 3:1 contrast on white, so identity is carried by legends, panel titles and position,
never by color alone.

**Note on F1.** In 103 the comparator R is one forced set: only three other heads of L7 and L17 attend to the cue, so all
ten "random" sets were the same set. N-BEST's per-frame values are read as the records store them: 104's
`null_values.N-BEST` is the per-frame larger of its two best-ranked sets; in 105 both of D₂'s rankings give one set,
{L22.H11, L23.H11, L23.H13} (`x.n_best`). These are different controls, and the figure labels them separately.
