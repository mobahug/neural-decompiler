# Paper II figures

Every plotted value comes from a committed record, read with `git show <commit>:<path>` by `figure_data.py`, which
writes `figure-data.json` with each record's path, commit and blob sha256 and each value set's key path.
`make_figures.py` draws the figures from that file alone. No value is computed beyond:
- selecting per-frame values from the records;
- joining C₂ and C₄ frames by the records' own pairing (`frames-105.json`'s `paired` numbers and
  `confirmation-104.json`'s numbers);
- the medians and counts printed on the figures, taken over the plotted per-frame values. They equal the records'
  medians: 0.850, 0.858 and 0.822; −0.051, +0.035 and +0.035; 26, 7 and 8 of 35; and F3's 0.86/0.82, 0.53/0.53,
  0.76/0.69 and 0.34/0.32 (C₄/C₂), equal to the `medians` blocks of 104's and 105's `confirm-result.json`; and F6's
  medians, equal to the `summaries` of 106's `confirm-result.json` (for example 0.809, 0.730 and 0.572 from the cue).

F5 is drawn from the commits themselves: each event names the commit that recorded it (a frame freeze, a procedure's
retrodiction record, a lock, or a phase that ran a model, 101's and 102's stage-1 runs included) and, for a phase that
ran a model, the guarded launcher's run record. `figure_data.py` reads each run record's models and refuses to continue if they differ from the event's, and
checks that the events are in commit order; the dates are the commits' committer dates. The selection of events is the
figure's only choice: every phase of 101–105 that froze frames, committed a procedure with its retrodiction record,
locked, or ran a model. Not drawn: the launchers' rehearsals and smoke tests (101), 102's verify re-derivations of its
retrodiction and discovery, and the reads of model weights by the locks (101's and 102's locks loaded 70M's weights; no
lock ran a prompt) and by 101's report phase.

Both scripts are deterministic: a rebuild reproduces `figure-data.json` and every PNG, SVG and PDF byte for byte (the
PDFs and SVGs carry no date, and the SVG ids are fixed).

To rebuild, from the repository root:

    .venv/bin/python research/paper-ii/figures/figure_data.py
    .venv/bin/python research/paper-ii/figures/make_figures.py

The files keep the names they were drawn under. From draft v3 on, the figures are numbered by their place in the text:
F1 is Figure 1, F5 Figure 2, F2 Figure 3, F3 Figure 4, F4 Figure 5 and F6 (from draft v4 on) Figure 6.

| figure | what it shows | records (path @ commit) |
|---|---|---|
| F1 `F1-read-across-sets` | 410M's blind read T₄₁₀ per frame on C₃ (103), C₄ (104) and C₂ (105), with one preregistered comparator per set: the forced same-layer control R (103; B-1L not shown) or the best-ranked disjoint heads N-BEST (104, 105; N-ALL and N-CUE not shown) | `experiments/103-multi-stage-read-discovery/confirm-result.json` @ `1a19d0c`; `experiments/104-read-specificity-controls/confirm-result.json` @ `ab10ec0`; `experiments/105-cross-template-read/confirm-result.json` @ `24b0b46`; the locks @ `d73568f` and `d67befe` for the set names |
| F2 `F2-consumption-profiles` | the cue-position consumption profile R_c(l) on the discovery frames: 410M on D (103) and on D₂ (105); 160M and 70M on D (103's MD-2 record) | `experiments/103-multi-stage-read-discovery/discovery-410m.json` @ `759d4ef`; `experiments/105-cross-template-read/discovery-105.json` @ `1a9a11a`; `experiments/103-multi-stage-read-discovery/md2-record.json` @ `c49984d` |
| F3 `F3-members` | 410M: T₄₁₀ and T₄₁₀ − {h} per frame on C₄ and C₂ | 104's and 105's `confirm-result.json` and locks, as for F1 |
| F5 `F5-protocol-timeline` | every frame freeze, procedure record, lock and model-running phase of 101–105, in commit order, by model: spent data, discovery on frames the model had never run, 101's and 102's first confirmation stages, and the once-only confirmations | the commits and run records listed in `figure_data.py`'s `F5_EVENTS` (30 events, `a857f9a` to `24b0b46`) |
| F4 `F4-paired-frames` | each read's recovery on a C₂ frame against its paired C₄ frame (35 pairs) | 104's and 105's `confirm-result.json` and locks; `experiments/105-cross-template-read/frames-105.json` @ `d073751`; `experiments/104-read-specificity-controls/confirmation-104.json` @ `daebe73` |
| F6 `F6-position-test` | 106 on C₆: each read's per-frame `rec` at distance 1 and 2, and the parts of its distance-2 output read from the cue's position and from " very" (`T-whole` at both distances, `T-cue`, `T-mid`) | `experiments/106-position-test/confirm-result.json` @ `4d1a374` |

**Palette.** The validated first three categorical slots (blue `#2a78d6`, orange `#eb6834`, aqua `#1baf7a`) and a
neutral gray `#8a8984` for comparators. All pairs pass the CVD and normal-vision checks (worst all-pairs CVD ΔE 9.2,
normal-vision 24.0). Aqua is below 3:1 contrast on white, so identity is carried by legends, panel titles and position,
never by color alone.

**Note on F1.** In 103 the comparator R is one forced set: only three other heads of L7 and L17 attend to the cue, so all
ten "random" sets were the same set. N-BEST's per-frame values are read as the records store them: 104's
`null_values.N-BEST` is the per-frame larger of its two best-ranked sets; in 105 both of D₂'s rankings give one set,
{L22.H11, L23.H11, L23.H13} (`x.n_best`). These are different controls, and the figure labels them separately.
