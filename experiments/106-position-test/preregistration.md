# Experiment 106: preregistration (rendered from the lock)

Lock content sha256: `0af058150c1ee031480b8866eb477a96edcf0930cdba0081912b36e15d315e59`; protocol commit `398c021d94a0ce6b31bd282eb354a058a18b034a`; design revision 4.

Scope: 106 v1; coordinated one/two noun-number agreement on Pythia-70M/160M/410M-deduped; 103's frozen reads (T70, T160, T410); the cue directly before the adjective (distance 1) against one inserted word, " very" (distance 2); joint head-output patching at the target, whole and split by source position (the cue, the inserted word, the target, the prefix; joint and value only); where the read heads take the cue's information from at distance 2, not the model's algorithm; no claim beyond the inserted word, the template and the three models

C₆: [630, 657, 662, 663, 664, 670, 675, 679, 683, 684, 686, 687, 688, 691, 695, 697, 701, 703, 704, 707, 708, 709, 711, 712, 713, 716, 717, 718, 719, 721, 722, 723, 724, 726, 727, 728] (C₆ checked by the user, from the rows the AI check kept (AI flags excluded rows; AI notes advisory)).

## p160

- T = ['L03.H01', 'L07.H07', 'L11.H00']; manifest 1440 keys (sha256 `8bfc1597eb3ff42310dcbe142e4fc69aab025786064f7d6697f476df781b4ea4`).
- Predicted from E₆: source label `CUE_READ` (qualifier content), whole read at distance 2 `CARRIES_AT_DISTANCE`; medians rec(T) 0.8037954446920546, rec_cue 0.7429749390786717, rec_mid 0.010335101138276404.

## p410

- T = ['L07.H02', 'L07.H10', 'L17.H04']; manifest 1440 keys (sha256 `4dd85c84dc819e630e25229721a1fd706c73f071d0acb1c8c464f8c70820c2db`).
- Predicted from E₆: source label `CUE_READ` (qualifier content), whole read at distance 2 `CARRIES_AT_DISTANCE`; medians rec(T) 0.7763487597109485, rec_cue 0.6179794019771472, rec_mid 0.005366191621835881.

## p70

- T = ['L03.H04']; manifest 792 keys (sha256 `1de69e12701f1b846014b0c4b33b9ac0ced797da103a1f98201c9eefc3ab7700`).
- Predicted from E₆: source label `CUE_READ` (qualifier content), whole read at distance 2 `CARRIES_AT_DISTANCE`; medians rec(T) 0.8537726389662852, rec_cue 0.8388748884519727, rec_mid 0.02125820691982172.

Statistics and labels: design revision 4 §6, bound by the lock's digest and the protocol commit.
