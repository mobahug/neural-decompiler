# Experiment 103: preregistration (rendered from the lock)

Lock content sha256: `4898420f6e823ebcc97b74de3e9f69a0c37e8a001447e01704bebb49b1b07cde`; protocol commit `759d4ef687abe9e76583f50cf426efdf7bcf6f9c`.

Scope: MD-2 v1; coordinated one/two noun-number agreement; one template; developed on Pythia-70M/160M-deduped → Pythia-410M-deduped blind; joint head-output patching at the target position; the read-discovery recipe, not the model's algorithm; no claim of composition between the heads

410M discovery: result (found T = ['L07.H02', 'L07.H10', 'L17.H04']).

## p160

- T = ['L03.H01', 'L07.H07', 'L11.H00'] (stage layers [[3, 0.4200027869052685], [7, 0.291235670443938], [11, 0.14780967863427183]]).
- Arms: ['ALL-LAYERS', 'B-1L', 'B-ATTN', 'LOO-L03', 'LOO-L07', 'LOO-L11', 'MD1-3', 'R0', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'T']; manifest 1368 keys (sha256 `368f3106f65f5a54e9cc37283ec07187e23eb5ae2d5740dd2a350011d626b465`).

## p410

- T = ['L07.H02', 'L07.H10', 'L17.H04'] (stage layers [[17, 0.41275723350002325], [7, 0.2834551855054851]]).
- Arms: ['ALL-LAYERS', 'B-1L', 'B-ATTN', 'B-DLA', 'B-TOP', 'LOO-L07', 'LOO-L17', 'R0', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'T']; manifest 1368 keys (sha256 `a003d4887ffd138775cf331245917bdb891d8836962c5b9f8535698d050bf71a`).

## p70

- T = ['L03.H04'] (stage layers [[3, 0.8442003951194255]]).
- Arms: ['ALL-LAYERS', 'B-ATTN', 'MD1-3', 'R0', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'T']; manifest 1080 keys (sha256 `ddd85a5c637305966609407f90e416b0852a18076b6160d253b317f9c1d4bbe2`).

Statistics: design revision 5 §6, bound by the lock's digest.
