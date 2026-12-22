# Collection notes

* Before collection a test fixture expected the second of two tied "left"
  scores. The protocol chooses the first. Corrected the expected index and
  added an unequal case. No scoring code changed.
* The first ordinary pass at `182b11b` stopped at its first paired batch.
  The all-head baseline attempted to put 96 rows of probabilities (48
  originals and 48 donors) into 48 slots. NumPy raised a shape mismatch.
  Only a progress count and an exception appeared, with no result files,
  scores or intervention outcomes. The corrected pass slices the first 48
  rows, matching the layout of all other recipient fields. Restarted both
  models from the beginning with the same design, IDs and locks.
* In the next attempt the final assembly of Pythia's proposals expected
  the public position index but received the private token cache. A
  `KeyError` on the model name stopped the run. No score was printed
  or saved. The call now uses the matching rows of the public index.
  Tested the complete assembly with artificial uniform probabilities
  before restarting the same ordinary runs.
