# Collection notes

* At `5fde671` the first fitting attempt stopped before any forward pass.
  Four of 278 fit stems occur both at the start of a prefix and after a
  space. The tokenizer assigns different IDs in these contexts. The first
  implementation wrongly demanded one ID pair per stem. It now averages the
  differences of the distinct observed ID pairs within a stem before the
  equal-stem average. No example, score, threshold or split changed.
* A synthetic test of the projection analysis caught a missing transpose
  before the first score run. The two columns were being unpacked on
  the example axis. The fix unpacks the parallel and residual effects
  by column. The archived model outputs and definitions are unchanged.
* The first projection audit start at `bf33084` stopped at the clean-tree
  guard as the verb forecasts were finishing. No audit examples ran.
  We committed the completed verb forecasts, then retried the same code.
* Before scoring the all-token diagnostic, a metadata comparison found
  that Python's in-memory tuple of *is / are* IDs serialized as a JSON
  list. The checker now compares the elements in order with the same
  routine used by the other verifiers. No candidate or response changed.
