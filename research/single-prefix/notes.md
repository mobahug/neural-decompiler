# Collection notes

* At `5fde671` the first fitting attempt stopped before any forward pass.
  Four of 278 fit stems occur both at the start of a prefix and after a
  space. The tokenizer assigns different IDs in these contexts. The first
  implementation wrongly demanded one ID pair per stem. It now averages the
  differences of the distinct observed ID pairs within a stem before the
  equal-stem average. No example, score, threshold or split changed.
