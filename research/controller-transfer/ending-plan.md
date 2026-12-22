# Follow-up on the last word

**Exploratory.** Fixed after the [negative test](README.md) at `b7a135f`,
before new interventions or shortened-prefix runs. No change of rule, fitting,
baseline, primary decision or claim status. The motivating contrast is between
the earlier noun-final tests and the low coverage on these adverb-final
prefixes. The two studies also differ in many other ways.

Keep the exact first rotation used by the channel check in C1, C2, X1, X2,
F1 and F2, all 36 triples × eight number assignments. The controller comes
first or second. Dropping the final adverb leaves a third, **noncontrolling**
noun as the prediction position. Exclude all last-controller patterns because
the edited noun would be the prediction position itself. No selection within
the remaining patterns. There are 1,728 paired prefixes in this diagnostic.

1. Delete just the terminal token, *probably* or *apparently*. Measure ordinary c
   and the same three controller interventions (noun values, all values, whole
   outputs). The primary contrast for this diagnostic is **short minus long**
   for whole-output recovery, the ratio of mean oriented change to mean full
   flip. Predict that removing the adverb raises this share. Require an increase
   ≥ .10 in the four pooled C/X patterns, a paired lower bound above zero,
   positive differences in both controller slots and the original task gates
   on each shortened pattern. Report F separately. A failure stays recorded.
   This manipulates word identity, distance and prediction position together
   and cannot identify the effect of any of them in isolation.
2. In the original long prefixes, keep the controller values swapped and
   additionally exchange (a) all other earlier values or (b) just the last
   token's own value, in each case at the final query in the three heads.
   Use unedited donor values and otherwise live recipient computations.
   Combine with the archived controller-only and all-values conditions.
   If y is the signed shift toward the donor, calculate the last token's
   contribution as the average of y(b) − y(noun) and y(all) − y(a).
   Calculate the other earlier tokens' contribution symmetrically. Show
   the interaction y(all) − y(a) − y(b) + y(noun). This split equally shares
   any interaction. It depends on the specified interventions. A working
   hypothesis is that the earlier tokens explain more of the extra effect
   than the final token. Require the paired lower bound for earlier-minus-final
   above zero in the same pooled C/X subset. Do not select individual tokens.

Keep all measures even if the task gate fails. Use the same 10,000 paired
triple draws, recomputing ratios within each. Reuse the archived long scores.
Replay the ordinary long activations only for new interventions, with a .005
nat score check. This adds 5,184 shortened edits and 3,456 long edits. Check
the first family in each of the six patterns (every mask, both lengths) with
a dense NumPy implementation to .005 nat. These contrasts use spent nouns.
They cannot rescue the original comparison.
