# A strong effect on the next prediction can vanish one token later

**Exploratory follow-up on used examples.** The transfer test closed before
these runs. The extra measurements help locate a failure of the three-head
explanation. Neither changes the original rule or the comparison to simpler
methods. [Ending plan](ending-plan.md) · [Position plan](position-plan.md)

Consider *The detective said that the suppliers beside the adviser …*.
We changed *suppliers* to *supplier* in the donor, keeping *adviser* fixed.
One readout is immediately after *adviser*. The other is after adding
*probably*. What happens when we exchange the same three heads between
these runs, in both directions?

## Keep the grammar and change the endpoint

We used 1,152 paired clause prefixes from C1, C2, X1 and X2 plus 576 fronted
prefixes from F1 and F2. These are all number combinations in the first
rotation of 36 triples. Only first and middle controllers were included,
so the final noun was always a distractor. All six shortened patterns
cleared the behavior gates. Each share is the ratio of two means over the
same rows, an oriented edit shift divided by the full subject flip.

| Where the model predicts | Full subject change | Three complete head outputs | Recovered |
|---|---:|---:|---:|
| At the last noun in the clauses | 6.68 nats | 6.20 nats | **92.7%** |
| At *probably* in the same clauses | 9.52 | 3.14 | **33.0%** |
| At the last noun in fronted comparisons | 5.70 | 5.39 | **94.6%** |
| At *apparently* in those comparisons | 8.64 | 3.45 | **40.0%** |

The pooled clause difference was **59.7 percentage points** (paired 95%
interval 58.5–60.8). Removing the adverb increased the raw effect as well
as the share. The gain was 65.3 points with first controllers, 53.5 with
middle controllers, and 54.6 in the separate fronted check. This met the
[diagnostic prediction](ending.json). Deleting one word changes lexical
content, distance and prediction position together, so this alone cannot
explain the difference.

## Keep the endpoint and move the edit

We retained the full sentence including the adverb. The very same prefix
ends at the preceding noun, so in a causal transformer its ordinary activations
there cannot depend on the following adverb. We exchanged complete head
outputs at that noun, at the adverb or at both. All later computation,
including the keys and values at the earlier token, could respond. We
always scored the preference **at the adverb**.

| Edit location in the long clauses | Change toward donor | Share |
|---|---:|---:|
| Preceding noun only | 0.272 nats | 2.9% |
| Adverb only | 3.141 | 33.0% |
| Both | 3.207 | 33.7% |

The earlier edit added only **0.69 percentage points** [0.64, 0.75] to the
adverb edit, far below the anticipated ten. The joint effect fell 0.206 nats
short of addition. In F1/F2 the earlier edit alone recovered 2.8% and added
0.55 points to the adverb edit. The hypothesis that moving the same three
sites upstream would restore their strong effect failed.
[Position measurements](position.json)

## Where does the extra value signal come from?

In the long clauses, changing all values instead of just the controller's at
the three heads added 1.855 nats. In a separate two-by-two comparison we kept
the controller's values swapped and varied the remaining earlier values and
the adverb's own value. Averaging over the two states of the other factor gives
0.913 nats from other earlier positions and 0.942 from the adverb itself.
The paired earlier-minus-final difference was −0.029 [−0.098, 0.042].
The prediction that the other earlier tokens dominate also failed. The
interaction was −0.021 nats. These contrasts concern value inputs at the
adverb, distinct from editing head outputs at the preceding noun.

The evidence supports a limited interpretation. A head can matter strongly
to the immediate readout while having little influence on a later prediction.
The measurements do not identify a unique route for the remaining information.
Both follow-ups were chosen after seeing earlier outcomes, and the intervals
describe variation over the same 36 triples. No independent confirmation
or claim upgrade follows. [Verification](reproduce.md)
