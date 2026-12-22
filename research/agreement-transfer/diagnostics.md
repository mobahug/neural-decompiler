# Development findings and secondary comparisons

**After discovery, before any L/P/R forward.** The rules in [competition.md](competition.md)
remain fixed. This note identifies a diagnostic available from the already planned
measurements. It cannot change the primary comparisons.

D1 top-two ranking and greedy pair search both chose L13.H10 and L22.H11.
MD-2 picked the same two plus L04.H02. On D1 the pair recovered 0.92237 and
the trio 0.92215. A profile drop of 0.12237 at layer 4 led MD-2 to include
a site with individual recovery only 0.00012. A layer-wide drop can have other
causes than the head chosen there. Measure the change in c from adding that
head to the two, using the existing panel. Call its average impact small if
the upper endpoint of the paired 95% family interval for the **mean absolute
change in c** is below .10 nat on P and R pooled. Show per-template results
and maximum absolute change to expose exceptions. Check the same pair's
carry gates. This is a D-motivated diagnostic, with a threshold chosen before
testing, and does not establish individual head necessity.

The 15 D pairs had mean absolute interaction .069 nat, below the .10 test
signal floor. Four of the six panel heads have individual D1 median recovery
under .02. There is reason to doubt that the claimed advantage can be shown.
Retain all 15, every control and the original floor. Also show the dominant
pair separately, including its nonadditivity and prediction error. This pair
cannot stand in for the whole panel. D fitted errors are in-sample, so any
extrapolation from their ranking would be premature.

For clarity, a “best baseline” is the one method with the smallest mean error
in the relevant sample, selected anew within each bootstrap sample. For
localization, the four size-matched selectors are top, attention, DLA and
greedy. Old-three is a fixed transfer control. All intervals are conditional
on these hand-built templates, these fixed sites and this checkpoint.
