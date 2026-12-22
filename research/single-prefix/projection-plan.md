# Which part of the hidden change affects the verb?

Post-hoc diagnostic motivated by the main results. On the new Wikipedia
examples the responsive calculation gave useful verb scores even when the
hidden changes missed the vector threshold. Its predicted direction accounted
for roughly 48–67% of unweighted squared displacement at S and 61–78% at J.
The following test uses the true answer, so it cannot count as a forecast.

For each prefix with the supplied subject, flatten a position's value changes
over all layers, heads and coordinates. Let u be its predicted change, d its
actual change. Split d into the Euclidean projection onto u and an orthogonal
remainder. Use one coefficient (d · u) / (u · u) per position per example,
zero if u is zero. Keep the two positions separate. Use the unweighted
metric and the already saved predictions. Repeat for the responsive,
frozen and constant mean predictions. None sees a new fit.

At T replace only values and leave the keys ordinary, allowing T to evolve
normally. Supply either the projection or the remainder, testing S alone,
J alone and both. Compare to the real values-only exchange with the same
source set. Record the effect of the unscaled predictions from the original
experiment separately. The output is nonlinear, so the two effects need
not add. A small remainder alone could also reflect a redundant pathway.
Both retention and removal matter.

Report the signed mean effect ratio, relative MAE, and mean absolute effect
of the remainder relative to the reference. For interpretation use 80–120%
retention, ≤25% relative MAE and ≤35% residual effect, provided the target
mean exceeds 0.5 nat. Show paired 95% stem or document intervals and
compare to projecting onto a fixed mean vector under the same information
conditions. This exploratory criterion leaves the original failure to
reconstruct all coordinates unchanged. Recheck a stratified sample using
native Transformers and fresh projection coefficients.
