# Secondary test of a two-word route

Written after development and after sealing the primary ordinary forecasts.
No test edit or inspection of test scores has occurred. The same 40 triples
and templates are reused, so this is not an independent replication. This
supplement has no bearing on the decisions in [design.md](design.md).

Motivation from C1 and C2 only. The first token after the subject carried
48.2% and 37.7% in isolated swaps. L10.H1 was the single strongest receiving
head in both the gradient and individual-effect rankings, also the head
with highest mean subject attention. Does combining the noun and its
successor generalize? How much does that one head carry?

## Physical test

Let S denote the subject and J its immediate successor. On every development
and test row exchange K/V into the final prediction token, running its full
computation. Use these arms:

* J, S+J, all except S+J, all except J, and S plus the second token after S
  as a matched two-token control. S alone and S plus the last noun are also
  available from the primary study. In these frames J and its successor are
  strictly earlier than the final noun. Because J has no changed predecessor
  other than S, its isolated swap tests all paths S → J → final that enter
  the final token via J. Other earlier inputs stay fixed.
* At L10.H1 alone exchange all earlier K/V, S, J, S+J, and all except S+J.
  These test the intersection of one receiving head and two positions.
  Also swap the two positions of the pair selected by the rule below across
  all heads. Only earlier positions may change, even if a rule selects the
  last noun and the successor happens to be the prediction token.

A compact two-position account requires pooled mean share at least 80%,
at least 65% in each frame pair, mean |F−d| at most 25% of mean |F|,
and at most 20% for the complementary edit. It must also beat both controls
(S with its second successor, S with the last noun) by at least 10% on
pooled MAE to F with the lower paired bound above zero versus the better
control in each draw. Require J alone at least 20% pooled and 10% in each
pair for a substantial relay. The head-specific concentration prediction
is at least 35% through L10.H1 reading S+J pooled and at least 25% in each
pair. Use the same cluster draws and gates as the primary study.
A two-position account is distributed across all layers and heads.

## Computational test without the controller label

From each unedited prefix read the final attention row of L10.H1. Assign
each of three candidate nouns the sum of its attention and its immediate
successor's attention. Include the self entry when it is the successor.
Predict the controller by the largest sum. Predict logit(is) − logit(are)
from the sum of those three masses signed by candidate number (+ singular,
− plural), with one global slope and intercept from C1/C2. This only needs
noun indices and their number features at inference, never the subject,
donor, true output or an intervention. No renormalization over candidates.

Compare with single-head noun-only and successor-only mass, the preceding
token plus noun, summed noun attention over the old three sites, the
12 selected sites and all 384 sites, a winner-take-all version, first,
middle, last, the three-noun majority, mean, a direct final logit projection
of this one head's mixed output, a ridge probe of that 64-vector and ridge on
six signed attention masses (noun and successor separately for each slot).
Use an affine fit per scalar baseline. Ridge standardizes on development,
uses an unpenalized intercept and penalty 10. Include an intentionally strong
surface benchmark for this test: take B after a comma, otherwise A. This
hardcoded cue is perfect for test role accuracy **by construction** but
does not work in C2. Give it a common affine calibration fitted to the true
development subject's number. Its role accuracy rules out claiming a new
parsing benchmark win. Retain the prior "first noun after comma or that"
baseline for comparison. No test tuning.

Report role accuracy, sign agreement with Pythia and continuous MAE.
Require a pooled error reduction of 10% over the best simple comparison
with positive lower paired bound (reselect best per bootstrap) and lower
point MAE than the best simple method in every frame pair to claim a
quantitative win. A high sign or role score alone cannot pass. For the
unlabeled pair intervention also report recovery and distance to F.
Freeze all ordinary predictions before the supplementary interventions.
Verify all arms on the first eight masks in each frame against the separate
NumPy reader. Retain negative results.
