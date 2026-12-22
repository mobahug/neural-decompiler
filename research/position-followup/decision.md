# Is more work on this circuit worth it?

**Stop expanding this particular head map.** We can now point to a concrete failure mode of
examining one component at a time. We still need evidence that we can turn that observation
into a method that predicts interventions on a different behavior.

[Paper II, §§7–8 and 13](../paper-ii/draft-v4-2026-10-22.md) already reports that the procedure
found a compact group in a larger model. On the specificity tests, it showed no advantage over
a simple ranking. The [follow-up](README.md) shows why interactions are worth testing, but it
started with heads already picked using this task. It gives no blind discovery win.

## The next decision should come from one test

**Can an interaction-aware procedure predict a previously unmeasured joint intervention more
accurately than strong, equally funded baselines?** Keep the checkpoint fixed and change the
behavior first. One candidate is verb agreement with an intervening noun, as in *The key to the
cabinets is/are …*. Cross singular and plural subjects with singular and plural intervening nouns.
This creates a wrong but nearby cue. Matching and mismatching cases distinguish reliance on
the grammatical subject from reliance on the nearest noun.

1. **Check behavior cheaply.** On development sentences only, verify the *is* versus *are*
   contrast follows the subject even when the nearby noun disagrees. If this prerequisite
   fails, stop and record it. Do not spend a confirmation set looking for an effect the model lacks.
2. **Freeze the competition.** Before touching new examples, fix disjoint vocabulary and
   sentence structures, a cap on discovery forwards, the component budget and the same panel
   of intervention sites for every method to predict. Balance agreeing and conflicting cases.
   Include single-head ranking, a simple greedy pair search, and an additive predictor learned
   from the same development budget. Count every pair probe and failed search against that cap.
3. **Demand an explanation that risks being wrong.** Specify the algorithm for choosing heads
   and predicting the sign and size of each install and block in held-out sentences. For a pair,
   predict the extra effect beyond the sum. A compact rule should state which noun controls the
   verb and how the edits change that preference. No reading the held-out edited activations to
   make a prediction. Score localization separately so finding a strong set cannot substitute for
   predicting what it does.
4. **Decide once.** A proposed bar for discussion is at least 20% lower mean absolute error in
   logit units than the strongest budget-matched baseline, with a paired interval for improvement
   above zero and a positive gain on the conflicting sentences. Average repeated interventions
   within the underlying sentence family before resampling families. Fix the sample size, bar,
   nontrivial signal floor, tie policy and decision rule using development data before a lock.
   A miss ends this method version. Keep the simpler baseline. A win merits a prespecified
   transfer to an unseen model family.

This is a proposal. No new task prompts have been run or registered. Even a win here would support
one transfer, with more work needed to justify a general neural decompiler.
