# Study environment factors, with the Bayesian belief assumed

**Question:** Is the kitchen study a comparison of follower methods, or a study of which environment factors make the Bayesian belief pay off?

**Answer:** Environment factors. The researcher chose this framing on 2026-12-03.

**Evidence:** the researcher's choice in the session of 2026-12-03 (below); issue #10.

**Status:** decided

**Next:** settle the remaining questions of issue #10 (which Bayesian decision rule, which factors are swept), then update `documents/environment.md`, Measurements.

## Situation

The study had grown to seven varied quantities (follower, β, ρ, reward setup, training budget, training method, cooking time) and four measures, and the learned followers do not reach 95 % of value iteration ([kitchen-learning-fixes](../experiments/2026-12-03-kitchen-learning-fixes/README.md)).

## Options considered

1. Compare methods: the follower type is the main independent variable (the five-follower design).
2. Environment factors: assume the Bayesian belief and sweep the environment (β, ρ, later cooking time); the followers become fixed references.
3. Both with equal weight.

## Choice

The researcher, in their words: "I was under the impression that we ASSUMED a bayesian belief model and wanted to determine the settings/environmental factors that created the best results." They then chose option 2.

Agent's suggestions that came with the choice, not yet confirmed beyond the option text: the primary measure is the fraction of the plan-blind-to-oracle gap that the Bayesian follower closes, (belief − blind) / (oracle − blind), computed within each environment setting; the three followers come from value iteration (a plan-blind value-iteration follower has to be built), so training noise does not enter; Q-learning becomes a secondary question (can a learner reach the Bayesian follower's score?).

## Revisit if

The gap (oracle − blind) is near zero in some settings, which makes the fraction undefined or noisy there.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `1fe01fe`, draft.
