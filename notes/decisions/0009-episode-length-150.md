# Episodes last 150 steps

**Question:** How many steps does an episode last in the kitchen study?

**Answer:** 150 steps, chosen by the researcher on 2026-12-03. Not yet implemented; the environment's default horizon is still 100.

**Evidence:** the researcher's answer in the session of 2026-12-03 (below); [horizon-check](../experiments/2026-12-03-horizon-check/README.md).

**Status:** decided

**Next:** set the default horizon to 150, then rerun the value-of-inference sweep, the explanation analysis and the simulator page.

## Situation

The researcher was concerned that 100 steps is too short for the followers' scores to differ much. The horizon check found that at 200 steps every follower serves slightly more than twice its 100-step score, the gap per 100 steps changes by at most 0.54 burgers, and at ρ > 0 the fraction QMDP recovers stays inside its 100-step interval; only the ρ = 0 fractions rise, because the start-up cost of identifying the plan is spread over more steps.

## Options considered

Keep 100 (the agent's recommendation, since the conclusions do not change), switch to 200, or report both.

## Choice

The researcher, in the selection dialog: "Make 150 the standard."

## Revisit if

Results at 150 steps differ from those at 100 and 200 in a way the horizon check does not predict.

## Addendum 2026-12-03

Implemented on branch `horizon-150`: `GridworldEnv`'s default horizon is 150, and every kitchen measurement was rerun ([rerun-150-steps](../experiments/2026-12-03-rerun-150-steps/README.md)). The 100-step outputs are kept with the suffix `_h100`.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `c498591`, draft.
