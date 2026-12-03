# A hidden saboteur as a side experiment

**Question:** Does the study include a leader that follows a plan outside the belief's library, and what may the follower know about it?

**Answer:** Yes, as a side experiment, decided by the researcher on 2026-12-03. The follower does not know what sabotage is: its belief and its Q-values cover only the three known plans, so it must act on its priors about those plans.

**Evidence:** the researcher's words in the session of 2026-12-03 (below); [sabotage-check](../experiments/2026-12-03-sabotage-check/README.md).

**Status:** decided

**Next:** issue #13, which lists the open choices below for the researcher to decide.

## Situation

The researcher proposed a "sabotage" plan in which the leader stands on the cell that blocks the short route from the fridge to the serve station, so the follower can still score by the long route down the left corridor. A quick check found that the QMDP and plan-blind followers serve 0 burgers at β = 5, ρ = 0, against 3.00 for a value-iteration follower that knows about the saboteur, because they wait for a leader their model says is about to act.

## Choice

The researcher, in their words: "I honestly think this is a good side experiment. Even though the follower didn't achieve its goal, it will still be interesting to talk about. Just make sure that for sabotage, the follower doesn't really know what sabotage means, so it has to use its priors about the plans it does know about."

So the QMDP and plan-blind followers, the belief filter and their value-iteration Q-tables stay three-plan models. The value-iteration follower that knows about the saboteur is a reference for how many burgers the long route allows, not a follower under test (agent's reading, consistent with the quick check).

## Open

Agent's list, not decided: whether sabotage lasts the whole episode or the leader switches into it partway; whether the saboteur is a Boltzmann leader at the setting's β (as in the quick check) or stands still; which β and ρ settings; whether to keep the reference follower.

## Revisit if

The side experiment's results start to change the main study's conclusions.

## Addendum 2026-12-03: design choices

The researcher chose, in the selection dialog: both conditions, sabotage for the whole episode and the leader switching into sabotage at a random step (the agent's recommendation); a saboteur that walks straight to the blocking cell and stands still (the agent had recommended a Boltzmann saboteur); one setting, β = 5 and ρ = 0 (the agent had recommended the full grid); and no reference follower (the agent had recommended keeping it). Issue #13 states these.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `8f813ae`, draft.
