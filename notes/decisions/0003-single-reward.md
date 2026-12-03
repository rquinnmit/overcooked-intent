# One reward for every measurement

**Question:** Should the kitchen study compare several reward setups, or use one reward throughout?

**Answer:** One reward: +1 for each burger served, shared by both agents. The researcher decided this on 2026-12-03.

**Evidence:** the researcher's answer in the session of 2026-12-03 (below); issue #10.

**Status:** decided

**Next:** none; `documents/environment.md`, Reward and Measurements, and `experiments/value_of_inference.py` follow it.

## Situation

Measurements item 1 compared reward setups (default, collision penalty 0.1, consistency bonus 0.1 and 0.25). Under [decision 0002](0002-environment-factors-framing.md) the main followers come from value iteration, which the potential-based bonus cannot change, and the collision penalty changes the task rather than the reward for the same task.

## Options considered

1. Keep reward setups as an experimental axis.
2. One reward for every measurement (agent's proposal).

## Choice

The researcher, in their words: "I agree on using one reward of +1 for each burger served, mark this where needed." The collision penalty and the bonus stay in the code, off by default, and move to the spec's Future work as axes. Using the bonus as a training aid for learned followers was the agent's suggestion and is not decided.

## Revisit if

A question in the study needs agents that avoid blocking each other, which only the collision penalty rewards.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `96b2609`, draft.
