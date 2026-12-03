# Replace station completion with a burger kitchen

**Question:** Should the stations hold real tasks that depend on each other, in place of three interchangeable stations that each agent completes?

**Answer:** Yes. The researcher chose a diner kitchen with a fridge, a grill and a serve station.

**Evidence:** the researcher's answers in the session of 2026-12-03 (below).

**Status:** decided

**Next:** rerun every measurement on the kitchen environment; the 2026-12-02 experiments describe the station-completion environment only.

## Situation

The simulator page showed agents completing stations A, B and C, which the researcher found unclear ("it's kind of unclear what the current system is even doing"). Interchangeable stations measure division of labour but not dependent work between the agents.

## Options considered

1. Task names as labels only, with the environment unchanged (agent's suggestion).
2. Real tasks with dependencies, modelled on Overcooked.

## Choice

The researcher chose option 2, in their words: "The station tasks should not be labels only. They should hold real meaning, similar to Overcooked [...] We need some stations to be dependent on eachother for the experiment to measure teamwork." Then:

- Stations: fridge, grill, serve; the researcher removed the agent's proposed drink station.
- Grill cooks instantly and holds the cooked patty until either agent takes it (agent's proposal, accepted).
- Reward +1 per burger served; no rounds (accepted).
- Plans: full cook, prep cook, server (agent's proposal, accepted).
- Observation adds both agents' held items and the grill's state (accepted).
- The station environment is replaced in place; its notes stay as the record and are marked superseded (accepted).
- Reward setups: keep the collision penalty, remove the same-target penalty, keep the consistency bonus redefined as shaping toward the role the inferred plan leaves to the follower, with b swept over {0, 0.1, 0.25} (researcher, with the agent's definition).

## Revisit if

The kitchen's tabular state space makes Q-learning miss 95 % of value iteration at an affordable budget.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, from commit `71d0329`, draft.
