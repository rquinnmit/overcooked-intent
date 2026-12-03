# Grill cooking time of 3 steps

**Question:** Does the grill cook instantly, or take time?

**Answer:** A patty takes 3 steps to cook; this is the standard kitchen. The researcher decided this on 2026-12-03.

**Evidence:** the researcher's request in the session of 2026-12-03 (below); issues #9 and #10.

**Status:** decided

**Next:** none for the environment. Kitchen experiments run before this decision used instant cooking; their notes say so.

## Situation

With instant cooking, a handoff saves nothing: the cook who loads the grill can take the patty back on the next step, so two cooks gain mostly from working in parallel. The researcher raised this ("usually that time gap makes collaboration more important"), and the agent suggested a cooking time of about 3 steps (issue #9).

## Options considered

1. Instant cooking (the kitchen as first built).
2. A cooking time as a swept factor (0 and 3).
3. A fixed cooking time of 3 steps.

## Choice

The researcher, in their words: "I want to set the standard grilling time to 3 seconds. Propogate this through the codebase, notes." The environment counts time in steps, not seconds, so this is 3 steps (the agent's reading, stated to the researcher). It is the default of `GridworldEnv(cook_time=...)`; `cook_time=0` keeps instant cooking for the tests written for it. Cooking time is not swept.

Behaviour the agent chose while implementing it: the grill counts down at the start of each step, before interacts resolve, so a patty loaded on step t can be taken from step t + 3; a full-cook leader waits at the grill while its patty cooks, and a prep cook goes back to the fridge.

## Revisit if

The pilot or the sweep shows that 3 steps makes one plan's best response trivial, or the layout conditions fail at some β.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `grill-cook-time` from `e548b23`, draft.
