# Plan-conditioned behaviour

**Question:** From the same start state, do the followers choose different actions under each of the three plans (documents/environment.md, Measurements item 2; issue #7)?

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** run `experiments/plan_conditioned_behaviour.py` at β = 5, ρ = 0.

## Plan (written before running, 2026-12-02)

- What I expect, and why: the value-iteration oracle, the learned oracle, the most-likely-plan rule, the QMDP rule and the belief-level follower take a different path under circling than under the other two plans, because the oracle's best response from the start is to step left toward A under circling and right toward B and C otherwise (spec, Grid). The value-iteration oracle differs from its first step; the belief-based followers only after the leader's first 3 up-steps, which are common to all plans. Under nearest-first and specialist the leader heads to A first, so I expect the same actions under those two plans in the first 15 steps. The plan-blind follower sees the leader's cell and last action, so it can also react once the leader's path diverges, but I expect it to differ later than the belief-based followers or not at all.
- What counts as success or failure: this is an illustration from one seeded episode per plan, not a rate. A follower counts as plan-conditioned when its action sequence under circling differs from its sequence under the other plans. It counts against the expectation if a belief-based follower acts identically under all three plans, or the plan-blind follower differs earlier than the belief-based followers.
- Comparison point: the value-iteration oracle's actions under each plan.

## Setup

- Code: `experiments/plan_conditioned_behaviour.py`, β = 5, ρ = 0, 15 steps, episode seed 3 for all plans; learned followers trained for 300k episodes with training seed 0 and the settings of [2026-12-02-q-learning-budget](../2026-12-02-q-learning-budget/README.md).
- Command: `uv run python experiments/plan_conditioned_behaviour.py`
- Output: `figures/plan_conditioned_behaviour.png`; the printed action sequences are saved to `actions.txt` in this folder.
- The leader is stochastic at β = 5, so the leader's path, and therefore the follower's, depends on the episode seed.

Provenance: Claude Opus 5.5 (agent), 2026-12-02, code at `3722386` plus the uncommitted issue #7 changes; draft.
