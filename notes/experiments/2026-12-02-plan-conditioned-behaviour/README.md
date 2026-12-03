# Plan-conditioned behaviour

**Question:** From the same start state, do the followers choose different actions under each of the three plans (documents/environment.md, Measurements item 2; issue #7)?

**Answer:** In one seeded episode per plan at β = 5, ρ = 0, every follower acts differently under circling than under the other plans, including the plan-blind follower, which reacts to the leader's observed path. Only the value-iteration oracle and the learned oracle differ from the first step. The belief-based followers differ from step 5–7, and the plan-blind follower from step 5.

**Evidence:** one episode per plan and follower, 15 steps; [actions.txt](actions.txt) and `figures/plan_conditioned_behaviour.png`.

**Status:** finished

**Next:** a rate over many episodes (for example, which station each follower completes first under each plan) would turn this illustration into evidence.

## Plan (written before running, 2026-12-02)

- What I expect, and why: the value-iteration oracle, the learned oracle, the most-likely-plan rule, the QMDP rule and the belief-level follower take a different path under circling than under the other two plans, because the oracle's best response from the start is to step left toward A under circling and right toward B and C otherwise (spec, Grid). The value-iteration oracle differs from its first step; the belief-based followers only after the leader's first 3 up-steps, which are common to all plans. Under nearest-first and specialist the leader heads to A first, so I expect the same actions under those two plans in the first 15 steps. The plan-blind follower sees the leader's cell and last action, so it can also react once the leader's path diverges, but I expect it to differ later than the belief-based followers or not at all.
- What counts as success or failure: this is an illustration from one seeded episode per plan, not a rate. A follower counts as plan-conditioned when its action sequence under circling differs from its sequence under the other plans. It counts against the expectation if a belief-based follower acts identically under all three plans, or the plan-blind follower differs earlier than the belief-based followers.
- Comparison point: the value-iteration oracle's actions under each plan.

## Setup

- Code: `experiments/plan_conditioned_behaviour.py`, β = 5, ρ = 0, 15 steps, episode seed 3 for all plans; learned followers trained for 300k episodes with training seed 0 and the settings of [2026-12-02-q-learning-budget](../2026-12-02-q-learning-budget/README.md).
- Command: `uv run python experiments/plan_conditioned_behaviour.py`
- Output: `figures/plan_conditioned_behaviour.png`; the printed action sequences are saved to `actions.txt` in this folder.
- The leader is stochastic at β = 5, so the leader's path, and therefore the follower's, depends on the episode seed.

## Results

Run 2026-12-02 15:58–16:10 EST. The first step at which each follower's action under circling differs from its action under nearest-first, and the first step at which nearest-first and specialist differ, both 1-indexed, read from [actions.txt](actions.txt):

| Follower | circling vs nearest-first | specialist vs nearest-first |
|---|---|---|
| value-iteration oracle | 1 | 4 |
| learned oracle | 1 | 1 |
| most-likely-plan rule | 7 | none in 15 steps |
| QMDP rule | 6 | 12 |
| belief-level | 5 | 10 |
| plan-blind | 5 | 10 |

Under nearest-first and specialist, the value-iteration oracle steps right twice and completes C; under circling it steps left and completes A. Interact away from a station and stay are both no-ops, so the learned oracle's step-1 difference between nearest-first (interact) and specialist (stay) does not change its cell; its paths separate at step 3.

## Verdict

- Expected and observed: the oracles differ from step 1, the belief-based followers only after the leader's 3 common up-steps.
- Against the expectation: the plan-blind follower differs at step 5, the same step as belief-level and earlier than the two rules (6 and 7), so a different action under a different plan does not by itself show that a follower uses the plan. The plan-blind follower observes the leader's cell and last action, which separate the plans once the leader's path does.
- Against the expectation: most followers also differ between nearest-first and specialist within 15 steps. The value-iteration oracle knows the plan and that the specialist leaves C to it. For the plan-blind follower, which cannot know the plan, the difference at step 10 must come from a difference in the leader's observed cells or actions. Unexplained which; a candidate is that after visiting A the nearest-first leader can target C while the specialist targets B.
- One episode per plan shows that the behaviour can differ, not how often or how much.

Provenance: Claude Opus 5.5 (agent), 2026-12-02, code at `f580c8d`; draft.

## Addendum 2026-12-03: superseded

These results are from the station-completion environment, which the burger kitchen replaced on 2026-12-03 ([decision 0001](../../decisions/0001-kitchen-environment.md)). They do not describe the current environment.
