# Q-learning training budget on the kitchen environment

**Question:** On the kitchen environment ([decision 0001](../../decisions/0001-kitchen-environment.md)), does tabular Q-learning with the settings of [q-learning-budget](../2026-12-02-q-learning-budget/README.md) bring the learned oracle follower within 95 % of value iteration's burgers served per episode at β = 5, ρ = 0, and which budget, 100k or 300k episodes, should the measurements use?

**Answer:** Neither budget works. The learned oracle follower reaches 0.70–0.76 of value iteration at β = 5, ρ = 0 (seeds 0 and 1), against the required 0.95, and 300k episodes scores 0.04 below 100k on both seeds. Unexplained.

**Evidence:** two training seeds per follower and budget, 1000 evaluation episodes; [budget.txt](budget.txt).

**Status:** finished

**Next:** find why Q-learning stops improving on the kitchen before rerunning any measurement.

## Plan (written before running)

- What I expect, and why: the observation grows from about 35,000 to about 300,000 indexable states (7^4 cell coordinates × 3 × 3 held items × 2 grill states × 7 last actions), so 100k episodes may no longer reach 95 % for the learned oracle; the plan-blind and belief-level followers at ρ > 0 needed 300k on the station environment and likely need at least that here.
- Success: the learned oracle reaches ≥ 0.95 of value iteration at β = 5, ρ = 0 at one of the two budgets, on training seeds 0 and 1. The budget for the measurements is the smaller one at which every follower's score at β = 5, ρ ∈ {0, 0.1} changes by less than 5 % of value iteration from 100k to 300k; otherwise 300k, with the change reported.
- Comparison point: value iteration (γ = 0.99) on the same seeded evaluation episodes.

## Setup

- Code: branch `kitchen`, the commit that adds this note.
- Followers: learned oracle, belief-level, plan-blind; β = 5; ρ ∈ {0, 0.1}; training seeds 0 and 1; 100k and 300k episodes; 1000 evaluation episodes, seed 3, as in `experiments/value_of_inference.py`.
- Command: `uv run python notes/experiments/2026-12-03-kitchen-budget/budget.py > notes/experiments/2026-12-03-kitchen-budget/budget.txt`

## Results

Run 2026-12-03 09:52–10:12 EST from commit `5794a97`, 18 CPUs ([budget.txt](budget.txt)). Value iteration served 11.539 burgers per episode at ρ = 0 and 10.706 at ρ = 0.1. Fractions of value iteration:

| ρ | Follower | Seed 0, 100k | Seed 0, 300k | Seed 1, 100k | Seed 1, 300k |
|---|---|---|---|---|---|
| 0 | learned oracle | 0.759 | 0.722 | 0.748 | 0.704 |
| 0 | belief-level | 0.466 | 0.720 | 0.701 | 0.691 |
| 0 | plan-blind | 0.846 | 0.756 | 0.741 | 0.729 |
| 0.1 | learned oracle | 0.690 | 0.684 | 0.658 | 0.676 |
| 0.1 | belief-level | 0.638 | 0.544 | 0.552 | 0.527 |
| 0.1 | plan-blind | 0.650 | 0.544 | 0.573 | 0.527 |

## Verdict

Fails the success criterion at both budgets. Scores mostly fall from 100k to 300k, and the plan-blind follower scores at or above the learned oracle on 3 of 4 runs at ρ = 0, so the learned scores do not yet measure the value of plan information. Candidate causes, none tested: the greedy policy enters loops in which the leader, which ignores the follower, blocks it in the one-cell-wide column beside the counters; the linear ε schedule spends more of a longer run exploring; the observation indexes about 300,000 cells-and-items states of which about 61,000 are reachable, so many are rarely visited.

## Failed attempts

## Addendum 2026-12-03

The Q-learning measurement moved from `experiments/value_of_inference.py` to `experiments/learned_followers.py` (issue #11), so this note's script now finds `LEARNED`, `VALUE_ITERATION` and `score` there; change its import to rerun it.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `kitchen`, draft.

## Addendum 2026-12-03: losses by plan

`by_plan.py` trained one learned oracle follower (100k episodes, seed 0, β = 5, ρ = 0, commit `1af53b0`) and ran its greedy policy for 200 episodes (seeds 0–199) ([by_plan.txt](by_plan.txt)). Burgers served per episode, by the leader's plan: server 9.93 (74 episodes), prep cook 10.94 (71), full cook 5.29 (55). The follower's cell and item were unchanged on 46.9 of 100 steps under full cook and 8.1 under prep cook. So the shortfall is almost all under full cook, where the follower contributes about nothing: a full cook alone with a follower that stays served 6.00 in the smoke test of 2026-12-03 (log). Candidate cause, untested: under full cook the best response is the follower's own fridge → grill → serve chain, about 15 steps before any reward, which ε-greedy exploration rarely completes; under the other plans the follower's part pays off within about 5 steps. The consistency bonus targets exactly this chain, so the bonus setups are a test of this explanation.

## Addendum 2026-12-03: instant cooking

These runs used instant cooking. The standard kitchen now cooks a patty for 3 steps ([decision 0005](../../decisions/0005-cooking-time.md)), so these numbers describe the instant-cooking kitchen only.
