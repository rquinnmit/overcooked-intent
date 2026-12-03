# Q-learning training budget on the kitchen environment

**Question:** On the kitchen environment ([decision 0001](../../decisions/0001-kitchen-environment.md)), does tabular Q-learning with the settings of [q-learning-budget](../2026-12-02-q-learning-budget/README.md) bring the learned oracle follower within 95 % of value iteration's burgers served per episode at β = 5, ρ = 0, and which budget, 100k or 300k episodes, should the measurements use?

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** run `budget.py` in this folder.

## Plan (written before running)

- What I expect, and why: the observation grows from about 35,000 to about 300,000 indexable states (7^4 cell coordinates × 3 × 3 held items × 2 grill states × 7 last actions), so 100k episodes may no longer reach 95 % for the learned oracle; the plan-blind and belief-level followers at ρ > 0 needed 300k on the station environment and likely need at least that here.
- Success: the learned oracle reaches ≥ 0.95 of value iteration at β = 5, ρ = 0 at one of the two budgets, on training seeds 0 and 1. The budget for the measurements is the smaller one at which every follower's score at β = 5, ρ ∈ {0, 0.1} changes by less than 5 % of value iteration from 100k to 300k; otherwise 300k, with the change reported.
- Comparison point: value iteration (γ = 0.99) on the same seeded evaluation episodes.

## Setup

- Code: branch `kitchen`, the commit that adds this note.
- Followers: learned oracle, belief-level, plan-blind; β = 5; ρ ∈ {0, 0.1}; training seeds 0 and 1; 100k and 300k episodes; 1000 evaluation episodes, seed 3, as in `experiments/value_of_inference.py`.
- Command: `uv run python notes/experiments/2026-12-03-kitchen-budget/budget.py > notes/experiments/2026-12-03-kitchen-budget/budget.txt`

## Results

## Verdict

## Failed attempts

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `kitchen`, draft.
