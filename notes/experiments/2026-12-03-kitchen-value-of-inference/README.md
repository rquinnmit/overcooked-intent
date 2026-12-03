# How much of the plan's value inference recovers, across β and ρ

**Question:** In the kitchen with a 3-step cooking time, how does the fraction of the value of plan information that the QMDP follower recovers, (QMDP − plan-blind) / (plan-aware − plan-blind), change with leader rationality β and plan-switch probability ρ (issue #11; decisions 0006–0008)?

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** run `experiments/value_of_inference.py`.

## Plan (written before running)

- What I expect, and why: the [sweep-range](../2026-12-03-sweep-range/README.md) estimate (200 episodes, other seeds) predicts that the value of plan information, plan-aware − plan-blind, falls as ρ rises at every β and rises with β. QMDP recovers at least 0.95 of it at β = 5 for ρ ≤ 0.05. At β = 1.5 and 2 the fraction falls as ρ rises, to below 0.5 at ρ = 0.1. At β = 1 the gap cannot be told apart from zero for ρ ≥ 0.05.
- What counts as a finding: a factor changes how much inference recovers if, with the other factor held fixed, two of its values give fractions whose bootstrap 95 % intervals do not overlap. The fraction is reported only where the gap's 95 % interval, mean ± 1.96 paired standard errors, is above zero.
- What counts as failure of the design: the gap is unresolved in more than half of the 16 settings, which would mean the grid of [decision 0007](../../decisions/0007-sweep-grid.md) misses the region where the plan matters.
- Comparison point: the three followers within each setting, on the same episode seeds; the sweep-range estimates for the expected shape.

## Setup

- Code: branch `value-iteration-measure` (issue #11), `experiments/value_of_inference.py`; cooking time 3, horizon 100, one reward (+1 per burger served).
- Followers: plan-aware (value iteration, true plan), QMDP (the exact filter's belief, which knows the true β and ρ), plan-blind (QMDP with the belief fixed at 1/3 per plan), all greedy on one value-iteration Q-table per setting (γ = 0.99).
- Grid: β ∈ {1, 1.5, 2, 5} × ρ ∈ {0, 0.02, 0.05, 0.1}; 1000 episodes per follower and setting, episode seeds 3 000 000 to 3 000 999, shared by the three followers.
- Statistics: paired standard error of the per-episode gap; the fraction's interval from 2000 bootstrap resamples of episodes, generator seed 0.
- Command: `uv run python experiments/value_of_inference.py`
- Outputs: `results/value_of_inference_kitchen.csv` (one row per follower, setting and episode), `figures/value_of_inference.png`.

## Results

## Verdict

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `value-iteration-measure`, draft.
