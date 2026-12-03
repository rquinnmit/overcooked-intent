# Where in β and ρ the plan matters

**Question:** Over which leader rationality β and plan-switch probability ρ does knowing the leader's plan change the follower's score, and does the QMDP rule recover that value, in the kitchen with a 3-step cooking time (issue #10)?

**Answer:** The value of plan information, plan-aware − plan-blind, is at most 0.14 burgers per episode at β ≤ 0.5 and at most 0.05 at ρ = 0.3 for every β; β = 10 is within 0.15 of β = 5 everywhere. The fraction of it that QMDP recovers varies most at β = 1.5 and 2 (0.92 to 0.41 and 0.98 to 0.25 as ρ goes from 0 to 0.1) and is 0.87–1.00 at β ≥ 3. A rough estimate from 200 episodes and one seed.

**Evidence:** [gap_grid_run1.txt](gap_grid_run1.txt), [gap_grid_run2.txt](gap_grid_run2.txt), [belief_grid.txt](belief_grid.txt).

**Status:** finished

**Next:** the sweep of [decision 0007](../../decisions/0007-sweep-grid.md), with more episodes.

## Plan

Departure from the template: this was a quick estimate for a discussion with the researcher, and no plan was written before running. It informed the choice of sweep values and nothing is judged against it.

## Setup

- Code: main at `b7e1b89` (cooking time 3, the default), horizon 100.
- [gap_grid.py](gap_grid.py): for each β and ρ, value iteration gives the plan-aware Q-table Q(s, a, p) (about 12 s per setting). Three followers act on it: plan-aware (the true plan), QMDP (the exact filter's belief) and plan-blind (QMDP with the belief fixed at 1/3 per plan). 200 episodes each, evaluation seed 1000, the same seeds for all three. The filter knows the true β and ρ. Run 1 covered β ∈ {0.2, 0.5, 1, 2, 5, 10} × ρ ∈ {0, 0.02, 0.05, 0.1, 0.3}, run 2 β ∈ {1.5, 3} × ρ ∈ {0, 0.02, 0.05, 0.1}.
- [belief_grid.py](belief_grid.py): the mean belief on the true plan over steps 1–100 with a uniformly random follower, 100 episodes, from `experiments/belief_accuracy.py`. Its output was printed to the terminal and copied into belief_grid.txt.
- Commands, from the project root: `uv run python notes/experiments/2026-12-03-sweep-range/gap_grid.py` and `.../belief_grid.py`.

## Results

Value of plan information (plan-aware − plan-blind, burgers per episode) / fraction recovered by QMDP, (QMDP − plan-blind) / (plan-aware − plan-blind), from the two gap_grid files:

| β | ρ = 0 | 0.02 | 0.05 | 0.1 | 0.3 |
|---|---|---|---|---|---|
| 0.5 | 0.14 / 0.71 | 0.04 / −1.14 | 0.02 / −1.80 | −0.00 / 4.00 | −0.00 / −0.00 |
| 1 | 0.38 / 0.61 | 0.29 / 0.25 | 0.00 / – | 0.00 / −8.00 | −0.01 / 3.00 |
| 1.5 | 0.97 / 0.92 | 0.62 / 0.69 | 0.25 / 0.66 | 0.08 / 0.41 | |
| 2 | 1.21 / 0.98 | 0.82 / 0.82 | 0.31 / 0.65 | 0.10 / 0.25 | 0.04 / 0.57 |
| 3 | 2.86 / 1.00 | 2.08 / 0.98 | 1.43 / 0.93 | 0.75 / 0.93 | |
| 5 | 3.00 / 1.00 | 2.46 / 0.99 | 1.43 / 0.95 | 0.97 / 0.87 | 0.05 / 1.18 |
| 10 | 2.89 / 1.00 | 2.49 / 0.99 | 1.34 / 0.98 | 0.94 / 0.93 | 0.05 / 1.30 |

β = 0.2 gives |gap| ≤ 0.04 at every ρ. Where the gap is below about 0.3, the fraction takes values from −8 to 4, so 200 episodes cannot measure it there.

The plan-blind score rises with ρ at β = 5, from 7.71 at ρ = 0 to 9.77 at ρ = 0.3, so the gap shrinks from both sides. Unexplained; a candidate is that under frequent switches the plan-aware Q-values already average over the plans.

Mean belief on the true plan falls from 0.967 at β = 5, ρ = 0 to 0.680 at ρ = 0.02 and 0.486 at ρ = 0.1 (belief_grid.txt).

## Verdict

The plan matters, and inference partly fails, at β between about 1 and 2 and ρ between 0.02 and 0.1. Outside this region the gap is near zero (β ≤ 0.5, ρ = 0.3) or QMDP recovers nearly all of it (β ≥ 3, ρ ≤ 0.05). This does not show standard errors, which the sweep needs before any fraction is compared.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `b7e1b89`, draft.
