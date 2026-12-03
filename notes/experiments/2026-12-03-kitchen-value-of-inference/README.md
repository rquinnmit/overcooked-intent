# How much of the plan's value inference recovers, across β and ρ

**Question:** In the kitchen with a 3-step cooking time, how does the fraction of the value of plan information that the QMDP follower recovers, (QMDP − plan-blind) / (plan-aware − plan-blind), change with leader rationality β and plan-switch probability ρ (issue #11; decisions 0006–0008)?

**Answer:** Both factors change it, by the Plan's criterion of non-overlapping intervals. Raising ρ lowers the fraction at β = 1.5, 2 and 5 (for example 0.985 at ρ = 0 against 0.781 at ρ = 0.02, β = 2), and raising β raises it at ρ = 0 (0.633, 0.925, 0.985, 0.995 for β = 1, 1.5, 2, 5) and at ρ = 0.05 (0.653 at β = 2 against 0.961 at β = 5). It is not monotone everywhere: at β = 1.5 it is 0.538 at ρ = 0.05 and 0.734 at ρ = 0.1, with overlapping intervals. Across the 15 resolved settings it ranges from 0.463 (β = 1, ρ = 0.02) to 0.995 (β = 5, ρ = 0). The value of plan information falls with ρ at every β and rises with β at every ρ, from 0.018 to 3.72 burgers per episode. These are the first run's numbers; the current result is the rerun in the second addendum, with the belief also conditioned on the leader's interact outcomes, which gives the same verdict and fractions from 0.551 to 0.995.

**Evidence:** 1000 paired episodes per follower and setting; first run (belief conditioned on actions only): [results/value_of_inference_kitchen_actions_only.csv](../../../results/value_of_inference_kitchen_actions_only.csv), [table.txt](table.txt), [figures/value_of_inference_actions_only.png](../../../figures/value_of_inference_actions_only.png); rerun with the belief also conditioned on the leader's interact outcomes (second addendum): [results/value_of_inference_kitchen_h100.csv](../../../results/value_of_inference_kitchen_h100.csv), [table_outcome_belief.txt](table_outcome_belief.txt), [figures/value_of_inference_h100.png](../../../figures/value_of_inference_h100.png).

**Status:** finished

**Next:** none planned; the researcher decides whether the gap or the fraction leads the presentation.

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
- Outputs: `results/value_of_inference_kitchen.csv` (one row per follower, setting and episode), `figures/value_of_inference.png`; renamed with the suffix `_actions_only` on 2026-12-03 when the rerun took these paths.

## Results

Run 2026-12-03 at 15:57 EST, 24 s on 16 processes, from `f08509f` plus the uncommitted issue #11 code, committed with these results. Mean burgers served per episode, value of plan information (gap) ± paired standard error, and the fraction recovered with its bootstrap 95 % interval, from [table.txt](table.txt):

| β | ρ | plan-aware | QMDP | plan-blind | gap ± SE | fraction [95 % interval] |
|---|---|---|---|---|---|---|
| 1 | 0 | 7.128 | 6.959 | 6.668 | 0.460 ± 0.027 | 0.633 [0.549, 0.715] |
| 1 | 0.02 | 6.799 | 6.689 | 6.594 | 0.205 ± 0.026 | 0.463 [0.262, 0.646] |
| 1 | 0.05 | 6.549 | 6.493 | 6.441 | 0.108 ± 0.021 | 0.481 [0.195, 0.702] |
| 1 | 0.1 | 6.454 | 6.405 | 6.436 | 0.018 ± 0.017 | not resolved |
| 1.5 | 0 | 8.646 | 8.573 | 7.675 | 0.971 ± 0.047 | 0.925 [0.901, 0.948] |
| 1.5 | 0.02 | 8.151 | 8.027 | 7.666 | 0.485 ± 0.040 | 0.744 [0.645, 0.845] |
| 1.5 | 0.05 | 7.803 | 7.676 | 7.528 | 0.275 ± 0.033 | 0.538 [0.384, 0.690] |
| 1.5 | 0.1 | 7.528 | 7.499 | 7.419 | 0.109 ± 0.018 | 0.734 [0.500, 0.978] |
| 2 | 0 | 9.315 | 9.294 | 7.881 | 1.434 ± 0.047 | 0.985 [0.970, 1.001] |
| 2 | 0.02 | 8.950 | 8.797 | 8.250 | 0.700 ± 0.044 | 0.781 [0.720, 0.842] |
| 2 | 0.05 | 8.595 | 8.455 | 8.191 | 0.404 ± 0.039 | 0.653 [0.551, 0.752] |
| 2 | 0.1 | 8.297 | 8.217 | 8.139 | 0.158 ± 0.022 | 0.494 [0.315, 0.675] |
| 5 | 0 | 10.618 | 10.599 | 6.898 | 3.720 ± 0.150 | 0.995 [0.992, 0.997] |
| 5 | 0.02 | 10.545 | 10.452 | 8.143 | 2.402 ± 0.106 | 0.961 [0.947, 0.973] |
| 5 | 0.05 | 10.351 | 10.289 | 8.775 | 1.576 ± 0.071 | 0.961 [0.942, 0.980] |
| 5 | 0.1 | 9.981 | 9.869 | 8.965 | 1.016 ± 0.045 | 0.890 [0.852, 0.927] |

Observations against the Plan:

- The gap falls as ρ rises at every β and rises with β at every ρ, as expected.
- At β = 5 the fraction is at least 0.95 for ρ ≤ 0.05, as expected.
- At β = 2 the fraction falls with ρ to 0.494 at ρ = 0.1, as expected. At β = 1.5 it falls to 0.538 at ρ = 0.05 and is 0.734 at ρ = 0.1, not below 0.5 as expected; the intervals at ρ = 0.05 and 0.1 overlap.
- At β = 1 the gap is resolved at ρ = 0.05 (0.108 ± 0.021), against the expectation; only ρ = 0.1 is unresolved. The design holds: 1 of 16 settings is unresolved.
- ρ changes the fraction at β = 1.5 (ρ = 0 against 0.05), 2 (ρ = 0 against 0.02) and 5 (ρ = 0 against 0.1): the intervals do not overlap. At β = 1 the intervals overlap.
- β changes the fraction: at ρ = 0, β = 1 against 1.5 and 1.5 against 2 do not overlap; at ρ = 0.05, β = 2 against 5 do not overlap.
- QMDP's loss against plan-aware is at most 0.169 burgers per episode (β = 1, ρ = 0). Every fraction below 0.8 has a gap under 1 burger.
- The interval at β = 2, ρ = 0 reaches 1.001: plan-aware is greedy on a discounted Q-table, not optimal for exactly 100 steps, so in some resamples QMDP scores above it.

## Verdict

The design meets its criterion: β and ρ each change how much of the plan's value inference recovers, and the gap is resolved in 15 of 16 settings. Inference recovers nearly all of it when the leader is near-rational and rarely switches (β = 5, ρ ≤ 0.05), and 0.48–0.73 of it when β ≤ 2 and ρ ≥ 0.05. The results do not show why; candidate causes are slower belief convergence at low β and the belief lagging each plan switch (see the belief estimate in [sweep-range](../2026-12-03-sweep-range/README.md)). One evaluation seed range, and the filter knows the true β and ρ.

## Addendum 2026-12-03

The Answer line was rewritten after a review found it overstated the trends against this note's own table: it read "falls as ρ rises at β = 1.5, 2 and 5 … and rises with β", but the fraction is equal at ρ = 0.02 and 0.05 for β = 5, rises from ρ = 0.05 to 0.1 at β = 1.5, and is lower at β = 2 than at β = 1.5 for ρ = 0.1. The table and Observations are unchanged.

## Addendum 2026-12-03 (second): rerun with the belief conditioned on interact outcomes

A code review found that the filter used only the leader's actions, not what its interacts did, although a leader interacts only at its own plan's target (for example, at the fridge a prep cook picks up a patty while a full cook does nothing). The researcher chose to condition on both. The rerun ran at 16:28 EST on branch `explain-inference`, with the same command, seeds and statistics; the first run's outputs were renamed with the suffix `_actions_only`. The plan-aware and plan-blind episodes are identical in the two runs (checked); only QMDP changes.

Fraction recovered, first run → rerun, from [table.txt](table.txt) and [table_outcome_belief.txt](table_outcome_belief.txt): β = 1: 0.633 → 0.739, 0.463 → 0.551, 0.481 → 0.583 (ρ = 0, 0.02, 0.05); β = 1.5: 0.925 → 0.939, 0.744 → 0.767, 0.538 → 0.564, 0.734 → 0.780; β = 2: 0.985 → 0.988, 0.781 → 0.786, 0.653 → 0.681, 0.494 → 0.551; β = 5: unchanged to three decimals. β = 1, ρ = 0.1 stays unresolved.

The Plan's criterion gives the same verdict: ρ lowers the fraction at β = 1.5 (ρ = 0 [0.916, 0.960] against 0.05 [0.423, 0.702]), 2 (ρ = 0 [0.973, 1.003] against 0.02 [0.723, 0.847]) and 5; β raises it at ρ = 0 (β = 1 [0.663, 0.819] < 1.5 [0.916, 0.960] < 2 [0.973, 1.003]) and at ρ = 0.05 (β = 2 [0.583, 0.783] < 5 [0.942, 0.980]). The resolved fractions now range from 0.551 (β = 1, ρ = 0.02, and β = 2, ρ = 0.1) to 0.995 (β = 5, ρ = 0). The rerun is the current result.

## Addendum 2026-12-03 (episode length)

Episodes became 150 steps ([decision 0009](../../decisions/0009-episode-length-150.md)). This note's 100-step outputs were renamed with the suffix `_h100` and its links updated; the 150-step rerun is [rerun-150-steps](../2026-12-03-rerun-150-steps/README.md).

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `value-iteration-measure`, draft.
