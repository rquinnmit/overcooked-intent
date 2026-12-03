# Q-learning settings and training budget

**Question:** Which tabular Q-learning settings bring the learned oracle follower (Q-learning on the oracle wrapper's observation) within 95 % of the value-iteration oracle's stations per episode at β = 5, ρ = 0, and is 100k training episodes enough for the other followers?

**Answer:** A per-visit learning rate α = max(0.01, n(s,a)^−0.8) with ε decaying linearly from 1 to 0.05 over 100k episodes reaches 96.7–97.3 % at β = 5, ρ = 0. 100k episodes is not enough for the plan-blind and belief-level followers at ρ > 0: at 300k their scores rise by up to 13 stations per episode.

**Evidence:** single training seeds per setting, 200 or 1000 evaluation episodes; records in this folder.

**Status:** finished

**Next:** the 3-seed, 300k-episode table in [2026-12-02-value-of-inference](../2026-12-02-value-of-inference/README.md).

## Setup

- Code: commit `8217679` plus the uncommitted `src/intent_rl/learning.py` of the day; the final settings are in `bfbe75e`.
- Training seed 0 unless a row names another; evaluation seed 1. Each training episode is H = 100 steps, γ = 0.99.
- The value-iteration oracle scored 77.53 stations per episode at β = 5, ρ = 0 over 200 evaluation episodes (seed 1). This number came from the assertion message of `test_learned_oracle_follower_scores_within_5_percent_of_value_iteration` and was not saved; the third column of both sweep files divides by it.
- Scripts: `sweep1_constant_alpha.py` (used the `train` of the day, constant α, since replaced), `sweep2_visit_alpha.py` (a local `train` with the per-visit rate), `budget_300k.py` (used `experiments/value_of_inference.py` as of `bfbe75e` plus the follower renaming).

## Results

1. Constant α, learned oracle at β = 5, ρ = 0 ([sweep1_constant_alpha.txt](sweep1_constant_alpha.txt); tuple = episodes, α, final ε). The best was 72.8 stations (0.939) at 100k, α = 0.3, final ε = 0.05. Scores were not monotonic in training length: at α = 0.3, final ε = 0.05, 200k episodes scored 64.6 (0.833). A 20k-episode run scored 54.83 (from the failing test's assertion message, not saved).
2. Per-visit α, learned oracle at β = 5, ρ = 0 ([sweep2_visit_alpha.txt](sweep2_visit_alpha.txt); tuple = episodes, ω, minimum α, seed; final ε = 0.05). ω = 0.8 at 100k scored 0.967 and 0.973 on seeds 0 and 1. 200k did not improve on 100k.
3. 100k vs 300k at β = 5, training seed 0, 1000 evaluation episodes ([table_100k_seed0.csv](table_100k_seed0.csv), [budget_300k.txt](budget_300k.txt)):

| ρ | Follower | 100k | 300k |
|---|---|---|---|
| 0.02 | learned oracle | 67.99 | 67.12 |
| 0.02 | belief-level | 63.49 | 63.04 |
| 0.02 | plan-blind | 36.64 | 46.16 |
| 0.1 | learned oracle | 58.82 | 56.59 |
| 0.1 | belief-level | 44.47 | 57.76 |
| 0.1 | plan-blind | 47.80 | 56.36 |

## Verdict

The per-visit learning rate meets the 95 % tolerance at β = 5, ρ = 0. The 100k table (`bfbe75e`) is not converged for the plan-blind and belief-level followers, and its result that plan-blind beats belief-level at ρ = 0.1 does not hold at 300k. At ρ > 0 the learned oracle follower stays at about 0.85–0.91 of value iteration at both budgets; unexplained. Candidate causes: its observation lacks the leader's visited stations, which value iteration uses; single-seed noise.

## Failed attempts

- Constant α ∈ {0.1, 0.3} up to 200k episodes: does not reach 95 % reliably and is not monotonic in budget.
- Final ε = 0.01 with the per-visit rate (100k, seed 0): 73.475 stations, 94.8 % (from the failing test's assertion message, not saved).

## Addendum 2026-12-03

The Q-learning measurement moved from `experiments/value_of_inference.py` to `experiments/learned_followers.py` (issue #11), so this note's script now finds `score` there; change its import to rerun it.

Provenance: Claude Opus 5.5 (agent), 2026-12-02, commits `8217679`–`bfbe75e`, draft.

## Addendum 2026-12-03: superseded

These results are from the station-completion environment, which the burger kitchen replaced on 2026-12-03 ([decision 0001](../../decisions/0001-kitchen-environment.md)). They do not describe the current environment.
