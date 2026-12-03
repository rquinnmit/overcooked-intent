# Most-likely-plan and QMDP rules in the fraction-of-oracle table

**Question:** What fraction of the value-iteration oracle's stations per episode do the most-likely-plan rule and the QMDP rule reach, for β ∈ {2, 5, 10} and ρ ∈ {0, 0.02, 0.1} (documents/environment.md, Learner and decision rules and Measurements item 1; issue #7)?

**Answer:** Both rules reach 0.973–0.992 at every β and ρ, above the learned oracle, belief-level and plan-blind followers at every setting. At ρ = 0.1, where the belief-level follower is no better than plan-blind, the rules stay at 0.973–0.988, so the filter's belief carries enough plan information at ρ = 0.1 to score near the oracle.

**Evidence:** one deterministic policy per rule, 1000 evaluation episodes on the same seeds as the other rows; [results/value_of_inference.csv](../../../results/value_of_inference.csv) and the printed [table.txt](table.txt).

**Status:** finished

**Next:** the open question of [2026-12-02-value-of-inference](../2026-12-02-value-of-inference/README.md), why belief-level gains nothing at ρ = 0.1.

## Plan

Not written before running: the rows were computed and seen before this note existed, which departs from the notes' plan-first rule. No success criterion was fixed in advance; the acceptance criterion of issue #7 only asks that the rows exist.

## Setup

- Rules: `Oracle.act_most_likely` (greedy on Q(s, a, p) for the belief's most likely plan) and `Oracle.act_qmdp` (argmax over a of Σ_p b(p) Q(s, a, p)) in `src/intent_rl/oracle.py`. Both read the leader's visited stations from the belief filter, not from the leader.
- The value-iteration Q-table and the filter use the leader's β and ρ, so the belief is exact.
- Command: `uv run python experiments/value_of_inference.py --followers "most-likely-plan rule" "QMDP rule"`, which recomputes the value-iteration oracle and these two rows and keeps the learned rows of the saved table; the recomputed value-iteration scores equal the saved ones.
- Default reward only.

## Results

Fraction of the value-iteration oracle's stations per episode, from [table.txt](table.txt); the rules have no training seeds, so no standard deviation:

| β | ρ | most-likely-plan rule | QMDP rule | belief-level (for comparison) |
|---|---|---|---|---|
| 2 | 0 | 0.986 | 0.987 | 0.864 |
| 2 | 0.02 | 0.986 | 0.988 | 0.849 |
| 2 | 0.1 | 0.986 | 0.987 | 0.818 |
| 5 | 0 | 0.989 | 0.976 | 0.930 |
| 5 | 0.02 | 0.984 | 0.985 | 0.851 |
| 5 | 0.1 | 0.973 | 0.983 | 0.845 |
| 10 | 0 | 0.992 | 0.975 | 0.941 |
| 10 | 0.02 | 0.987 | 0.989 | 0.844 |
| 10 | 0.1 | 0.984 | 0.988 | 0.813 |

## Verdict

- What uncertainty costs, measured with the exact Q-table: at most 0.027 of the oracle's score for either rule. The gap between the belief-level follower and the oracle (0.06–0.19) is therefore mostly learning error, not missing plan information.
- At ρ = 0.1 the rules are 0.13–0.18 above belief-level. This rules out "the belief rarely reaches useful confidence at ρ = 0.1" as the whole cause of belief-level's lost gain. Still unexplained; the remaining candidate from the value-of-inference note is undertraining of the belief-level Q-table.
- QMDP is below the most-likely-plan rule at ρ = 0 for β = 5 (0.976 vs 0.989) and β = 10 (0.975 vs 0.992), and above it at ρ = 0.1 for β = 5 (0.983 vs 0.973). Unexplained. Evaluation noise is not measured (one evaluation seed), so differences of about 0.01 between the rules may be noise.

Provenance: Claude Opus 5.5 (agent), 2026-12-02, code at `3722386` plus the uncommitted issue #7 changes, committed with this note; draft.

## Addendum 2026-12-03: superseded

These results are from the station-completion environment, which the burger kitchen replaced on 2026-12-03 ([decision 0001](../../decisions/0001-kitchen-environment.md)). They do not describe the current environment.
