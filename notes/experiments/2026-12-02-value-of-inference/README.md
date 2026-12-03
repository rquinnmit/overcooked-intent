# Value of inference: fraction-of-oracle table

**Question:** For each β ∈ {2, 5, 10} and ρ ∈ {0, 0.02, 0.1}, what fraction of the value-iteration oracle's stations per episode do the learned oracle, belief-level and plan-blind followers reach (documents/environment.md, Measurements item 1; issue #6)?

**Answer:** At ρ = 0 and ρ = 0.02, the belief-level follower scores 0.09–0.47 above the plan-blind follower at every β, so inference pays. At ρ = 0.1 the gain is gone: belief-level is above plan-blind only at β = 2 (by 0.05), equal within training noise at β = 5, and below it at β = 10 (by 0.055, against a seed standard deviation of 0.054). The learned oracle follower is above belief-level by 0.03–0.07 at ρ = 0, and its 0.963 at β = 5 meets the 95 % tolerance.

**Evidence:** 3 training seeds × 300k episodes per follower, 1000 evaluation episodes each; [results/value_of_inference.csv](../../../results/value_of_inference.csv).

**Status:** finished

**Next:** issue #7 adds the most-likely-plan and QMDP rows, which use the value-iteration Q-table and need no training.

## Plan (written before running, 2026-12-02 10:45 EST)

- What I expect, and why: belief-level above plan-blind wherever the oracle's best response differs by plan (β ≥ 2 at ρ = 0), with the gap shrinking as ρ grows, because frequent switching makes the plan less predictable for both. Learned oracle at or above belief-level.
- What counts as success or failure: a gap between two followers counts only when it exceeds the larger of their standard deviations over the 3 training seeds. The learned oracle must reach ≥ 0.95 at β = 5, ρ = 0 (the user's tolerance).
- Comparison point: the value-iteration oracle, evaluated on the same seeded episodes.

## Setup

- Code: `experiments/value_of_inference.py` with training seeds 0, 1, 2, evaluation seed 3, 300k training episodes, 1000 evaluation episodes; committed with this note's results.
- Command: `uv run python experiments/value_of_inference.py`
- Output: `results/value_of_inference.csv` (one row per follower, β, ρ and training seed).
- Training settings from [2026-12-02-q-learning-budget](../2026-12-02-q-learning-budget/README.md). Default reward only; reward setups are not part of issue #6.

## Results

Run 2026-12-02 10:44–14:51 EST, 4 h 7 min on 18 processes. Fraction of the value-iteration oracle's stations per episode, mean ± standard deviation over training seeds 0–2, as printed by the script from [results/value_of_inference.csv](../../../results/value_of_inference.csv):

| β | ρ | learned oracle | belief-level | plan-blind |
|---|---|---|---|---|
| 2 | 0 | 0.931 ± 0.001 | 0.864 ± 0.006 | 0.518 ± 0.006 |
| 2 | 0.02 | 0.941 ± 0.011 | 0.849 ± 0.012 | 0.755 ± 0.024 |
| 2 | 0.1 | 0.806 ± 0.032 | 0.818 ± 0.011 | 0.766 ± 0.030 |
| 5 | 0 | 0.963 ± 0.009 | 0.930 ± 0.002 | 0.461 ± 0.014 |
| 5 | 0.02 | 0.874 ± 0.024 | 0.851 ± 0.014 | 0.599 ± 0.053 |
| 5 | 0.1 | 0.856 ± 0.005 | 0.845 ± 0.030 | 0.861 ± 0.007 |
| 10 | 0 | 0.971 ± 0.008 | 0.941 ± 0.000 | 0.502 ± 0.060 |
| 10 | 0.02 | 0.892 ± 0.013 | 0.844 ± 0.007 | 0.627 ± 0.029 |
| 10 | 0.1 | 0.883 ± 0.003 | 0.813 ± 0.054 | 0.868 ± 0.008 |

The value-iteration oracle scored 59.9–79.1 stations per episode (same CSV). At β = 5, ρ = 0 the learned oracle's seeds scored 0.952, 0.970 and 0.965. At β = 10, ρ = 0.1, belief-level seed 0 scored 0.752 against 0.835 and 0.851 for seeds 1 and 2.

## Verdict

Against the plan's criterion (a gap counts when it exceeds the larger of the two seed standard deviations):

- Belief-level above plan-blind: holds at ρ = 0 and 0.02 for every β, and at β = 2, ρ = 0.1. Does not hold at β = 5, ρ = 0.1 (no gap) or β = 10, ρ = 0.1 (plan-blind above, by a margin barely over the criterion and driven by belief-level seed 0).
- The gap shrinks as ρ grows, as expected. That it reaches zero or below at ρ = 0.1 was not expected; unexplained. Candidate causes: at ρ = 0.1 the plan switches every 10 steps on average, so the belief rarely reaches high confidence; the belief-level table is 9× larger than plan-blind's and may still be undertrained.
- Learned oracle at or above belief-level: holds except at β = 2, ρ = 0.1, where the two are equal within noise.
- The learned oracle meets the 95 % tolerance at β = 5, ρ = 0 (mean 0.963, lowest seed 0.952) and at β = 10, ρ = 0 (0.971), but not at the other settings (0.81–0.94). The comparison of belief-level against the oracle measures "what uncertainty costs" only up to this learning error.

Three seeds give a rough estimate of the standard deviation, so gaps near the criterion (β = 10, ρ = 0.1; β = 5, ρ = 0.02 oracle vs belief-level) are weak evidence either way.

Provenance: Claude Opus 5.5 (agent), 2026-12-02, code at `2c18947` plus the uncommitted seed changes to `experiments/value_of_inference.py`, committed with this note; draft.

## Addendum 2026-12-03: superseded

These results are from the station-completion environment, which the burger kitchen replaced on 2026-12-03 ([decision 0001](../../decisions/0001-kitchen-environment.md)). They do not describe the current environment.
