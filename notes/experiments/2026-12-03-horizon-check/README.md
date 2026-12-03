# Does a longer episode change the sweep's conclusions?

**Question:** If episodes last 200 steps instead of 100, do the value of plan information (plan-aware − plan-blind) and the fraction QMDP recovers change, beyond scaling with length?

**Answer:** Only at ρ = 0. The gap per 100 steps changes by at most 0.54 burgers (β = 5, ρ = 0: 3.720 → 4.258), and at ρ > 0 the fraction recovered at 200 steps lies inside its 100-step 95 % interval in all 11 settings resolved at 100 steps. At ρ = 0 the fraction rises (β = 1: 0.739 → 0.893; β = 1.5: 0.939 → 0.981), because QMDP's loss is mostly the one-time cost of identifying the plan at the start, which a longer episode spreads over more steps. Doubling the length raises the gap's t-statistic by 1.13–1.72× in those settings, at most what doubling the episodes would give (√2 ≈ 1.41 on average).

**Evidence:** [table.txt](table.txt) and [scores.txt](scores.txt) (each follower's mean burgers at both lengths, from an identical rerun), printed from a scratch CSV of 96 000 episodes that was not kept; [horizon.py](horizon.py) regenerates it.

**Status:** finished

**Next:** the researcher decides the episode length.

## Plan

Departure from the template: a quick check asked by the researcher during a discussion; no plan was written before running.

## Setup

- Code: main at `1a10f3d`; [horizon.py](horizon.py) runs the sweep's followers (plan-aware, QMDP, plan-blind) with `GridworldEnv(horizon=100 or 200)` on the sweep's grid and seeds, 1000 episodes each, and summarizes with `experiments/value_of_inference.py`'s `summary`. The belief conditions on actions and interact outcomes. Value iteration is unchanged (γ = 0.99, no horizon).
- Command: `uv run python notes/experiments/2026-12-03-horizon-check/horizon.py <out.csv>`

## Results

Every follower serves more than twice as many burgers in 200 steps as in 100, by 0.57 to 2.04 burgers ([scores.txt](scores.txt)), consistent with a fixed start-up time before the first burger and an unfinished burger at the end. At β = 5, ρ = 0 the plan-aware follower serves 23.240 against plan-blind's 14.723 at 200 steps (10.618 against 6.898 at 100).

See [table.txt](table.txt): columns 100 and 200 are the horizons. β = 1, ρ = 0.1 becomes resolved at 200 steps (gap 0.103, t = 3.4), with fraction 0.282 and interval [−0.359, 0.691]. The largest move at ρ > 0 is β = 1.5, ρ = 0.1 (0.780 → 0.605), still inside the 100-step interval [0.557, 1.020].

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `1a10f3d`, draft.
