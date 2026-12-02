# Value of inference: fraction-of-oracle table

**Question:** For each β ∈ {2, 5, 10} and ρ ∈ {0, 0.02, 0.1}, what fraction of the value-iteration oracle's stations per episode do the learned oracle, belief-level and plan-blind followers reach (documents/environment.md, Measurements item 1; issue #6)?

**Answer:** Open.

**Evidence:** none yet

**Status:** running

**Next:** read the table when the run finishes.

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

## Verdict

Provenance: Claude Opus 5.5 (agent), 2026-12-02, code at `bfbe75e` plus uncommitted seed changes, draft.
