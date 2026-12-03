# Every kitchen measurement at 150-step episodes

**Question:** With episodes of 150 steps ([decision 0009](../../decisions/0009-episode-length-150.md)), what are the value-of-inference sweep, the explanation analysis and the sabotage check, and do their conclusions match the 100-step runs?

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** run the four scripts below.

## Plan (written before running)

- What I expect, and why: the [horizon-check](../2026-12-03-horizon-check/README.md) compared 100 and 200 steps on the same seeds. From it I expect, at 150 steps: the value of plan information per 100 steps within 0.3 burgers of its 100-step value in every setting; at ρ > 0, every fraction recovered inside its 100-step 95 % interval (second addendum of [kitchen-value-of-inference](../2026-12-03-kitchen-value-of-inference/README.md)); at ρ = 0, fractions at or above their 100-step values (β = 1: between 0.739 and 0.893). For the [explanation analysis](../2026-12-03-explain-inference/README.md), the same verdicts: most of QMDP's regret on steps with b_true < 0.5, and the share of such steps not ranking the fraction lost across β (Spearman below 0.8). For the [sabotage check](../2026-12-03-sabotage-check/README.md), QMDP and plan-blind serve 0 burgers at β = 5, ρ = 0.
- What counts as a changed conclusion: any ρ > 0 fraction outside its 100-step interval, or a different verdict on any of the explanation's predictions 1a–2b, or nonzero burgers for QMDP or plan-blind against the saboteur at β = 5.
- Comparison point: the 100-step runs, whose outputs were renamed with the suffix `_h100`.

## Setup

- Code: branch `horizon-150`, `GridworldEnv` default horizon 150; otherwise as the 100-step runs (same seeds, followers, belief with interact outcomes, statistics).
- Commands: `uv run python experiments/value_of_inference.py`, `uv run python experiments/explain_inference.py`, `uv run python notes/experiments/2026-12-03-sabotage-check/sabotage.py`, `uv run python experiments/simulator.py`.
- Outputs: `results/value_of_inference_kitchen.csv`, `figures/value_of_inference.png`, `results/explain_inference.csv`, `results/explain_inference_regret_by_belief.csv`, `figures/explain_inference.png`, the printed outputs in this folder.

## Results

## Verdict

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `horizon-150`, draft.
