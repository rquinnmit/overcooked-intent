# Every kitchen measurement at 150-step episodes

**Question:** With episodes of 150 steps ([decision 0009](../../decisions/0009-episode-length-150.md)), what are the value-of-inference sweep, the explanation analysis and the sabotage check, and do their conclusions match the 100-step runs?

**Answer:** The conclusions hold at 150 steps. At ρ > 0, all 11 fractions recovered that were resolved at 100 steps lie inside their 100-step intervals; the ρ = 0 fractions rose (β = 1: 0.739 → 0.852); the explanation's five predictions get the same verdicts; and against the saboteur QMDP and plan-blind still serve 0 burgers at β = 5. One prediction failed: the value of plan information per 100 steps rose by 0.359 burgers at β = 5, ρ = 0, above the predicted 0.3; it stayed within 0.15 elsewhere. The fraction QMDP recovers now ranges from 0.359 (β = 1, ρ = 0.1, newly resolved, interval [−0.533, 0.922]) and 0.610 to 0.998.

**Evidence:** [value_of_inference.txt](value_of_inference.txt) with [results/value_of_inference_kitchen.csv](../../../results/value_of_inference_kitchen.csv); [comparison.txt](comparison.txt) against the 100-step run; [explain_inference.txt](explain_inference.txt) with [results/explain_inference.csv](../../../results/explain_inference.csv); [sabotage.txt](sabotage.txt); [value_iteration_curve.txt](value_iteration_curve.txt) with [results/value_iteration_curve.csv](../../../results/value_iteration_curve.csv) and [figures/value_iteration.png](../../../figures/value_iteration.png).

**Status:** finished

**Next:** none; the 150-step runs are the current results.

## Plan (written before running)

- What I expect, and why: the [horizon-check](../2026-12-03-horizon-check/README.md) compared 100 and 200 steps on the same seeds. From it I expect, at 150 steps: the value of plan information per 100 steps within 0.3 burgers of its 100-step value in every setting; at ρ > 0, every fraction recovered inside its 100-step 95 % interval (second addendum of [kitchen-value-of-inference](../2026-12-03-kitchen-value-of-inference/README.md)); at ρ = 0, fractions at or above their 100-step values (β = 1: between 0.739 and 0.893). For the [explanation analysis](../2026-12-03-explain-inference/README.md), the same verdicts: most of QMDP's regret on steps with b_true < 0.5, and the share of such steps not ranking the fraction lost across β (Spearman below 0.8). For the [sabotage check](../2026-12-03-sabotage-check/README.md), QMDP and plan-blind serve 0 burgers at β = 5, ρ = 0.
- What counts as a changed conclusion: any ρ > 0 fraction outside its 100-step interval, or a different verdict on any of the explanation's predictions 1a–2b, or nonzero burgers for QMDP or plan-blind against the saboteur at β = 5.
- Comparison point: the 100-step runs, whose outputs were renamed with the suffix `_h100`.

## Setup

- Code: branch `horizon-150`, `GridworldEnv` default horizon 150; otherwise as the 100-step runs (same seeds, followers, belief with interact outcomes, statistics).
- Commands: `uv run python experiments/value_of_inference.py`, `uv run python experiments/explain_inference.py`, `uv run python notes/experiments/2026-12-03-sabotage-check/sabotage.py`, `uv run python experiments/simulator.py`.
- Outputs: `results/value_of_inference_kitchen.csv`, `figures/value_of_inference.png`, `results/explain_inference.csv`, `results/explain_inference_regret_by_belief.csv`, `figures/explain_inference.png`, the printed outputs in this folder.

## Results

Run 2026-12-03 from 17:19 EST on branch `horizon-150` (commit `3284a9e` plus the uncommitted value-iteration curve script), committed with these results. The simulator page was regenerated at 150 steps, and the value-iteration figure (documents/visuals.md, figure 8) was made here for the first time.

- Sweep ([value_of_inference.txt](value_of_inference.txt)): plan-aware serves 10.0–17.0 burgers per episode; the value of plan information is 0.064 (β = 1, ρ = 0.1) to 6.118 (β = 5, ρ = 0); all 16 settings are now resolved.
- Against the 100-step run ([comparison.txt](comparison.txt)): the value of plan information per 100 steps changed by at most 0.146 except at β = 5, ρ = 0 (+0.359); the 11 ρ > 0 fractions resolved at 100 steps are all inside their 100-step intervals; the ρ = 0 fractions are 0.852, 0.976, 0.989 and 0.998 for β = 1, 1.5, 2, 5, each at or above its 100-step value.
- Explanation ([explain_inference.txt](explain_inference.txt)): 1a fails (minimum low-to-high-belief regret ratio 6.8); 1b fails (Spearman 0.650); 1c holds where defined (median delay at ρ = 0: 21, 12, 10, 8; at ρ = 0.02: 30, 16, 15, 12; infinite at ρ ≥ 0.05); 2a fails (Spearman 0.732); 2b fails (disagreement at β = 5: 0.216, 0.084, 0.092, 0.045). Same verdicts as at 100 steps.
- Sabotage ([sabotage.txt](sabotage.txt)): at β = 5, ρ = 0 the reference follower serves 5.00 and QMDP and plan-blind 0 in every episode; at β = 2, ρ = 0.05, QMDP 2.06 and plan-blind 0.74 against 5.07.
- Value-iteration curve ([value_iteration_curve.txt](value_iteration_curve.txt)), QMDP at ρ = 0, 500 episodes per checkpoint: 0.81–1.19 burgers after 1 iteration, 6.40–8.91 after 8, 10.09–16.72 after 15, and within 0.06 of the final score from 50 iterations on (final 11.07, 13.47, 14.41, 17.02 for β = 1, 1.5, 2, 5); the Bellman residual is still above 1e-4 at 500 iterations and about 1e-9 at 2000.

## Verdict

No conclusion changed. The one failed prediction, a larger gap per step at β = 5, ρ = 0, matches the horizon check's direction (+0.54 per 100 steps at 200 steps there) and does not touch the fraction, which rose from 0.995 to 0.998.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `horizon-150`, draft.
