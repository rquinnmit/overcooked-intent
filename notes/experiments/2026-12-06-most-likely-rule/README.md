# The most-likely-plan rule on the kitchen sweep

**Question:** On the kitchen at 150 steps, does the most-likely-plan rule recover the same fraction of the value of plan information as QMDP across β ∈ {1, 1.5, 2, 5} × ρ ∈ {0, 0.02, 0.05, 0.1}? That is, does the main result depend on QMDP specifically ([decision 0006](../../decisions/0006-qmdp-followers.md), "Revisit if"; [decision 0008](../../decisions/0008-measures.md))?

**Answer:** Mostly, but not by the criterion fixed in advance. The most-likely-plan rule beats plan-blind in 14 of 16 settings and follows QMDP's pattern across β and ρ, but scores at or below QMDP in 15 of 16, and the rank correlation of the two rules' fractions is 0.788, just under the 0.8 set before running. The gap is largest where the leader is noisy and the belief stays split: at β = 1, ρ = 0 the most-likely rule recovers 0.217 of the value of plan information against QMDP's 0.852. The main result comes from inference, but QMDP's hedging across plans adds to it when the belief is uncertain.

**Evidence:** [most_likely_rule.py](most_likely_rule.py), printed [output.txt](output.txt), per-episode scores in [results/most_likely_rule.csv](../../../results/most_likely_rule.csv).

**Status:** finished

## Plan (written before running)

- Why: the course's evaluation lecture (L19, Tip 2) asks whether a result comes from the change being studied (the belief) or from an incidental choice (the decision rule). The only earlier check, [decision-rules](../2026-12-02-decision-rules/README.md), was on the superseded station-completion environment, where both rules reached 0.973–0.992 of the oracle.
- What I expect: at ρ = 0 both rules within 0.05 of each other in every β (a stable belief makes hedging unnecessary). At ρ > 0 and β ≤ 2, the most-likely-plan rule below QMDP, because QMDP hedges while the belief is split after a switch; by how much I do not know.
- What counts as "the pattern holds": across the settings where the fraction is resolved for both rules, the Spearman rank correlation between the two rules' fractions is at least 0.8, and the most-likely-plan fraction is above 0 (beats plan-blind) wherever QMDP's is.
- Comparison point: QMDP and plan-blind on the same seeds; plan-aware as the ceiling.

## Setup

- Code: `PlanAwareQ.act_most_likely` (greedy on Q(s, a, p) for the belief's most likely plan, ties to the first listed plan) beside `act_qmdp`, `act` and `act_blind`, all on the same value-iteration Q-table per setting.
- Seeds and statistics as `experiments/value_of_inference.py`: 1000 evaluation episodes per setting on the same episode seeds for all four followers, fraction = (rule − plan-blind) / (plan-aware − plan-blind) with a 2000-resample percentile bootstrap 95 % interval, and the paired difference most-likely − QMDP with its standard error.
- Command: `uv run python notes/experiments/2026-12-06-most-likely-rule/most_likely_rule.py > notes/experiments/2026-12-06-most-likely-rule/output.txt`

## Results

Run 2026-12-06 on branch `most-likely-rule`. A first run printed fractions in place of the QMDP and most-likely burger columns of the first table (a column-name clash in the script); the fraction and difference tables were unaffected. The script was fixed and rerun on the same seeds, and its plan-aware and plan-blind scores match `results/value_of_inference_kitchen.csv` exactly.

- Fraction recovered, most-likely vs QMDP: from −0.219 (β = 1, ρ = 0.1, interval [−2.501, 0.364]) to 0.989 (β = 2, ρ = 0), against QMDP's 0.359 to 0.998.
- Paired difference most-likely − QMDP: between −0.460 (β = 1, ρ = 0) and +0.011 (β = 2, ρ = 0.1) burgers per episode; negative in 14 settings, 0.000 at β = 2, ρ = 0, and +0.011 ± 0.023 at β = 2, ρ = 0.1.
- Largest shortfalls: β = 1, ρ = 0 (−0.460 ± 0.080), β = 1.5, ρ = 0 (−0.277 ± 0.066), β = 1.5, ρ = 0.02 (−0.253 ± 0.056), β = 5, ρ = 0 (−0.212 ± 0.014).
- Most-likely's interval lies above 0 in 14 of 16 settings, QMDP's in 15; the extra miss is β = 1, ρ = 0 (interval [−0.016, 0.432]).

## Verdict

- Prediction "within 0.05 at ρ = 0": held at β = 2 (0.000) and β = 5 (0.034); failed at β = 1 (0.635) and β = 1.5 (0.166).
- Prediction "most-likely below QMDP at ρ > 0, β ≤ 2": held in 8 of 9 settings; at β = 2, ρ = 0.1 the two are within one standard error.
- "Pattern holds" criterion: failed narrowly. Spearman 0.788 < 0.8, and most-likely is not above 0 at β = 1, ρ = 0, where QMDP is.

The ρ = 0 failures at low β were not expected: with no switches, the belief should settle on the true plan. A noisy leader keeps it split for longer, and acting on the top plan alone commits to the wrong role when the top plan is wrong, while QMDP picks actions that are good under several plans. Why β = 5, ρ = 0 also shows a gap (−0.212) has not been examined; one candidate is the first steps, where all three plans' leaders move alike and the most-likely rule breaks the uniform belief's tie towards the first listed plan.

For the talk: the result that inference recovers most of the value of plan information does not depend on QMDP, but the size of the fraction does, by up to 0.63 at β = 1.
