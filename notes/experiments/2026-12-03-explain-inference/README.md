# Why inference recovers less of the plan's value at low β and high ρ

**Question:** In the [kitchen-value-of-inference](../2026-12-03-kitchen-value-of-inference/README.md) sweep (rerun with the belief conditioned on actions and interact outcomes), what explains (1) where the QMDP follower loses value against the plan-aware follower, so that the fraction recovered falls with ρ and rises with β, and (2) why the value of plan information, plan-aware − plan-blind, falls with ρ and rises with β?

**Answer:** Partly. Most of QMDP's regret (71–98 % in every resolved setting except β = 5, ρ = 0) falls on steps where its belief on the true plan is below 0.5, and within β = 2 and β = 5 the fraction lost rises with the share of such steps. But the share of low-belief steps does not rank the fraction lost across β (Spearman 0.514 against the predicted ≥ 0.8): at about 0.55 of steps with low belief, β = 5 loses 0.11 of the plan's value and β = 2 loses 0.45. Plan information's value tracks how often plan-blind acts differently only loosely (Spearman 0.744 against ≥ 0.8). Four of the five predictions failed their thresholds; the β trend is unexplained.

**Evidence:** 1000 episodes per setting, played by QMDP and by the plan-aware follower; [results/explain_inference_h100.csv](../../../results/explain_inference_h100.csv), [results/explain_inference_regret_by_belief_h100.csv](../../../results/explain_inference_regret_by_belief_h100.csv), the printed [output.txt](output.txt), [figures/explain_inference_h100.png](../../../figures/explain_inference_h100.png).

**Status:** finished

**Next:** measure plan-blind's regret on its own trajectory (see Failed attempts), test why being unsure costs less at β = 5, and use a censoring-aware identification delay.

## Plan (written before running)

Terms. Q is the plan-aware value-iteration Q-table of each setting, indexed by the plan the leader holds before its next action, as the followers use it. b_true is the belief's probability on that plan when the follower decides. A follower's one-step regret is Q(s, a_plan-aware, p) − Q(s, a, p). By the performance-difference identity, a follower's discounted shortfall against the plan-aware follower is the discounted sum of its one-step regrets along its own trajectory, so regret is where the loss happens; the hypotheses are about when it happens.

**Hypothesis 1 (belief lag).** QMDP's regret comes from steps where the belief is wrong or unsure, and such steps are more common at high ρ (more switches) and low β (each action carries less evidence).
- Prediction 1a: in every resolved setting, QMDP's mean regret on steps with b_true < 0.5 is at least 10 times its mean regret on steps with b_true > 0.8.
- Prediction 1b: across the 15 resolved settings, the fraction lost, 1 − fraction recovered, increases with the share of QMDP's steps with b_true < 0.5; Spearman rank correlation ≥ 0.8.
- Prediction 1c: the identification delay, the steps from an episode start or a plan switch until b_true first exceeds 0.8, falls as β rises at every ρ.

**Hypothesis 2 (actionable plan information).** The value of plan information is large where the plan changes the best action. At high ρ the plan is likely to change soon, so the plans' Q-values move together; at low β the leader's actions are less predictable under every plan.
- Prediction 2a: across the 16 settings, the gap increases with the disagreement rate, the share of steps on the plan-aware follower's trajectory where the plan-blind follower's action differs from the plan-aware follower's; Spearman ≥ 0.8.
- Prediction 2b: at β = 5 the disagreement rate falls as ρ rises, which would explain why the plan-blind score rises with ρ there (6.898 at ρ = 0 to 8.965 at ρ = 0.1).

**Structural ambiguity (descriptive, no prediction).** The share of steps at which the three plans give the leader different target stations. On the other steps every plan predicts the same leader behaviour, and only the interact outcome or later steps can separate them.

What would refute: 1a or 1b failing means belief lag does not account for QMDP's loss, and the loss comes from acting under a correct but spread belief; 2a failing means the gap is driven by the size, not the frequency, of the disagreements.

## Setup

- Code: branch `explain-inference`, from `2d7678f`; `experiments/explain_inference.py`.
- Same grid, seeds (3 000 000 to 3 000 999), cooking time 3, horizon 100 and value-iteration Q-tables as the sweep. Each episode is played twice per setting: by QMDP (for hypothesis 1 and the structural count) and by the plan-aware follower (for hypothesis 2).
- Outputs: per-setting summary and regret by b_true bin in `results/`.

## Results

Run 2026-12-03 at 16:31 EST, 23 s on 16 processes, from `fac6fbd` plus the uncommitted script, committed with these results. All numbers from [results/explain_inference_h100.csv](../../../results/explain_inference_h100.csv) and [results/explain_inference_regret_by_belief_h100.csv](../../../results/explain_inference_regret_by_belief_h100.csv); fraction and gap from the sweep's rerun.

| β | ρ | steps with b_true < 0.5 | share of QMDP's regret on them | plans unidentified | informative steps | fraction lost | plan-blind acts differently | gap |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.186 | 0.729 | 0.019 | 0.630 | 0.261 | 0.124 | 0.460 |
| 1 | 0.02 | 0.380 | 0.842 | 0.448 | 0.663 | 0.449 | 0.068 | 0.205 |
| 1 | 0.05 | 0.516 | 0.824 | 0.639 | 0.730 | 0.417 | 0.024 | 0.108 |
| 1 | 0.1 | 0.659 | 0.870 | 0.793 | 0.732 | – | 0.018 | 0.018 |
| 1.5 | 0 | 0.116 | 0.757 | 0.001 | 0.618 | 0.061 | 0.126 | 0.971 |
| 1.5 | 0.02 | 0.300 | 0.821 | 0.333 | 0.616 | 0.233 | 0.094 | 0.485 |
| 1.5 | 0.05 | 0.441 | 0.826 | 0.520 | 0.641 | 0.436 | 0.069 | 0.275 |
| 1.5 | 0.1 | 0.564 | 0.874 | 0.682 | 0.677 | 0.220 | 0.027 | 0.109 |
| 2 | 0 | 0.081 | 0.714 | 0.000 | 0.579 | 0.012 | 0.152 | 1.434 |
| 2 | 0.02 | 0.307 | 0.840 | 0.378 | 0.554 | 0.214 | 0.111 | 0.700 |
| 2 | 0.05 | 0.442 | 0.896 | 0.532 | 0.577 | 0.319 | 0.097 | 0.404 |
| 2 | 0.1 | 0.547 | 0.976 | 0.643 | 0.628 | 0.449 | 0.044 | 0.158 |
| 5 | 0 | 0.048 | 0.000 | 0.000 | 0.463 | 0.005 | 0.221 | 3.720 |
| 5 | 0.02 | 0.296 | 0.892 | 0.404 | 0.477 | 0.039 | 0.086 | 2.402 |
| 5 | 0.05 | 0.482 | 0.870 | 0.559 | 0.497 | 0.039 | 0.095 | 1.576 |
| 5 | 0.1 | 0.553 | 0.955 | 0.637 | 0.544 | 0.110 | 0.045 | 1.016 |

"Plans unidentified" is the share of plan segments (from an episode start or a switch to the next switch or the episode end) in which b_true never exceeds 0.8. "Informative steps" is the share of QMDP's steps at which the three plans give the leader different targets.

Against the Plan:

- 1a fails: the ratio of mean regret on low-belief to high-belief steps is at least 13.8 in every resolved setting except β = 5, ρ = 0.05, where it is 5.0. At β = 5, ρ = 0, QMDP's regret is all on steps with b_true between 0.5 and 0.8, and none on low-belief steps.
- 1b fails: Spearman 0.514 across the 15 resolved settings (≥ 0.8 predicted). Within β = 2 and β = 5 the fraction lost rises with the share of low-belief steps; within β = 1 and 1.5 it does not (β = 1.5, ρ = 0.1 loses 0.220 at the highest share, 0.564). Across β, the same share costs less at higher β.
- 1c holds where it is defined: the median identification delay falls with β at ρ = 0 (21, 12, 10, 8 leader actions for β = 1, 1.5, 2, 5) and at ρ = 0.02 (34, 16, 14, 8). At ρ ≥ 0.05 the median is infinite at every β, because more than half of the plan segments end unidentified.
- 2a fails narrowly: Spearman 0.744 across the 16 settings (≥ 0.8 predicted).
- 2b fails: at β = 5 plan-blind's disagreement rate goes 0.221, 0.086, 0.095, 0.045 for ρ = 0, 0.02, 0.05, 0.1, which falls overall but not monotonically.
- Not predicted: at β = 5, ρ = 0, plan-blind acts differently on 0.221 of the plan-aware follower's steps, but only 0.013 of steps cost more than 1e-4 in Q-value, while its gap is the largest (3.720 burgers).
- Structural ambiguity: the plans give the leader different targets on only 0.46–0.73 of steps; the share is lowest at β = 5.
- Post hoc, not in the Plan: the Plan's disagreement rate counts steps where plan-blind's action differs only by a Q-value tie-break (a fresh-context review found median regret 5.7e-6 on the differing steps at β = 5, ρ = 0, within value iteration's error). Counting only disagreements that cost more than 1e-4 ("costly_disagreement" in the CSV), Spearman with the gap is 0.429, and at β = 5 the rate goes 0.013, 0.083, 0.090, 0.044 for ρ = 0 to 0.1. So the tie-free measure supports hypothesis 2 even less.
- Measurement limits found by the same review: the median delay treats segments cut off by the next switch or the episode end as never identified, so at ρ ≥ 0.05 it mostly measures segment length; a censoring-aware median (Kaplan–Meier) would make 1c testable there. A switch on an episode's last step adds a segment with no decisions, counted as unidentified (about 1 in 20 episodes at ρ = 0.1).

## Verdict

Hypothesis 1 is supported in form but not in its tested strength. QMDP loses value mostly while its belief is wrong, and plans often go unidentified at ρ ≥ 0.02 (0.33–0.79 of segments), so belief lag accounts for the ρ trend within β = 2 and 5. It does not account for the β trend: a step with low belief costs less of the plan's value when the leader is near-rational. Candidate causes, untested: the fraction divides by a gap that is largest at β = 5; at β = 5 a wrong belief may often pick an action that is still good under the true plan. Hypothesis 2 is not supported as measured, with or without Q-value ties; the disagreement rate was measured on the plan-aware follower's trajectory, which does not show where plan-blind loses (Failed attempts).

## Failed attempts

- Plan-blind's disagreement with plan-aware on the plan-aware follower's trajectory as the driver of the gap: rules out this measure, not the hypothesis. By the performance-difference identity, plan-blind's shortfall is its regret summed along its own trajectory; at β = 5, ρ = 0 it rarely errs on plan-aware's states (0.013 costly steps) yet loses 3.720 burgers, so it must reach states plan-aware avoids.

## Addendum 2026-12-03 (episode length)

Episodes became 150 steps ([decision 0009](../../decisions/0009-episode-length-150.md)). This note's 100-step outputs were renamed with the suffix `_h100` and its links updated; the 150-step rerun is [rerun-150-steps](../2026-12-03-rerun-150-steps/README.md).

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `explain-inference`; script checked by a fresh-context review (plan indices, timing, join and rank correlation correct); draft.
