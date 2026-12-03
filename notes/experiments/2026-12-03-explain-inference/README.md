# Why inference recovers less of the plan's value at low β and high ρ

**Question:** In the [kitchen-value-of-inference](../2026-12-03-kitchen-value-of-inference/README.md) sweep (rerun with the belief conditioned on actions and interact outcomes), what explains (1) where the QMDP follower loses value against the plan-aware follower, so that the fraction recovered falls with ρ and rises with β, and (2) why the value of plan information, plan-aware − plan-blind, falls with ρ and rises with β?

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** write and run `experiments/explain_inference.py`.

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

## Verdict

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `explain-inference`, draft.
