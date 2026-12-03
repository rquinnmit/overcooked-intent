# The Bayesian follower is the QMDP rule; learned followers are secondary

**Question:** Which follower is the Bayesian follower of the main results, and what role do the learned (Q-learning) followers keep (issue #10)?

**Answer:** The QMDP rule on the plan-aware value-iteration Q-table. The learned followers stay in the code but are not main results and do not appear on the simulator page for now. The researcher decided this on 2026-12-03.

**Evidence:** the researcher's words in the session of 2026-12-03 (below); issue #10.

**Status:** decided

**Next:** build the value-iteration plan-blind follower; remove the learned followers from the simulator page.

## Situation

[Decision 0002](0002-environment-factors-framing.md) assumes the Bayesian belief and takes the three main followers from value iteration. The belief needs a decision rule. On the old station-completion environment, the most-likely-plan and QMDP rules both reached 0.973–0.992 of the plan-aware follower at every β and ρ ([decision-rules](../experiments/2026-12-02-decision-rules/README.md)). The original belief-level follower is a Q-learner that sees only the most likely plan and a three-level confidence, and on the kitchen the learned followers reach 0.70–0.94 of value iteration ([kitchen-learning-fixes](../experiments/2026-12-03-kitchen-learning-fixes/README.md)).

## Options considered

1. QMDP: the action that maximizes Σ_p b(p) Q(s, a, p), using the whole belief b.
2. Most-likely-plan: act greedily on Q(s, a, p) for the plan with the highest belief.
3. The learned belief-level follower.

## Choice

The researcher, in their words: "I agree with the use of QMDP, it seems more intuitive." On the learned followers: "We can keep the learned followers in the code, but they shouldn't be our main results, nor should they appear in the frontend design currently."

Agent's definition, stated to the researcher and not separately confirmed: the plan-blind follower is QMDP with the belief fixed at 1/3 per plan, so it differs from the Bayesian follower only in the belief update. QMDP never acts to learn more about the plan; this costs little here, because the follower learns the plan from the leader's actions, which its own actions barely affect.

## Revisit if

A setting shows a follower that waits to learn the plan scoring above QMDP, or the most-likely-plan rule ranks the settings differently from QMDP.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `e4d1611`, draft.
