# Status

## Best current results

The environment became a burger kitchen on 2026-12-03 ([decision 0001](decisions/0001-kitchen-environment.md)). The results below are from the station-completion environment and are superseded; kitchen results are pending ([kitchen-budget](experiments/2026-12-03-kitchen-budget/README.md)).

- Value of inference: belief-level reaches 0.84–0.94 of the value-iteration oracle against 0.46–0.76 for plan-blind at ρ ≤ 0.02; at ρ = 0.1 the two are within 0.06 of each other at every β ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)).
- Decision rules on the value-iteration Q-table: the most-likely-plan and QMDP rules reach 0.973–0.992 of the oracle at every β and ρ, above every learned follower ([decision-rules](experiments/2026-12-02-decision-rules/README.md)).
- Learned oracle follower: 0.963 (3 seeds, 300k episodes) and 0.967–0.973 of the value-iteration oracle at β = 5, ρ = 0, 100k episodes ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).

## Open questions

- Why tabular Q-learning plateaus at 0.70–0.76 of value iteration on the instant-cooking kitchen ([kitchen-budget](experiments/2026-12-03-kitchen-budget/README.md)): under full cook the follower does not learn its own chain; the consistency bonus fixes that (best run 0.937), but prep-cook and server scores still fall from 100k to 300k episodes, unexplained ([kitchen-learning-fixes](experiments/2026-12-03-kitchen-learning-fixes/README.md)).

- Why the learned oracle follower stays at about 0.85–0.91 of value iteration at ρ > 0 ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Why the belief-level follower gives no gain at ρ = 0.1 for β ≥ 5 ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)), although the rules acting on the same belief reach 0.973–0.988 there ([decision-rules](experiments/2026-12-02-decision-rules/README.md)).

## Next steps

- No kitchen measurement runs until issue #10 is settled. Decided so far: study environment factors with the Bayesian belief assumed ([decision 0002](decisions/0002-environment-factors-framing.md)); one reward, +1 per burger served ([decision 0003](decisions/0003-single-reward.md)); the training budget is chosen later from learning curves (issue #10 comment).
- The value-iteration plan-blind follower that decision 0002's gap fraction needs does not exist yet.
- The grill cooks a patty for 3 steps in the standard kitchen ([decision 0005](decisions/0005-cooking-time.md)). The kitchen-budget and kitchen-learning-fixes results used instant cooking.

## Decisions waiting on the researcher

- Issue #10, still open: which rule is the Bayesian follower (QMDP or most-likely-plan); which β and ρ values are swept; whether the consistency bonus is a training aid for the learned followers. Blocks every kitchen measurement.
