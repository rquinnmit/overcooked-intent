# Status

## Best current results

- Value of inference: belief-level reaches 0.84–0.94 of the value-iteration oracle against 0.46–0.76 for plan-blind at ρ ≤ 0.02; at ρ = 0.1 the two are within 0.06 of each other at every β ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)).
- Decision rules on the value-iteration Q-table: the most-likely-plan and QMDP rules reach 0.973–0.992 of the oracle at every β and ρ, above every learned follower ([decision-rules](experiments/2026-12-02-decision-rules/README.md)).
- Learned oracle follower: 0.963 (3 seeds, 300k episodes) and 0.967–0.973 of the value-iteration oracle at β = 5, ρ = 0, 100k episodes ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).

## Open questions

- Why the learned oracle follower stays at about 0.85–0.91 of value iteration at ρ > 0 ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Why the belief-level follower gives no gain at ρ = 0.1 for β ≥ 5 ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)), although the rules acting on the same belief reach 0.973–0.988 there ([decision-rules](experiments/2026-12-02-decision-rules/README.md)).

## Next steps

- Plan-conditioned behaviour is one episode per plan; a rate over many episodes would be evidence ([plan-conditioned-behaviour](experiments/2026-12-02-plan-conditioned-behaviour/README.md)).
- Measurements item 1 also asks for reward setups; no ticket covers that comparison yet.

## Decisions waiting on the researcher

- None.
