# Status

## Best current results

- Value of inference: belief-level reaches 0.84–0.94 of the value-iteration oracle against 0.46–0.76 for plan-blind at ρ ≤ 0.02; at ρ = 0.1 the two are within 0.06 of each other at every β ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)).
- Learned oracle follower: 0.963 (3 seeds, 300k episodes) and 0.967–0.973 of the value-iteration oracle at β = 5, ρ = 0, 100k episodes ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).

## Open questions

- Why the learned oracle follower stays at about 0.85–0.91 of value iteration at ρ > 0 ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Why inference gives no gain at ρ = 0.1 for β ≥ 5 ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)).

## Next steps

- Issue #7: most-likely-plan and QMDP rows of the same table.
- Measurements item 1 also asks for reward setups; no ticket covers that comparison yet.

## Decisions waiting on the researcher

- None.
