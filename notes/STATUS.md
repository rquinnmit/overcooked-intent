# Status

## Best current results

- Kitchen, cooking time 3, value-iteration followers: β and ρ each change how much of the plan's value QMDP recovers, from 0.995 at β = 5, ρ = 0 to 0.551 at β = 1, ρ = 0.02, though not monotonically in every row (belief conditioned on the leader's actions and interact outcomes); the value of plan information is 0.018–3.72 burgers per episode ([kitchen-value-of-inference](experiments/2026-12-03-kitchen-value-of-inference/README.md)).

The environment became a burger kitchen on 2026-12-03 ([decision 0001](decisions/0001-kitchen-environment.md)). The kitchen result is the first bullet; the bullets after it are from the station-completion environment and are superseded.

- Value of inference: belief-level reaches 0.84–0.94 of the value-iteration oracle against 0.46–0.76 for plan-blind at ρ ≤ 0.02; at ρ = 0.1 the two are within 0.06 of each other at every β ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)).
- Decision rules on the value-iteration Q-table: the most-likely-plan and QMDP rules reach 0.973–0.992 of the oracle at every β and ρ, above every learned follower ([decision-rules](experiments/2026-12-02-decision-rules/README.md)).
- Learned oracle follower: 0.963 (3 seeds, 300k episodes) and 0.967–0.973 of the value-iteration oracle at β = 5, ρ = 0, 100k episodes ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).

## Open questions

- Why a step with a wrong belief costs less of the plan's value at β = 5 than at β ≤ 2, and where plan-blind loses its value ([explain-inference](experiments/2026-12-03-explain-inference/README.md)); belief lag accounts for the ρ trend within β = 2 and 5, not for the β trend.
- Why tabular Q-learning plateaus at 0.70–0.76 of value iteration on the instant-cooking kitchen ([kitchen-budget](experiments/2026-12-03-kitchen-budget/README.md)): under full cook the follower does not learn its own chain; the consistency bonus fixes that (best run 0.937), but prep-cook and server scores still fall from 100k to 300k episodes, unexplained ([kitchen-learning-fixes](experiments/2026-12-03-kitchen-learning-fixes/README.md)).

- Station-completion environment, superseded: why the learned oracle follower stays at about 0.85–0.91 of value iteration at ρ > 0 ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Station-completion environment, superseded: why the belief-level follower gives no gain at ρ = 0.1 for β ≥ 5 ([value-of-inference](experiments/2026-12-02-value-of-inference/README.md)), although the rules acting on the same belief reach 0.973–0.988 there ([decision-rules](experiments/2026-12-02-decision-rules/README.md)).

## Next steps

- Issue #10 is settled. The study sweeps β ∈ {1, 1.5, 2, 5} × ρ ∈ {0, 0.02, 0.05, 0.1} ([decision 0007](decisions/0007-sweep-grid.md)) with three value-iteration followers: plan-aware, Bayesian (QMDP) and plan-blind (QMDP with the belief at the prior) ([decision 0006](decisions/0006-qmdp-followers.md)). It reports the fraction recovered by inference and the value of plan information ([decision 0008](decisions/0008-measures.md)). A scratch estimate puts the informative region at β ≈ 1–2, ρ ≈ 0.02–0.1 ([sweep-range](experiments/2026-12-03-sweep-range/README.md)).
- Issues #11 (plan-blind follower, main measurement) and #12 (simulator page with the three followers) are merged into main (`8f24212`).
- Episodes become 150 steps ([decision 0009](decisions/0009-episode-length-150.md)); not yet implemented, and every result above uses 100.
- Planned figure (researcher's choice): one panel of burgers served against value-iteration iterations, with one curve per β ∈ {1, 1.5, 2, 5} at ρ = 0, beside the Bellman residual on a log scale. Proposed by the agent, not yet confirmed: raw burgers per episode, QMDP follower. A scratch check at β = 5, ρ = 0 found the score flat from about 20 iterations while the values need about 1000 to converge (log of 2026-12-03).
- Side experiment ([decision 0010](decisions/0010-sabotage-side-experiment.md)): a hidden saboteur outside the belief's library; the follower knows only the three plans. A quick check found QMDP and plan-blind serve 0 burgers at β = 5 ([sabotage-check](experiments/2026-12-03-sabotage-check/README.md)). Its design is open.
- One reward, +1 per burger served ([decision 0003](decisions/0003-single-reward.md)); cooking time 3 steps ([decision 0005](decisions/0005-cooking-time.md)). The kitchen-budget and kitchen-learning-fixes results used instant cooking and learned followers, which are now secondary.

## Decisions waiting on the researcher

- Deleting the leftovers of the discarded decision 0004: two comments on issues #9 and #10, the local branch `cook-time` and its stash.
