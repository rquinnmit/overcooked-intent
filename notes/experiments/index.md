# Experiments

| Date | Name | Question | Status | Key result |
|---|---|---|---|---|
| 2026-12-02 | [q-learning-budget](2026-12-02-q-learning-budget/README.md) | Which Q-learning settings reach 95 % of value iteration, and is 100k episodes enough? | superseded by the kitchen | per-visit α reaches 0.967–0.973 at β = 5, ρ = 0; 100k is not enough at ρ > 0 |
| 2026-12-02 | [value-of-inference](2026-12-02-value-of-inference/README.md) | Fraction of the value-iteration oracle's score per follower, β and ρ | superseded by the kitchen | belief-level beats plan-blind by 0.09–0.47 at ρ ≤ 0.02; no gain at ρ = 0.1 for β ≥ 5 |
| 2026-12-02 | [decision-rules](2026-12-02-decision-rules/README.md) | Fraction of the oracle's score for the most-likely-plan and QMDP rules | superseded by the kitchen | both rules 0.973–0.992 at every β and ρ, above every learned follower |
| 2026-12-02 | [plan-conditioned-behaviour](2026-12-02-plan-conditioned-behaviour/README.md) | Do the followers act differently under each plan from the same start state? | superseded by the kitchen | every follower, plan-blind included, acts differently under circling within 7 steps (one episode per plan) |
| 2026-12-03 | [kitchen-budget](2026-12-03-kitchen-budget/README.md) | Does Q-learning reach 95 % of value iteration on the kitchen, at 100k or 300k episodes? | finished | no: learned oracle 0.70–0.76 at β = 5, ρ = 0; 300k is not better than 100k |
| 2026-12-03 | [kitchen-learning-fixes](2026-12-03-kitchen-learning-fixes/README.md) | Do the bonus, longer exploration or optimistic values reach 95 % of value iteration on the kitchen? | finished | bonus fixes full cook (5.36 → 11.0) but best run is 0.937; exploration hold no help; optimistic fails |
| 2026-12-03 | [sweep-range](2026-12-03-sweep-range/README.md) | Over which β and ρ does plan information change the score, and does QMDP recover it? | finished | gap ≤ 0.14 at β ≤ 0.5 and ≤ 0.05 at ρ = 0.3; QMDP's fraction varies most at β = 1.5–2 (scratch, 200 episodes) |
| 2026-12-03 | [kitchen-value-of-inference](2026-12-03-kitchen-value-of-inference/README.md) | How does the fraction of plan value that QMDP recovers change with β and ρ? | finished | both change it: fraction 0.551–0.995 (rerun with the interact-outcome belief), not monotone in every row; gap 0.018–3.72 burgers |
| 2026-12-03 | [explain-inference](2026-12-03-explain-inference/README.md) | Why does inference recover less at low β and high ρ, and why does plan information matter less there? | planned | |
