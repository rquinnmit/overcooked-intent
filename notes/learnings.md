# Learnings

- A single Q-learning run per follower is not enough to rank followers: at β = 5, ρ = 0.1, tripling the budget from 100k to 300k episodes moved scores by up to 13 stations per episode and reversed the plan-blind vs belief-level order ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Scripts that use `multiprocessing.Pool` need an `if __name__ == "__main__":` guard on macOS, whose spawn start method re-imports the main script in every worker.
- `Leader.current_target` is the target chosen in the last `act`, from the state before the step; to show the target from the leader's current state, call `intent_rl.leader.target(plan, held, grill)`.
- A station on the border has one access cell, so a leader that waits there blocks the follower from it; the kitchen's grill is an interior counter for this reason ([decision 0001](decisions/0001-kitchen-environment.md)).
- Record each decision in the issue body, not only in a comment, and update `documents/environment.md` and `STATUS.md` in the same commit: on 2026-12-03 a fresh session read issue #10's stale body and the stale spec and started on work the researcher had not chosen.

- Measure a follower's losses on its own trajectory. By the performance-difference identity, its shortfall is its one-step regret summed along the states it visits; regret measured on another follower's states can miss them (2026-12-03, [explain-inference](experiments/2026-12-03-explain-inference/README.md)).
- Discount Q-value ties before counting action disagreements: 17 % of the plan-aware follower's steps are exact ties at β = 5, ρ = 0, broken by action index.
- Stage commits by file name, not with `git add -A`: on 2026-12-03 edits made in the working tree by someone else during the issue #13 session (the spec's bonus and plan-access text) were swept into a sabotage commit and had to be split out (`b16f3a6`).
