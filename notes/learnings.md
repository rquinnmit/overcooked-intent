# Learnings

- A single Q-learning run per follower is not enough to rank followers: at β = 5, ρ = 0.1, tripling the budget from 100k to 300k episodes moved scores by up to 13 stations per episode and reversed the plan-blind vs belief-level order ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Scripts that use `multiprocessing.Pool` need an `if __name__ == "__main__":` guard on macOS, whose spawn start method re-imports the main script in every worker.
- `Leader.current_target` is the target chosen in the last `act`, from the state before the step; to show the target from the leader's current state, call `intent_rl.leader.target(plan, held, grill_full)`.
- A station on the border has one access cell, so a leader that waits there blocks the follower from it; the kitchen's grill is an interior counter for this reason ([decision 0001](decisions/0001-kitchen-environment.md)).
- Record each decision in the issue body, not only in a comment, and update `documents/environment.md` and `STATUS.md` in the same commit: on 2026-12-03 a fresh session read issue #10's stale body and the stale spec and started on work the researcher had not chosen.
