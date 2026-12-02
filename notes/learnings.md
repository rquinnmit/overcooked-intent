# Learnings

- A single Q-learning run per follower is not enough to rank followers: at β = 5, ρ = 0.1, tripling the budget from 100k to 300k episodes moved scores by up to 13 stations per episode and reversed the plan-blind vs belief-level order ([q-learning-budget](experiments/2026-12-02-q-learning-budget/README.md)).
- Scripts that use `multiprocessing.Pool` need an `if __name__ == "__main__":` guard on macOS, whose spawn start method re-imports the main script in every worker.
