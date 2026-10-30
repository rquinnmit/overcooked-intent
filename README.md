# Learning Collaborative Policies from Uncertain Intentions

6.7920 final project (Ryan Quinn, John Spivey). An agent shares a gridworld with
a scripted teammate whose goal is hidden, and learns how to act on its belief
about that goal. The proposal is in `documents/`.

## Layout

- `src/intent_rl/` — environment, teammate, belief update, decision rules, agents
- `experiments/` — settings and the sweep script
- `results/` — raw results (CSV)
- `figures/` — plots for the paper; plotting scripts save here
- `paper/` — LaTeX write-up
- `documents/` — proposal and other course documents
- `tests/` — tests

## Running

```sh
uv sync          # set up the environment
uv run pytest    # run the tests
```

## Status

- [x] Repo layout
- [ ] Gridworld environment and scripted teammate
- [ ] Oracle and goal-blind baselines; check the oracle clearly wins
- [ ] Bayesian belief update over the teammate's goal
- [ ] Decision rules on the belief, without learning
- [ ] Tabular Q-learning and SARSA
- [ ] DQN
- [ ] Sweeps over goal ambiguity, ρ and β
- [ ] Figures
- [ ] Paper
