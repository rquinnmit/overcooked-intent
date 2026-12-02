# Learning Collaborative Policies from Uncertain Intentions

The environment is specified in `documents/environment.md`.

```sh
uv run pytest                                   # tests
uv run python experiments/layout_check.py       # checks the layout conditions of the spec's Grid section
uv run python experiments/belief_accuracy.py    # saves figures/belief_accuracy.png
uv run python experiments/value_of_inference.py # saves results/value_of_inference.csv, the fraction-of-oracle table
uv run python experiments/plan_conditioned_behaviour.py  # saves figures/plan_conditioned_behaviour.png
uv run python experiments/simulator.py          # saves figures/simulator.html, the episode player
```

The learned oracle follower must reach at least 95 % of the value-iteration
oracle's stations per episode at β = 5, ρ = 0 (`tests/test_learning.py`).
