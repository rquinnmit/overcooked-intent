# Overcooked-Intent: learning collaborative policies from uncertain intentions

The environment is specified in `documents/environment.md`.

```sh
uv run pytest                                   # tests; add -m "not slow" while iterating
uv run python experiments/layout_check.py       # checks the layout conditions of the spec's Grid section
uv run python experiments/value_of_inference.py # the main measurement: saves results/value_of_inference_kitchen.csv and figures/value_of_inference.png
uv run python experiments/simulator.py          # saves figures/simulator.html and simulator_data.js, the episode player
python3 -m http.server -d figures               # serves the player at localhost:8000/simulator.html for Playwright, which blocks file:// URLs
git config core.hooksPath .githooks             # once per clone: lint and type-check before each commit
```

These scripts measure what the spec's Future work lists, outside the main results:

```sh
uv run python experiments/learned_followers.py           # Q-learning followers: saves results/learned_followers.csv
uv run python experiments/belief_accuracy.py             # saves figures/belief_accuracy.png
uv run python experiments/plan_conditioned_behaviour.py  # saves figures/plan_conditioned_behaviour.png
```

The slow test in `tests/test_learning.py` checks the secondary learned followers:
the learned plan-aware follower must reach at least 95 % of the value-iteration
plan-aware follower's burgers served per episode at β = 5, ρ = 0. On the kitchen it
fails: 8.425 against 10.615 burgers (0.79) on 2026-12-03 (`notes/log/2026-12-03.md`),
and 0.70–0.76 with instant cooking (`notes/experiments/2026-12-03-kitchen-budget`).
