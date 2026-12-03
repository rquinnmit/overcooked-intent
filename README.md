# Overcooked-Intent: learning collaborative policies from uncertain intentions

The environment is specified in `documents/environment.md`.

```sh
uv run pytest                                   # tests; add -m "not slow" while iterating
uv run python experiments/layout_check.py       # checks the layout conditions of the spec's Grid section
uv run python experiments/belief_accuracy.py    # saves figures/belief_accuracy.png
uv run python experiments/value_of_inference.py # saves results/value_of_inference.csv, the fraction-of-plan-aware table
uv run python experiments/plan_conditioned_behaviour.py  # saves figures/plan_conditioned_behaviour.png
uv run python experiments/simulator.py          # saves figures/simulator.html, the episode player
python3 -m http.server -d figures               # serves the player at localhost:8000/simulator.html for Playwright, which blocks file:// URLs
git config core.hooksPath .githooks             # once per clone: lint and type-check before each commit
```

The learned plan-aware follower must reach at least 95 % of the value-iteration
plan-aware follower's burgers served per episode at β = 5, ρ = 0 (`tests/test_learning.py`).
