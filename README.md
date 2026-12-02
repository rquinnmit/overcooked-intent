# Learning Collaborative Policies from Uncertain Intentions

The environment is specified in `documents/environment.md`.

```sh
uv run pytest                                   # tests
uv run python experiments/layout_check.py       # checks the layout conditions of the spec's Grid section
uv run python experiments/belief_accuracy.py    # saves figures/belief_accuracy.png
uv run python experiments/value_of_inference.py # saves results/value_of_inference.csv, the fraction-of-oracle table
```
