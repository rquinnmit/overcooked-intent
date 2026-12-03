"""Burgers served per episode, as a fraction of value iteration, at 100k and 300k episodes.

Usage: uv run python notes/experiments/2026-12-03-kitchen-budget/budget.py
"""

import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))
from value_of_inference import LEARNED, VALUE_ITERATION, score

BETA, RHOS, SEEDS, BUDGETS, EVAL = 5.0, (0.0, 0.1), (0, 1), (100_000, 300_000), 1000

if __name__ == "__main__":
    jobs = [(BETA, rho, VALUE_ITERATION, None, 0, EVAL, "default") for rho in RHOS]
    jobs += [
        (BETA, rho, follower, seed, budget, EVAL, "default")
        for rho, follower, seed, budget in itertools.product(
            RHOS, LEARNED, SEEDS, BUDGETS
        )
    ]
    with Pool() as pool:
        rows = pool.starmap(score, jobs)
    exact = {rho: served for _, rho, name, _, served in rows if name == VALUE_ITERATION}
    print("rho  follower  seed  episodes  served  fraction")
    for (_, rho, name, seed, served), job in zip(rows, jobs):
        print(
            f"{rho:g}  {name}  {seed}  {job[4]}  {served:.3f}  {served / exact[rho]:.3f}"
        )
