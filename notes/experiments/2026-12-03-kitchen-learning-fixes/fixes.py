"""Learned oracle follower at beta = 5, rho = 0 under learning fixes, scored per leader plan.

Usage: uv run python notes/experiments/2026-12-03-kitchen-learning-fixes/fixes.py
"""

import itertools
from multiprocessing import Pool

import numpy as np

from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.learning import greedy, train
from intent_rl.oracle import Oracle
from intent_rl.wrappers import OraclePlan

BETA, SEEDS, BUDGETS, EVAL = 5.0, (0, 1), (100_000, 300_000), 300
ARMS = {  # name: (environment reward terms, training options)
    "baseline": ({}, {}),
    "bonus 0.1": ({"consistency_bonus": 0.1}, {}),
    "bonus 0.25": ({"consistency_bonus": 0.25}, {}),
    "explore half": ({}, {"explore_fraction": 0.5}),
    "optimistic 20": ({}, {"initial_q": 20.0}),
}


def per_plan(env, policy):
    """Mean burgers served per episode under each plan, over EVAL seeded episodes each."""
    world = env.unwrapped
    out = []
    for plan in PLANS:
        total = 0
        for seed in range(EVAL):
            observation, _ = env.reset(seed=1000 + seed, options={"plan": plan})
            for _ in range(world.horizon):
                observation, _, _, _, info = env.step(policy(observation))
                total += info["served"]
        out.append(total / EVAL)
    return out


def run(arm, seed, episodes):
    terms, options = ARMS[arm]
    q = train(OraclePlan(GridworldEnv(beta=BETA, **terms)), episodes, seed, **options)
    return per_plan(OraclePlan(GridworldEnv(beta=BETA)), greedy(q))


def exact():
    env = GridworldEnv(beta=BETA)
    oracle = Oracle(env.layout, BETA, 0.0)
    return per_plan(env, lambda observation: oracle.act(env))


if __name__ == "__main__":
    jobs = list(itertools.product(ARMS, SEEDS, BUDGETS))
    with Pool() as pool:
        vi = pool.apply_async(exact)
        rows = pool.starmap(run, jobs)
        vi = vi.get()
    print("arm  seed  episodes  " + "  ".join(PLANS) + "  mean  fraction_of_vi")
    print(
        f"value iteration  -  -  {'  '.join(f'{x:.3f}' for x in vi)}  {np.mean(vi):.3f}  1.000"
    )
    for (arm, seed, episodes), served in zip(jobs, rows):
        cells = "  ".join(f"{x:.3f}" for x in served)
        print(
            f"{arm}  {seed}  {episodes}  {cells}  {np.mean(served):.3f}  {np.mean(served) / np.mean(vi):.3f}"
        )
