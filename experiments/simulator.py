"""The simulator page of documents/environment.md, Visualization.

Trains the learned followers for each beta and rho with one training seed, records one episode
for every follower, plan, beta, rho and episode seed, and writes them to figures/simulator_data.js.
figures/simulator.html, a copy of experiments/simulator_template.html, loads that file, so the two
must stay side by side. Trained Q-tables are cached in
results/simulator_tables/, so later runs only record; delete the cache after changing training.

Usage: uv run python experiments/simulator.py [--episodes 300000]
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from value_of_inference import (
    BETAS,
    LEARNED,
    RHOS,
    RULES,
    VALUE_ITERATION,
    followers,
    train_learned,
)

from intent_rl.grid import COOK_TIME, INTERACT, MOVES, READY, STATIONS, STAY
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.recording import record

TRAIN_SEED, EPISODE_SEEDS = 0, range(5)
SHOWN_RULES = {name: rule for name, rule in RULES.items() if name != VALUE_ITERATION}
HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "simulator_template.html"
PAGE = HERE.parent / "figures" / "simulator.html"
DATA = PAGE.with_name("simulator_data.js")
TABLES = HERE.parent / "results" / "simulator_tables"


def cached_table(follower, beta, rho, episodes):
    path = (
        TABLES
        / f"kitchen_cook{COOK_TIME}_{follower}_beta{beta:g}_rho{rho:g}_{episodes}.npz"
    )
    if path.exists():
        return np.load(path)["q"]
    q = train_learned(follower, beta, rho, episodes, TRAIN_SEED)
    TABLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, q=q)
    return q


def columns(frames):
    """The frames as one list per field, with the belief rounded, to keep the page small."""
    episode = {key: [frame[key] for frame in frames] for key in frames[0]}
    episode["belief"] = [[round(p, 3) for p in b] for b in episode["belief"]]
    return episode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300_000)
    args = parser.parse_args()
    jobs = [
        (follower, beta, rho)
        for beta, rho in itertools.product(BETAS, RHOS)
        for follower in LEARNED
    ]
    with Pool() as pool:
        trained = pool.starmap(cached_table, [(*job, args.episodes) for job in jobs])
    tables = dict(zip(jobs, trained))

    episodes = {}
    for beta, rho in itertools.product(BETAS, RHOS):
        learned = {name: tables[name, beta, rho] for name in LEARNED}
        shown = followers(beta, rho, learned, SHOWN_RULES)
        for name, (env, policy) in shown.items():
            for plan, seed in itertools.product(PLANS, EPISODE_SEEDS):
                key = f"{name}|{plan}|{beta:g}|{rho:g}|{seed}"
                episodes[key] = columns(record(env, policy, plan, seed))
    layout = GridworldEnv().layout
    data = {
        "background": layout.background,
        "station_cells": layout.stations,
        "station_names": STATIONS,
        "starts": {"leader": layout.leader_start, "follower": layout.follower_start},
        "moves": MOVES,
        "stay": STAY,
        "interact": INTERACT,
        "ready": READY,
        "cook_time": COOK_TIME,
        "plans": PLANS,
        "followers": [*LEARNED, *SHOWN_RULES],
        "betas": [f"{b:g}" for b in BETAS],
        "rhos": [f"{r:g}" for r in RHOS],
        "seeds": list(EPISODE_SEEDS),
        "episodes": episodes,
    }
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(TEMPLATE.read_text())
    DATA.write_text(f"const DATA = {json.dumps(data)};\n")
    print(f"Saved {PAGE} and {DATA} ({DATA.stat().st_size / 1e6:.1f} MB)")
