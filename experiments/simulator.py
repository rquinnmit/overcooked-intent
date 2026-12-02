"""The simulator page of documents/environment.md, Visualization.

Trains the learned followers for each beta and rho with one training seed, records one episode
for every follower, plan, beta, rho and episode seed, and writes them into figures/simulator.html,
built from experiments/simulator_template.html.

Usage: uv run python experiments/simulator.py [--episodes 300000]
"""

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

from value_of_inference import BETAS, LEARNED, RHOS, RULES, VALUE_ITERATION

from intent_rl.grid import STATIONS
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.learning import greedy, train
from intent_rl.oracle import Oracle
from intent_rl.recording import record

TRAIN_SEED, EPISODE_SEEDS = 0, range(5)
SHOWN_RULES = {name: rule for name, rule in RULES.items() if name != VALUE_ITERATION}
HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "simulator_template.html"
PAGE = HERE.parent / "figures" / "simulator.html"


def train_learned(follower, beta, rho, episodes):
    return train(
        LEARNED[follower](GridworldEnv(beta=beta, rho=rho)), episodes, TRAIN_SEED
    )


def columns(frames):
    """The frames as one list per field, with the belief rounded, to keep the page small."""
    episode = {key: [frame[key] for frame in frames] for key in frames[0]}
    episode["belief"] = [[round(p, 3) for p in b] for b in episode["belief"]]
    return episode


def followers(beta, rho, tables):
    """(env, policy) for every shown follower at this beta and rho."""
    env = GridworldEnv(beta=beta, rho=rho)
    oracle = Oracle(env.layout, beta, rho)
    shown = {
        name: (env, lambda observation, rule=rule: rule(oracle, env))
        for name, rule in SHOWN_RULES.items()
    }
    for name, wrapper in LEARNED.items():
        shown[name] = (
            wrapper(GridworldEnv(beta=beta, rho=rho)),
            greedy(tables[name, beta, rho]),
        )
    return shown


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
        trained = pool.starmap(train_learned, [(*job, args.episodes) for job in jobs])
    tables = dict(zip(jobs, trained))

    episodes = {}
    for beta, rho in itertools.product(BETAS, RHOS):
        for name, (env, policy) in followers(beta, rho, tables).items():
            for plan, seed in itertools.product(PLANS, EPISODE_SEEDS):
                key = f"{name}|{plan}|{beta:g}|{rho:g}|{seed}"
                episodes[key] = columns(record(env, policy, plan, seed))
    layout = GridworldEnv().layout
    data = {
        "background": layout.background,
        "stations": layout.stations,
        "station_names": STATIONS,
        "plans": PLANS,
        "followers": [*LEARNED, *SHOWN_RULES],
        "betas": [f"{b:g}" for b in BETAS],
        "rhos": [f"{r:g}" for r in RHOS],
        "seeds": list(EPISODE_SEEDS),
        "episodes": episodes,
    }
    page = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data))
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(page)
    print(f"Saved {PAGE} ({PAGE.stat().st_size / 1e6:.1f} MB)")
