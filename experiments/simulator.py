"""The simulator page of documents/environment.md, Visualization.

Records one episode for every value-iteration follower, plan, beta, rho and episode seed, plus the
hidden-saboteur episodes of experiments/sabotage.py for its followers and setting, and writes them to
figures/simulator_data.js. figures/simulator.html, a copy of
experiments/simulator_template.html, loads that file, so the two must stay side by side.

Usage: uv run python experiments/simulator.py
"""

import itertools
import json
from multiprocessing import Pool
from pathlib import Path

from sabotage import BETA, FOLLOWERS_UNDER_TEST, RHO, setup
from value_of_inference import BETAS, FOLLOWERS, RHOS

from intent_rl.grid import COOK_TIME, INTERACT, MOVES, READY, STATIONS, STAY
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.plan_aware import PlanAwareQ
from intent_rl.recording import record

EPISODE_SEEDS = range(5)
HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "simulator_template.html"
PAGE = HERE.parent / "figures" / "simulator.html"
DATA = PAGE.with_name("simulator_data.js")
# The page's plan menu entries for the conditions of experiments/sabotage.py.
SABOTAGE = {"sabotage": "whole episode", "switch to sabotage": "switch-in"}


def columns(frames):
    """The frames as one list per field, with the belief rounded, to keep the page small."""
    episode = {key: [frame[key] for frame in frames] for key in frames[0]}
    episode["belief"] = [[round(p, 3) for p in b] for b in episode["belief"]]
    return episode


def setting(beta, rho):
    """Every follower's recorded episodes at one beta and rho, keyed as the page looks them up."""
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    return {
        f"{name}|{plan}|{beta:g}|{rho:g}|{seed}": columns(
            record(env, lambda observation, act=act: act(q, env), plan, seed)
        )
        for name, act in FOLLOWERS.items()
        for plan, seed in itertools.product(PLANS, EPISODE_SEEDS)
    }


def sabotage(entry):
    """The hidden-saboteur episodes of one plan menu entry, at experiments/sabotage.py's setting."""
    episodes = {}
    for name in FOLLOWERS_UNDER_TEST:
        env, policy = setup(SABOTAGE[entry], name)
        for seed in EPISODE_SEEDS:
            frames = record(
                env, lambda obs, act=policy, world=env: act(world), None, seed
            )
            episodes[f"{name}|{entry}|{BETA:g}|{RHO:g}|{seed}"] = columns(frames)
    return episodes


if __name__ == "__main__":
    with Pool() as pool:
        recorded = pool.starmap(setting, itertools.product(BETAS, RHOS))
        recorded += pool.map(sabotage, SABOTAGE)
    episodes = {key: episode for part in recorded for key, episode in part.items()}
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
        "sabotage": {
            "entries": list(SABOTAGE),
            "followers": FOLLOWERS_UNDER_TEST,
            "beta": f"{BETA:g}",
            "rho": f"{RHO:g}",
        },
        "followers": list(FOLLOWERS),
        "betas": [f"{b:g}" for b in BETAS],
        "rhos": [f"{r:g}" for r in RHOS],
        "seeds": list(EPISODE_SEEDS),
        "episodes": episodes,
    }
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(TEMPLATE.read_text())
    DATA.write_text(f"const DATA = {json.dumps(data)};\n")
    print(f"Saved {PAGE} and {DATA} ({DATA.stat().st_size / 1e6:.1f} MB)")
