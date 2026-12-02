"""Checks the two layout conditions of documents/environment.md, section Grid.

Usage: uv run python experiments/layout_check.py [--beta 5] [--rho 0]
"""

import argparse

import numpy as np

from intent_rl.grid import INTERACT, STATIONS
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader
from intent_rl.oracle import Oracle

ACTION_NAMES = ("up", "down", "left", "right", "stay", "interact")
STEPS = 20


def shared_steps(layout, beta=30.0):
    """Initial steps in which every plan's leader takes the same action with probability > 0.99."""
    leader = Leader(layout, beta, rho=0.0)
    cell, visited = layout.leader_start, set()
    for step in range(STEPS):
        probs = [leader.action_probabilities(p, cell, visited) for p in PLANS]
        actions = {int(np.argmax(p)) for p in probs}
        if len(actions) > 1 or min(p.max() for p in probs) < 0.99:
            return step
        action = actions.pop()
        if action == INTERACT:
            visited = visited | {layout.station_beside(cell)}
        cell = layout.moved(cell, action)
    return STEPS


def best_responses(env, oracle):
    """Per plan: the oracle's first action and the stations the follower completes greedily."""
    out = {}
    for plan in PLANS:
        env.reset(seed=0, options={"plan": plan})
        first, stations = oracle.act(env), []
        for _ in range(STEPS):
            action, before = oracle.act(env), list(env.complete)
            env.step(action)
            station = env.layout.station_beside(env.follower_cell)
            if action == INTERACT and station is not None and not before[station]:
                stations.append(STATIONS[station])
        out[plan] = (ACTION_NAMES[first], stations)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--rho", type=float, default=0.0)
    args = parser.parse_args()
    env = GridworldEnv(beta=args.beta, rho=args.rho)
    oracle = Oracle(env.layout, args.beta, args.rho)
    env.reset(seed=0)
    print(env.render())
    print(
        f"\nAll plans move the leader the same way for {shared_steps(env.layout)} steps at beta = 30."
    )
    print(f"Oracle best responses at beta = {args.beta}, rho = {args.rho}:")
    for plan, (first, stations) in best_responses(env, oracle).items():
        print(
            f"  {plan}: first action {first}; completes {', '.join(stations) or 'nothing'} in {STEPS} steps"
        )
