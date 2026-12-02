"""Checks the two layout conditions of documents/environment.md, section Grid.

Usage: uv run python experiments/layout_check.py [--beta 5] [--rho 0]
"""

import argparse

import numpy as np

from intent_rl.grid import INTERACT
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader
from intent_rl.oracle import Oracle

ACTION_NAMES = ("up", "down", "left", "right", "stay", "interact")


def shared_steps(layout, beta=30.0):
    """Initial steps during which every plan's most likely leader action is the same one,
    taken with probability above 0.99."""
    leader = Leader(layout, beta, rho=0.0)
    cell, visited = layout.leader_start, set()
    for step in range(100):
        probs = [leader.action_probabilities(p, cell, visited) for p in PLANS]
        actions = {int(np.argmax(p)) for p in probs}
        if len(actions) > 1 or min(p.max() for p in probs) < 0.99:
            return step
        action = actions.pop()
        if action == INTERACT:
            visited = visited | {layout.station_beside(cell)}
        cell = layout.moved(cell, action)
    return 100


def best_responses(env, oracle, steps=20):
    """For each plan: the oracle's first action and the stations it completes in a
    greedy episode of the given length, seeded identically across plans."""
    out = {}
    for plan in PLANS:
        env.reset(seed=0, options={"plan": plan})
        first, stations = oracle.act(env), []
        for _ in range(steps):
            action, before = oracle.act(env), list(env.complete)
            env.step(action)
            station = env.layout.station_beside(env.follower_cell)
            if (
                action == INTERACT
                and station is not None
                and before[station] != env.complete[station]
            ):
                stations.append("ABC"[station])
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
        f"\nAll plans move the leader the same way for {shared_steps(env.layout)} steps."
    )
    print(f"Oracle best responses at beta = {args.beta}, rho = {args.rho}:")
    for plan, (first, stations) in best_responses(env, oracle).items():
        print(
            f"  {plan}: first action {first}; completes {', '.join(stations) or 'nothing'} in 20 steps"
        )
