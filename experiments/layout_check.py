"""Checks the two layout conditions of documents/environment.md, section Grid.

Usage: uv run python experiments/layout_check.py [--beta 5] [--rho 0]
"""

import argparse

import numpy as np

from intent_rl.grid import COOK_TIME, EMPTY, INTERACT, NOTHING, STATIONS, interact, tick
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader, target
from intent_rl.plan_aware import PlanAwareQ

ACTION_NAMES = ("up", "down", "left", "right", "stay", "interact")
STEPS = 20


def shared_steps(layout, beta=30.0):
    """Initial steps in which every plan's leader takes the same action with probability > 0.99."""
    leader = Leader(layout, beta, rho=0.0)
    cell, held, grill = layout.leader_start, NOTHING, EMPTY
    for step in range(STEPS):
        probs = [leader.action_probabilities(p, cell, held, grill) for p in PLANS]
        actions = {int(np.argmax(p)) for p in probs}
        if len(actions) > 1 or min(p.max() for p in probs) < 0.99:
            return step
        action = actions.pop()
        station = layout.station_beside(cell)
        goal = target(
            PLANS[0], held, grill
        )  # chosen before the countdown, as in Leader.act
        grill = tick(grill)
        if action == INTERACT and station == goal:
            held, grill, _ = interact(station, held, grill, COOK_TIME)
        cell = layout.moved(cell, action)
    return STEPS


def best_responses(env, plan_aware):
    """Per plan: the plan-aware follower's first action and the stations its follower uses greedily."""
    out = {}
    for plan in PLANS:
        env.reset(seed=0, options={"plan": plan})
        first, stations = plan_aware.act(env), []
        for _ in range(STEPS):
            action = plan_aware.act(env)
            before = env.follower_held
            env.step(action)
            station = env.layout.station_beside(env.follower_cell)
            # Every effective follower interact changes its item; the leader can change the grill.
            if action == INTERACT and env.follower_held != before:
                stations.append(STATIONS[station])
        out[plan] = (ACTION_NAMES[first], stations)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--rho", type=float, default=0.0)
    args = parser.parse_args()
    env = GridworldEnv(beta=args.beta, rho=args.rho)
    plan_aware = PlanAwareQ(env.layout, args.beta, args.rho)
    env.reset(seed=0)
    print(env.render())
    print(
        f"\nAll plans move the leader the same way for {shared_steps(env.layout)} steps at beta = 30."
    )
    print(
        f"Plan-aware follower's best responses at beta = {args.beta}, rho = {args.rho}:"
    )
    for plan, (first, stations) in best_responses(env, plan_aware).items():
        print(
            f"  {plan}: first action {first}; uses {', '.join(stations) or 'nothing'} in {STEPS} steps"
        )
