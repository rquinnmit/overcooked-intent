from itertools import pairwise

import numpy as np
import pytest

from intent_rl.grid import INTERACT, LEFT, RIGHT, STAY, UP, Layout
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader

LAYOUT = Layout(
    """
##A####
#.....#
B.....#
#.....C
#.....#
#.L.F.#
#######
"""
)


@pytest.mark.parametrize("plan", PLANS)
def test_beta_zero_gives_uniform_actions(plan):
    leader = Leader(LAYOUT, beta=0.0, rho=0.0)
    probs = leader.action_probabilities(plan, (3, 3), visited=set())
    assert np.allclose(probs, 1 / 6)


A, B, C = range(3)


@pytest.mark.parametrize(
    "plan, cell, visited, best",
    [
        ("fixed-route", (3, 2), set(), UP),  # toward A, beside it at (1, 2)
        ("fixed-route", (1, 2), set(), INTERACT),
        ("fixed-route", (2, 3), {A}, LEFT),  # toward B, beside it at (2, 1)
        ("nearest-first", (3, 4), set(), RIGHT),  # C is 1 step away; A and B are 4
        ("nearest-first", (2, 2), set(), UP),  # A and B tie at 1 step; ties go to A
        ("specialist", (3, 4), {A, B}, STAY),
    ],
)
def test_large_beta_takes_the_shortest_path_to_the_target(plan, cell, visited, best):
    leader = Leader(LAYOUT, beta=30.0, rho=0.0)
    probs = leader.action_probabilities(plan, cell, visited)
    assert probs[best] > 0.99


def run(env, plan, steps):
    """Steps the env with a follower that stays; returns the observations and rewards."""
    env.reset(seed=0, options={"plan": plan})
    results = [env.step(STAY) for _ in range(steps)]
    return [r[0] for r in results], [r[1] for r in results]


@pytest.mark.parametrize(
    "plan, second_round_first",
    [
        ("nearest-first", (15, [0, 0, 1])),  # the round ends beside C, so C is nearest
        ("fixed-route", (20, [1, 0, 0])),
    ],
)
def test_leader_completes_a_b_c_along_shortest_paths(plan, second_round_first):
    observations, rewards = run(GridworldEnv(beta=30.0, rho=0.0), plan, 20)
    completion_steps = [t + 1 for t, r in enumerate(rewards) if r > 0]
    assert completion_steps == [5, 8, 14, second_round_first[0]]
    flags = [list(observations[t - 1][4:7]) for t in completion_steps]
    assert flags == [[1, 0, 0], [1, 1, 0], [0, 0, 0], second_round_first[1]]


def test_specialist_stays_in_place_after_visiting_a_and_b():
    observations, rewards = run(GridworldEnv(beta=30.0, rho=0.0), "specialist", 100)
    assert [t + 1 for t, r in enumerate(rewards) if r > 0] == [5, 8]
    leader_cells = {tuple(obs[2:4]) for obs in observations[8:]}
    assert leader_cells == {(2, 1)}


def test_random_walking_specialist_never_completes_c():
    env = GridworldEnv(beta=0.0, rho=0.0)
    for seed in range(20):
        env.reset(seed=seed, options={"plan": "specialist"})
        for _ in range(100):
            obs, *_ = env.step(STAY)
            assert obs[6] == 0


def plan_change_rate(rho, episodes=20, steps=100):
    env = GridworldEnv(beta=0.0, rho=rho)
    changes = 0
    for seed in range(episodes):
        _, info = env.reset(seed=seed)
        plans = [info["plan"]] + [env.step(STAY)[4]["plan"] for _ in range(steps)]
        changes += sum(a != b for a, b in pairwise(plans))
    return changes / (episodes * steps)


def test_plan_never_changes_without_switching():
    assert plan_change_rate(rho=0.0) == 0


def test_plan_switch_rate_matches_rho():
    rho, n = 0.2, 2000
    standard_error = (rho * (1 - rho) / n) ** 0.5
    assert abs(plan_change_rate(rho) - rho) < 4 * standard_error
