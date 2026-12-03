from itertools import pairwise

import numpy as np
import pytest
from layouts import TEST_LAYOUT, make_env

from intent_rl.grid import (
    COOKED,
    FRIDGE,
    GRILL,
    INTERACT,
    NOTHING,
    RAW,
    RIGHT,
    SERVE,
    STAY,
    UP,
    Layout,
)
from intent_rl.leader import PLANS, ROLE, Leader, target

LAYOUT = Layout(TEST_LAYOUT)


@pytest.mark.parametrize(
    "plan, held, grill_full, station",
    [
        ("full cook", NOTHING, False, FRIDGE),
        ("full cook", NOTHING, True, GRILL),  # takes the cooked patty back
        ("prep cook", NOTHING, False, FRIDGE),
        ("prep cook", NOTHING, True, FRIDGE),  # never takes a cooked patty
        ("server", NOTHING, False, GRILL),  # waits at the grill for a patty
        ("server", NOTHING, True, GRILL),
    ]
    + [(plan, RAW, full, GRILL) for plan in PLANS for full in (False, True)]
    + [(plan, COOKED, full, SERVE) for plan in PLANS for full in (False, True)],
)
def test_target_follows_the_plan_only_with_empty_hands(plan, held, grill_full, station):
    assert target(plan, held, grill_full) == station


def test_role_pairs_prep_cook_with_server_and_full_cook_with_itself():
    assert ROLE == {
        "full cook": "full cook",
        "prep cook": "server",
        "server": "prep cook",
    }


@pytest.mark.parametrize("plan", PLANS)
def test_beta_zero_gives_uniform_actions(plan):
    leader = Leader(LAYOUT, beta=0.0, rho=0.0)
    probs = leader.action_probabilities(plan, (3, 3), NOTHING, False)
    assert np.allclose(probs, 1 / 6)


@pytest.mark.parametrize(
    "plan, cell, held, grill_full, best",
    [
        ("full cook", (5, 1), NOTHING, False, UP),  # toward the fridge above (1, 1)
        ("full cook", (1, 1), NOTHING, False, INTERACT),
        ("full cook", (3, 1), RAW, False, UP),  # to (2, 1), left of the grill
        ("server", (2, 1), NOTHING, False, INTERACT),  # waits beside the empty grill
        ("prep cook", (2, 1), NOTHING, True, UP),  # back to the fridge
        ("full cook", (3, 4), COOKED, False, RIGHT),  # to (3, 5), left of serve
    ],
)
def test_large_beta_takes_the_shortest_path_to_the_target(
    plan, cell, held, grill_full, best
):
    leader = Leader(LAYOUT, beta=30.0, rho=0.0)
    assert leader.action_probabilities(plan, cell, held, grill_full)[best] > 0.99


def run(env, plan, steps):
    """Steps the env with a follower that stays; returns the observations and rewards."""
    env.reset(seed=0, options={"plan": plan})
    results = [env.step(STAY) for _ in range(steps)]
    return [r[0] for r in results], [r[1] for r in results]


@pytest.mark.parametrize("seed", range(6))
def test_full_cook_serves_alone_along_shortest_paths(seed):
    # From the fridge at (1, 1) the grill is 1 step away on two sides, which ties. Via
    # (1, 2): 4 steps up, take, 1 step, load, take back, 5 steps to (3, 5), serve: step 14.
    # Via (2, 1) the walk to serve is 7 steps: step 16. Each later burger adds 6 steps back
    # to the fridge and the same 10 or 12.
    env = make_env(beta=30.0, rho=0.0)
    env.reset(seed=seed, options={"plan": "full cook"})
    served = [t + 1 for t in range(60) if env.step(STAY)[1] > 0]
    assert served[0] in (14, 16)
    assert {b - a for a, b in pairwise(served)} <= {16, 18}


def test_prep_cook_loads_the_grill_then_waits_beside_it_with_a_second_patty():
    observations, rewards = run(make_env(beta=30.0, rho=0.0), "prep cook", 40)
    assert sum(rewards) == 0
    assert list(observations[-1][2:7]) == [2, 1, NOTHING, RAW, 1]


def test_server_waits_beside_the_empty_grill():
    observations, rewards = run(make_env(beta=30.0, rho=0.0), "server", 40)
    assert sum(rewards) == 0
    assert {tuple(obs[2:4]) for obs in observations[3:]} == {(2, 1)}


def plan_change_rate(rho, episodes=20, steps=100):
    env = make_env(beta=0.0, rho=rho)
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
