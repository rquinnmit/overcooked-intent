from itertools import pairwise

import numpy as np
import pytest
from layouts import TEST_LAYOUT, make_env

from intent_rl.grid import (
    COOKED,
    EMPTY,
    FRIDGE,
    GRILL,
    INTERACT,
    NOTHING,
    RAW,
    READY,
    RIGHT,
    SERVE,
    STAY,
    UP,
    Layout,
)
from intent_rl.leader import PLANS, ROLE, Leader, Saboteur, target

LAYOUT = Layout(TEST_LAYOUT)
COOKING = READY + 2  # a patty with 2 steps left


@pytest.mark.parametrize(
    "plan, held, grill, station",
    [
        ("full cook", NOTHING, EMPTY, FRIDGE),
        ("full cook", NOTHING, READY, GRILL),  # takes the cooked patty back
        ("full cook", NOTHING, COOKING, GRILL),  # waits while it cooks
        ("prep cook", NOTHING, EMPTY, FRIDGE),
        ("prep cook", NOTHING, READY, FRIDGE),  # never takes a cooked patty
        ("prep cook", NOTHING, COOKING, FRIDGE),
        ("server", NOTHING, EMPTY, GRILL),  # waits at the grill for a patty
        ("server", NOTHING, COOKING, GRILL),
        ("server", NOTHING, READY, GRILL),
    ]
    + [(plan, RAW, g, GRILL) for plan in PLANS for g in (EMPTY, COOKING, READY)]
    + [(plan, COOKED, g, SERVE) for plan in PLANS for g in (EMPTY, COOKING, READY)],
)
def test_target_follows_the_plan_only_with_empty_hands(plan, held, grill, station):
    assert target(plan, held, grill) == station


def test_role_pairs_prep_cook_with_server_and_full_cook_with_itself():
    assert ROLE == {
        "full cook": "full cook",
        "prep cook": "server",
        "server": "prep cook",
    }


@pytest.mark.parametrize("plan", PLANS)
def test_beta_zero_gives_uniform_actions(plan):
    leader = Leader(LAYOUT, beta=0.0, rho=0.0)
    probs = leader.action_probabilities(plan, (3, 3), NOTHING, EMPTY)
    assert np.allclose(probs, 1 / 6)


@pytest.mark.parametrize(
    "plan, cell, held, grill, best",
    [
        ("full cook", (5, 1), NOTHING, EMPTY, UP),  # toward the fridge above (1, 1)
        ("full cook", (1, 1), NOTHING, EMPTY, INTERACT),
        ("full cook", (3, 1), RAW, EMPTY, UP),  # to (2, 1), left of the grill
        ("full cook", (2, 1), NOTHING, COOKING, INTERACT),  # waits beside it
        ("server", (2, 1), NOTHING, EMPTY, INTERACT),  # waits beside the empty grill
        ("prep cook", (2, 1), NOTHING, READY, UP),  # back to the fridge
        ("full cook", (3, 4), COOKED, EMPTY, RIGHT),  # to (3, 5), left of serve
    ],
)
def test_large_beta_takes_the_shortest_path_to_the_target(
    plan, cell, held, grill, best
):
    leader = Leader(LAYOUT, beta=30.0, rho=0.0)
    assert leader.action_probabilities(plan, cell, held, grill)[best] > 0.99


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


@pytest.mark.parametrize("seed", range(6))
def test_full_cook_waits_three_steps_for_its_patty(seed):
    # The same route as with instant cooking, but the patty is taken 3 steps after
    # loading instead of 1: each burger takes 2 steps longer.
    env = make_env(beta=30.0, rho=0.0, cook_time=3)
    env.reset(seed=seed, options={"plan": "full cook"})
    served = [t + 1 for t in range(60) if env.step(STAY)[1] > 0]
    assert served[0] in (16, 18)
    assert {b - a for a, b in pairwise(served)} <= {18, 20}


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


# Right of the fridge's access cell (1, 1) and above the grill: blocks the short route to serve.
BLOCK = (1, 2)


def test_saboteur_walks_to_the_blocking_cell_and_never_interacts():
    # From the start (5, 1), up the left corridor to (1, 1) and right: 5 steps.
    env = make_env(beta=5.0, rho=0.0, leader=Saboteur(LAYOUT, BLOCK))
    env.reset(seed=0)
    cells, actions = [], []
    for _ in range(env.horizon):
        env.step(STAY)
        cells.append(env.leader_cell)
        actions.append(env.leader_action)
    assert cells[3:5] == [(1, 1), BLOCK]
    assert set(cells[4:]) == {BLOCK}
    assert INTERACT not in actions


def test_switched_saboteur_cooperates_until_its_switch_step():
    cooperator = Leader(LAYOUT, beta=30.0, rho=0.0)
    saboteur = Saboteur(LAYOUT, BLOCK, cooperator, switch_steps=[30])
    env = make_env(beta=5.0, rho=0.0, leader=saboteur)
    env.reset(seed=0, options={"plan": "full cook"})
    plans, actions = [], []
    for _ in range(env.horizon):
        plans.append(env.step(STAY)[4]["plan"])
        actions.append(env.leader_action)
    assert saboteur.switch_step == 30
    assert set(plans[:30]) == {"full cook"}
    assert set(plans[30:]) == {"sabotage"}
    assert INTERACT in actions[:30]
    assert INTERACT not in actions[30:]
    assert env.leader_cell == BLOCK
