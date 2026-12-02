import numpy as np
import pytest

from intent_rl.grid import INTERACT, MOVES, STAY
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.oracle import Oracle

BETA, RHO = 2.0, 0.05


@pytest.fixture(scope="module")
def oracle():
    env = GridworldEnv(beta=BETA, rho=RHO)
    return Oracle(env.layout, BETA, RHO, tol=1e-4)


def test_value_iteration_reaches_a_fixed_point_of_the_bellman_backup(oracle):
    values = oracle.q.max(-1).ravel()
    backup = oracle.reward + oracle.gamma * (
        oracle.weights * values[oracle.next_state]
    ).sum(-1)
    backup = np.einsum("flcvqa,pq->flcvpa", backup, oracle.switch)
    # The Bellman backup contracts by gamma, so the tolerance bounds the residual.
    assert np.abs(backup - oracle.q).max() < 1e-4


def walk_to(env, stations):
    """Interacts beside the first of the stations, or steps toward the nearest one."""
    distances = env.leader.distances
    if not stations:
        return STAY
    goal = min(stations, key=lambda s: distances[s][env.follower_cell])
    if distances[goal][env.follower_cell] == 0:
        return INTERACT
    return min(
        MOVES, key=lambda a: distances[goal][env.layout.moved(env.follower_cell, a)]
    )


def incomplete(env):
    return [s for s, done in enumerate(env.complete) if not done]


def not_the_leaders_target(env):
    target = env.leader.target(env.leader.plan, env.leader_cell, env.leader.visited)
    return [s for s in incomplete(env) if s != target] or incomplete(env)


HAND_WRITTEN = {
    "stay": lambda env, rng: STAY,
    "random": lambda env, rng: int(rng.integers(6)),
    "nearest incomplete station": lambda env, rng: walk_to(env, incomplete(env)),
    "stations the leader is not heading to": lambda env, rng: walk_to(
        env, not_the_leaders_target(env)
    ),
}


def mean_score(policy, plan, episodes=20):
    env = GridworldEnv(beta=BETA, rho=RHO)
    rng = np.random.default_rng(0)
    scores = []
    for seed in range(episodes):
        env.reset(seed=seed, options={"plan": plan})
        scores.append(sum(env.step(policy(env, rng))[1] for _ in range(env.horizon)))
    return np.mean(scores)


@pytest.mark.parametrize("plan", PLANS)
def test_greedy_oracle_scores_at_least_as_well_as_hand_written_followers(oracle, plan):
    oracle_score = mean_score(lambda env, rng: oracle.act(env), plan)
    for name, policy in HAND_WRITTEN.items():
        assert oracle_score >= mean_score(policy, plan), name
