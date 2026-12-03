import numpy as np
import pytest

from intent_rl.grid import INTERACT, MOVES, N_ACTIONS, STAY
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, target
from intent_rl.oracle import Oracle

BETA, RHO = 2.0, 0.05


@pytest.fixture(scope="module")
def oracle():
    env = GridworldEnv(beta=BETA, rho=RHO)
    return Oracle(env.layout, BETA, RHO, tol=1e-4)


def test_value_iteration_reaches_a_fixed_point_of_the_bellman_backup(oracle):
    assert np.abs(oracle.backup(oracle.q) - oracle.q).max() < 1e-4


def work_as(plan):
    """A hand-written follower that works the given plan's role along shortest paths."""

    def policy(env, rng):
        station = target(plan, env.follower_held, env.grill_full)
        dist = env.leader.distances[station]
        if dist[env.follower_cell] == 0:
            return INTERACT
        return min(MOVES, key=lambda a: dist[env.layout.moved(env.follower_cell, a)])

    return policy


HAND_WRITTEN = {
    "stay": lambda env, rng: STAY,
    "random": lambda env, rng: int(rng.integers(N_ACTIONS)),
    **{f"works as {plan}": work_as(plan) for plan in PLANS},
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


@pytest.mark.parametrize("plan", PLANS)
def test_rules_act_as_the_oracle_for_the_plan_the_belief_is_certain_of(oracle, plan):
    env = GridworldEnv(beta=BETA, rho=RHO)
    rng = np.random.default_rng(0)
    env.reset(seed=0, options={"plan": plan})
    for _ in range(env.horizon):
        for believed in range(len(PLANS)):
            env.belief.probabilities = np.eye(len(PLANS))[believed]
            q = oracle.q_values(env)[believed]
            assert oracle.act_most_likely(env) == np.argmax(q)
            assert oracle.act_qmdp(env) == np.argmax(q)
        env.step(int(rng.integers(N_ACTIONS)))
