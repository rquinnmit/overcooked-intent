import numpy as np
import pytest

from intent_rl.grid import INTERACT, MOVES, N_ACTIONS, STAY
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, target
from intent_rl.plan_aware import PlanAwareQ

BETA, RHO = 2.0, 0.05


@pytest.fixture(scope="module")
def plan_aware():
    env = GridworldEnv(beta=BETA, rho=RHO)
    return PlanAwareQ(env.layout, BETA, RHO, tol=1e-4)


def test_value_iteration_reaches_a_fixed_point_of_the_bellman_backup(plan_aware):
    assert np.abs(plan_aware.backup(plan_aware.q) - plan_aware.q).max() < 1e-4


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
def test_greedy_plan_aware_follower_scores_at_least_as_well_as_hand_written_followers(
    plan_aware, plan
):
    plan_aware_score = mean_score(lambda env, rng: plan_aware.act(env), plan)
    for name, policy in HAND_WRITTEN.items():
        assert plan_aware_score >= mean_score(policy, plan), name


@pytest.mark.parametrize("plan", PLANS)
def test_rules_act_as_the_plan_aware_follower_for_the_plan_the_belief_is_certain_of(
    plan_aware, plan
):
    env = GridworldEnv(beta=BETA, rho=RHO)
    rng = np.random.default_rng(0)
    env.reset(seed=0, options={"plan": plan})
    for _ in range(env.horizon):
        for believed in range(len(PLANS)):
            env.belief.probabilities = np.eye(len(PLANS))[believed]
            q = plan_aware.q_values(env)[believed]
            assert plan_aware.act_most_likely(env) == np.argmax(q)
            assert plan_aware.act_qmdp(env) == np.argmax(q)
        env.step(int(rng.integers(N_ACTIONS)))
