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
        station = target(plan, env.follower_held, env.grill)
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


def test_plan_blind_follower_ignores_the_belief_and_the_true_plan(plan_aware):
    env = GridworldEnv(beta=BETA, rho=RHO)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(env.horizon):
        env.belief.probabilities = np.full(len(PLANS), 1 / len(PLANS))
        blind = plan_aware.act_blind(env)
        assert blind == plan_aware.act_qmdp(env)
        for plan in PLANS:
            env.leader.plan = plan
            env.belief.probabilities = rng.dirichlet(np.ones(len(PLANS)))
            assert plan_aware.act_blind(env) == blind
        env.step(int(rng.integers(N_ACTIONS)))


class FixedLeader:
    """A leader on a fixed plan that plays a fixed action, so one joint action can be stepped."""

    def __init__(self, plan, action):
        self.plan, self.action = plan, action

    def reset(self, rng, plan=None):
        pass

    def act(self, cell, held, grill, rng):
        self.current_target = target(self.plan, held, grill)
        return self.action


@pytest.mark.parametrize("cook_time", [0, 3])
def test_transitions_and_rewards_match_the_environment(cook_time):
    beta, rho = 1.5, 0.2
    model = PlanAwareQ(GridworldEnv().layout, beta, rho, cook_time=cook_time, tol=1)
    full = model.next_state.shape
    weights = np.broadcast_to(model.weights, full)
    rng = np.random.default_rng(cook_time)
    for _ in range(300):
        f, l = rng.choice(len(model.cells), size=2, replace=False)
        fh, lh = rng.integers(3, size=2)
        g, k, af = (
            rng.integers(full[4]),
            rng.integers(len(PLANS)),
            rng.integers(N_ACTIONS),
        )
        expected_served = 0.0
        for al in range(N_ACTIONS):
            leader = FixedLeader(PLANS[k], al)
            env = GridworldEnv(beta=beta, rho=rho, cook_time=cook_time, leader=leader)
            env.reset(seed=0)
            env.follower_cell, env.leader_cell = model.cells[f], model.cells[l]
            env.follower_held, env.leader_held, env.grill = int(fh), int(lh), int(g)
            *_, info = env.step(int(af))
            state = (
                model.index[env.follower_cell],
                model.index[env.leader_cell],
                env.follower_held,
                env.leader_held,
                env.grill,
                k,
            )
            index = (f, l, fh, lh, g, k, af, al)
            assert model.next_state[index] == np.ravel_multi_index(state, full[:6])
            expected_served += weights[index] * info["served"]
        assert np.isclose(model.reward[f, l, fh, lh, g, k, af], expected_served)


def test_backup_matches_sampled_steps_with_a_switching_leader():
    beta, rho, gamma, samples = 1.5, 0.5, 0.99, 3000
    model = PlanAwareQ(GridworldEnv().layout, beta, rho, gamma=gamma, tol=1)
    rng = np.random.default_rng(0)
    q = rng.random(model.reward.shape)
    backed_up = model.backup(q)
    env = GridworldEnv(beta=beta, rho=rho)
    for _ in range(5):
        f, l = rng.choice(len(model.cells), size=2, replace=False)
        fh, lh, g = (int(x) for x in rng.integers(3, size=3))
        k, af = int(rng.integers(len(PLANS))), int(rng.integers(N_ACTIONS))
        returns = []
        for seed in range(samples):
            env.reset(seed=seed)
            env.follower_cell, env.leader_cell = model.cells[f], model.cells[l]
            env.follower_held, env.leader_held, env.grill = fh, lh, g
            env.leader.plan = PLANS[k]
            *_, info = env.step(af)
            after = q[
                model.index[env.follower_cell],
                model.index[env.leader_cell],
                env.follower_held,
                env.leader_held,
                env.grill,
                PLANS.index(env.leader.plan),
            ]
            returns.append(info["served"] + gamma * after.max())
        error = 4 * np.std(returns) / np.sqrt(samples)
        assert abs(np.mean(returns) - backed_up[f, l, fh, lh, g, k, af]) < error
