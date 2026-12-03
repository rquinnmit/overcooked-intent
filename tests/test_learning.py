import numpy as np
import pytest

from intent_rl.grid import INTERACT, LAYOUT, LEFT, RIGHT, STAY, UP, Layout
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import Leader
from intent_rl.learning import evaluate, greedy, train
from intent_rl.plan_aware import PlanAwareQ
from intent_rl.wrappers import BeliefLevel, PlanAware, PlanBlind

BETA = 5.0
TRAINING_EPISODES = 100_000


class ServerLeader(Leader):
    def reset(self, rng, plan=None):
        super().reset(rng, plan="server")


def test_evaluate_counts_burgers_served_per_episode():
    # The server leader waits left of the grill. The follower takes a patty from the fridge,
    # loads the grill from above and steps out of the way; the leader takes it and serves.
    env = GridworldEnv(leader=ServerLeader(Layout(LAYOUT), beta=50.0, rho=0.0))
    script = [UP] * 4 + [LEFT] * 3 + [INTERACT, RIGHT, INTERACT] + [RIGHT] * 3

    def policy(observation):
        t = env.unwrapped.t
        return script[t] if t < len(script) else STAY

    assert evaluate(env, policy, episodes=3, seed=0) == 1.0


def test_training_with_a_fixed_seed_is_reproducible():
    def q():
        return train(BeliefLevel(GridworldEnv(beta=BETA, rho=0.1)), episodes=20, seed=3)

    assert np.array_equal(q(), q())


def test_zero_episodes_leave_every_q_value_at_its_initial_value():
    q = train(PlanBlind(GridworldEnv()), episodes=0, seed=0, initial_q=7.0)
    assert np.all(q == 7.0)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="On the kitchen the learned follower reaches 0.79 of value iteration "
    "(notes/log/2026-12-03.md); learned followers are secondary (decision 0006).",
)
def test_learned_plan_aware_follower_scores_within_5_percent_of_value_iteration():
    env = PlanAware(GridworldEnv(beta=BETA))
    plan_aware = PlanAwareQ(env.unwrapped.layout, BETA, rho=0.0, tol=1e-4)
    q = train(env, episodes=TRAINING_EPISODES, seed=0)
    exact = evaluate(
        env, lambda obs: plan_aware.act(env.unwrapped), episodes=200, seed=1
    )
    learned = evaluate(env, greedy(q), episodes=200, seed=1)
    assert learned >= 0.95 * exact
