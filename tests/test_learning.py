import numpy as np
import pytest

from intent_rl.grid import INTERACT, LAYOUT, LEFT, STAY, Layout
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import Leader
from intent_rl.learning import evaluate, greedy, train
from intent_rl.oracle import Oracle
from intent_rl.wrappers import BeliefLevel, OraclePlan

BETA = 5.0
TRAINING_EPISODES = 100_000


class CirclingLeader(Leader):
    def reset(self, rng, plan=None):
        super().reset(rng, plan="circling")


def test_evaluate_counts_stations_completed_per_episode():
    # The circling leader completes nothing, and the follower steps beside A and completes it.
    env = GridworldEnv(leader=CirclingLeader(Layout(LAYOUT), beta=50.0, rho=0.0))
    script = [LEFT, INTERACT]

    def policy(observation):
        t = env.unwrapped.t
        return script[t] if t < len(script) else STAY

    assert evaluate(env, policy, episodes=3, seed=0) == 1.0


def test_training_with_a_fixed_seed_is_reproducible():
    def q():
        return train(BeliefLevel(GridworldEnv(beta=BETA, rho=0.1)), episodes=20, seed=3)

    assert np.array_equal(q(), q())


@pytest.mark.slow
def test_learned_oracle_follower_scores_within_5_percent_of_value_iteration():
    env = OraclePlan(GridworldEnv(beta=BETA))
    oracle = Oracle(env.unwrapped.layout, BETA, rho=0.0, tol=1e-4)
    q = train(env, episodes=TRAINING_EPISODES, seed=0)
    exact = evaluate(env, lambda obs: oracle.act(env.unwrapped), episodes=200, seed=1)
    learned = evaluate(env, greedy(q), episodes=200, seed=1)
    assert learned >= 0.95 * exact
