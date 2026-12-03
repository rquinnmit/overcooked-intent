import itertools

import numpy as np
import pytest
from layouts import TEST_LAYOUT, make_env

from intent_rl.belief import BeliefFilter
from intent_rl.grid import STAY, Layout
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader

LAYOUT = Layout(TEST_LAYOUT)


def test_belief_starts_uniform():
    belief = BeliefFilter(Leader(LAYOUT, beta=0.0, rho=0.3))
    assert np.allclose(belief.probabilities, 1 / 3)


def brute_force_posterior(model, steps):
    """P(plan at the last step | leader states and actions), summed over plan sequences."""
    n = len(PLANS)
    posterior = np.zeros(n)
    for plans in itertools.product(range(n), repeat=len(steps)):
        weight = 1 / n
        for t, (plan, (state, action)) in enumerate(zip(plans, steps)):
            if t > 0:
                weight *= 1 - model.rho if plan == plans[t - 1] else model.rho / (n - 1)
            weight *= model.action_probabilities(PLANS[plan], *state)[action]
        posterior[plans[-1]] += weight
    return posterior / posterior.sum()


@pytest.mark.parametrize("seed", range(5))
def test_posterior_matches_brute_force_when_the_model_matches_the_leader(seed):
    env = make_env(beta=3.0, rho=0.2)
    env.reset(seed=seed)
    steps = []
    for _ in range(7):
        state = (env.leader_cell, env.leader_held, env.grill_full)
        env.step(STAY)
        steps.append((state, env.leader_action))
    expected = brute_force_posterior(env.leader, steps)
    assert np.allclose(env.belief.probabilities, expected)


@pytest.mark.parametrize("plan", PLANS)
def test_belief_on_the_true_plan_reaches_one_once_the_plans_diverge(plan):
    env = GridworldEnv(beta=30.0, rho=0.0)
    env.reset(seed=0, options={"plan": plan})
    # The spec's layout moves the leader up for 3 steps under every plan.
    for _ in range(3):
        env.step(STAY)
    assert np.allclose(env.belief.probabilities, 1 / 3, atol=0.01)
    for _ in range(27):
        env.step(STAY)
    assert env.belief.probabilities[PLANS.index(plan)] > 1 - 1e-6
