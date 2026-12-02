import itertools

import numpy as np
import pytest
from layouts import TEST_LAYOUT, make_env

from intent_rl.belief import BeliefFilter
from intent_rl.grid import INTERACT, STAY, Layout
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader

LAYOUT = Layout(TEST_LAYOUT)


def test_belief_starts_uniform():
    belief = BeliefFilter(Leader(LAYOUT, beta=0.0, rho=0.3))
    assert np.allclose(belief.probabilities, 1 / 3)


def test_update_applies_switching_then_bayes_rule():
    # With beta = 0 every plan acts uniformly (likelihood 1/6), except that the specialist
    # stays with probability 1 once it has visited A and B.
    belief = BeliefFilter(Leader(LAYOUT, beta=0.0, rho=0.3))
    belief.update((1, 2), INTERACT)  # beside A
    belief.update((2, 1), INTERACT)  # beside B
    assert np.allclose(belief.probabilities, 1 / 3)
    belief.update((2, 1), STAY)
    assert np.allclose(belief.probabilities, [1 / 8, 1 / 8, 3 / 4])
    # Switching moves the belief to 0.7 b + 0.15 (1 - b) = (7/32, 7/32, 9/16) before Bayes rule.
    belief.update((2, 1), STAY)
    assert np.allclose(belief.probabilities, [7 / 122, 7 / 122, 54 / 61])
    assert belief.most_likely() == "specialist"


def test_end_round_forgets_the_leaders_visits():
    belief = BeliefFilter(Leader(LAYOUT, beta=0.0, rho=0.0))
    belief.update((1, 2), INTERACT)
    belief.update((2, 1), INTERACT)
    belief.end_round()
    # The specialist targets A again, so it no longer stays with probability 1.
    belief.update((2, 1), STAY)
    assert np.allclose(belief.probabilities, 1 / 3)


def brute_force_posterior(model, steps):
    """P(plan at the last step | leader actions), summed over every sequence of plans."""
    n = len(PLANS)
    posterior = np.zeros(n)
    for plans in itertools.product(range(n), repeat=len(steps)):
        weight = 1 / n
        visited = set()
        for t, (plan, (cell, action)) in enumerate(zip(plans, steps)):
            if t > 0:
                weight *= 1 - model.rho if plan == plans[t - 1] else model.rho / (n - 1)
            weight *= model.action_probabilities(PLANS[plan], cell, visited)[action]
            station = model.layout.station_beside(cell)
            if action == INTERACT and station is not None:
                visited = visited | {station}
        posterior[plans[-1]] += weight
    return posterior / posterior.sum()


@pytest.mark.parametrize("seed", range(5))
def test_posterior_matches_brute_force_when_the_model_matches_the_leader(seed):
    env = make_env(beta=3.0, rho=0.2)
    env.reset(seed=seed)
    steps = []
    for _ in range(6):
        cell = env.leader_cell
        env.step(STAY)
        steps.append((cell, env.leader_action))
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
