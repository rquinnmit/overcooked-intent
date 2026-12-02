import numpy as np
from layouts import TEST_LAYOUT

from intent_rl.belief import BeliefFilter
from intent_rl.grid import INTERACT, STAY, Layout
from intent_rl.leader import Leader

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
