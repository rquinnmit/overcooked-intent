"""The scripted leader of documents/environment.md, section Leader."""

import numpy as np

from intent_rl.grid import (
    COOKED,
    FRIDGE,
    GRILL,
    INTERACT,
    N_ACTIONS,
    RAW,
    SERVE,
    STATIONS,
)

PLANS = ("full cook", "prep cook", "server")
# The plan whose work each plan leaves to the follower, used by the consistency bonus.
ROLE = {"full cook": "full cook", "prep cook": "server", "server": "prep cook"}


def target(plan, held, grill_full):
    """The station a cook on this plan works at next, given its item and the grill."""
    if held == COOKED:
        return SERVE
    if held == RAW:
        return GRILL
    if plan == "server" or (plan == "full cook" and grill_full):
        return GRILL
    return FRIDGE


class Leader:
    def __init__(self, layout, beta, rho):
        self.layout = layout
        self.beta = beta
        self.rho = rho
        self.distances = [layout.distances_to(s) for s in range(len(STATIONS))]

    def action_probabilities(self, plan, cell, held, grill_full):
        """P(action | plan, leader cell, leader's item, grill state)."""
        dist = self.distances[target(plan, held, grill_full)]
        scores = np.array(
            [-dist[self.layout.moved(cell, a)] for a in range(N_ACTIONS)], dtype=float
        )
        if dist[cell] == 0:
            scores[INTERACT] = 1.0
        weights = np.exp(self.beta * (scores - scores.max()))
        return weights / weights.sum()

    def reset(self, rng, plan=None):
        self.plan = plan or PLANS[rng.integers(len(PLANS))]
        self.current_target = None

    def act(self, cell, held, grill_full, rng):
        if rng.random() < self.rho:
            others = [p for p in PLANS if p != self.plan]
            self.plan = others[rng.integers(len(others))]
        # Chosen from the state before this step; the follower's interact may change the grill.
        self.current_target = target(self.plan, held, grill_full)
        probs = self.action_probabilities(self.plan, cell, held, grill_full)
        return int(rng.choice(N_ACTIONS, p=probs))
