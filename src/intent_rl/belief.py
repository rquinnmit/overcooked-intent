"""The exact Bayesian filter over the plan library, from documents/environment.md, Interface."""

import numpy as np

from intent_rl.grid import INTERACT
from intent_rl.leader import PLANS


class BeliefFilter:
    """The posterior over PLANS given the leader's cells and actions; exact when the
    model's beta and rho equal the leader's."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.probabilities = np.full(len(PLANS), 1 / len(PLANS))
        self.visited = set()

    def update(self, cell, action):
        """Conditions on the leader taking the action from the cell."""
        b, n = self.probabilities, len(PLANS)
        b = (1 - self.model.rho) * b + self.model.rho * (1 - b) / (n - 1)
        likelihood = [
            self.model.action_probabilities(plan, cell, self.visited)[action]
            for plan in PLANS
        ]
        b = b * likelihood
        self.probabilities = b / b.sum()
        station = self.model.layout.station_beside(cell)
        if action == INTERACT and station is not None:
            self.visited.add(station)

    def end_round(self):
        self.visited = set()

    def most_likely(self):
        return PLANS[int(np.argmax(self.probabilities))]

    def inferred_target(self, cell):
        """The leader's target under the most likely plan, from the leader's cell."""
        return self.model.target(self.most_likely(), cell, self.visited)
