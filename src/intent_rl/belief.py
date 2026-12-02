"""The exact Bayesian filter over the plan library, from documents/environment.md, Interface."""

import numpy as np

from intent_rl.grid import INTERACT
from intent_rl.leader import PLANS


class BeliefFilter:
    """Exact only when the model's beta and rho equal the leader's."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.probabilities = np.full(len(PLANS), 1 / len(PLANS))
        self.visited = set()

    def update(self, cell, action):
        """Conditions on the leader taking the action from the cell."""
        rho, prior = self.model.rho, self.probabilities
        prior = (1 - rho) * prior + rho * (1 - prior) / (len(PLANS) - 1)
        likelihood = [
            self.model.action_probabilities(plan, cell, self.visited)[action]
            for plan in PLANS
        ]
        posterior = prior * likelihood
        self.probabilities = posterior / posterior.sum()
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
