"""The exact Bayesian filter over the plan library, from documents/environment.md, Interface."""

import numpy as np

from intent_rl.leader import PLANS


class BeliefFilter:
    """Assumes a uniform initial plan and the three-plan leader with matching beta and rho."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.probabilities = np.full(len(PLANS), 1 / len(PLANS))

    def update(self, cell, held, grill, action):
        """Conditions on the leader taking the action from the observed state."""
        rho, prior = self.model.rho, self.probabilities
        prior = (1 - rho) * prior + rho * (1 - prior) / (len(PLANS) - 1)
        likelihood = [
            self.model.action_probabilities(plan, cell, held, grill)[action]
            for plan in PLANS
        ]
        posterior = prior * likelihood
        self.probabilities = posterior / posterior.sum()

    def condition(self, consistent):
        """Keeps only the plans whose predicted outcome of the leader's interact was observed."""
        posterior = self.probabilities * consistent
        self.probabilities = posterior / posterior.sum()

    def most_likely(self):
        return PLANS[int(np.argmax(self.probabilities))]
