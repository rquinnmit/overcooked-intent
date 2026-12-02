"""The scripted leader of documents/environment.md, section Leader."""

import numpy as np

from intent_rl.grid import INTERACT, NO_ACTION, STAY

PLANS = ("nearest-first", "fixed-route", "specialist")
ROUTES = {"nearest-first": (0, 1, 2), "fixed-route": (0, 1, 2), "specialist": (0, 1)}


class Leader:
    def __init__(self, layout, beta, rho):
        self.layout = layout
        self.beta = beta
        self.rho = rho
        self.distances = [layout.distances_to(s) for s in range(len(layout.stations))]

    def target(self, plan, cell, visited):
        remaining = [s for s in ROUTES[plan] if s not in visited]
        if not remaining:
            return None
        if plan == "nearest-first":
            return min(remaining, key=lambda s: self.distances[s][cell])
        return remaining[0]

    def action_probabilities(self, plan, cell, visited):
        """P(action | plan, leader cell, stations the leader has visited this round)."""
        target = self.target(plan, cell, visited)
        if target is None:
            return np.eye(NO_ACTION)[STAY]
        dist = self.distances[target]
        scores = np.array(
            [-dist[self.layout.moved(cell, a)] for a in range(NO_ACTION)], dtype=float
        )
        if dist[cell] == 0:
            scores[INTERACT] = 1.0
        weights = np.exp(self.beta * (scores - scores.max()))
        return weights / weights.sum()

    def reset(self, rng, plan=None):
        self.plan = plan or PLANS[rng.integers(len(PLANS))]
        self.visited = set()
        self.current_target = None

    def act(self, cell, rng):
        if rng.random() < self.rho:
            others = [p for p in PLANS if p != self.plan]
            self.plan = others[rng.integers(len(others))]
        probs = self.action_probabilities(self.plan, cell, self.visited)
        self.current_target = self.target(self.plan, cell, self.visited)
        action = int(rng.choice(NO_ACTION, p=probs))
        if action == INTERACT and self.layout.beside(cell, self.current_target):
            self.visited.add(self.current_target)
        return action

    def can_complete(self, station):
        """Whether this step's interact may complete the station: only its target."""
        return station == self.current_target

    def end_round(self):
        self.visited = set()
