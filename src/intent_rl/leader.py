"""The scripted leader of documents/environment.md, section Leader."""

import numpy as np

from intent_rl.grid import DOWN, INTERACT, LEFT, MOVES, N_ACTIONS, RIGHT, STAY, UP

PLANS = ("nearest-first", "circling", "specialist")
ROUTES = {"nearest-first": (0, 1, 2), "specialist": (0, 1)}
LOOP_MOVES = (UP, UP, UP, RIGHT, DOWN, DOWN, DOWN, LEFT)


class Leader:
    def __init__(self, layout, beta, rho):
        self.layout = layout
        self.beta = beta
        self.rho = rho
        self.loop = self._loop(layout)
        goals = [*range(len(layout.stations)), *self.loop]
        self.distances = {goal: layout.distances_to(goal) for goal in goals}

    @staticmethod
    def _loop(layout):
        """The circling plan's cells: a 4-row, 2-column loop up from the leader's start."""
        loop, cell = [], layout.leader_start
        for action in LOOP_MOVES:
            loop.append(cell)
            dr, dc = MOVES[action]
            cell = (cell[0] + dr, cell[1] + dc)
        if not set(loop) <= layout.floor:
            raise ValueError(f"the circling loop {loop} leaves the floor")
        return loop

    def target(self, plan, cell, visited):
        """A station index, a loop cell for the circling plan, or None when done."""
        if plan == "circling":
            if cell in self.loop:
                return self.loop[(self.loop.index(cell) + 1) % len(self.loop)]
            return min(self.loop, key=lambda goal: self.distances[goal][cell])
        remaining = [s for s in ROUTES[plan] if s not in visited]
        if not remaining:
            return None
        if plan == "nearest-first":
            return min(remaining, key=lambda s: self.distances[s][cell])
        return remaining[0]

    def action_probabilities(self, plan, cell, visited):
        """P(action | plan, leader cell, stations the leader has visited this round)."""
        return self._probabilities(self.target(plan, cell, visited), cell)

    def _probabilities(self, target, cell):
        if target is None:
            return np.eye(N_ACTIONS)[STAY]
        dist = self.distances[target]
        scores = np.array(
            [-dist[self.layout.moved(cell, a)] for a in range(N_ACTIONS)], dtype=float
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
        # Chosen from the cell before this step's move; it lags the cell after the step.
        self.current_target = self.target(self.plan, cell, self.visited)
        probs = self._probabilities(self.current_target, cell)
        action = int(rng.choice(N_ACTIONS, p=probs))
        station = self.layout.station_beside(cell)
        if action == INTERACT and station is not None:
            self.visited.add(station)
        return action

    def can_complete(self, station):
        """Whether the interact chosen by the last act may complete the station."""
        return station == self.current_target

    def end_round(self):
        self.visited = set()
