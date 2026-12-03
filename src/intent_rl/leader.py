"""The scripted leader of documents/environment.md, section Leader."""

import numpy as np

from intent_rl.grid import (
    COOKED,
    EMPTY,
    FRIDGE,
    GRILL,
    INTERACT,
    MOVES,
    N_ACTIONS,
    RAW,
    SERVE,
    STATIONS,
    STAY,
)

PLANS = ("full cook", "prep cook", "server")
# The plan whose work each plan leaves to the follower, used by the consistency bonus.
ROLE = {"full cook": "full cook", "prep cook": "server", "server": "prep cook"}


def target(plan, held, grill):
    """The station a cook on this plan works at next, given its item and the grill."""
    if held == COOKED:
        return SERVE
    if held == RAW:
        return GRILL
    if plan == "server" or (plan == "full cook" and grill != EMPTY):
        return GRILL
    return FRIDGE


class Leader:
    def __init__(self, layout, beta, rho):
        self.layout = layout
        self.beta = beta
        self.rho = rho
        self.distances = [layout.distances_to(s) for s in range(len(STATIONS))]

    def action_probabilities(self, plan, cell, held, grill):
        """P(action | plan, leader cell, leader's item, grill state)."""
        dist = self.distances[target(plan, held, grill)]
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

    def act(self, cell, held, grill, rng):
        if rng.random() < self.rho:
            others = [p for p in PLANS if p != self.plan]
            self.plan = others[rng.integers(len(others))]
        # Chosen before the grill's countdown and the follower's interact change the grill.
        self.current_target = target(self.plan, held, grill)
        probs = self.action_probabilities(self.plan, cell, held, grill)
        return int(rng.choice(N_ACTIONS, p=probs))


class Saboteur:
    """A leader outside the plan library: walks a shortest path to `block`, then stays; never interacts.

    With a cooperator, it acts as the cooperator until a switch step drawn from `switch_steps`.
    """

    def __init__(self, layout, block, cooperator=None, switch_steps=(0,)):
        self.layout = layout
        self.distances = layout.distances_to_cells([block])
        self.cooperator = cooperator
        self.switch_steps = switch_steps

    def reset(self, rng, plan=None):
        self.t = 0
        self.switch_step = self.switch_steps[rng.integers(len(self.switch_steps))]
        self.plan, self.current_target = "sabotage", None
        if self.cooperator:
            self.cooperator.reset(rng, plan)
            if self.switch_step > 0:
                self.plan = self.cooperator.plan

    def act(self, cell, held, grill, rng):
        self.t += 1
        if self.t <= self.switch_step:
            action = self.cooperator.act(cell, held, grill, rng)
            self.plan = self.cooperator.plan
            self.current_target = self.cooperator.current_target
            return action
        self.plan, self.current_target = "sabotage", None
        closer = (
            a
            for a in MOVES
            if self.distances[self.layout.moved(cell, a)] < self.distances[cell]
        )
        return next(closer, STAY)
