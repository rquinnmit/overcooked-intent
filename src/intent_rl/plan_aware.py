"""The plan-aware Q-table Q(s, a, p): value iteration over the follower's MDP when the plan is known."""

import numpy as np

from intent_rl.grid import (
    COOK_TIME,
    INTERACT,
    ITEMS,
    N_ACTIONS,
    STATIONS,
    grill_states,
    interact,
    tick,
)
from intent_rl.leader import PLANS, Leader, target


def _station_rules(cook_time):
    """interact() as arrays indexed by (station, held, grill); station -1 is no station."""
    shape = (len(STATIONS) + 1, len(ITEMS), grill_states(cook_time))
    held, grill, served = np.zeros(shape, int), np.zeros(shape, int), np.zeros(shape)
    for s in range(-1, len(STATIONS)):
        for h in range(len(ITEMS)):
            for g in range(shape[2]):
                out = interact(s, h, g, cook_time) if s >= 0 else (h, g, False)
                held[s, h, g], grill[s, h, g], served[s, h, g] = out
    return held, grill, served


class PlanAwareQ:
    """State: follower cell, leader cell, follower item, leader item, grill state, plan."""

    def __init__(self, layout, beta, rho, cook_time=COOK_TIME, gamma=0.99, tol=1e-6):
        self.layout = layout
        self.cook_time = cook_time
        self.cells = sorted(layout.floor)
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.gamma = gamma
        self._build(Leader(layout, beta, rho), rho)
        self.q, self.iterations = self._iterate(tol)

    def _build(self, leader, rho):
        n, h, p, a = len(self.cells), len(ITEMS), len(PLANS), N_ACTIONS
        n_grill = grill_states(self.cook_time)
        move = np.array(
            [
                [self.index[self.layout.moved(c, act)] for act in range(a)]
                for c in self.cells
            ]
        )
        beside = np.array(
            [
                -1 if (st := self.layout.station_beside(c)) is None else st
                for c in self.cells
            ]
        )
        pi = np.empty((p, n, h, n_grill, a))
        goal = np.empty((p, h, n_grill), int)
        for k, plan in enumerate(PLANS):
            for held in range(h):
                for g in range(n_grill):
                    goal[k, held, g] = target(plan, held, g)
                    for li, cell in enumerate(self.cells):
                        pi[k, li, held, g] = leader.action_probabilities(
                            plan, cell, held, g
                        )
        rule_held, rule_grill, rule_served = _station_rules(self.cook_time)
        ticked = np.array([tick(g) for g in range(n_grill)])

        # Axes: follower cell, leader cell, follower item, leader item, grill, plan after the
        # switch that precedes each leader action, follower action, leader action.
        f, l, fh, lh, g, nxt, af, al = np.ix_(
            *map(np.arange, (n, n, h, h, n_grill, p, a, a))
        )
        f1, l1 = move[f, af], move[l, al]
        blocked = (f1 == l1) | ((f1 == l) & (l1 == f))
        f2, l2 = np.where(blocked, f, f1), np.where(blocked, l, l1)
        # The leader acts only at the target it chose from the grill before the countdown.
        g_ticked = ticked[g]
        fs = np.where(af == INTERACT, beside[f2], -1)
        fh1, g1 = rule_held[fs, fh, g_ticked], rule_grill[fs, fh, g_ticked]
        ls = np.where(
            (al == INTERACT) & (beside[l2] == goal[nxt, lh, g]), beside[l2], -1
        )
        lh1, g2 = rule_held[ls, lh, g1], rule_grill[ls, lh, g1]
        served = rule_served[fs, fh, g_ticked] + rule_served[ls, lh, g1]

        self.weights = pi[nxt, l, lh, g, al]
        shape = (n, n, h, h, n_grill, p)
        self.next_state = np.ravel_multi_index((f2, l2, fh1, lh1, g2, nxt), shape)
        self.next_state = self.next_state.astype(np.int32)
        self.reward = (self.weights * served).sum(-1)
        self.switch = np.full((p, p), rho / (p - 1))
        np.fill_diagonal(self.switch, 1 - rho)

    def backup(self, q):
        """The Bellman optimality backup of a Q-table."""
        values = q.max(-1).ravel()
        after_switch = self.reward + self.gamma * (
            self.weights * values[self.next_state]
        ).sum(-1)
        return np.einsum("flxygqa,pq->flxygpa", after_switch, self.switch)

    def _iterate(self, tol):
        q = np.zeros(self.reward.shape)
        for iteration in range(1, 100_000):
            new_q = self.backup(q)
            if np.abs(new_q - q).max() < tol:
                return new_q, iteration
            q = new_q
        raise RuntimeError("value iteration did not converge")

    def q_values(self, env):
        """Q(s, a, p) in the env's current state, as an array indexed by plan and action."""
        if env.cook_time != self.cook_time:
            raise ValueError(
                f"env cooks for {env.cook_time} steps, the model for {self.cook_time}"
            )
        return self.q[
            self.index[env.follower_cell],
            self.index[env.leader_cell],
            env.follower_held,
            env.leader_held,
            env.grill,
        ]

    def act(self, env):
        """The greedy action in the env's current state, read from the true leader."""
        return int(np.argmax(self.q_values(env)[PLANS.index(env.leader.plan)]))

    def act_most_likely(self, env):
        """The most-likely-plan rule: greedy on the plan-aware Q-table under the belief's top plan."""
        plan = PLANS.index(env.belief.most_likely())
        return int(np.argmax(self.q_values(env)[plan]))

    def act_qmdp(self, env):
        """The QMDP rule: maximizes the belief-weighted plan-aware Q-value."""
        return int(np.argmax(env.belief.probabilities @ self.q_values(env)))

    def act_blind(self, env):
        """The plan-blind follower: the QMDP rule with the belief fixed at the uniform prior."""
        return int(np.argmax(self.q_values(env).mean(axis=0)))
