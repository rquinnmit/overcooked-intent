"""The oracle Q-table Q(s, a, p): value iteration over the follower's MDP when the plan is known."""

import numpy as np

from intent_rl.grid import INTERACT, N_ACTIONS, STATIONS
from intent_rl.leader import PLANS, Leader

N_SUBSETS = 2 ** len(STATIONS)  # complete and visited stations are bitmasks


def bitmask(stations):
    return sum(1 << s for s, present in enumerate(stations) if present)


class Oracle:
    """State: follower cell, leader cell, complete stations, leader's visited stations, plan."""

    def __init__(self, layout, beta, rho, gamma=0.99, tol=1e-6):
        self.layout = layout
        self.cells = sorted(layout.floor)
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.gamma = gamma
        self._build(Leader(layout, beta, rho), rho)
        self.q, self.iterations = self._iterate(tol)

    def _build(self, leader, rho):
        n, s, p, a = len(self.cells), N_SUBSETS, len(PLANS), N_ACTIONS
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
        visited_sets = [
            {i for i in range(len(STATIONS)) if v >> i & 1} for v in range(s)
        ]
        pi = np.empty((p, n, s, a))
        allowed = np.full((p, n, s), -1)
        for k, plan in enumerate(PLANS):
            for li, cell in enumerate(self.cells):
                for v, visited in enumerate(visited_sets):
                    pi[k, li, v] = leader.action_probabilities(plan, cell, visited)
                    target = leader.target(plan, cell, visited)
                    if isinstance(target, int):
                        allowed[k, li, v] = target

        # Axes: follower cell, leader cell, complete, visited, plan after the switch
        # that precedes each leader action, follower action, leader action.
        f, l, c, v, nxt, af, al = np.ix_(*map(np.arange, (n, n, s, s, p, a, a)))
        f1, l1 = move[f, af], move[l, al]
        blocked = (f1 == l1) | ((f1 == l) & (l1 == f))
        f2, l2 = np.where(blocked, f, f1), np.where(blocked, l, l1)
        fs = beside[f2]
        fbit = np.where(fs >= 0, 1 << np.maximum(fs, 0), 0)
        f_done = (af == INTERACT) & (fs >= 0) & (c & fbit == 0)
        c1 = c | np.where(f_done, fbit, 0)
        ls = beside[l]  # an interacting leader has not moved
        lbit = np.where(ls >= 0, 1 << np.maximum(ls, 0), 0)
        l_interacts = (al == INTERACT) & (ls >= 0)
        l_done = l_interacts & (allowed[nxt, l, v] == ls) & (c1 & lbit == 0)
        c2 = c1 | np.where(l_done, lbit, 0)
        v2 = v | np.where(l_interacts, lbit, 0)
        round_over = c2 == N_SUBSETS - 1
        c2, v2 = np.where(round_over, 0, c2), np.where(round_over, 0, v2)

        self.weights = pi[nxt, l, v, al]
        self.next_state = np.ravel_multi_index((f2, l2, c2, v2, nxt), (n, n, s, s, p))
        self.next_state = self.next_state.astype(np.int32)
        self.reward = (self.weights * (f_done.astype(float) + l_done)).sum(-1)
        self.switch = np.full((p, p), rho / (p - 1))
        np.fill_diagonal(self.switch, 1 - rho)

    def backup(self, q):
        """The Bellman optimality backup of a Q-table."""
        values = q.max(-1).ravel()
        after_switch = self.reward + self.gamma * (
            self.weights * values[self.next_state]
        ).sum(-1)
        return np.einsum("flcvqa,pq->flcvpa", after_switch, self.switch)

    def _iterate(self, tol):
        q = np.zeros(self.reward.shape)
        for iteration in range(1, 100_000):
            new_q = self.backup(q)
            if np.abs(new_q - q).max() < tol:
                return new_q, iteration
            q = new_q
        raise RuntimeError("value iteration did not converge")

    def q_values(self, env, visited):
        """Q(s, a, p) in the env's current state, as an array indexed by plan and action."""
        return self.q[
            self.index[env.follower_cell],
            self.index[env.leader_cell],
            bitmask(env.complete),
            bitmask(i in visited for i in range(len(STATIONS))),
        ]

    def act(self, env):
        """The greedy action in the env's current state, read from the true leader."""
        q = self.q_values(env, env.leader.visited)[PLANS.index(env.leader.plan)]
        return int(np.argmax(q))

    # The rules read the visited stations from the belief filter, which tracks them
    # from the leader's observed actions, so they use no hidden state.
    def act_most_likely(self, env):
        """The most-likely-plan rule: greedy on the oracle Q-table under the belief's top plan."""
        plan = PLANS.index(env.belief.most_likely())
        return int(np.argmax(self.q_values(env, env.belief.visited)[plan]))

    def act_qmdp(self, env):
        """The QMDP rule: maximizes the belief-weighted oracle Q-value."""
        q = self.q_values(env, env.belief.visited)
        return int(np.argmax(env.belief.probabilities @ q))
