"""The leader-follower gridworld of documents/environment.md."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from intent_rl.belief import BeliefFilter
from intent_rl.grid import (
    INTERACT,
    LAYOUT,
    N_ACTIONS,
    NO_ACTION,
    STATIONS,
    Layout,
)
from intent_rl.leader import Leader


class GridworldEnv(gym.Env):
    metadata = {"render_modes": ("ansi", "human")}  # noqa: RUF012 (Gymnasium convention)

    def __init__(
        self,
        layout=LAYOUT,
        beta=0.0,
        rho=0.0,
        leader=None,
        horizon=100,
        render_mode=None,
        collision_penalty=0.0,
        same_target_penalty=0.0,
        consistency_bonus=0.0,
    ):
        self.layout = Layout(layout)
        self.leader = leader or Leader(self.layout, beta, rho)
        self.belief = BeliefFilter(Leader(self.layout, beta, rho))
        self.horizon = horizon
        self.render_mode = render_mode
        self.collision_penalty = collision_penalty
        self.same_target_penalty = same_target_penalty
        self.consistency_bonus = consistency_bonus
        self.observation_space = spaces.MultiDiscrete(
            [self.layout.size] * 4 + [2] * len(STATIONS) + [NO_ACTION + 1]
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.follower_cell = self.layout.follower_start
        self.leader_cell = self.layout.leader_start
        self.complete = [False] * len(STATIONS)
        self.leader_action = NO_ACTION
        self.t = 0
        self.leader.reset(self.np_random, plan=(options or {}).get("plan"))
        self.belief.reset()
        self.potential = self._potential()
        return self._obs(), {"plan": self.leader.plan}

    def _obs(self):
        return np.array(
            [
                *self.follower_cell,
                *self.leader_cell,
                *self.complete,
                self.leader_action,
            ],
            dtype=np.int64,
        )

    def step(self, action):
        reward, stations = 0.0, 0
        leader_action = self.leader.act(self.leader_cell, self.np_random)
        self.belief.update(self.leader_cell, leader_action)
        follower = self.layout.moved(self.follower_cell, action)
        leader = self.layout.moved(self.leader_cell, leader_action)
        swapped = (follower, leader) == (self.leader_cell, self.follower_cell)
        blocked = follower == leader or swapped
        if not blocked:
            self.follower_cell, self.leader_cell = follower, leader
        self.leader_action = leader_action
        if blocked:
            reward -= self.collision_penalty
        if action == INTERACT:
            station = self._interact(self.follower_cell, lambda station: True)
            if station is not None:
                reward += 1.0
                stations += 1
                if station == self.leader.current_target:
                    reward -= self.same_target_penalty
        if (
            leader_action == INTERACT
            and self._interact(self.leader_cell, self.leader.can_complete) is not None
        ):
            reward += 1.0
            stations += 1
        if all(self.complete):
            self.complete = [False] * len(STATIONS)
            self.leader.end_round()
            self.belief.end_round()
        potential, self.potential = self.potential, self._potential()
        reward += self.potential - potential
        self.t += 1
        if self.render_mode == "human":
            print(self.render(), end="\n\n")
        return (
            self._obs(),
            reward,
            False,
            self.t >= self.horizon,
            {"plan": self.leader.plan, "stations": stations},
        )

    def render(self):
        grid = [list(row) for row in self.layout.background]
        for (r, c), name, done in zip(self.layout.stations, STATIONS, self.complete):
            grid[r][c] = name.lower() if done else name
        grid[self.leader_cell[0]][self.leader_cell[1]] = "L"
        grid[self.follower_cell[0]][self.follower_cell[1]] = "F"
        return "\n".join("".join(row) for row in grid)

    def _potential(self):
        """The consistency bonus's shaping potential, from documents/environment.md, Reward."""
        if not self.consistency_bonus:
            return 0.0
        target = self.belief.inferred_target(self.leader_cell)
        dist = self.belief.model.distances
        allowed = [
            dist[s][self.follower_cell]
            for s, done in enumerate(self.complete)
            if not done and s != target
        ]
        return -self.consistency_bonus * min(allowed, default=0)

    def _interact(self, cell, allowed):
        """Completes the station beside the cell if allowed; returns it, or None."""
        station = self.layout.station_beside(cell)
        if station is None or not allowed(station) or self.complete[station]:
            return None
        self.complete[station] = True
        return station
