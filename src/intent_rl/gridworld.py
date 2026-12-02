"""The leader-follower gridworld of documents/environment.md."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from intent_rl.grid import (
    INTERACT,
    N_ACTIONS,
    NO_ACTION,
    PROVISIONAL_LAYOUT,
    STATIONS,
    Layout,
)
from intent_rl.leader import Leader


class GridworldEnv(gym.Env):
    metadata = {"render_modes": ("ansi", "human")}  # noqa: RUF012 (Gymnasium convention)

    def __init__(
        self,
        layout=PROVISIONAL_LAYOUT,
        beta=0.0,
        rho=0.0,
        leader=None,
        horizon=100,
        render_mode=None,
    ):
        self.layout = Layout(layout)
        self.leader = leader or Leader(self.layout, beta, rho)
        self.horizon = horizon
        self.render_mode = render_mode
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
        leader_action = self.leader.act(self.leader_cell, self.np_random)
        follower = self.layout.moved(self.follower_cell, action)
        leader = self.layout.moved(self.leader_cell, leader_action)
        swapped = (follower, leader) == (self.leader_cell, self.follower_cell)
        if follower != leader and not swapped:
            self.follower_cell, self.leader_cell = follower, leader
        self.leader_action = leader_action
        reward = 0.0
        if action == INTERACT:
            reward += self._interact(self.follower_cell, lambda station: True)
        if leader_action == INTERACT:
            reward += self._interact(self.leader_cell, self.leader.can_complete)
        if all(self.complete):
            self.complete = [False] * len(STATIONS)
            self.leader.end_round()
        self.t += 1
        if self.render_mode == "human":
            print(self.render(), end="\n\n")
        return (
            self._obs(),
            reward,
            False,
            self.t >= self.horizon,
            {"plan": self.leader.plan},
        )

    def render(self):
        grid = [list(row) for row in self.layout.background]
        for (r, c), name, done in zip(self.layout.stations, STATIONS, self.complete):
            grid[r][c] = name.lower() if done else name
        grid[self.leader_cell[0]][self.leader_cell[1]] = "L"
        grid[self.follower_cell[0]][self.follower_cell[1]] = "F"
        return "\n".join("".join(row) for row in grid)

    def _interact(self, cell, allowed):
        station = self.layout.station_beside(cell)
        if station is None or not allowed(station) or self.complete[station]:
            return 0.0
        self.complete[station] = True
        return 1.0
