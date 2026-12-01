"""The leader-follower gridworld of documents/environment.md."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

UP, DOWN, LEFT, RIGHT, STAY, INTERACT = range(6)
NO_ACTION = 6
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
PLANS = ("nearest-first", "fixed-route", "specialist")
STATIONS = "ABC"

# Provisional layout from the spec; L and F mark the leader and follower start cells.
PROVISIONAL_LAYOUT = """
##A####
#.....#
B.....#
#.....C
#.....#
#.L.F.#
#######
"""


def random_leader(obs, rng):
    return int(rng.integers(NO_ACTION))


class GridworldEnv(gym.Env):
    metadata = {"render_modes": ("ansi", "human")}  # noqa: RUF012 (Gymnasium convention)

    def __init__(
        self,
        layout=PROVISIONAL_LAYOUT,
        leader=random_leader,
        horizon=100,
        render_mode=None,
    ):
        rows = layout.strip().splitlines()
        self.background = [row.replace("L", ".").replace("F", ".") for row in rows]
        cells = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
        cell_of = {ch: cell for cell, ch in cells.items()}
        self.stations = [cell_of[s] for s in STATIONS]
        self.leader_start = cell_of["L"]
        self.follower_start = cell_of["F"]
        self.floor = {cell for cell, ch in cells.items() if ch in ".LF"}
        self.leader_policy = leader
        self.horizon = horizon
        self.render_mode = render_mode
        size = max(len(rows), max(len(row) for row in rows))
        self.observation_space = spaces.MultiDiscrete(
            [size] * 4 + [2] * len(STATIONS) + [NO_ACTION + 1]
        )
        self.action_space = spaces.Discrete(NO_ACTION)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.follower_cell = self.follower_start
        self.leader_cell = self.leader_start
        self.complete = [False] * len(STATIONS)
        self.leader_action = NO_ACTION
        self.t = 0
        self.plan = PLANS[self.np_random.integers(len(PLANS))]
        return self._obs(), {"plan": self.plan}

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
        leader_action = self.leader_policy(self._obs(), self.np_random)
        follower = self._moved(self.follower_cell, action)
        leader = self._moved(self.leader_cell, leader_action)
        swapped = (follower, leader) == (self.leader_cell, self.follower_cell)
        if follower != leader and not swapped:
            self.follower_cell, self.leader_cell = follower, leader
        self.leader_action = leader_action
        reward = 0.0
        for cell, act in (
            (self.follower_cell, action),
            (self.leader_cell, leader_action),
        ):
            if act == INTERACT:
                reward += self._interact(cell)
        if all(self.complete):
            self.complete = [False] * len(STATIONS)
        self.t += 1
        if self.render_mode == "human":
            print(self.render(), end="\n\n")
        return self._obs(), reward, False, self.t >= self.horizon, {"plan": self.plan}

    def render(self):
        grid = [list(row) for row in self.background]
        for (r, c), name, done in zip(self.stations, STATIONS, self.complete):
            grid[r][c] = name.lower() if done else name
        grid[self.leader_cell[0]][self.leader_cell[1]] = "L"
        grid[self.follower_cell[0]][self.follower_cell[1]] = "F"
        return "\n".join("".join(row) for row in grid)

    def _interact(self, cell):
        for i, station in enumerate(self.stations):
            adjacent = abs(cell[0] - station[0]) + abs(cell[1] - station[1]) == 1
            if adjacent and not self.complete[i]:
                self.complete[i] = True
                return 1.0
        return 0.0

    def _moved(self, cell, action):
        dr, dc = MOVES.get(action, (0, 0))
        target = (cell[0] + dr, cell[1] + dc)
        return target if target in self.floor else cell
