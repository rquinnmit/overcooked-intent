"""The leader-follower kitchen of documents/environment.md."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from intent_rl.belief import BeliefFilter
from intent_rl.grid import (
    COOK_TIME,
    EMPTY,
    GRILL,
    INTERACT,
    ITEMS,
    LAYOUT,
    N_ACTIONS,
    NO_ACTION,
    NOTHING,
    READY,
    STATION_CHARS,
    Layout,
    grill_states,
    interact,
    tick,
)
from intent_rl.leader import PLANS, ROLE, Leader, target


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
        cook_time=COOK_TIME,
        collision_penalty=0.0,
        consistency_bonus=0.0,
    ):
        self.layout = Layout(layout)
        self.leader = leader or Leader(self.layout, beta, rho)
        self.belief = BeliefFilter(Leader(self.layout, beta, rho))
        self.horizon = horizon
        self.render_mode = render_mode
        self.cook_time = cook_time
        self.collision_penalty = collision_penalty
        self.consistency_bonus = consistency_bonus
        n_items = len(ITEMS)
        self.observation_space = spaces.MultiDiscrete(
            [self.layout.size] * 4
            + [n_items, n_items, grill_states(cook_time), NO_ACTION + 1]
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.follower_cell = self.layout.follower_start
        self.leader_cell = self.layout.leader_start
        self.follower_held = self.leader_held = NOTHING
        self.grill = EMPTY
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
                self.follower_held,
                self.leader_held,
                self.grill,
                self.leader_action,
            ],
            dtype=np.int64,
        )

    def step(self, action):
        reward, served = 0.0, 0
        state = (self.leader_cell, self.leader_held, self.grill)
        leader_action = self.leader.act(*state, self.np_random)
        self.belief.update(*state, leader_action)
        follower = self.layout.moved(self.follower_cell, action)
        leader = self.layout.moved(self.leader_cell, leader_action)
        swapped = (follower, leader) == (self.leader_cell, self.follower_cell)
        blocked = follower == leader or swapped
        if not blocked:
            self.follower_cell, self.leader_cell = follower, leader
        else:
            reward -= self.collision_penalty
        self.leader_action = leader_action
        self.grill = tick(self.grill)
        if action == INTERACT:
            station = self.layout.station_beside(self.follower_cell)
            if station is not None:
                self.follower_held, self.grill, done = interact(
                    station, self.follower_held, self.grill, self.cook_time
                )
                served += done
        if leader_action == INTERACT:
            station = self.layout.station_beside(self.leader_cell)

            def outcome(goal):
                if station is None or station != goal:
                    return self.leader_held, self.grill, False
                return interact(station, self.leader_held, self.grill, self.cook_time)

            result = outcome(self.leader.current_target)
            self.belief.condition(
                [outcome(target(p, *state[1:]))[:2] == result[:2] for p in PLANS]
            )
            self.leader_held, self.grill, done = result
            served += done
        reward += served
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
            {"plan": self.leader.plan, "served": served},
        )

    def render(self):
        grid = [list(row) for row in self.layout.background]
        for (r, c), ch in zip(self.layout.stations, STATION_CHARS):
            grid[r][c] = ch
        if self.grill != EMPTY:
            r, c = self.layout.stations[GRILL]
            grid[r][c] = "g" if self.grill == READY else str(self.grill - READY)
        grid[self.leader_cell[0]][self.leader_cell[1]] = "L"
        grid[self.follower_cell[0]][self.follower_cell[1]] = "F"
        hands = (
            f"L holds {ITEMS[self.leader_held]}; F holds {ITEMS[self.follower_held]}"
        )
        return "\n".join("".join(row) for row in grid) + "\n" + hands

    def _potential(self):
        """The consistency bonus's shaping potential, from documents/environment.md, Reward."""
        if not self.consistency_bonus:
            return 0.0
        role = ROLE[self.belief.most_likely()]
        station = target(role, self.follower_held, self.grill)
        return (
            -self.consistency_bonus
            * self.belief.model.distances[station][self.follower_cell]
        )
