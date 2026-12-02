"""The observation wrappers of documents/environment.md, Interface: one per experimental condition."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from intent_rl.leader import PLANS

N_LEVELS = 3  # low, medium, high


def confidence_level(confidence):
    return 0 if confidence < 0.5 else 1 if confidence <= 0.85 else 2


class _PlanObservation(gym.ObservationWrapper):
    """Appends plan_fields() to the gridworld's observation; field i takes sizes[i] values."""

    sizes: tuple[int, ...] = ()

    def __init__(self, env):
        super().__init__(env)
        nvec = np.concatenate([env.observation_space.nvec, self.sizes])
        self.observation_space = spaces.MultiDiscrete(nvec)

    def plan_fields(self):
        raise NotImplementedError

    def observation(self, observation):
        return np.concatenate([observation, self.plan_fields()]).astype(np.int64)


class PlanBlind(_PlanObservation):
    def plan_fields(self):
        return []


class OraclePlan(_PlanObservation):
    sizes = (len(PLANS),)

    def plan_fields(self):
        return [PLANS.index(self.unwrapped.leader.plan)]


class MostLikelyPlan(_PlanObservation):
    sizes = (len(PLANS),)

    def plan_fields(self):
        return [PLANS.index(self.unwrapped.belief.most_likely())]


class BeliefLevel(_PlanObservation):
    sizes = (len(PLANS), N_LEVELS)

    def plan_fields(self):
        belief = self.unwrapped.belief
        return [
            PLANS.index(belief.most_likely()),
            confidence_level(belief.probabilities.max()),
        ]
