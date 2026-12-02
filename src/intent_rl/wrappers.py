"""The observation wrappers of documents/environment.md, Interface: one per experimental condition."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from intent_rl.leader import PLANS

LEVELS = ("low", "medium", "high")


def confidence_level(confidence):
    """Low below 0.5, medium from 0.5 to 0.85, high above 0.85."""
    return 0 if confidence < 0.5 else 1 if confidence <= 0.85 else 2


class _PlanObservation(gym.ObservationWrapper):
    """Appends plan_fields() to the gridworld's observation; each field has the given number of values."""

    def __init__(self, env, sizes):
        super().__init__(env)
        nvec = np.concatenate([env.observation_space.nvec, sizes])
        self.observation_space = spaces.MultiDiscrete(nvec)

    def plan_fields(self):
        raise NotImplementedError

    def observation(self, observation):
        return np.concatenate([observation, self.plan_fields()]).astype(np.int64)


class PlanBlind(_PlanObservation):
    def __init__(self, env):
        super().__init__(env, [])

    def plan_fields(self):
        return []


class OraclePlan(_PlanObservation):
    def __init__(self, env):
        super().__init__(env, [len(PLANS)])

    def plan_fields(self):
        return [PLANS.index(self.unwrapped.leader.plan)]


class MostLikelyPlan(_PlanObservation):
    def __init__(self, env):
        super().__init__(env, [len(PLANS)])

    def plan_fields(self):
        return [int(np.argmax(self.unwrapped.belief.probabilities))]


class BeliefLevel(_PlanObservation):
    def __init__(self, env):
        super().__init__(env, [len(PLANS), len(LEVELS)])

    def plan_fields(self):
        probabilities = self.unwrapped.belief.probabilities
        return [int(np.argmax(probabilities)), confidence_level(probabilities.max())]
