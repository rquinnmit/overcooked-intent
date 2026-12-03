"""Post-hoc check (after the Plan's results): when after the switch do the switch-in followers serve?

Replays the switch-in episodes of experiments/sabotage.py and prints, per follower, the delay from the
switch step to each burger served after it, and the cooperative rate before the switch.

Run from the project root: uv run python notes/experiments/2026-12-03-sabotage-side-experiment/post_switch.py
"""

import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "experiments")
from sabotage import BETA, FOLLOWERS, RHO, episode_seeds, make_env

from intent_rl.plan_aware import PlanAwareQ

EPISODES = 1000


def delays(follower):
    env = make_env("switch-in")
    q = PlanAwareQ(env.layout, BETA, RHO)
    act = FOLLOWERS[follower]
    out, before, cooperative_steps = [], 0, 0
    for seed in episode_seeds(EPISODES):
        env.reset(seed=seed)
        switch, truncated, t = env.leader.switch_step, False, 0
        while not truncated:
            *_, truncated, info = env.step(act(q, env))
            if info["served"] and t >= switch:
                out.append(t - switch)
            before += info["served"] and t < switch
            t += 1
        cooperative_steps += switch
    return follower, np.array(out), before, cooperative_steps


if __name__ == "__main__":
    with Pool() as pool:
        for follower, d, before, steps in pool.map(delays, ["QMDP", "plan-blind"]):
            print(
                f"{follower}: {len(d)} burgers after the switch in {EPISODES} episodes"
            )
            for limit in (10, 20, 30, 50):
                print(
                    f"  served within {limit:2d} steps of the switch: {(d < limit).mean():.3f}"
                )
            print(
                f"  delay quantiles 50/90/99 %: {np.percentile(d, [50, 90, 99]).round(1)}, max {d.max()}"
            )
            print(
                f"  before the switch: {before} burgers in {steps} steps = {150 * before / steps:.2f} per 150 steps"
            )
