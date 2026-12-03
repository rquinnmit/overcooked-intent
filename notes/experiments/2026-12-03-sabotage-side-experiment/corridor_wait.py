"""Post-hoc check: per-plan Q-values where the whole-episode followers wait, with the saboteur on (1, 2).

Prints, for follower cells in the left corridor, each plan's best action, its Q-value and its margin over
the second-best action, the plan-blind action, and the leader model's action probabilities at (1, 2).
Empty hands and an empty grill throughout, as in the traced episodes.

Run from the project root: uv run python notes/experiments/2026-12-03-sabotage-side-experiment/corridor_wait.py
"""

import numpy as np

from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader
from intent_rl.plan_aware import PlanAwareQ

env = GridworldEnv(beta=5, rho=0)
q = PlanAwareQ(env.layout, 5, 0)
env.reset(seed=0)
env.leader_cell = (1, 2)
names = ["up", "down", "left", "right", "stay", "interact"]
lead = Leader(env.layout, 5, 0)
for fc in [(5, 1), (4, 1), (3, 1), (2, 1), (5, 2)]:
    env.follower_cell = fc
    v = q.q_values(env)
    print(
        fc,
        {
            p: (
                names[int(v[k].argmax())],
                round(float(v[k].max()), 2),
                round(float(np.sort(v[k])[-1] - np.sort(v[k])[-2]), 3),
            )
            for k, p in enumerate(PLANS)
        },
        "blind:",
        names[int(v.mean(0).argmax())],
    )
print("P(leader action | plan) at (1,2), empty, grill empty:")
for p in PLANS:
    print(p, dict(zip(names, lead.action_probabilities(p, (1, 2), 0, 0).round(3))))
