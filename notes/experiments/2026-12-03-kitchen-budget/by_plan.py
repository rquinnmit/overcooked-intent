"""Where does the greedy learned oracle lose burgers against value iteration? beta=5, rho=0."""

import collections

import numpy as np

from intent_rl.gridworld import GridworldEnv
from intent_rl.learning import greedy, train
from intent_rl.oracle import Oracle
from intent_rl.wrappers import OraclePlan

env = OraclePlan(GridworldEnv(beta=5.0))
q = train(env, 100_000, seed=0)

policy = greedy(q)
world = env.unwrapped
oracle = Oracle(world.layout, 5.0, 0.0)
by_plan = collections.defaultdict(list)
stuck = collections.Counter()
for seed in range(200):
    obs, info = env.reset(seed=seed)
    served, blocked, still = 0, 0, 0
    for t in range(100):
        before = (world.follower_cell, world.follower_held)
        obs, r, _, _, i = env.step(policy(obs))
        served += i["served"]
        still += (world.follower_cell, world.follower_held) == before
    by_plan[info["plan"]].append((served, still))
for plan, rows in by_plan.items():
    a = np.array(rows)
    print(
        plan,
        "served",
        a[:, 0].mean().round(2),
        "follower unchanged steps",
        a[:, 1].mean().round(1),
        "episodes with <5 served",
        (a[:, 0] < 5).sum(),
        "of",
        len(a),
    )
