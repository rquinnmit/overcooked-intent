"""Quick check: a hidden 'sabotage' leader that blocks the short route from the fridge to the serve station.

The saboteur is a Boltzmann leader (same beta) heading for BLOCK, the cell right of the fridge's access
cell (also the cell above the grill); it never interacts. The belief filter and the QMDP and
plan-blind followers know only the three plans. The ceiling is value iteration against the saboteur.

Run from the project root: uv run python notes/experiments/2026-12-03-sabotage-check/sabotage.py
"""

import sys
from collections import deque
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "experiments")
from value_of_inference import episode_seeds  # noqa: E402

from intent_rl.grid import INTERACT, MOVES, N_ACTIONS  # noqa: E402
from intent_rl.gridworld import GridworldEnv  # noqa: E402
from intent_rl.leader import PLANS  # noqa: E402
from intent_rl.plan_aware import PlanAwareQ  # noqa: E402

BLOCK = (1, 2)
EPISODES = 300


class Saboteur:
    """Moves toward BLOCK with Boltzmann noise and never interacts; ignores the plan argument."""

    plan = "sabotage"
    current_target = None

    def __init__(self, layout, beta):
        self.layout, self.beta = layout, beta
        self.dist = {BLOCK: 0}
        frontier = deque([BLOCK])
        while frontier:
            cell = frontier.popleft()
            for a in MOVES:
                nxt = layout.moved(cell, a)
                if nxt not in self.dist:
                    self.dist[nxt] = self.dist[cell] + 1
                    frontier.append(nxt)

    def action_probabilities(self, plan, cell, held, grill):
        scores = np.array([-self.dist[self.layout.moved(cell, a)] for a in range(N_ACTIONS)], float)
        weights = np.exp(self.beta * (scores - scores.max()))
        weights[INTERACT] = 0.0
        return weights / weights.sum()

    def reset(self, rng, plan=None):
        pass

    def act(self, cell, held, grill, rng):
        return int(rng.choice(N_ACTIONS, p=self.action_probabilities(None, cell, held, grill)))


class CeilingQ(PlanAwareQ):
    """Value iteration with the saboteur as the leader (every plan index is the same saboteur)."""

    def __init__(self, layout, beta):
        self.layout, self.cook_time = layout, GridworldEnv().cook_time
        self.cells = sorted(layout.floor)
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.gamma = 0.99
        self._build(Saboteur(layout, beta), 0.0)
        self.q, self.iterations = self._iterate(1e-6)

    def act(self, env):
        return int(np.argmax(self.q_values(env)[0]))


def run(setting):
    beta, rho = setting
    env = GridworldEnv(beta=beta, rho=rho)
    env.leader = Saboteur(env.layout, beta)
    q = PlanAwareQ(env.layout, beta, rho)
    ceiling = CeilingQ(env.layout, beta)
    followers = {"ceiling": ceiling.act, "QMDP": q.act_qmdp, "plan-blind": q.act_blind}
    out = {}
    for name, act in followers.items():
        scores, beliefs, stuck = [], [], 0
        for seed in episode_seeds(EPISODES):
            env.reset(seed=seed)
            total, truncated, last_serve = 0, False, 0
            while not truncated:
                *_, truncated, info = env.step(act(env))
                total += info["served"]
                beliefs.append(env.belief.probabilities.copy())
            scores.append(total)
            stuck += total == 0
        out[name] = (np.mean(scores), np.std(scores) / np.sqrt(EPISODES), stuck / EPISODES, np.mean(beliefs, axis=0))
    return beta, rho, out


if __name__ == "__main__":
    with Pool() as pool:
        for beta, rho, out in pool.map(run, [(5.0, 0.0), (2.0, 0.05)]):
            print(f"beta = {beta:g}, rho = {rho:g} (belief model), sabotage leader, {EPISODES} episodes")
            for name, (mean, se, stuck, belief) in out.items():
                mean_belief = ", ".join(f"{p} {b:.2f}" for p, b in zip(PLANS, belief))
                print(f"  {name:10s} burgers {mean:5.2f} ± {se:.2f}  episodes with 0 burgers {stuck:.2f}  mean belief: {mean_belief}")
