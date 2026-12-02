"""Value of inference, documents/environment.md, Measurements item 1.

Trains the oracle, plan-blind and belief-level followers by Q-learning for each beta and
rho, and reports their stations completed per episode as a fraction of the value-iteration
oracle's score, over the same seeded evaluation episodes.

Usage: uv run python experiments/value_of_inference.py [--episodes 100000] [--eval 1000]
"""

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from intent_rl.gridworld import GridworldEnv
from intent_rl.learning import evaluate, greedy, train
from intent_rl.oracle import Oracle
from intent_rl.wrappers import BeliefLevel, OraclePlan, PlanBlind

BETAS = (2.0, 5.0, 10.0)
RHOS = (0.0, 0.02, 0.1)
FOLLOWERS = {"oracle": OraclePlan, "belief-level": BeliefLevel, "plan-blind": PlanBlind}
TRAIN_SEED, EVAL_SEED = 0, 1
TABLE = Path(__file__).resolve().parents[1] / "results" / "value_of_inference.csv"


def score(job):
    """Mean stations per evaluation episode of one follower, or of value iteration."""
    beta, rho, follower, episodes, eval_episodes = job
    env = GridworldEnv(beta=beta, rho=rho)
    if follower == "value iteration":
        oracle = Oracle(env.layout, beta, rho)
        policy = lambda observation: oracle.act(env)
    else:
        env = FOLLOWERS[follower](env)
        policy = greedy(train(env, episodes, seed=TRAIN_SEED))
    return beta, rho, follower, evaluate(env, policy, eval_episodes, seed=EVAL_SEED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100_000)
    parser.add_argument("--eval", type=int, default=1000)
    args = parser.parse_args()
    jobs = [
        (beta, rho, follower, args.episodes, args.eval)
        for beta, rho in itertools.product(BETAS, RHOS)
        for follower in ("value iteration", *FOLLOWERS)
    ]
    with Pool() as pool:
        rows = pool.map(score, jobs)
    scores = pd.DataFrame(rows, columns=["beta", "rho", "follower", "stations"])
    exact = scores[scores.follower == "value iteration"].set_index(["beta", "rho"])
    scores["fraction_of_oracle"] = (
        scores.stations / exact.stations.loc[list(zip(scores.beta, scores.rho))].values
    )
    TABLE.parent.mkdir(exist_ok=True)
    scores.to_csv(TABLE, index=False, float_format="%.4f")
    table = scores.pivot_table(
        index=["beta", "rho"], columns="follower", values="fraction_of_oracle"
    )
    print(table[["oracle", "belief-level", "plan-blind"]].round(3).to_string())
    print(f"Saved {TABLE}")
