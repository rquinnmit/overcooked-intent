"""Value of inference, documents/environment.md, Measurements item 1.

Trains the learned oracle, plan-blind and belief-level followers by Q-learning for each beta and
rho and training seed, and reports their stations completed per episode as a fraction of
the value-iteration oracle's score, over the same seeded evaluation episodes. The printed
table gives the mean and standard deviation over training seeds.

Usage: uv run python experiments/value_of_inference.py [--episodes 300000] [--eval 1000]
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
VALUE_ITERATION = "value-iteration oracle"
FOLLOWERS = {
    "learned oracle": OraclePlan,
    "belief-level": BeliefLevel,
    "plan-blind": PlanBlind,
}
TRAIN_SEEDS, EVAL_SEED = (0, 1, 2), 3
TABLE = Path(__file__).resolve().parents[1] / "results" / "value_of_inference.csv"


def score(beta, rho, follower, train_seed, episodes, eval_episodes):
    """Mean stations per evaluation episode of one follower, or of value iteration."""
    env = GridworldEnv(beta=beta, rho=rho)
    if follower == VALUE_ITERATION:
        oracle = Oracle(env.layout, beta, rho)
        policy = lambda observation: oracle.act(env)
    else:
        env = FOLLOWERS[follower](env)
        policy = greedy(train(env, episodes, seed=train_seed))
    return (
        beta,
        rho,
        follower,
        train_seed,
        evaluate(env, policy, eval_episodes, seed=EVAL_SEED),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300_000)
    parser.add_argument("--eval", type=int, default=1000)
    args = parser.parse_args()
    jobs = [
        (beta, rho, follower, seed, args.episodes, args.eval)
        for beta, rho in itertools.product(BETAS, RHOS)
        for follower, seeds in [(VALUE_ITERATION, [None])]
        + [(f, TRAIN_SEEDS) for f in FOLLOWERS]
        for seed in seeds
    ]
    with Pool() as pool:
        rows = pool.starmap(score, jobs)
    scores = pd.DataFrame(
        rows, columns=["beta", "rho", "follower", "train_seed", "stations"]
    )
    scores.train_seed = scores.train_seed.astype("Int64")
    exact = scores[scores.follower == VALUE_ITERATION][["beta", "rho", "stations"]]
    scores = scores.merge(exact, on=["beta", "rho"], suffixes=("", "_exact"))
    scores["fraction_of_oracle"] = (scores.stations / scores.stations_exact).round(4)
    scores = scores.drop(columns="stations_exact")
    TABLE.parent.mkdir(exist_ok=True)
    scores.to_csv(TABLE, index=False)
    fractions = scores.groupby(["beta", "rho", "follower"]).fraction_of_oracle
    table = (
        fractions.mean().map("{:.3f}".format)
        + " ± "
        + fractions.std().map("{:.3f}".format)
    ).unstack()
    print(table[list(FOLLOWERS)].to_string())
    print(f"Saved {TABLE}")
