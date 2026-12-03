"""Value of inference, documents/environment.md, Measurements item 1.

Trains the learned plan-aware, plan-blind and belief-level followers by Q-learning for each beta and
rho and training seed under one reward setup, runs the most-likely-plan and QMDP rules on the
value-iteration Q-table, and reports their burgers served per episode as a fraction of the
value-iteration plan-aware's score, over the same seeded evaluation episodes. The reward setup
changes only what the learners are trained on; every follower is scored by burgers served.
The printed table gives the mean and standard deviation over training seeds. --followers
recomputes only the named followers and keeps the other rows of the saved table.

Usage: uv run python experiments/value_of_inference.py [--episodes 300000] [--eval 1000]
       [--followers NAME ...] [--setup default]
"""

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from intent_rl.gridworld import GridworldEnv
from intent_rl.learning import evaluate, greedy, train
from intent_rl.plan_aware import PlanAwareQ
from intent_rl.wrappers import BeliefLevel, PlanAware, PlanBlind

BETAS = (2.0, 5.0, 10.0)
RHOS = (0.0, 0.02, 0.1)
VALUE_ITERATION = "value-iteration plan-aware"
RULES = {
    VALUE_ITERATION: PlanAwareQ.act,
    "most-likely-plan rule": PlanAwareQ.act_most_likely,
    "QMDP rule": PlanAwareQ.act_qmdp,
}
LEARNED = {
    "learned plan-aware": PlanAware,
    "belief-level": BeliefLevel,
    "plan-blind": PlanBlind,
}
# The reward terms of documents/environment.md, Reward; 0.1 is a tenth of a burger.
SETUPS = {
    "default": {},
    "collision": {"collision_penalty": 0.1},
    "bonus-0.1": {"consistency_bonus": 0.1},
    "bonus-0.25": {"consistency_bonus": 0.25},
}
TRAIN_SEEDS, EVAL_SEED = (0, 1, 2), 3
RESULTS = Path(__file__).resolve().parents[1] / "results"


def table_path(setup):
    suffix = "" if setup == "default" else f"_{setup}"
    return RESULTS / f"value_of_inference{suffix}.csv"


def train_learned(follower, beta, rho, episodes, seed, setup="default"):
    env = LEARNED[follower](GridworldEnv(beta=beta, rho=rho, **SETUPS[setup]))
    return train(env, episodes, seed)


def followers(beta, rho, tables, rules=RULES):
    """(env, policy) for each rule and each learned follower, given its Q-table by name."""
    env = GridworldEnv(beta=beta, rho=rho)
    plan_aware = PlanAwareQ(env.layout, beta, rho)
    shown = {
        name: (env, lambda observation, rule=rule: rule(plan_aware, env))
        for name, rule in rules.items()
    }
    for name, wrapper in LEARNED.items():
        shown[name] = (wrapper(GridworldEnv(beta=beta, rho=rho)), greedy(tables[name]))
    return shown


def score(beta, rho, follower, train_seed, episodes, eval_episodes, setup):
    """Mean burgers served per evaluation episode of one follower or rule."""
    env = GridworldEnv(beta=beta, rho=rho)
    if follower in RULES:
        plan_aware = PlanAwareQ(env.layout, beta, rho)
        policy = lambda observation: RULES[follower](plan_aware, env)
    else:
        env = LEARNED[follower](env)
        q = train_learned(follower, beta, rho, episodes, train_seed, setup)
        policy = greedy(q)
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
    names = [*LEARNED, *RULES]
    parser.add_argument("--followers", nargs="+", choices=names, default=names)
    parser.add_argument("--setup", choices=SETUPS, default="default")
    args = parser.parse_args()
    path = table_path(args.setup)
    recomputed = {VALUE_ITERATION, *args.followers}
    jobs = [
        (beta, rho, follower, seed, args.episodes, args.eval, args.setup)
        for beta, rho in itertools.product(BETAS, RHOS)
        for follower in [*RULES, *LEARNED]
        if follower in recomputed
        for seed in (TRAIN_SEEDS if follower in LEARNED else [None])
    ]
    with Pool() as pool:
        rows = pool.starmap(score, jobs)
    columns = ["beta", "rho", "follower", "train_seed", "served"]
    scores = pd.DataFrame(rows, columns=columns)
    if path.exists():
        kept = pd.read_csv(path)
        kept = kept[~kept.follower.isin(recomputed)][columns]
        scores = pd.concat([scores, kept]).sort_values(["beta", "rho"], kind="stable")
    scores["train_seed"] = scores["train_seed"].astype("Int64")
    exact = scores[scores.follower == VALUE_ITERATION][["beta", "rho", "served"]]
    scores = scores.merge(exact, on=["beta", "rho"], suffixes=("", "_exact"))
    scores["fraction_of_plan_aware"] = (scores.served / scores.served_exact).round(4)
    scores = scores.drop(columns="served_exact")
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(path, index=False)
    fractions = scores.groupby(["beta", "rho", "follower"]).fraction_of_plan_aware
    spread = fractions.std().map(lambda s: "" if pd.isna(s) else f" ± {s:.3f}")
    table = (fractions.mean().map("{:.3f}".format) + spread).unstack()
    print(table[[f for f in names if f in table and f != VALUE_ITERATION]].to_string())
    print(f"Saved {path}")
