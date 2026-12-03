"""Value of inference, documents/environment.md, Measurements.

For each beta and rho, value iteration gives the plan-aware Q-table, and the plan-aware, QMDP and
plan-blind followers act on it over the same seeded evaluation episodes. Saves burgers served per
episode to results/value_of_inference_kitchen.csv, prints per setting the value of plan information
(plan-aware - plan-blind) with its paired standard error and the fraction of it recovered by QMDP
with a bootstrap 95 % interval, and plots both against rho.

Usage: uv run python experiments/value_of_inference.py [--eval 1000]
"""

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intent_rl.gridworld import GridworldEnv
from intent_rl.plan_aware import PlanAwareQ

BETAS = (1.0, 1.5, 2.0, 5.0)
RHOS = (0.0, 0.02, 0.05, 0.1)
FOLLOWERS = {
    "plan-aware": PlanAwareQ.act,
    "QMDP": PlanAwareQ.act_qmdp,
    "plan-blind": PlanAwareQ.act_blind,
}
EVAL_SEED, BOOTSTRAP = 3, 2000
ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "value_of_inference_kitchen.csv"
FIGURE = ROOT / "figures" / "value_of_inference.png"


def served(env, act, seed):
    """Burgers served in one episode whose leader and plan switches are drawn from seed."""
    env.reset(seed=seed)
    total, truncated = 0, False
    while not truncated:
        *_, truncated, info = env.step(act(env))
        total += info["served"]
    return total


def episode_seeds(episodes):
    return range(EVAL_SEED * 10**6, EVAL_SEED * 10**6 + episodes)


def scores(beta, rho, episodes):
    """One row per follower and episode; every follower sees the same episode seeds."""
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    return [
        (beta, rho, name, seed, served(env, lambda world, act=act: act(q, world), seed))
        for name, act in FOLLOWERS.items()
        for seed in episode_seeds(episodes)
    ]


def summary(episodes):
    """Value of plan information with its paired standard error; fraction with a bootstrap interval."""
    served = episodes.pivot(index="seed", columns="follower", values="served")
    recovered = (served["QMDP"] - served["plan-blind"]).values
    gap = (served["plan-aware"] - served["plan-blind"]).values
    gap_se = gap.std(ddof=1) / np.sqrt(len(gap))
    row = {**served.mean().to_dict(), "gap": gap.mean(), "gap_se": gap_se}
    row |= dict.fromkeys(["fraction", "fraction_low", "fraction_high"], float("nan"))
    if gap.mean() - 1.96 * gap_se <= 0:
        return pd.Series(row)
    resampled = np.random.default_rng(0).integers(len(gap), size=(BOOTSTRAP, len(gap)))
    # A resample whose mean gap is 0 gives an infinite or NaN fraction.
    with np.errstate(invalid="ignore", divide="ignore"):
        fractions = recovered[resampled].mean(axis=1) / gap[resampled].mean(axis=1)
    row["fraction"] = recovered.mean() / gap.mean()
    row["fraction_low"], row["fraction_high"] = np.percentile(fractions, [2.5, 97.5])
    return pd.Series(row)


def plot(table):
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(BETAS)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for beta, color in zip(BETAS, colors):
        rows = table.loc[beta]
        rho = rows.index.values
        fraction = rows.fraction.values
        error = np.maximum(
            0,
            [
                fraction - rows.fraction_low.values,
                rows.fraction_high.values - fraction,
            ],
        )
        style = {
            "color": color,
            "linewidth": 2,
            "marker": "o",
            "markersize": 5,
            "capsize": 3,
        }
        left.errorbar(rho, fraction, yerr=error, label=f"β = {beta:g}", **style)
        right.errorbar(rho, rows.gap.values, yerr=1.96 * rows.gap_se.values, **style)
    left.set_ylabel("Fraction recovered by QMDP")
    left.set_ylim(top=1.1)
    right.set_ylabel("Plan-aware − plan-blind (burgers)")
    right.axhline(0, color="0.6", linewidth=1)
    for ax in (left, right):
        ax.set_xlabel("ρ (plan-switch probability)")
        ax.set_xticks(RHOS)
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=int, default=1000)
    args = parser.parse_args()
    settings = [(beta, rho, args.eval) for beta, rho in itertools.product(BETAS, RHOS)]
    with Pool() as pool:
        rows = [row for part in pool.starmap(scores, settings) for row in part]
    episodes = pd.DataFrame(rows, columns=["beta", "rho", "follower", "seed", "served"])
    TABLE.parent.mkdir(exist_ok=True)
    episodes.to_csv(TABLE, index=False)
    table = pd.DataFrame(
        {key: summary(group) for key, group in episodes.groupby(["beta", "rho"])}
    ).T
    print(table.round(3).to_string())
    plot(table)
    print(f"Saved {TABLE} and {FIGURE}")
