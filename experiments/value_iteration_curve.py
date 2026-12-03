"""Burgers served by the QMDP follower against value-iteration iterations (documents/visuals.md, figure 8).

For each beta at rho = 0, runs value iteration from Q = 0 and, at each checkpoint, evaluates the greedy
QMDP follower on the sweep's episode seeds; also records the Bellman residual, the largest change in
Q in the last iteration. Saves results/value_iteration_curve.csv and figures/value_iteration.png.

Usage: uv run python experiments/value_iteration_curve.py [--eval 500]
"""

import argparse
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from value_of_inference import BETAS, ROOT, episode_seeds, served

from intent_rl.gridworld import GridworldEnv
from intent_rl.plan_aware import PlanAwareQ

RHO = 0.0
CHECKPOINTS = (1, 2, 3, 5, 8, 10, 12, 15, 20, 30, 50, 100, 200, 500, 1000, 2000)
TABLE = ROOT / "results" / "value_iteration_curve.csv"
FIGURE = ROOT / "figures" / "value_iteration.png"


def curve(beta, episodes):
    env = GridworldEnv(beta=beta, rho=RHO)
    # tol=inf stops the constructor after one sweep; the loop below iterates from Q = 0.
    model = PlanAwareQ(env.layout, beta, RHO, tol=np.inf)
    q, rows = np.zeros_like(model.q), []
    for k in range(1, CHECKPOINTS[-1] + 1):
        new = model.backup(q)
        residual, q = np.abs(new - q).max(), new
        if k in CHECKPOINTS:
            model.q = q
            scores = [
                served(env, model.act_qmdp, seed) for seed in episode_seeds(episodes)
            ]
            rows.append(
                (
                    beta,
                    k,
                    np.mean(scores),
                    np.std(scores, ddof=1) / np.sqrt(episodes),
                    residual,
                )
            )
    return rows


def plot(table):
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(BETAS)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (beta, rows), color in zip(table.groupby("beta"), colors):
        left.errorbar(
            rows.iterations,
            rows.served,
            yerr=1.96 * rows.served_se,
            color=color,
            lw=2,
            marker="o",
            ms=4,
            capsize=2,
            label=f"β = {beta:g}",
        )
        right.plot(rows.iterations, rows.residual, color=color, lw=2)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("Value-iteration iterations")
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel(f"Burgers per episode (QMDP, ρ = {RHO:g})")
    left.legend(frameon=False, loc="upper left")
    right.set_yscale("log")
    right.set_ylabel("Bellman residual (max |ΔQ|)")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=int, default=500)
    args = parser.parse_args()
    with Pool() as pool:
        rows = [
            row
            for part in pool.starmap(curve, [(b, args.eval) for b in BETAS])
            for row in part
        ]
    table = pd.DataFrame(
        rows, columns=["beta", "iterations", "served", "served_se", "residual"]
    )
    table.to_csv(TABLE, index=False)
    print(
        table.pivot(index="iterations", columns="beta", values="served")
        .round(2)
        .to_string()
    )
    plot(table)
    print(f"Saved {TABLE} and {FIGURE}")
