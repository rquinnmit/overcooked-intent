"""Belief accuracy over time, a measure in documents/environment.md, Future work.

Plots the belief's probability on the leader's true plan at each step, averaged over
episodes with a uniformly random follower, for each beta and rho.

Usage: uv run python experiments/belief_accuracy.py [--episodes 200]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS

BETAS = (2.0, 5.0, 10.0)
RHOS = (0.0, 0.02, 0.1)
FIGURE = Path(__file__).resolve().parents[1] / "figures" / "belief_accuracy.png"


def belief_accuracy(beta, rho, episodes):
    """Mean belief on the true plan at steps 0..H, where step 0 is before any action."""
    env = GridworldEnv(beta=beta, rho=rho)
    env.action_space.seed(0)
    on_true_plan = np.zeros((episodes, env.horizon + 1))
    for episode in range(episodes):
        env.reset(seed=episode)
        for t in range(env.horizon + 1):
            if t > 0:
                env.step(env.action_space.sample())
            on_true_plan[episode, t] = env.belief.probabilities[
                PLANS.index(env.leader.plan)
            ]
    return on_true_plan.mean(axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    colors = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, len(BETAS)))
    fig, axes = plt.subplots(1, len(RHOS), figsize=(10, 3.2), sharey=True)
    for ax, rho in zip(axes, RHOS):
        for beta, color in zip(BETAS, colors):
            curve = belief_accuracy(beta, rho, args.episodes)
            ax.plot(curve, color=color, linewidth=2, label=f"β = {beta:g}")
        ax.axhline(1 / len(PLANS), color="0.6", linewidth=1, linestyle="--")
        ax.set_title(f"ρ = {rho:g}")
        ax.set_xlabel("Step")
        ax.set_ylim(0, 1)
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Belief on true plan")
    axes[-1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=200)
    print(f"Saved {FIGURE}")
