"""Plan-conditioned behaviour, documents/environment.md, Measurements item 2.

Starts one seeded episode under each plan from the same start state and plots the first
steps of every follower's path and actions, next to the leader's path. Learned followers are
trained as in experiments/value_of_inference.py, with one training seed.

Usage: uv run python experiments/plan_conditioned_behaviour.py [--beta 5] [--rho 0]
       [--episodes 300000] [--steps 15]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from value_of_inference import LEARNED, RULES

from intent_rl.grid import DOWN, INTERACT, LEFT, RIGHT, STATIONS, STAY, UP
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.learning import greedy, train
from intent_rl.oracle import Oracle

TRAIN_SEED, EPISODE_SEED = 0, 3
SYMBOLS = {UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→", STAY: "·", INTERACT: "✱"}
FIGURE = (
    Path(__file__).resolve().parents[1] / "figures" / "plan_conditioned_behaviour.png"
)


def train_learned(follower, beta, rho, episodes):
    return train(
        LEARNED[follower](GridworldEnv(beta=beta, rho=rho)), episodes, TRAIN_SEED
    )


def rollout(env, policy, plan, steps):
    """Follower cells, leader cells and follower actions over the first steps under a plan."""
    observation, _ = env.reset(seed=EPISODE_SEED, options={"plan": plan})
    world = env.unwrapped
    followers, leaders, actions = [world.follower_cell], [world.leader_cell], []
    for _ in range(steps):
        actions.append(policy(observation))
        observation, *_ = env.step(actions[-1])
        followers.append(world.follower_cell)
        leaders.append(world.leader_cell)
    return followers, leaders, actions


def draw(ax, layout, followers, leaders, actions):
    walls = np.array([[ch == "#" for ch in row] for row in layout.background])
    ax.imshow(walls, cmap="Greys", vmin=0, vmax=2.5)
    for (r, c), name in zip(layout.stations, STATIONS):
        ax.text(c, r, name, ha="center", va="center", fontweight="bold")
    for cells, color, label in [
        (leaders, "0.55", "leader"),
        (followers, "C0", "follower"),
    ]:
        rows, cols = np.array(cells).T
        ax.plot(
            cols, rows, color=color, linewidth=2, marker="o", markersize=3, label=label
        )
        ax.plot(cols[0], rows[0], color=color, marker="s", markersize=7)
    ax.set_xlabel(actions, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--episodes", type=int, default=300_000)
    parser.add_argument("--steps", type=int, default=15)
    args = parser.parse_args()
    env = GridworldEnv(beta=args.beta, rho=args.rho)
    oracle = Oracle(env.layout, args.beta, args.rho)
    followers = {
        name: (env, lambda observation, rule=rule: rule(oracle, env))
        for name, rule in RULES.items()
    }
    with Pool(len(LEARNED)) as pool:
        tables = pool.starmap(
            train_learned, [(f, args.beta, args.rho, args.episodes) for f in LEARNED]
        )
    for (name, wrapper), q in zip(LEARNED.items(), tables):
        followers[name] = (
            wrapper(GridworldEnv(beta=args.beta, rho=args.rho)),
            greedy(q),
        )

    fig, axes = plt.subplots(
        len(followers), len(PLANS), figsize=(7.5, 2.6 * len(followers))
    )
    for row, (name, (follower_env, policy)) in zip(axes, followers.items()):
        for ax, plan in zip(row, PLANS):
            followers_path, leaders_path, actions = rollout(
                follower_env, policy, plan, args.steps
            )
            symbols = "".join(SYMBOLS[a] for a in actions)
            draw(ax, env.layout, followers_path, leaders_path, symbols)
            print(f"{name:>24} {plan:>14} {symbols}")
        row[0].set_ylabel(name)
    for ax, plan in zip(axes[0], PLANS):
        ax.set_title(plan)
    axes[0, -1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(f"First {args.steps} steps, β = {args.beta:g}, ρ = {args.rho:g}")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=200)
    print(f"Saved {FIGURE}")
