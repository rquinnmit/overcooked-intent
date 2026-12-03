"""Example figures for documents/visuals.md, at the default episode length, saved to figures/drafts/.

Run from the project root: uv run python figures/drafts/make_drafts.py
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "experiments")
from value_of_inference import BETAS, RHOS, served  # noqa: E402

from intent_rl.grid import STAY  # noqa: E402
from intent_rl.gridworld import GridworldEnv  # noqa: E402
from intent_rl.leader import PLANS  # noqa: E402
from intent_rl.plan_aware import PlanAwareQ  # noqa: E402

OUT = Path("figures/drafts")
OUT.mkdir(parents=True, exist_ok=True)
PLAN_COLOR = dict(zip(PLANS, ["#257de0", "#f47230", "#00b894"]))  # reference palette slots 1-3
FOLLOWER_COLOR = {"plan-aware": "#191919", "QMDP": "#257de0", "plan-blind": "#f47230"}
BETA_COLOR = dict(zip(BETAS, plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(BETAS)))))
INK2 = "#666666"
SEEDS = range(3_000_000, 3_000_300)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="0.92")


def draw_kitchen(ax):
    layout = GridworldEnv().layout
    rows = layout.background
    names = {"R": "fridge", "G": "grill", "S": "serve"}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            color = {"#": "#3a3c43", ".": "#f4f4f4"}.get(ch, "#f2a600")
            ax.add_patch(plt.Rectangle((c, -r), 1, -1, color=color, ec="white", lw=1))
            if ch in names:
                ax.text(c + 0.5, -r - 0.5, names[ch], ha="center", va="center", fontsize=8)
    ax.set_xlim(0, len(rows[0]))
    ax.set_ylim(-len(rows), 0)
    ax.set_aspect("equal")
    ax.axis("off")


def path_xy(cells, offset=0.0):
    return [c + 0.5 + offset for _, c in cells], [-r - 0.5 + offset for r, _ in cells]


def leader_cells(beta, plan, seed, steps):
    env = GridworldEnv(beta=beta, rho=0.0)
    env.reset(seed=seed, options={"plan": plan})
    cells = [env.leader_cell]
    for _ in range(steps):
        env.step(STAY)
        cells.append(env.leader_cell)
    return cells


def fig_kitchen_and_plans():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    work = {
        "full cook": "leader cooks whole burgers;\nfollower does the same in parallel",
        "prep cook": "leader fetches and grills;\nfollower serves",
        "server": "leader grills and serves;\nfollower fetches patties",
    }
    env = GridworldEnv(beta=30.0, rho=0.0)
    q = PlanAwareQ(env.layout, 30.0, 0.0)
    for ax, plan in zip(axes, PLANS):
        draw_kitchen(ax)
        env.reset(seed=0, options={"plan": plan})
        leader, follower = [env.leader_cell], [env.follower_cell]
        for _ in range(30):
            env.step(q.act(env))
            leader.append(env.leader_cell)
            follower.append(env.follower_cell)
        xs, ys = path_xy(leader, -0.07)
        ax.plot(xs, ys, color=PLAN_COLOR[plan], lw=2.5, alpha=0.9, label="leader")
        xs, ys = path_xy(follower, 0.07)
        ax.plot(xs, ys, color="#191919", lw=1.5, ls="--", alpha=0.8, label="follower")
        ax.set_title(f"{plan}\n{work[plan]}", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("First 30 steps under each plan: leader (solid), plan-aware follower (dashed); β = 30", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "1_kitchen_and_plans.png", dpi=160)


def fig_beta_paths():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    for ax, beta in zip(axes, (1.0, 5.0)):
        draw_kitchen(ax)
        for i, seed in enumerate(range(3)):
            xs, ys = path_xy(leader_cells(beta, "full cook", seed, 30), offset=(i - 1) * 0.08)
            ax.plot(xs, ys, color=PLAN_COLOR["full cook"], lw=1.8, alpha=0.7)
        ax.set_title(f"β = {beta:g}: three 30-step leader paths, plan full cook", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "2_beta_paths.png", dpi=160)


def plan_sequence(rho, seed, steps=100):
    env = GridworldEnv(beta=2.0, rho=rho)
    env.reset(seed=seed)
    plans = []
    for _ in range(steps):
        env.step(STAY)
        plans.append(PLANS.index(env.leader.plan))
    return plans


def fig_rho_strips():
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([PLAN_COLOR[p] for p in PLANS])
    fig, axes = plt.subplots(len(RHOS), 1, figsize=(8, 3.6), sharex=True)
    for ax, rho in zip(axes, RHOS):
        strips = np.array([plan_sequence(rho, s) for s in range(4)])
        ax.imshow(strips, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_yticks([])
        ax.set_ylabel(f"ρ = {rho:g}", rotation=0, ha="right", va="center", fontsize=9)
    axes[-1].set_xlabel("Step (4 episodes per row group; colour = leader's plan)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PLAN_COLOR[p]) for p in PLANS]
    fig.legend(handles, PLANS, ncol=3, frameon=False, loc="upper center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "3_rho_strips.png", dpi=160)


def qmdp_episode(beta, rho, q, seed):
    env = GridworldEnv(beta=beta, rho=rho)
    env.reset(seed=seed)
    beliefs, plans = [env.belief.probabilities.copy()], [PLANS.index(env.leader.plan)]
    truncated = False
    while not truncated:
        *_, truncated, _ = env.step(q.act_qmdp(env))
        beliefs.append(env.belief.probabilities.copy())
        plans.append(PLANS.index(env.leader.plan))
    return np.array(beliefs), np.array(plans)


def fig_belief_episode():
    beta, rho = 2.0, 0.05
    q = PlanAwareQ(GridworldEnv().layout, beta, rho)
    for seed in SEEDS:
        beliefs, plans = qmdp_episode(beta, rho, q, seed)
        if (np.diff(plans) != 0).sum() >= 2:
            break
    fig, (top, strip) = plt.subplots(
        2, 1, figsize=(8, 3.4), sharex=True, gridspec_kw={"height_ratios": [6, 1]}
    )
    steps = np.arange(len(plans))
    top.stackplot(steps, beliefs.T, colors=[PLAN_COLOR[p] for p in PLANS], labels=PLANS, alpha=0.85)
    top.set_ylabel("Belief")
    top.set_ylim(0, 1)
    top.set_xlim(0, steps[-1])
    top.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=9)
    from matplotlib.colors import ListedColormap

    strip.imshow(plans[None], aspect="auto", cmap=ListedColormap([PLAN_COLOR[p] for p in PLANS]),
                 vmin=0, vmax=2, extent=(0, steps[-1], 0, 1))
    strip.set_yticks([])
    strip.set_ylabel("true", rotation=0, ha="right", va="center")
    strip.set_xlabel(f"Step (QMDP follower, β = {beta:g}, ρ = {rho:g}, episode seed {seed})")
    fig.tight_layout()
    fig.savefig(OUT / "4_belief_one_episode.png", dpi=160)


def fig_raw_scores():
    d = pd.read_csv("results/value_of_inference_kitchen.csv")
    means = d.groupby(["beta", "rho", "follower"]).served.mean()
    fig, axes = plt.subplots(1, len(BETAS), figsize=(11, 3.2), sharey=True)
    width = 0.26
    for ax, beta in zip(axes, BETAS):
        x = np.arange(len(RHOS))
        for i, follower in enumerate(FOLLOWER_COLOR):
            values = [means[beta, rho, follower] for rho in RHOS]
            ax.bar(x + (i - 1) * width, values, width - 0.03, color=FOLLOWER_COLOR[follower], label=follower)
        ax.set_xticks(x, [f"{r:g}" for r in RHOS])
        ax.set_title(f"β = {beta:g}", fontsize=10)
        ax.set_xlabel("ρ")
        style(ax)
    axes[0].set_ylabel("Burgers per episode")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="upper center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "5_raw_scores.png", dpi=160)


def recovery(beta, rho=0.05, window=20, episodes=300):
    q = PlanAwareQ(GridworldEnv().layout, beta, rho)
    curves = []
    for seed in SEEDS[:episodes]:
        beliefs, plans = qmdp_episode(beta, rho, q, seed)
        for t in np.flatnonzero(np.diff(plans) != 0) + 1:
            segment = plans[t : t + window + 1]
            if len(segment) == window + 1 and (segment == plans[t]).all():
                curves.append(beliefs[t : t + window + 1, plans[t]])
    return beta, np.mean(curves, axis=0), len(curves)


def fig_recovery(results):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for beta, curve, n in results:
        ax.plot(np.arange(len(curve)), curve, color=BETA_COLOR[beta], lw=2, label=f"β = {beta:g} ({n} switches)")
    ax.axhline(1 / 3, color=INK2, lw=1, ls="--")
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("Leader actions since the plan switched (ρ = 0.05, QMDP)")
    ax.set_ylabel("Belief on the new plan")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "6_belief_recovery.png", dpi=160)


CHECKPOINTS = [1, 3, 5, 8, 10, 12, 15, 20, 30, 50, 100, 300, 1000, 2000]


def vi_curve(beta, rho=0.0, episodes=50):
    env = GridworldEnv(beta=beta, rho=rho)
    model = PlanAwareQ(env.layout, beta, rho, tol=1e9)
    q, k, scores, residuals = np.zeros_like(model.q), 0, [], []
    for checkpoint in CHECKPOINTS:
        while k < checkpoint:
            new = model.backup(q)
            residual = np.abs(new - q).max()
            q, k = new, k + 1
        model.q = q
        scores.append(np.mean([served(env, model.act_qmdp, s) for s in SEEDS[:episodes]]))
        residuals.append(residual)
    return beta, scores, residuals


def fig_vi(results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
    for beta, scores, residuals in results:
        left.plot(CHECKPOINTS, scores, color=BETA_COLOR[beta], lw=2, marker="o", ms=4, label=f"β = {beta:g}")
        right.plot(CHECKPOINTS, residuals, color=BETA_COLOR[beta], lw=2)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("Value-iteration iterations")
        style(ax)
    left.set_ylabel("Burgers per episode (QMDP, ρ = 0)")
    right.set_yscale("log")
    right.set_ylabel("Bellman residual (max |ΔQ|)")
    left.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "7_value_iteration.png", dpi=160)


def fig_cumulative():
    beta, rho = 2.0, 0.05
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    acts = {"plan-aware": q.act, "QMDP": q.act_qmdp, "plan-blind": q.act_blind}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, act in acts.items():
        totals = []
        for seed in SEEDS:
            env.reset(seed=seed)
            per_step, truncated = [], False
            while not truncated:
                *_, truncated, info = env.step(act(env))
                per_step.append(info["served"])
            totals.append(np.cumsum(per_step))
        ax.plot(np.arange(1, env.horizon + 1), np.mean(totals, axis=0), color=FOLLOWER_COLOR[name], lw=2, label=name)
    ax.set_xlabel(f"Step (β = {beta:g}, ρ = {rho:g}, 300 episodes)")
    ax.set_ylabel("Burgers served so far")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "8_cumulative_burgers.png", dpi=160)


def fig_information_map():
    beta, rho = 2.0, 0.05
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    shape = (len(env.layout.background), len(env.layout.background[0]))
    total, visits = np.zeros(shape), np.zeros(shape)
    for seed in SEEDS:
        env.reset(seed=seed)
        truncated = False
        while not truncated:
            values, b = q.q_values(env), env.belief.probabilities
            total[env.follower_cell] += b @ values.max(axis=1) - (b @ values).max()
            visits[env.follower_cell] += 1
            *_, truncated, _ = env.step(q.act_qmdp(env))
    grid = np.where(visits > 0, total / np.maximum(visits, 1), np.nan)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    draw_kitchen(ax)
    rows, cols = grid.shape
    image = ax.imshow(grid, cmap="Blues", extent=(0, cols, -rows, 0), zorder=3)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Mean value of knowing the plan")
    ax.set_title(f"Value of knowing the plan, by follower cell, on QMDP's\nvisited states and beliefs (β = {beta:g}, ρ = {rho:g}, 300 episodes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "9_information_map.png", dpi=160)


if __name__ == "__main__" and sys.argv[1:] == ["fixes"]:
    fig_kitchen_and_plans()
    fig_raw_scores()
    fig_information_map()
elif __name__ == "__main__":
    fig_kitchen_and_plans()
    fig_beta_paths()
    fig_rho_strips()
    fig_raw_scores()
    with Pool() as pool:
        rec = pool.map(recovery, BETAS)
        vi = pool.map(vi_curve, BETAS)
    fig_recovery(rec)
    fig_vi(vi)
    fig_belief_episode()
    fig_cumulative()
    fig_information_map()
    print("done")
