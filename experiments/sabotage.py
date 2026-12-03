"""The hidden-saboteur side experiment of notes/decisions/0010-sabotage-side-experiment.md (issue #13).

The leader is a saboteur outside the plan library: it walks a shortest path to BLOCK, the cell right
of the fridge's access cell and above the grill, stands there and never interacts. In the whole-episode
condition it sabotages from the first step; in the switch-in condition it cooperates under a uniformly
drawn plan until a switch step drawn uniformly from 1 to 149. The QMDP and plan-blind followers act on
the three-plan Q-table and belief at beta = 5, rho = 0. Saves one row per episode to
results/sabotage.csv, prints a summary per condition and follower and where the followers end, and
plots burgers served.

Usage: uv run python experiments/sabotage.py [--eval 1000]
       uv run python experiments/sabotage.py --trace SEED --condition switch-in --follower QMDP
"""

import argparse
import itertools
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from value_of_inference import FOLLOWERS, ROOT, episode_seeds

from intent_rl.grid import ITEMS, LAYOUT, Layout
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, Leader, Saboteur
from intent_rl.plan_aware import PlanAwareQ

BETA, RHO = 5.0, 0.0
BLOCK = (1, 2)
CONDITIONS = ("whole episode", "switch-in")
FOLLOWERS_UNDER_TEST = ("QMDP", "plan-blind")
HORIZON = GridworldEnv().horizon
# Burgers per 150-step episode that a follower knowing about the saboteur serves by the long route
# (notes/experiments/2026-12-03-rerun-150-steps/sabotage.txt).
LONG_ROUTE = 5.00
TABLE = ROOT / "results" / "sabotage.csv"
FIGURE = ROOT / "figures" / "sabotage.png"


def make_env(condition):
    """The filter takes beta and rho from the constructor, not from the injected leader."""
    layout = Layout(LAYOUT)
    env = GridworldEnv(beta=BETA, rho=RHO)
    if condition == "whole episode":
        env.leader = Saboteur(layout, BLOCK)
    else:
        cooperator = Leader(layout, BETA, RHO)
        env.leader = Saboteur(layout, BLOCK, cooperator, range(1, env.horizon))
    return env


def setup(condition, follower):
    """The condition's env and the follower's policy on the three-plan Q-table."""
    env = make_env(condition)
    q = PlanAwareQ(env.layout, BETA, RHO)
    act = FOLLOWERS[follower]
    return env, lambda world: act(q, world)


def episode(env, act, seed, trace=False):
    """Burgers served in all and from the switch step, the mean belief from it, and the end state."""
    env.reset(seed=seed)
    switch, plan_before = env.leader.switch_step, env.leader.plan
    served, served_after, beliefs, truncated, t = 0, 0, [], False, 0
    while not truncated:
        action = act(env)
        *_, truncated, info = env.step(action)
        served += info["served"]
        if t >= switch:
            served_after += info["served"]
            beliefs.append(env.belief.probabilities)
        if trace:
            belief = " ".join(f"{p:.2f}" for p in env.belief.probabilities)
            print(
                f"t={t:3d} {env.leader.plan:9s} F{env.follower_cell} a={action} "
                f"holds {ITEMS[env.follower_held]:12s} L{env.leader_cell} "
                f"holds {ITEMS[env.leader_held]:12s} grill {env.grill} "
                f"belief {belief} served {served}"
            )
        t += 1
    mean_belief = np.mean(beliefs, axis=0)
    return {
        "seed": seed,
        "switch_step": switch,
        "served": served,
        "served_after": served_after,
        "plan_before": plan_before,
        **{f"belief {p}": b for p, b in zip(PLANS, mean_belief)},
        # NaN in the whole-episode condition, which has no plan before sabotage.
        "belief plan before": dict(zip(PLANS, mean_belief)).get(plan_before, np.nan),
        "follower_cell": str(env.follower_cell),
        "follower_held": ITEMS[env.follower_held],
        "leader_held": ITEMS[env.leader_held],
        "grill": env.grill,
    }


def run(condition, follower, episodes):
    env, policy = setup(condition, follower)
    return [
        {"condition": condition, "follower": follower, **episode(env, policy, seed)}
        for seed in episode_seeds(episodes)
    ]


def summary(rows):
    """Burgers with standard errors, zero-burger shares, the long-route share and the mean belief."""
    n = len(rows)
    # The long route's burgers scaled to the steps left after the switch.
    allowance = LONG_ROUTE * (HORIZON - rows.switch_step) / HORIZON
    out = {
        "burgers": rows.served.mean(),
        "burgers_se": rows.served.std(ddof=1) / np.sqrt(n),
        "after_switch": rows.served_after.mean(),
        "after_switch_se": rows.served_after.std(ddof=1) / np.sqrt(n),
        "share_zero": (rows.served == 0).mean(),
        "share_zero_after_switch": (rows.served_after == 0).mean(),
        "long_route_share": rows.served_after.mean() / allowance.mean(),
    }
    return pd.Series(out | rows.filter(like="belief ").mean().to_dict())


def plot(episodes, table):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = {"QMDP": "#257de0", "plan-blind": "#f47230"}
    width = 0.34
    for i, follower in enumerate(FOLLOWERS_UNDER_TEST):
        rows = table.xs(follower, level="follower").loc[list(CONDITIONS)]
        x = np.arange(len(CONDITIONS)) + (i - 0.5) * (width + 0.02)
        left.bar(x, rows.burgers, width, color=colors[follower], label=follower)
        left.errorbar(
            x,
            rows.burgers,
            yerr=1.96 * rows.burgers_se,
            fmt="none",
            ecolor="0.2",
            capsize=3,
        )
        switched = episodes[
            (episodes.condition == "switch-in") & (episodes.follower == follower)
        ]
        bins = pd.cut(switched.switch_step, list(range(0, HORIZON + 1, 15)))
        binned = switched.groupby(bins, observed=True).served_after
        centers = [b.mid for b in binned.mean().index]
        right.errorbar(
            centers,
            binned.mean(),
            yerr=1.96 * binned.sem(),
            color=colors[follower],
            marker="o",
            markersize=5,
            capsize=3,
            linewidth=2,
            label=follower,
        )
    whole = table.loc["whole episode"]
    if (whole.share_zero == 1).all():
        left.text(
            0, 0.3, "0 burgers in\nevery episode", ha="center", va="bottom", color="0.3"
        )
    left.axhline(LONG_ROUTE, color="0.4", linestyle="--", linewidth=1)
    left.text(-0.5, LONG_ROUTE + 0.1, "long route", va="bottom", color="0.4")
    left.set_xticks(
        range(len(CONDITIONS)), ["Saboteur all episode", "Switches into sabotage"]
    )
    left.set_xlim(-0.6, 1.6)
    left.set_ylabel("Burgers per episode")
    left.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))
    steps = np.arange(0, HORIZON)
    right.plot(
        steps,
        LONG_ROUTE * (HORIZON - steps) / HORIZON,
        color="0.4",
        linestyle="--",
        linewidth=1,
        label="long route",
    )
    right.set_xlabel("Switch step")
    right.set_ylabel("Burgers after the switch")
    for ax in (left, right):
        ax.grid(color="0.9", axis="y")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    right.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=int, default=1000)
    parser.add_argument(
        "--trace", type=int, help="print one episode with this seed, step by step"
    )
    parser.add_argument("--condition", choices=CONDITIONS, default="whole episode")
    parser.add_argument("--follower", choices=FOLLOWERS_UNDER_TEST, default="QMDP")
    args = parser.parse_args()
    if args.trace is not None:
        env, policy = setup(args.condition, args.follower)
        print(episode(env, policy, args.trace, trace=True))
        raise SystemExit
    jobs = [
        (*job, args.eval) for job in itertools.product(CONDITIONS, FOLLOWERS_UNDER_TEST)
    ]
    with Pool() as pool:
        episodes = pd.DataFrame(
            [row for part in pool.starmap(run, jobs) for row in part]
        )
    episodes.to_csv(TABLE, index=False)
    groups = episodes.groupby(["condition", "follower"])
    table = pd.DataFrame({key: summary(rows) for key, rows in groups}).T
    table.index.names = ["condition", "follower"]
    print(
        f"beta = {BETA:g}, rho = {RHO:g}, {args.eval} episodes per condition and follower"
    )
    print(table.round(3).to_string())
    print("\nWhere each episode ends (share of episodes):")
    ends = ["follower_cell", "follower_held", "leader_held", "grill"]
    for (condition, follower), rows in groups:
        top = rows.value_counts(subset=ends, normalize=True).head(4)
        print(f"{condition}, {follower}:\n{top.round(3).to_string()}")
    plot(episodes, table)
    print(f"Saved {TABLE} and {FIGURE}")
