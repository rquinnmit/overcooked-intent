"""Every setting behind the main kitchen results, as a table (course evaluation lecture L19).

Reads the values from the code where it can, so the table stays in step with it. Saves
results/evaluation_settings.csv, figures/evaluation_settings.png and a short version for a
slide, figures/evaluation_settings_condensed.png.

Usage: uv run python experiments/evaluation_settings.py
"""

import inspect
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS
from intent_rl.plan_aware import PlanAwareQ
from value_of_inference import BETAS, BOOTSTRAP, RHOS, episode_seeds

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "evaluation_settings.csv"
FIGURE = ROOT / "figures" / "evaluation_settings.png"
SLIDE_FIGURE = ROOT / "figures" / "evaluation_settings_condensed.png"
SLIDE_ROWS = [
    ("Baseline / oracle", "plan-blind (no plan) / plan-aware (told the plan)"),
    ("Training noise", "none: all followers share one value-iteration Q-table"),
    ("Sweep", "β ∈ {1, 1.5, 2, 5} × ρ ∈ {0, 0.02, 0.05, 0.1}"),
    ("Episodes", "1000 per setting, same seeds for all followers (paired)"),
    ("Seeds", "grid chosen on seed 1000; results on separate seeds"),
    ("Intervals", "paired SEs; bootstrap 95 % for the fraction"),
    ("Tests", "paired t-tests, Holm-corrected over 32, α = 0.05"),
]
EPISODES = 1000


def default(cls, name):
    return inspect.signature(cls.__init__).parameters[name].default


def rows():
    seeds = episode_seeds(EPISODES)
    env = GridworldEnv()
    return [
        ("Environment", "Kitchen", f"5×5 floor, {len(PLANS)} plans: " + ", ".join(PLANS)),
        ("Environment", "Episode length H", f"{env.horizon} steps"),
        ("Environment", "Cooking time", f"{env.cook_time} steps"),
        ("Environment", "Reward", "+1 per burger served, shared"),
        ("Sweep", "Leader rationality β", ", ".join(f"{b:g}" for b in BETAS)),
        ("Sweep", "Plan-switch probability ρ", ", ".join(f"{r:g}" for r in RHOS)),
        ("Planner", "Method", "value iteration, plan known (plan-aware Q-table)"),
        ("Planner", "Discount γ", f"{default(PlanAwareQ, 'gamma')}"),
        ("Planner", "Stopping rule", f"max |ΔQ| < {default(PlanAwareQ, 'tol'):g}"),
        ("Followers", "Compared", "plan-aware (oracle), QMDP, plan-blind (fixed belief)"),
        ("Followers", "Belief", "exact Bayesian filter with the true β and ρ"),
        ("Followers", "Training", "none: all act on the same Q-table"),
        ("Evaluation", "Episodes per setting", f"{EPISODES}, the same seeds for every follower (paired)"),
        ("Evaluation", "Episode seeds", f"{seeds[0]:,}–{seeds[-1]:,}"),
        ("Evaluation", "Grid chosen on", "200 episodes from environment seed 1000 (separate)"),
        ("Statistics", "Value of plan information", "mean with paired standard error"),
        ("Statistics", "Fraction recovered", f"percentile bootstrap 95 % interval, {BOOTSTRAP} resamples"),
        ("Statistics", "Follower comparisons", "paired two-sided t-tests, Holm over 32, α = 0.05"),
    ]


def draw(table, path, labels, widths, group_column=False, width=10, fontsize=10):
    fig, ax = plt.subplots(figsize=(width, 0.36 * len(table) * fontsize / 10 + 0.6))
    ax.axis("off")
    shown = table.copy()
    if group_column:
        shown.loc[shown.group.duplicated(), "group"] = ""
    cells = ax.table(cellText=shown.values, colLabels=labels, colWidths=widths,
                     loc="center", cellLoc="left")
    cells.auto_set_font_size(False)
    cells.set_fontsize(fontsize)
    cells.scale(1, 1.35 * fontsize / 10)
    for (r, c), cell in cells.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.visible_edges = "B"
        if r == 0:
            cell.set_text_props(weight="bold")
        elif c == 0:
            cell.set_text_props(weight="bold", color="#444444")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    table = pd.DataFrame(rows(), columns=["group", "setting", "value"])
    TABLE.parent.mkdir(exist_ok=True)
    table.to_csv(TABLE, index=False)
    print(table.to_string(index=False))

    draw(table, FIGURE, ["", "Setting", "Value"], [0.14, 0.27, 0.59], group_column=True)
    slide = pd.DataFrame(SLIDE_ROWS, columns=["setting", "value"])
    draw(slide, SLIDE_FIGURE, ["Setting", "Value"], [0.22, 0.78], width=11, fontsize=12)
    print(f"Saved {TABLE}, {FIGURE} and {SLIDE_FIGURE}")
