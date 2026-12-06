"""Paired differences between the followers, with 95 % intervals, for the evaluation slide.

Reads results/value_of_inference_kitchen.csv (no episodes are rerun). Left: QMDP - plan-blind;
right: plan-aware - QMDP; burgers per episode against rho, one line per beta, in the style of the
paired-t-test plots in the course's evaluation lecture (L19, Tip 1A). An interval that does not
cross 0 is a significant paired difference before correction; hollow markers are the settings not
significant after the Holm correction over all 32 tests, as in
notes/experiments/2026-12-06-paired-t-tests/.

Usage: uv run python experiments/paired_t_test_figure.py
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from value_of_inference import BETAS, RHOS, ROOT, TABLE

FIGURE = ROOT / "figures" / "paired_t_tests.png"
COMPARISONS = (("QMDP", "plan-blind"), ("plan-aware", "QMDP"))
TITLES = ("QMDP − plan-blind", "Plan-aware − QMDP")
ALPHA = 0.05


def differences(episodes):
    rows = []
    for (beta, rho), group in episodes.groupby(["beta", "rho"]):
        s = group.pivot(index="seed", columns="follower", values="served")
        for a, b in COMPARISONS:
            d = (s[a] - s[b]).values
            se = d.std(ddof=1) / math.sqrt(len(d))
            p = math.erfc(abs(d.mean() / se) / math.sqrt(2)) if se > 0 else 0.0
            rows.append({"beta": beta, "rho": rho, "comparison": a, "diff": d.mean(),
                         "half": 1.96 * se, "p": p})
    table = pd.DataFrame(rows)
    order = np.argsort(table.p.values)
    adjusted, running = np.empty(len(table)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(table) - rank) * table.p.values[i]))
        adjusted[i] = running
    table["significant"] = adjusted < ALPHA
    return table


def plot(table):
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(BETAS)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, (a, _), title in zip(axes, COMPARISONS, TITLES):
        part = table[table.comparison == a]
        for beta, color in zip(BETAS, colors):
            rows = part[part.beta == beta].sort_values("rho")
            ax.errorbar(rows.rho, rows["diff"], yerr=rows.half, color=color, linewidth=2,
                        capsize=3, label=f"β = {beta:g}")
            for _, r in rows.iterrows():
                ax.plot(r.rho, r["diff"], "o", markersize=6, color=color,
                        markerfacecolor=color if r.significant else "white")
        ax.axhline(0, color="0.3", linewidth=1)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("ρ (plan-switch probability)")
        ax.set_xticks(RHOS)
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Paired difference (burgers per episode)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.text(0.01, 0.01, "1000 paired episodes per setting; bars: 95 % intervals; "
             "hollow: not significant after Holm correction over 32 tests",
             fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    table = differences(pd.read_csv(TABLE))
    plot(table)
    print(f"Significant: {table.significant.sum()} of {len(table)}")
    print(f"Saved {FIGURE}")
