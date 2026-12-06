"""The value-of-inference figure with the fraction axis cropped to the resolved range, for slides.

Same data and style as experiments/value_of_inference.py, read from its saved per-episode table
(no episodes are rerun). The left panel's axis starts at 0.3; an interval that reaches below it is
cut at the axis, marked with an arrow and given its full range in a note.

Usage: uv run python experiments/value_of_inference_fitted.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from value_of_inference import BETAS, RHOS, ROOT, TABLE, summary

FIGURE = ROOT / "figures" / "value_of_inference_fitted.png"
BOTTOM, TOP = 0.3, 1.05


def plot(table):
    colors = plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(BETAS)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.7))
    cropped = []
    for beta, color in zip(BETAS, colors):
        rows = table.loc[beta]
        rho = rows.index.values
        fraction = rows.fraction.values
        error = np.maximum(
            0, [fraction - rows.fraction_low.values, rows.fraction_high.values - fraction]
        )
        style = {"color": color, "linewidth": 2, "marker": "o", "markersize": 5, "capsize": 3}
        left.errorbar(rho, fraction, yerr=error, label=f"β = {beta:g}", **style)
        right.errorbar(rho, rows.gap.values, yerr=1.96 * rows.gap_se.values, **style)
        for r, low in zip(rho, rows.fraction_low.values):
            if low < BOTTOM:
                cropped.append((beta, r, low, color))
    for beta, r, low, color in cropped:
        left.annotate("", xy=(r, BOTTOM), xytext=(r, BOTTOM + 0.06),
                      arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.5},
                      annotation_clip=False)
    if cropped:
        note = "; ".join(f"β = {b:g}, ρ = {r:g}: interval reaches {low:.2f}" for b, r, low, _ in cropped)
        fig.text(0.01, 0.01, f"↓ cut at the axis. {note}",
                  fontsize=8, color="0.35")
    left.set_ylabel("Fraction recovered by QMDP")
    left.set_ylim(BOTTOM, TOP)
    right.set_ylabel("Plan-aware − plan-blind (burgers)")
    right.axhline(0, color="0.6", linewidth=1)
    for ax in (left, right):
        ax.set_xlabel("ρ (plan-switch probability)")
        ax.set_xticks(RHOS)
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    right.legend(*left.get_legend_handles_labels(), frameon=False, loc="upper right")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    episodes = pd.read_csv(TABLE)
    table = pd.DataFrame(
        {key: summary(group) for key, group in episodes.groupby(["beta", "rho"])}
    ).T
    plot(table)
    print(f"Saved {FIGURE}")
