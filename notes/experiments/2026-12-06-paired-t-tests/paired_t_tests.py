"""Paired t-tests between the three followers of the kitchen sweep, with a Holm-Bonferroni correction.

Reads results/value_of_inference_kitchen.csv (one row per follower and seeded episode). Per setting,
tests QMDP - plan-blind and plan-aware - QMDP on the paired per-episode differences, two-sided.
With 1000 episodes per setting the t distribution is replaced by the normal for p-values.

Run from the project root: uv run python notes/experiments/2026-12-06-paired-t-tests/paired_t_tests.py
"""

import math

import numpy as np
import pandas as pd

TABLE = "results/value_of_inference_kitchen.csv"
COMPARISONS = (("QMDP", "plan-blind"), ("plan-aware", "QMDP"))
ALPHA = 0.05


def paired_test(a, b):
    d = a - b
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = d.mean() / se if se > 0 else math.copysign(math.inf, d.mean()) if d.mean() else 0.0
    p = math.erfc(abs(t) / math.sqrt(2))
    return d.mean(), se, t, p


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


if __name__ == "__main__":
    episodes = pd.read_csv(TABLE)
    rows = []
    for (beta, rho), group in episodes.groupby(["beta", "rho"]):
        s = group.pivot(index="seed", columns="follower", values="served")
        for a, b in COMPARISONS:
            diff, se, t, p = paired_test(s[a].values, s[b].values)
            rows.append({"beta": beta, "rho": rho, "comparison": f"{a} - {b}",
                         "n": len(s), "diff": diff, "se": se, "t": t, "p": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].values)
    table["significant"] = table["p_holm"] < ALPHA
    pd.set_option("display.width", 200)
    for comparison, part in table.groupby("comparison", sort=False):
        print(f"{comparison}, burgers per episode (paired, two-sided, Holm over {len(table)} tests)")
        print(part.drop(columns="comparison").set_index(["beta", "rho"])
              .round({"diff": 3, "se": 3, "t": 2}).to_string(
                  formatters={"p": "{:.2e}".format, "p_holm": "{:.2e}".format}))
        print(f"Significant at alpha = {ALPHA}: {part.significant.sum()} of {len(part)}\n")
