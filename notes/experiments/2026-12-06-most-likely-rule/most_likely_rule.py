"""The most-likely-plan rule beside QMDP on the kitchen sweep (150-step episodes).

For each beta and rho, the plan-aware, QMDP, most-likely-plan and plan-blind followers act on the
same value-iteration Q-table over the same seeded episodes as experiments/value_of_inference.py.
Prints, per setting, the fraction of the value of plan information each rule recovers with a
bootstrap 95 % interval, and the paired difference most-likely - QMDP with its standard error;
then the Spearman rank correlation of the two rules' fractions over the settings resolved for both.

Run from the project root: uv run python notes/experiments/2026-12-06-most-likely-rule/most_likely_rule.py
"""

import itertools
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments")
from value_of_inference import BETAS, BOOTSTRAP, RHOS, episode_seeds, served  # noqa: E402

from intent_rl.gridworld import GridworldEnv  # noqa: E402
from intent_rl.plan_aware import PlanAwareQ  # noqa: E402

EPISODES = 1000
TABLE = "results/most_likely_rule.csv"
FOLLOWERS = {
    "plan-aware": PlanAwareQ.act,
    "QMDP": PlanAwareQ.act_qmdp,
    "most-likely": PlanAwareQ.act_most_likely,
    "plan-blind": PlanAwareQ.act_blind,
}
RULES = ("QMDP", "most-likely")


def scores(beta, rho):
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    return [
        (beta, rho, name, seed, served(env, lambda world, act=act: act(q, world), seed))
        for name, act in FOLLOWERS.items()
        for seed in episode_seeds(EPISODES)
    ]


def summary(group):
    s = group.pivot(index="seed", columns="follower", values="served")
    gap = (s["plan-aware"] - s["plan-blind"]).values
    gap_se = gap.std(ddof=1) / np.sqrt(len(gap))
    diff = (s["most-likely"] - s["QMDP"]).values
    row = {**s.mean().to_dict(), "gap": gap.mean(), "gap_se": gap_se,
           "ml_minus_qmdp": diff.mean(), "diff_se": diff.std(ddof=1) / np.sqrt(len(diff))}
    resolved = gap.mean() - 1.96 * gap_se > 0
    idx = np.random.default_rng(0).integers(len(gap), size=(BOOTSTRAP, len(gap)))
    for rule in RULES:
        recovered = (s[rule] - s["plan-blind"]).values
        if not resolved:
            row |= {f"{rule}_fraction": np.nan, f"{rule}_low": np.nan, f"{rule}_high": np.nan}
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = recovered[idx].mean(axis=1) / gap[idx].mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        row |= {f"{rule}_fraction": recovered.mean() / gap.mean(), f"{rule}_low": low, f"{rule}_high": high}
    return pd.Series(row)


if __name__ == "__main__":
    with Pool() as pool:
        rows = [r for part in pool.starmap(scores, itertools.product(BETAS, RHOS)) for r in part]
    episodes = pd.DataFrame(rows, columns=["beta", "rho", "follower", "seed", "served"])
    episodes.to_csv(TABLE, index=False)
    table = pd.DataFrame({k: summary(g) for k, g in episodes.groupby(["beta", "rho"])}).T
    pd.set_option("display.width", 200)
    print("Burgers served per episode, 1000 episodes per setting")
    print(table[list(FOLLOWERS)].round(3).to_string())
    print("\nFraction of the value of plan information recovered, bootstrap 95 % interval")
    cols = ["gap", "gap_se"] + [c for r in RULES for c in (f"{r}_fraction", f"{r}_low", f"{r}_high")]
    print(table[cols].round(3).to_string())
    print("\nPaired difference most-likely - QMDP, burgers per episode")
    print(table[["ml_minus_qmdp", "diff_se"]].round(3).to_string())
    both = table.dropna(subset=[f"{r}_fraction" for r in RULES])
    rho_s = np.corrcoef(both["QMDP_fraction"].rank(), both["most-likely_fraction"].rank())[0, 1]
    print(f"\nSpearman rank correlation over {len(both)} resolved settings: {rho_s:.3f}")
    above = both["most-likely_low"] > 0
    print(f"Most-likely interval above 0 in {above.sum()} of {len(both)} settings; "
          f"QMDP in {(both['QMDP_low'] > 0).sum()}")
