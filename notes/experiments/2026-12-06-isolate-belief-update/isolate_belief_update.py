"""Isolating the belief update (X) under the QMDP (A) and most-likely-plan (B) decision rules.

Runs B, the most-likely-plan rule with the belief fixed at the uniform prior (so always the first
listed plan, full cook), on the same seeds as results/most_likely_rule.csv, which already holds
A (plan-blind), A + X (QMDP) and B + X (most-likely). Prints per-setting paired t-tests of
(A + X) - A and (B + X) - B with a Holm correction over the 32 tests, then pooled paired tests.

Run from the project root:
uv run python notes/experiments/2026-12-06-isolate-belief-update/isolate_belief_update.py
"""

import itertools
import math
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments")
from value_of_inference import BETAS, RHOS, episode_seeds, served  # noqa: E402

from intent_rl.gridworld import GridworldEnv  # noqa: E402
from intent_rl.leader import PLANS  # noqa: E402
from intent_rl.plan_aware import PlanAwareQ  # noqa: E402

EPISODES = 1000
EARLIER = "results/most_likely_rule.csv"
TABLE = "results/isolate_belief_update.csv"
PRIOR_PLAN = 0  # argmax of the uniform prior: ties go to the first listed plan
PAIRS = {"A: QMDP rule": ("QMDP", "plan-blind"), "B: most-likely rule": ("most-likely", "most-likely-prior")}
ALPHA = 0.05


def most_likely_prior(q, env):
    """The most-likely-plan rule with the belief fixed at the uniform prior."""
    return int(np.argmax(q.q_values(env)[PRIOR_PLAN]))


def scores(beta, rho):
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    return [(beta, rho, "most-likely-prior", seed, served(env, lambda w: most_likely_prior(q, w), seed))
            for seed in episode_seeds(EPISODES)]


def paired(d):
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = d.mean() / se
    return d.mean(), se, t, math.erfc(abs(t) / math.sqrt(2))


def holm(p):
    order, adjusted, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


if __name__ == "__main__":
    assert PLANS[PRIOR_PLAN] == "full cook"
    with Pool() as pool:
        rows = [r for part in pool.starmap(scores, itertools.product(BETAS, RHOS)) for r in part]
    new = pd.DataFrame(rows, columns=["beta", "rho", "follower", "seed", "served"])
    new.to_csv(TABLE, index=False)
    episodes = pd.concat([pd.read_csv(EARLIER), new])
    wide = episodes.pivot_table(index=["beta", "rho", "seed"], columns="follower", values="served")

    tests = []
    for (beta, rho), s in wide.groupby(level=["beta", "rho"]):
        for rule, (with_x, without_x) in PAIRS.items():
            diff, se, t, p = paired((s[with_x] - s[without_x]).values)
            tests.append({"beta": beta, "rho": rho, "rule": rule, "without X": s[without_x].mean(),
                          "with X": s[with_x].mean(), "diff": diff, "se": se, "t": t, "p": p})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p.values)
    tests["significant"] = tests.p_holm < ALPHA

    pd.set_option("display.width", 200)
    for rule, part in tests.groupby("rule", sort=False):
        print(f"{rule}: (rule + X) - (rule), burgers per episode; paired, two-sided, Holm over {len(tests)}")
        print(part.drop(columns="rule").set_index(["beta", "rho"]).round(
            {"without X": 3, "with X": 3, "diff": 3, "se": 3, "t": 2}).to_string(
            formatters={"p": "{:.2e}".format, "p_holm": "{:.2e}".format}))
        print(f"Significant: {part.significant.sum()} of {len(part)}\n")

    print("Pooled over all settings and episodes")
    for name, cols in [*PAIRS.items(), ("both rules", None)]:
        if cols is None:
            d = np.concatenate([(wide[a] - wide[b]).values for a, b in PAIRS.values()])
        else:
            d = (wide[cols[0]] - wide[cols[1]]).values
        diff, se, t, p = paired(d)
        print(f"  {name:22s} n = {len(d):6d}  diff = {diff:.3f} ± {1.96 * se:.3f}  t = {t:.1f}  p = {p:.2e}")
    gain = tests.pivot_table(index=["beta", "rho"], columns="rule", values="diff")
    larger = (gain["B: most-likely rule"] > gain["A: QMDP rule"]).sum()
    print(f"\nB's gain from X larger than A's in {larger} of {len(gain)} settings")
