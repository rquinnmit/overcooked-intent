"""Explains the value-of-inference sweep: where QMDP loses value, and when plan information matters.

For each beta and rho of experiments/value_of_inference.py, plays its episodes twice. With the QMDP
follower it logs, per step, the belief on the leader's plan (b_true), QMDP's one-step regret against
the plan-aware action, and whether the plans give the leader different targets. With the plan-aware
follower it logs whether the plan-blind follower would act differently. Saves a per-setting summary
and QMDP's regret by belief bin to results/, a figure to figures/, and prints the checks of
notes/experiments/2026-12-03-explain-inference.

Usage: uv run python experiments/explain_inference.py [--eval 1000]
"""

import argparse
import itertools
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from value_of_inference import BETAS, RHOS, ROOT, episode_seeds, summary

from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS, target
from intent_rl.plan_aware import PlanAwareQ

LOW, HIGH = 0.5, 0.8  # b_true thresholds of the Plan
TIE = 1e-4  # Q-value differences below this are within value iteration's error
SUMMARY = ROOT / "results" / "explain_inference.csv"
BINS = ROOT / "results" / "explain_inference_regret_by_belief.csv"
FIGURE = ROOT / "figures" / "explain_inference.png"
SWEEP = ROOT / "results" / "value_of_inference_kitchen.csv"


def qmdp_episode(env, q, seed):
    """Per-step (b_true, regret, informative) of a QMDP episode, and its identification delays.

    A delay counts the leader actions seen under the current plan before b_true first exceeds HIGH;
    a plan that ends unidentified gives an infinite delay.
    """
    env.reset(seed=seed)
    steps, delays, seen, identified, truncated = [], [], 0, False, False
    while not truncated:
        values, belief = q.q_values(env), env.belief.probabilities
        k = PLANS.index(env.leader.plan)
        if not identified and belief[k] > HIGH:
            delays.append(seen)
            identified = True
        action = int(np.argmax(belief @ values))
        targets = {target(p, env.leader_held, env.grill) for p in PLANS}
        steps.append((belief[k], values[k].max() - values[k, action], len(targets) > 1))
        plan = env.leader.plan
        *_, truncated, _ = env.step(action)
        if env.leader.plan != plan:
            if not identified:
                delays.append(np.inf)
            seen, identified = 1, False
        else:
            seen += 1
    if not identified:
        delays.append(np.inf)
    return steps, delays


def aware_episode(env, q, seed):
    """Per-step (plan-blind acts differently, plan-blind's regret) along a plan-aware episode."""
    env.reset(seed=seed)
    steps, truncated = [], False
    while not truncated:
        values = q.q_values(env)
        k = PLANS.index(env.leader.plan)
        blind = int(np.argmax(values.mean(axis=0)))
        steps.append(
            (blind != int(np.argmax(values[k])), values[k].max() - values[k, blind])
        )
        *_, truncated, _ = env.step(q.act(env))
    return steps


def explain(beta, rho, episodes):
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    qmdp, delays, aware = [], [], []
    for seed in episode_seeds(episodes):
        steps, episode_delays = qmdp_episode(env, q, seed)
        qmdp += steps
        delays += episode_delays
        aware += aware_episode(env, q, seed)
    b_true, regret, informative = map(np.array, zip(*qmdp))
    differs, blind_regret = map(np.array, zip(*aware))
    low, high = b_true < LOW, b_true > HIGH
    row = {
        "beta": beta,
        "rho": rho,
        "share_low_belief": low.mean(),
        "regret_low_belief": regret[low].mean() if low.any() else np.nan,
        "regret_high_belief": regret[high].mean(),
        "share_informative": informative.mean(),
        "median_delay": np.median(delays),
        "share_unidentified": np.isinf(delays).mean(),
        "disagreement": differs.mean(),
        "costly_disagreement": (blind_regret > TIE).mean(),
        "blind_regret": blind_regret.mean(),
    }
    bin_index = np.digitize(b_true, [LOW, HIGH])
    bins = [
        {
            "beta": beta,
            "rho": rho,
            "belief_bin": label,
            "steps": int((bin_index == i).sum()),
            "mean_regret": regret[bin_index == i].mean()
            if (bin_index == i).any()
            else np.nan,
            "share_of_regret": regret[bin_index == i].sum() / regret.sum(),
        }
        for i, label in enumerate([f"< {LOW}", f"{LOW}-{HIGH}", f"> {HIGH}"])
    ]
    return row, bins


def spearman(x, y):
    """Spearman rank correlation, as Pearson correlation of ranks (scipy is not a dependency)."""
    return x.rank().corr(y.rank())


def plot(table):
    colors = dict(zip(BETAS, plt.get_cmap("Blues")(np.linspace(0.4, 0.95, len(BETAS)))))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for beta, rows in table.groupby("beta"):
        style = {"color": colors[beta], "s": 40, "label": f"β = {beta:g}"}
        left.scatter(rows.share_low_belief, 1 - rows.fraction, **style)
        right.scatter(rows.disagreement, rows.gap, **style)
    left.set_xlabel(f"Share of QMDP's steps with belief on the true plan < {LOW}")
    left.set_ylabel("Fraction of plan value lost by QMDP")
    right.set_xlabel("Share of steps where plan-blind acts differently")
    right.set_ylabel("Plan-aware − plan-blind (burgers)")
    for ax in (left, right):
        ax.grid(color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=int, default=1000)
    args = parser.parse_args()
    grid = [(beta, rho, args.eval) for beta, rho in itertools.product(BETAS, RHOS)]
    with Pool() as pool:
        results = pool.starmap(explain, grid)
    sweep = pd.read_csv(SWEEP)
    measured = pd.DataFrame(
        {key: summary(group) for key, group in sweep.groupby(["beta", "rho"])}
    ).T[["gap", "fraction"]]
    table = pd.DataFrame([row for row, _ in results]).join(measured, on=["beta", "rho"])
    bins = pd.DataFrame([b for _, rows in results for b in rows])
    table.to_csv(SUMMARY, index=False)
    bins.to_csv(BINS, index=False)
    print(table.round(4).to_string(index=False))
    print(bins.round(5).to_string(index=False))

    resolved = table.dropna(subset=["fraction"])
    ratio = resolved.regret_low_belief / resolved.regret_high_belief
    print(
        f"1a: low/high-belief regret ratio, min over resolved settings = {ratio.min():.1f}"
    )
    lost = 1 - resolved.fraction
    print(
        f"1b: Spearman(fraction lost, share low belief) = {spearman(lost, resolved.share_low_belief):.3f}"
    )
    delays = table.pivot(index="beta", columns="rho", values="median_delay")
    print(f"1c: median delay by beta (rows) and rho (columns):\n{delays}")
    print(
        f"2a: Spearman(gap, disagreement) = {spearman(table.gap, table.disagreement):.3f}"
    )
    at5 = table[table.beta == 5.0].set_index("rho").disagreement
    print(f"2b: disagreement at beta = 5 by rho:\n{at5}")
    plot(table)
    print(f"Saved {SUMMARY}, {BINS} and {FIGURE}")
