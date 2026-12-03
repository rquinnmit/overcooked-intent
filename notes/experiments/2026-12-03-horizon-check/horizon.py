import itertools, sys
from multiprocessing import Pool
import pandas as pd
sys.path.insert(0, "experiments")
from value_of_inference import BETAS, RHOS, FOLLOWERS, episode_seeds, served, summary
from intent_rl.gridworld import GridworldEnv
from intent_rl.plan_aware import PlanAwareQ

def scores(beta, rho, horizon, episodes=1000):
    env = GridworldEnv(beta=beta, rho=rho, horizon=horizon)
    q = PlanAwareQ(env.layout, beta, rho)
    return [(beta, rho, horizon, name, seed, served(env, lambda w, act=act: act(q, w), seed))
            for name, act in FOLLOWERS.items() for seed in episode_seeds(episodes)]

if __name__ == "__main__":
    jobs = [(b, r, h) for b, r in itertools.product(BETAS, RHOS) for h in (100, 200)]
    with Pool() as pool:
        rows = [x for part in pool.starmap(scores, jobs) for x in part]
    d = pd.DataFrame(rows, columns=["beta", "rho", "horizon", "follower", "seed", "served"])
    d.to_csv(sys.argv[1], index=False)
    t = pd.DataFrame({k: summary(g) for k, g in d.groupby(["beta", "rho", "horizon"])}).T
    t["gap_per_100"] = t.gap / (t.index.get_level_values(2) / 100)
    t["gap_t"] = t.gap / t.gap_se
    print(t[["plan-aware", "gap", "gap_per_100", "gap_t", "fraction", "fraction_low", "fraction_high"]].unstack(2).round(3).to_string())
