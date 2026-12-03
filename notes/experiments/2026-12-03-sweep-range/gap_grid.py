import itertools
from multiprocessing import Pool
import numpy as np
from intent_rl.gridworld import GridworldEnv
from intent_rl.learning import evaluate
from intent_rl.plan_aware import PlanAwareQ

def run(args):
    beta, rho = args
    env = GridworldEnv(beta=beta, rho=rho)
    q = PlanAwareQ(env.layout, beta, rho)
    rules = {
        "aware": lambda o: q.act(env),
        "qmdp": lambda o: q.act_qmdp(env),
        "blind": lambda o: int(np.argmax(q.q_values(env).mean(axis=0))),
    }
    return beta, rho, {k: evaluate(env, p, 200, seed=1000) for k, p in rules.items()}

if __name__ == "__main__":
    # Run 1 used (0.2, 0.5, 1, 2, 5, 10) x (0, 0.02, 0.05, 0.1, 0.3); run 2 the grid below.
    grid = list(itertools.product((1.5, 3), (0, 0.02, 0.05, 0.1)))
    with Pool(8) as pool:
        for beta, rho, s in pool.imap(run, grid):
            gap = s["aware"] - s["blind"]
            frac = (s["qmdp"] - s["blind"]) / gap if abs(gap) > 1e-9 else float("nan")
            print(f"beta={beta:<4} rho={rho:<5} aware={s['aware']:6.2f} qmdp={s['qmdp']:6.2f} "
                  f"blind={s['blind']:6.2f} gap={gap:5.2f} frac={frac:5.2f}", flush=True)
