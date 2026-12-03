import sys, time
sys.path.insert(0, "experiments")  # run from the project root
import numpy as np
from belief_accuracy import belief_accuracy
from intent_rl.plan_aware import PlanAwareQ
from intent_rl.gridworld import GridworldEnv
t = time.time(); PlanAwareQ(GridworldEnv().layout, 5.0, 0.0); print(f"VI build {time.time()-t:.1f}s", flush=True)
rhos = (0, 0.02, 0.05, 0.1, 0.2, 0.3)
print("mean belief on true plan over steps 1-100 (random follower, 100 eps)")
print("beta \\ rho " + " ".join(f"{r:>6}" for r in rhos))
for beta in (0.1, 0.2, 0.5, 1, 2, 5, 10):
    row = [belief_accuracy(beta, rho, 100)[1:].mean() for rho in rhos]
    print(f"{beta:>10} " + " ".join(f"{v:6.3f}" for v in row), flush=True)
