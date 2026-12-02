import itertools
from multiprocessing import Pool
from intent_rl.gridworld import GridworldEnv
from intent_rl.learning import evaluate, greedy, train
from intent_rl.wrappers import OraclePlan

def run(args):
    episodes, alpha, eps = args
    env = OraclePlan(GridworldEnv(beta=5.0))
    q = train(env, episodes=episodes, seed=0, alpha=alpha, final_epsilon=eps)
    return args, evaluate(env, greedy(q), 200, seed=1)

if __name__ == "__main__":
    grid = list(itertools.product([50_000, 100_000, 200_000], [0.1, 0.3], [0.05, 0.01]))
    with Pool(12) as p:
        for args, score in p.imap_unordered(run, grid):
            print(args, score, score / 77.53, flush=True)
