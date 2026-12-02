import itertools
from multiprocessing import Pool
import numpy as np
from intent_rl.gridworld import GridworldEnv
from intent_rl.learning import evaluate, greedy
from intent_rl.wrappers import OraclePlan

def train(env, episodes, seed, omega, alpha0, final_epsilon=0.05, gamma=0.99):
    rng = np.random.default_rng(seed)
    shape = (*env.observation_space.nvec, env.action_space.n)
    q = np.zeros(shape); n = np.zeros(shape)
    observation, _ = env.reset(seed=seed)
    for episode in range(episodes):
        epsilon = 1 + (final_epsilon - 1) * episode / max(episodes - 1, 1)
        state, truncated = tuple(observation), False
        while not truncated:
            if rng.random() < epsilon:
                action = int(rng.integers(6))
            else:
                action = int(np.argmax(q[state]))
            observation, reward, _, truncated, _ = env.step(action)
            nxt = tuple(observation)
            sa = state + (action,)
            n[sa] += 1
            a = alpha0 if omega == 0 else max(alpha0, n[sa] ** -omega)
            q[sa] += a * (reward + gamma * q[nxt].max() - q[sa])
            state = nxt
        observation, _ = env.reset()
    return q

def run(args):
    episodes, omega, alpha0, seed = args
    env = OraclePlan(GridworldEnv(beta=5.0))
    q = train(env, episodes, seed, omega, alpha0)
    return args, evaluate(env, greedy(q), 200, seed=1)

if __name__ == "__main__":
    grid = list(itertools.product([100_000, 200_000], [(0.6, 0.01), (0.8, 0.01), (0.6, 0.05)], [0, 1]))
    grid = [(e, w, a, s) for e, (w, a), s in grid]
    with Pool(12) as p:
        for args, score in p.imap_unordered(run, grid):
            print(args, score, round(score / 77.53, 3), flush=True)
