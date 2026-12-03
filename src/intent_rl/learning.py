import numpy as np


def train(
    env,
    episodes,
    seed,
    gamma=0.99,
    omega=0.8,
    min_alpha=0.01,
    final_epsilon=0.05,
    explore_fraction=0.0,
    initial_q=0.0,
):
    """Epsilon-greedy Q-learning; returns the Q-table indexed by observation and action.

    Epsilon stays 1 for the first explore_fraction of the episodes, then falls linearly to
    final_epsilon; every Q-value starts at initial_q.
    """
    rng = np.random.default_rng(seed)
    q = np.full((*env.observation_space.nvec, env.action_space.n), float(initial_q))
    visits = np.zeros(q.shape)
    hold = int(explore_fraction * episodes)
    observation, _ = env.reset(seed=seed)
    for episode in range(episodes):
        progress = max(0, episode - hold) / max(episodes - hold - 1, 1)
        epsilon = 1 + (final_epsilon - 1) * progress
        state, truncated = tuple(observation), False
        while not truncated:
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                action = int(np.argmax(q[state]))
            observation, reward, _, truncated, _ = env.step(action)
            # Truncation is not termination, so every step bootstraps.
            next_state = tuple(observation)
            pair = (*state, action)
            visits[pair] += 1
            alpha = max(min_alpha, visits[pair] ** -omega)
            q[pair] += alpha * (reward + gamma * q[next_state].max() - q[pair])
            state = next_state
        observation, _ = env.reset()
    return q


def greedy(q):
    return lambda observation: int(np.argmax(q[tuple(observation)]))


def evaluate(env, policy, episodes, seed):
    """Mean burgers served per episode by both agents, with policy(observation) -> action."""
    total = 0
    observation, _ = env.reset(seed=seed)
    for _ in range(episodes):
        truncated = False
        while not truncated:
            observation, _, _, truncated, info = env.step(policy(observation))
            total += info["served"]
        observation, _ = env.reset()
    return total / episodes
