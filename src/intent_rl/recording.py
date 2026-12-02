"""Records an episode for the simulator page of documents/environment.md, Visualization."""

from intent_rl.grid import INTERACT


def record(env, policy, plan, seed):
    """One frame for the reset state and one after each step, read from public env state."""
    observation, _ = env.reset(seed=seed, options={"plan": plan})
    world = env.unwrapped
    owners: list[str | None] = [None] * len(world.complete)
    frames = [_frame(world, None, owners, [], 0)]
    truncated = False
    while not truncated:
        action = policy(observation)
        before = list(world.complete)
        observation, _, _, truncated, info = env.step(action)
        # The step that completes a round's last station resets every station.
        reset = info["stations"] > sum(world.complete) - sum(before)
        completed = [
            (s, _completer(world, action, s))
            for s, done in enumerate(before)
            if not done and (reset or world.complete[s])
        ]
        for s, agent in completed:
            owners[s] = agent
        if reset:
            owners = [None] * len(owners)
        stations = frames[-1]["stations"] + info["stations"]
        frames.append(_frame(world, action, owners, completed, stations))
    return frames


def _completer(world, follower_action, station):
    beside = world.layout.beside(world.follower_cell, station)
    return "follower" if follower_action == INTERACT and beside else "leader"


def _frame(world, follower_action, owners, completed, stations):
    return {
        "follower": world.follower_cell,
        "leader": world.leader_cell,
        "follower_action": follower_action,
        "leader_action": None if follower_action is None else world.leader_action,
        "plan": world.leader.plan,
        "target": world.leader.current_target,
        "belief": world.belief.probabilities.tolist(),
        "owners": list(owners),
        "completed": completed,
        "stations": stations,
    }
