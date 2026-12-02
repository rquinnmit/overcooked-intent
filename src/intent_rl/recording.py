"""Records an episode for the simulator page of documents/environment.md, Visualization."""

from intent_rl.grid import INTERACT


def record(env, policy, plan, seed):
    """One frame for the reset state and one after each step, read from public env state."""
    observation, _ = env.reset(seed=seed, options={"plan": plan})
    world = env.unwrapped
    owners: list[str | None] = [None] * len(world.complete)
    frames = [_frame(world, None, None, owners, [], 0)]
    truncated = False
    while not truncated:
        action = policy(observation)
        before = list(world.complete)
        observation, _, _, truncated, info = env.step(action)
        # The step that completes a round's last station resets every station.
        reset = info["stations"] > sum(world.complete) - sum(before)
        completions = [
            (s, _completer(world, action, s))
            for s, done in enumerate(before)
            if not done and (reset or world.complete[s])
        ]
        for s, agent in completions:
            owners[s] = agent
        count = frames[-1]["stations_completed"] + info["stations"]
        frames.append(
            _frame(world, action, world.leader_action, owners, completions, count)
        )
        if reset:
            owners = [None] * len(owners)
    return frames


def _completer(world, follower_action, station):
    beside = world.layout.beside(world.follower_cell, station)
    return "follower" if follower_action == INTERACT and beside else "leader"


def _frame(world, follower_action, leader_action, owners, completions, count):
    leader = world.leader
    return {
        "follower": world.follower_cell,
        "leader": world.leader_cell,
        "follower_action": follower_action,
        "leader_action": leader_action,
        "plan": leader.plan,
        "target": leader.target(leader.plan, world.leader_cell, leader.visited),
        "belief": world.belief.probabilities.tolist(),
        "owners": list(owners),
        "completions": completions,
        "stations_completed": count,
    }
