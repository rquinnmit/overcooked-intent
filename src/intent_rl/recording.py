"""Records an episode for the simulator page of documents/environment.md, Visualization."""

from intent_rl.grid import COOKED
from intent_rl.leader import PLANS, target


def record(env, policy, plan, seed):
    """One frame for the reset state and one after each step, read from public env state."""
    observation, _ = env.reset(seed=seed, options={"plan": plan})
    world = env.unwrapped
    frames = [_frame(world, None, None, [], 0)]
    truncated = False
    while not truncated:
        action = policy(observation)
        before = {"follower": world.follower_held, "leader": world.leader_held}
        observation, _, _, truncated, info = env.step(action)
        after = {"follower": world.follower_held, "leader": world.leader_held}
        # Only serving empties a hand that held a cooked patty.
        servers = [a for a in before if before[a] == COOKED and after[a] != COOKED]
        count = frames[-1]["served"] + info["served"]
        frames.append(_frame(world, action, world.leader_action, servers, count))
    return frames


def _frame(world, follower_action, leader_action, servers, count):
    leader = world.leader
    return {
        "follower": world.follower_cell,
        "leader": world.leader_cell,
        "follower_action": follower_action,
        "leader_action": leader_action,
        "follower_held": world.follower_held,
        "leader_held": world.leader_held,
        "grill": world.grill,
        "plan": leader.plan,
        # A leader outside the plan library, such as the saboteur, has no target station.
        "target": target(leader.plan, world.leader_held, world.grill)
        if leader.plan in PLANS
        else None,
        "belief": world.belief.probabilities.tolist(),
        "servers": servers,
        "served": count,
    }
