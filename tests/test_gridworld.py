from intent_rl.grid import (
    DOWN,
    INTERACT,
    LEFT,
    NO_ACTION,
    RIGHT,
    STAY,
    UP,
)
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS

# Observation layout: follower row/col, leader row/col, A/B/C complete, leader's last action.
FOLLOWER_START = (5, 4)
LEADER_START = (5, 2)


class ScriptedLeader:
    """A leader that plays the given actions in order, then stays."""

    plan = "fixed-route"

    def __init__(self, *actions):
        self.actions = list(actions)

    def reset(self, rng, plan=None):
        pass

    def act(self, cell, rng):
        return self.actions.pop(0) if self.actions else STAY

    def can_complete(self, station):
        return True

    def end_round(self):
        pass


def test_reset_places_agents_at_start_cells_with_no_stations_complete():
    env = GridworldEnv()
    obs, info = env.reset(seed=0)
    assert list(obs) == [*FOLLOWER_START, *LEADER_START, 0, 0, 0, NO_ACTION]
    assert info["plan"] in PLANS


def test_both_agents_move_in_the_same_step():
    env = GridworldEnv(leader=ScriptedLeader(UP))
    env.reset(seed=0)
    obs, reward, terminated, truncated, _ = env.step(LEFT)
    assert list(obs) == [5, 3, 4, 2, 0, 0, 0, UP]
    assert reward == 0
    assert not terminated and not truncated


def test_moving_into_a_wall_leaves_the_agent_in_place():
    env = GridworldEnv(leader=ScriptedLeader(STAY))
    env.reset(seed=0)
    obs, *_ = env.step(DOWN)
    assert tuple(obs[:2]) == FOLLOWER_START


def test_moving_into_a_station_leaves_the_agent_in_place():
    # The leader walks to (2, 1), next to station B at (2, 0), then moves left into it.
    env = GridworldEnv(leader=ScriptedLeader(LEFT, UP, UP, UP, LEFT))
    env.reset(seed=0)
    for _ in range(5):
        obs, *_ = env.step(STAY)
    assert tuple(obs[2:4]) == (2, 1)


def test_agents_entering_the_same_cell_both_stay():
    env = GridworldEnv(leader=ScriptedLeader(RIGHT))
    env.reset(seed=0)
    obs, *_ = env.step(LEFT)
    assert tuple(obs[:4]) == (*FOLLOWER_START, *LEADER_START)


def test_agents_swapping_cells_both_stay():
    env = GridworldEnv(leader=ScriptedLeader(RIGHT, RIGHT))
    env.reset(seed=0)
    env.step(STAY)  # the leader moves to (5, 3), beside the follower
    obs, *_ = env.step(LEFT)
    assert tuple(obs[:4]) == (5, 4, 5, 3)


def test_moving_into_a_staying_agent_leaves_both_in_place():
    env = GridworldEnv(leader=ScriptedLeader(RIGHT, RIGHT))
    env.reset(seed=0)
    obs, *_ = env.step(STAY)
    obs, *_ = env.step(STAY)
    assert tuple(obs[:4]) == (5, 4, 5, 3)


def walk_follower_to_station_c(env):
    """Moves the follower from its start to (3, 5), beside station C at (3, 6)."""
    for action in (RIGHT, UP, UP):
        env.step(action)


def test_interact_beside_a_station_completes_it_for_reward_one():
    env = GridworldEnv(leader=ScriptedLeader())
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [0, 0, 1]
    assert reward == 1


def test_interact_away_from_a_station_does_nothing():
    env = GridworldEnv(leader=ScriptedLeader())
    env.reset(seed=0)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [0, 0, 0]
    assert reward == 0


def test_interact_at_a_completed_station_does_nothing():
    env = GridworldEnv(leader=ScriptedLeader())
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    env.step(INTERACT)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [0, 0, 1]
    assert reward == 0


def test_stations_reset_after_all_three_are_complete():
    # The leader completes B from (2, 1) and then A from (1, 2); the follower completes C.
    leader = ScriptedLeader(LEFT, UP, UP, UP, INTERACT, UP, RIGHT, INTERACT)
    env = GridworldEnv(leader=leader)
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    rewards = [env.step(INTERACT)[1]]
    for _ in range(3):
        obs, reward, *_ = env.step(STAY)
        rewards.append(reward)
    assert list(obs[4:7]) == [0, 1, 1]
    obs, reward, *_ = env.step(STAY)
    assert list(obs[4:7]) == [0, 0, 0]
    assert sum(rewards) + reward == 3


def test_random_episode_truncates_after_one_hundred_steps():
    env = GridworldEnv()
    env.reset(seed=0)
    env.action_space.seed(0)
    truncations = [env.step(env.action_space.sample())[3] for _ in range(100)]
    assert truncations == [False] * 99 + [True]


def test_render_shows_agents_and_completed_stations():
    env = GridworldEnv(leader=ScriptedLeader(UP, UP, UP, UP), render_mode="ansi")
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    env.step(INTERACT)
    assert env.render() == (
        "##A####\n#.L...#\nB.....#\n#....Fc\n#.....#\n#.....#\n#######"
    )


def test_layout_argument_sets_start_cells_and_stations():
    layout = """
#####
AL.FB
#...#
##C##
"""
    env = GridworldEnv(layout=layout, leader=ScriptedLeader(), render_mode="ansi")
    obs, _ = env.reset(seed=0)
    assert tuple(obs[:4]) == (1, 3, 1, 1)
    obs, reward, *_ = env.step(INTERACT)  # the follower at (1, 3) is beside B at (1, 4)
    assert reward == 1 and list(obs[4:7]) == [0, 1, 0]
