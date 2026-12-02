import pytest
from layouts import make_env

from intent_rl.grid import (
    DOWN,
    INTERACT,
    LEFT,
    NO_ACTION,
    RIGHT,
    STAY,
    UP,
)
from intent_rl.leader import PLANS

# Observation layout: follower row/col, leader row/col, A/B/C complete, leader's last action.
FOLLOWER_START = (5, 4)
LEADER_START = (5, 2)


class ScriptedLeader:
    """A leader that plays the given actions in order, then stays, with a fixed target."""

    plan = "nearest-first"

    def __init__(self, *actions, target=None):
        self.actions = list(actions)
        self.current_target = target
        self.visited = set()

    def target(self, plan, cell, visited):
        return self.current_target

    def reset(self, rng, plan=None):
        pass

    def act(self, cell, rng):
        return self.actions.pop(0) if self.actions else STAY

    def can_complete(self, station):
        return True

    def end_round(self):
        pass


def test_reset_places_agents_at_start_cells_with_no_stations_complete():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert list(obs) == [*FOLLOWER_START, *LEADER_START, 0, 0, 0, NO_ACTION]
    assert info["plan"] in PLANS


def test_both_agents_move_in_the_same_step():
    env = make_env(leader=ScriptedLeader(UP))
    env.reset(seed=0)
    obs, reward, terminated, truncated, _ = env.step(LEFT)
    assert list(obs) == [5, 3, 4, 2, 0, 0, 0, UP]
    assert reward == 0
    assert not terminated and not truncated


def test_moving_into_a_wall_leaves_the_agent_in_place():
    env = make_env(leader=ScriptedLeader(STAY))
    env.reset(seed=0)
    obs, *_ = env.step(DOWN)
    assert tuple(obs[:2]) == FOLLOWER_START


def test_moving_into_a_station_leaves_the_agent_in_place():
    # The leader walks to (2, 1), next to station B at (2, 0), then moves left into it.
    env = make_env(leader=ScriptedLeader(LEFT, UP, UP, UP, LEFT))
    env.reset(seed=0)
    for _ in range(5):
        obs, *_ = env.step(STAY)
    assert tuple(obs[2:4]) == (2, 1)


def test_agents_entering_the_same_cell_both_stay():
    env = make_env(leader=ScriptedLeader(RIGHT))
    env.reset(seed=0)
    obs, *_ = env.step(LEFT)
    assert tuple(obs[:4]) == (*FOLLOWER_START, *LEADER_START)


def test_agents_swapping_cells_both_stay():
    env = make_env(leader=ScriptedLeader(RIGHT, RIGHT))
    env.reset(seed=0)
    env.step(STAY)  # the leader moves to (5, 3), beside the follower
    obs, *_ = env.step(LEFT)
    assert tuple(obs[:4]) == (5, 4, 5, 3)


def test_moving_into_a_staying_agent_leaves_both_in_place():
    env = make_env(leader=ScriptedLeader(RIGHT, RIGHT))
    env.reset(seed=0)
    obs, *_ = env.step(STAY)
    obs, *_ = env.step(STAY)
    assert tuple(obs[:4]) == (5, 4, 5, 3)


def walk_follower_to_station_c(env):
    """Moves the follower from its start to (3, 5), beside station C at (3, 6)."""
    for action in (RIGHT, UP, UP):
        env.step(action)


def test_interact_beside_a_station_completes_it_for_reward_one():
    env = make_env(leader=ScriptedLeader())
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [0, 0, 1]
    assert reward == 1


def test_interact_away_from_a_station_does_nothing():
    env = make_env(leader=ScriptedLeader())
    env.reset(seed=0)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [0, 0, 0]
    assert reward == 0


def test_interact_at_a_completed_station_does_nothing():
    env = make_env(leader=ScriptedLeader())
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    env.step(INTERACT)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [0, 0, 1]
    assert reward == 0


def test_stations_reset_after_all_three_are_complete():
    # The leader completes B from (2, 1) and then A from (1, 2); the follower completes C.
    leader = ScriptedLeader(LEFT, UP, UP, UP, INTERACT, UP, RIGHT, INTERACT)
    env = make_env(leader=leader)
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
    env = make_env()
    env.reset(seed=0)
    env.action_space.seed(0)
    truncations = [env.step(env.action_space.sample())[3] for _ in range(100)]
    assert truncations == [False] * 99 + [True]


def test_render_shows_agents_and_completed_stations():
    env = make_env(leader=ScriptedLeader(UP, UP, UP, UP), render_mode="ansi")
    env.reset(seed=0)
    walk_follower_to_station_c(env)
    env.step(INTERACT)
    assert env.render() == (
        "##A####\n#.L...#\nB.....#\n#....Fc\n#.....#\n#.....#\n#######"
    )


def test_layout_argument_sets_start_cells_and_stations():
    layout = """
##A##
#...#
#...#
#...#
CL.FB
#####
"""
    env = make_env(layout=layout, leader=ScriptedLeader(), render_mode="ansi")
    obs, _ = env.reset(seed=0)
    assert tuple(obs[:4]) == (4, 3, 4, 1)
    obs, reward, *_ = env.step(INTERACT)  # the follower at (4, 3) is beside B at (4, 4)
    assert reward == 1 and list(obs[4:7]) == [0, 1, 0]


TERMS_OFF = {
    "collision_penalty": 0.0,
    "same_target_penalty": 0.0,
    "consistency_bonus": 0.0,
}

# Steps with reward 1 for the nearest-first plan under beta = 1, rho = 0 and seeded
# random follower actions, recorded at commit 1fb2a7f, before the reward terms existed.
DEFAULT_REWARD_STEPS = [
    [11, 18, 32, 33, 38, 68, 70, 75, 81, 85, 91],
    [11, 14, 34, 51, 54, 91, 94],
    [6, 11, 20, 26, 41, 59, 62, 65, 73, 74, 82, 92],
    [12, 20, 30, 31, 46, 53, 58, 65, 75, 77, 88, 94, 95],
    [6, 13, 20, 30, 48, 53, 56, 59, 65, 67, 84, 94, 98],
]


@pytest.mark.parametrize("seed", range(5))
def test_rewards_with_every_term_off_match_the_default_reward(seed):
    env = make_env(beta=1.0, rho=0.0, **TERMS_OFF)
    env.reset(seed=seed, options={"plan": "nearest-first"})
    env.action_space.seed(seed)
    rewards = [env.step(env.action_space.sample())[1] for _ in range(100)]
    assert set(rewards) == {0.0, 1.0}
    assert [t for t, r in enumerate(rewards) if r] == DEFAULT_REWARD_STEPS[seed]


@pytest.mark.parametrize(
    "leader_actions, follower_actions, rewards",
    [
        ((RIGHT,), (LEFT,), [-0.5]),  # both would enter (5, 3)
        ((RIGHT, RIGHT), (STAY, LEFT), [0.0, -0.5]),  # swap
        (
            (RIGHT, RIGHT),
            (STAY, STAY),
            [0.0, -0.5],
        ),  # the leader enters the follower's cell
        ((UP,), (LEFT,), [0.0]),  # both move without conflict
        ((STAY,), (DOWN,), [0.0]),  # a wall, not the leader, blocks the follower
    ],
)
def test_collision_penalty_applies_only_when_the_agents_block_each_other(
    leader_actions, follower_actions, rewards
):
    env = make_env(leader=ScriptedLeader(*leader_actions), collision_penalty=0.5)
    env.reset(seed=0)
    assert [env.step(a)[1] for a in follower_actions] == rewards


@pytest.mark.parametrize("leader_target, reward", [(2, 0.5), (0, 1.0), (None, 1.0)])
def test_same_target_penalty_applies_when_the_follower_completes_the_leaders_target(
    leader_target, reward
):
    env = make_env(leader=ScriptedLeader(target=leader_target), same_target_penalty=0.5)
    env.reset(seed=0)
    assert [env.step(a)[1] for a in (RIGHT, UP, UP)] == [0.0, 0.0, 0.0]
    assert env.step(INTERACT)[1] == reward  # completes C
    assert env.step(INTERACT)[1] == 0.0  # C is already complete


# The consistency bonus b = 0.125 is the shaping F = phi(s') - phi(s), where
# phi = -b * (follower's distance to the nearest incomplete station other than the
# leader's target under the most likely plan). With beta = 0 the belief stays uniform
# while the leader's actions fit every plan, so nearest-first is the most likely plan.
@pytest.mark.parametrize(
    "leader_actions, follower_actions, rewards",
    [
        # The leader's target stays A; the follower closes on C (3, 2, 1, 0 steps away),
        # then completing C leaves only B, 5 steps away.
        ((), (RIGHT, UP, UP, INTERACT), [0.125, 0.125, 0.125, 1 - 5 * 0.125]),
        # On step 2 the leader's target becomes C, so the nearest allowed station jumps
        # from C (2 steps away) to A or B (6), then to 5; completing C changes nothing.
        ((UP, RIGHT, RIGHT), (RIGHT, UP, UP, INTERACT), [0.125, -0.5, 0.125, 1.0]),
        ((), (STAY, DOWN), [0.0, 0.0]),  # neither action moves the follower
    ],
)
def test_consistency_bonus_is_shaping_toward_stations_the_inferred_plan_leaves(
    leader_actions, follower_actions, rewards
):
    env = make_env(leader=ScriptedLeader(*leader_actions), consistency_bonus=0.125)
    env.reset(seed=0)
    assert [env.step(a)[1] for a in follower_actions] == rewards


def test_consistency_bonus_follows_the_belief():
    # The leader completes A (step 5) and B (step 8), then stays. After B no station is
    # allowed under nearest-first (target C), so phi rises from -3b to 0. With beta = 0
    # only the specialist stays surely, so the stay on step 9 makes it the most likely
    # plan; it has no target, C becomes allowed again, and phi is -2b, then -1b.
    leader = ScriptedLeader(UP, UP, UP, UP, INTERACT, LEFT, DOWN, INTERACT)
    env = make_env(leader=leader, consistency_bonus=0.125)
    env.reset(seed=0)
    rewards = [env.step(a)[1] for a in [STAY] * 8 + [UP, UP]]
    assert rewards == [0, 0, 0, 0, 1, 0, 0, 1.375, -0.25, 0.125]
