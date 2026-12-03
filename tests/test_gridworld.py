import numpy as np
import pytest
from layouts import make_env

from intent_rl.grid import (
    COOKED,
    DOWN,
    EMPTY,
    INTERACT,
    LEFT,
    NO_ACTION,
    NOTHING,
    RAW,
    READY,
    RIGHT,
    SERVE,
    STAY,
    UP,
)
from intent_rl.gridworld import GridworldEnv
from intent_rl.leader import PLANS

# Observation layout: follower row/col, leader row/col, follower item, leader item,
# grill state, leader's last action.
FOLLOWER_START = (5, 4)
LEADER_START = (5, 1)
TO_FRIDGE = (
    UP,
    UP,
    UP,
    UP,
    LEFT,
    LEFT,
    LEFT,
)  # follower start to (1, 1), below the fridge
FRIDGE_TO_GRILL = (RIGHT,)  # (1, 1) to (1, 2), above the grill
GRILL_TO_SERVE = (RIGHT, DOWN, DOWN, RIGHT, RIGHT)  # (1, 2) to (3, 5), left of serve


class _AnyStation:
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


ANY_STATION = _AnyStation()


class ScriptedLeader:
    """A leader that plays the given actions in order, then stays; by default its interact
    acts at any station."""

    plan = "full cook"

    def __init__(self, *actions, target=ANY_STATION):
        self.actions = list(actions)
        self.current_target = target

    def reset(self, rng, plan=None):
        pass

    def act(self, cell, held, grill, rng):
        return self.actions.pop(0) if self.actions else STAY


def steps(env, actions):
    return [env.step(a) for a in actions]


def test_reset_places_agents_at_start_cells_with_empty_hands_and_grill():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert list(obs) == [*FOLLOWER_START, *LEADER_START, 0, 0, 0, NO_ACTION]
    assert info["plan"] in PLANS


def test_both_agents_move_in_the_same_step():
    env = make_env(leader=ScriptedLeader(UP))
    env.reset(seed=0)
    obs, reward, terminated, truncated, _ = env.step(LEFT)
    assert list(obs) == [5, 3, 4, 1, 0, 0, 0, UP]
    assert reward == 0
    assert not terminated and not truncated


def test_moving_into_a_wall_or_a_counter_leaves_the_agent_in_place():
    # The leader tries the counter at (4, 2), then walks up to (2, 1) and tries the grill.
    env = make_env(leader=ScriptedLeader(UP, RIGHT, UP, UP, RIGHT))
    env.reset(seed=0)
    obs, *_ = env.step(DOWN)
    assert tuple(obs[:2]) == FOLLOWER_START
    obs = steps(env, [STAY])[-1][0]
    assert tuple(obs[2:4]) == (4, 1)
    obs = steps(env, [STAY] * 3)[-1][0]
    assert tuple(obs[2:4]) == (2, 1)


def test_agents_entering_the_same_cell_both_stay():
    env = make_env(leader=ScriptedLeader(RIGHT, RIGHT))
    env.reset(seed=0)
    env.step(STAY)  # the leader moves to (5, 2)
    obs, *_ = env.step(LEFT)  # both would enter (5, 3)
    assert tuple(obs[:4]) == (5, 4, 5, 2)


def test_agents_swapping_cells_both_stay():
    env = make_env(leader=ScriptedLeader(RIGHT, RIGHT, RIGHT))
    env.reset(seed=0)
    steps(env, [STAY, STAY])  # the leader moves to (5, 3), beside the follower
    obs, *_ = env.step(LEFT)
    assert tuple(obs[:4]) == (5, 4, 5, 3)


def test_follower_cooks_and_serves_a_burger_alone_for_reward_one():
    env = make_env(leader=ScriptedLeader())
    env.reset(seed=0)
    steps(env, TO_FRIDGE)
    obs, reward, *_ = env.step(INTERACT)
    assert obs[4] == RAW and reward == 0
    obs, *_ = steps(env, [INTERACT, *FRIDGE_TO_GRILL])[-1]
    assert obs[4] == RAW  # the fridge gives nothing to a full hand
    obs, *_ = env.step(INTERACT)
    assert obs[4] == NOTHING and obs[6] == 1  # the patty is on the grill
    obs, *_ = env.step(INTERACT)
    assert obs[4] == COOKED and obs[6] == 0
    steps(env, GRILL_TO_SERVE)
    obs, reward, *_, info = env.step(INTERACT)
    assert obs[4] == NOTHING and reward == 1 and info["served"] == 1
    _, reward, *_ = env.step(INTERACT)  # nothing left to serve
    assert reward == 0


def test_interact_away_from_a_station_does_nothing():
    env = make_env(leader=ScriptedLeader())
    env.reset(seed=0)
    obs, reward, *_ = env.step(INTERACT)
    assert list(obs[4:7]) == [NOTHING, NOTHING, 0] and reward == 0


def test_leader_loads_the_grill_and_the_follower_takes_the_patty_and_serves():
    # The leader walks to (1, 1), takes a patty, steps down to (2, 1) and loads the grill;
    # the follower waits at (2, 3), right of the grill.
    env = make_env(leader=ScriptedLeader(UP, UP, UP, UP, INTERACT, DOWN, INTERACT))
    env.reset(seed=0)
    obs = steps(env, [UP, UP, UP, LEFT, STAY, STAY, STAY])[-1][0]
    assert obs[5] == NOTHING and obs[6] == 1
    obs, *_ = env.step(INTERACT)
    assert obs[4] == COOKED and obs[6] == 0
    _, reward, *_ = steps(env, [DOWN, RIGHT, RIGHT, INTERACT])[-1]
    assert reward == 1


def test_follower_interact_resolves_before_the_leaders_at_the_grill():
    # Both wait at the grill holding patties; on the same step the follower loads it, so
    # the leader's load finds it full and the leader keeps its patty.
    env = make_env(leader=ScriptedLeader(UP, UP, UP, UP, INTERACT, DOWN, INTERACT))
    env.reset(seed=0)
    env.follower_held = RAW
    obs = steps(env, [UP, UP, UP, LEFT, STAY, STAY, INTERACT])[-1][0]
    assert list(obs[4:7]) == [NOTHING, RAW, 1]


def test_leader_interact_acts_only_at_its_target():
    leader = ScriptedLeader(UP, UP, UP, UP, INTERACT, target=SERVE)
    env = make_env(leader=leader)
    env.reset(seed=0)
    obs = steps(env, [STAY] * 5)[-1][0]
    assert obs[5] == NOTHING  # beside the fridge, but serving


def test_random_episode_truncates_after_one_hundred_steps():
    env = make_env()
    env.reset(seed=0)
    env.action_space.seed(0)
    truncations = [env.step(env.action_space.sample())[3] for _ in range(100)]
    assert truncations == [False] * 99 + [True]


def test_render_shows_agents_items_and_a_full_grill():
    env = make_env(leader=ScriptedLeader(), render_mode="ansi")
    env.reset(seed=0)
    steps(env, [*TO_FRIDGE, INTERACT, *FRIDGE_TO_GRILL, INTERACT, LEFT])
    assert env.render() == (
        "#R#####\n#F....#\n#.g...#\n#.#...S\n#.#...#\n#L....#\n#######\n"
        "L holds nothing; F holds nothing"
    )


@pytest.mark.parametrize("seed", range(3))
def test_reward_with_every_term_off_is_the_number_served(seed):
    env = make_env(beta=2.0, rho=0.1)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    for _ in range(100):
        _, reward, *_, info = env.step(env.action_space.sample())
        assert reward == info["served"]


@pytest.mark.parametrize(
    "leader_actions, follower_actions, rewards",
    [
        ((RIGHT, RIGHT), (STAY, LEFT), [0.0, -0.5]),  # both would enter (5, 3)
        ((RIGHT, RIGHT, RIGHT), (STAY, STAY, LEFT), [0.0, 0.0, -0.5]),  # swap
        ((RIGHT, RIGHT, RIGHT), (STAY, STAY, STAY), [0.0, 0.0, -0.5]),  # into a stayer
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


B = 0.125


@pytest.mark.parametrize(
    "inferred, rewards",
    [
        # Under full cook the follower's role is its own chain, from the fridge, whose
        # access cell (1, 1) is 7, 6, 5, 4, 3, then 4 steps away.
        ("full cook", [B, B, B, B, -B]),
        # Under server the follower's role is prep cook, which also starts at the fridge.
        ("server", [B, B, B, B, -B]),
        # Under prep cook the follower's role is server, which waits at the grill: its
        # nearest access cell is 4, 3, 2, 1, 2, then 1 step away.
        ("prep cook", [B, B, B, -B, B]),
    ],
)
def test_consistency_bonus_is_shaping_toward_the_role_the_inferred_plan_leaves(
    inferred, rewards
):
    # With beta = 0 and rho = 0 every plan explains every action equally, so a certain
    # belief stays certain.
    env = make_env(beta=0.0, leader=ScriptedLeader(), consistency_bonus=B)
    env.reset(seed=0)
    env.belief.probabilities = np.eye(len(PLANS))[PLANS.index(inferred)]
    env.potential = env._potential()
    assert [env.step(a)[1] for a in (UP, UP, UP, UP, DOWN)] == rewards


def test_consistency_bonus_moves_its_target_along_the_follower_role():
    # Inferred full cook: fridge, then grill once holding a patty, then serve once cooked.
    env = make_env(beta=0.0, leader=ScriptedLeader(), consistency_bonus=B)
    env.reset(seed=0)
    rewards = [env.step(a)[1] for a in (*TO_FRIDGE, INTERACT, *FRIDGE_TO_GRILL)]
    # Taking a patty at (1, 1) puts the grill 1 step away; (1, 2) is beside it.
    assert rewards == [B] * 7 + [-B, B]
    rewards = [env.step(a)[1] for a in (INTERACT, INTERACT)]
    # Loading leaves a patty on the grill, so the target stays the grill; taking the cooked
    # patty moves it to serve, 5 steps away.
    assert rewards == [0.0, -5 * B]


def test_default_cooking_time_is_three_steps():
    env = GridworldEnv()
    assert env.cook_time == 3
    assert env.observation_space.nvec[6] == 5  # empty, ready, and 3, 2 or 1 steps left


def test_a_loaded_patty_can_be_taken_three_steps_later():
    env = make_env(leader=ScriptedLeader(), cook_time=3)
    env.reset(seed=0)
    steps(env, [*TO_FRIDGE, INTERACT, *FRIDGE_TO_GRILL])
    obs, *_ = env.step(INTERACT)  # loaded on this step
    assert obs[4] == NOTHING and obs[6] == READY + 3
    grills = [list(env.step(INTERACT)[0][[4, 6]]) for _ in range(3)]
    # Interacts on the next two steps find the patty still cooking; on the third it is ready.
    assert grills == [[NOTHING, READY + 2], [NOTHING, READY + 1], [COOKED, EMPTY]]
