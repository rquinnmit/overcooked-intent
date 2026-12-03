from layouts import TEST_LAYOUT, make_env
from test_gridworld import FRIDGE_TO_GRILL, GRILL_TO_SERVE, TO_FRIDGE, ScriptedLeader

from intent_rl.grid import (
    COOKED,
    EMPTY,
    GRILL,
    INTERACT,
    LEFT,
    NOTHING,
    STAY,
    UP,
    Layout,
)
from intent_rl.leader import Saboteur
from intent_rl.recording import record


def stay(observation):
    return STAY


def test_first_frame_is_the_reset_state_and_later_frames_follow_each_step():
    env = make_env(leader=ScriptedLeader(UP), horizon=4)
    frames = record(env, lambda observation: LEFT, "server", seed=0)
    assert len(frames) == 5
    first, second = frames[0], frames[1]
    assert first["follower"] == (5, 4) and first["leader"] == (5, 1)
    assert first["follower_action"] is None and first["leader_action"] is None
    assert first["belief"] == [1 / 3] * 3
    assert first["served"] == 0 and first["grill"] == EMPTY
    assert second["follower"] == (5, 3) and second["leader"] == (4, 1)
    assert second["follower_action"] == LEFT and second["leader_action"] == UP


def test_frames_carry_the_true_plan_and_the_target_from_the_leaders_shown_state():
    frames = record(make_env(beta=30.0, horizon=4), stay, "server", seed=0)
    assert [f["plan"] for f in frames] == ["server"] * 5
    assert [f["target"] for f in frames] == [GRILL] * 5


def test_saboteur_frames_have_no_target_station():
    layout = Layout(TEST_LAYOUT)
    env = make_env(leader=Saboteur(layout, (1, 2)), horizon=4)
    frames = record(env, stay, None, seed=0)
    assert [f["plan"] for f in frames] == ["sabotage"] * 5
    assert [f["target"] for f in frames] == [None] * 5


def test_frames_name_the_agent_that_serves():
    # The follower cooks a burger alone: it takes the cooked patty at step 11 and serves
    # it at step 17.
    follower = iter(
        [*TO_FRIDGE, INTERACT, *FRIDGE_TO_GRILL, INTERACT, INTERACT]
        + [*GRILL_TO_SERVE, INTERACT]
    )
    frames = record(
        make_env(leader=ScriptedLeader(), horizon=18),
        lambda observation: next(follower, STAY),
        "full cook",
        seed=0,
    )
    assert frames[11]["follower_held"] == COOKED
    assert [f["servers"] for f in frames[16:]] == [[], ["follower"], []]
    assert frames[17]["served"] == 1 and frames[17]["follower_held"] == NOTHING
