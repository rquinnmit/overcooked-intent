from layouts import make_env
from test_gridworld import ScriptedLeader

from intent_rl.grid import INTERACT, LEFT, RIGHT, STAY, UP
from intent_rl.recording import record


def stay(observation):
    return STAY


def test_first_frame_is_the_reset_state_and_later_frames_follow_each_step():
    env = make_env(leader=ScriptedLeader(UP), horizon=4)
    frames = record(env, lambda observation: LEFT, "circling", seed=0)
    assert len(frames) == 5
    first, second = frames[0], frames[1]
    assert first["follower"] == (5, 4) and first["leader"] == (5, 2)
    assert first["follower_action"] is None and first["leader_action"] is None
    assert first["belief"] == [1 / 3] * 3
    assert first["stations_completed"] == 0
    assert second["follower"] == (5, 3) and second["leader"] == (4, 2)
    assert second["follower_action"] == LEFT and second["leader_action"] == UP


def test_frames_carry_the_true_plan_and_the_target_from_the_leaders_shown_cell():
    specialist = record(make_env(beta=10.0, horizon=2), stay, "specialist", seed=0)
    assert [f["plan"] for f in specialist] == ["specialist"] * 3
    # Station A, the first of the specialist's route.
    assert [f["target"] for f in specialist] == [0, 0, 0]
    circling = record(make_env(beta=10.0, horizon=1), stay, "circling", seed=0)
    assert circling[1]["leader"] == (4, 2)
    # The loop runs up from the leader's start at (5, 2).
    assert [f["target"] for f in circling] == [(4, 2), (3, 2)]


def test_completed_stations_belong_to_the_completing_agent_until_the_round_resets():
    # The follower completes C at step 4; the leader completes B at step 5 and A at step 8,
    # the last station of the round, so the stations reset for step 9.
    leader = ScriptedLeader(LEFT, UP, UP, UP, INTERACT, UP, RIGHT, INTERACT)
    follower = iter([RIGHT, UP, UP, INTERACT])
    frames = record(
        make_env(leader=leader, horizon=9),
        lambda observation: next(follower, STAY),
        "nearest-first",
        seed=0,
    )
    assert frames[4]["owners"] == [None, None, "follower"]
    assert frames[4]["completions"] == [(2, "follower")]
    assert frames[5]["owners"] == [None, "leader", "follower"]
    assert frames[8]["owners"] == ["leader", "leader", "follower"]
    assert frames[8]["completions"] == [(0, "leader")]
    assert frames[9]["owners"] == [None, None, None]
    counts = [f["stations_completed"] for f in frames]
    assert counts == [0, 0, 0, 0, 1, 2, 2, 2, 3, 3]
