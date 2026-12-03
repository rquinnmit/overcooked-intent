"""The layout the dynamics tests were written for, kept fixed so their cell coordinates hold."""

from functools import partial

from intent_rl.gridworld import GridworldEnv

# Fridge (0, 1), grill counter (2, 2), counters (3, 2) and (4, 2), serve (3, 6); leader start (5, 1), follower start (5, 4).
TEST_LAYOUT = """
#R#####
#.....#
#.G...#
#.#...S
#.#...#
#L..F.#
#######
"""

# The dynamics tests were written for instant cooking; cooking-time tests pass their own.
make_env = partial(GridworldEnv, layout=TEST_LAYOUT, cook_time=0)
