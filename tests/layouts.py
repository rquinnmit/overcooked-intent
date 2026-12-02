"""The layout the dynamics tests were written for, kept fixed so their cell coordinates hold."""

from functools import partial

from intent_rl.gridworld import GridworldEnv

TEST_LAYOUT = """
##A####
#.....#
B.....#
#.....C
#.....#
#.L.F.#
#######
"""

make_env = partial(GridworldEnv, layout=TEST_LAYOUT)
