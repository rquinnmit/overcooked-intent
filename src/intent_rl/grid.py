"""Actions and the parsed map shared by the environment and the leader."""

from collections import deque

UP, DOWN, LEFT, RIGHT, STAY, INTERACT = range(6)
N_ACTIONS = 6
NO_ACTION = N_ACTIONS  # the observation's leader action before the first step
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
STATIONS = "ABC"

# L and F mark the leader and follower start cells.
PROVISIONAL_LAYOUT = """
##A####
#.....#
B.....#
#.....C
#.....#
#.L.F.#
#######
"""


class Layout:
    def __init__(self, text):
        rows = text.strip().splitlines()
        self.background = [row.replace("L", ".").replace("F", ".") for row in rows]
        cells = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
        cell_of = {ch: cell for cell, ch in cells.items()}
        self.stations = [cell_of[s] for s in STATIONS]
        self.leader_start = cell_of["L"]
        self.follower_start = cell_of["F"]
        self.floor = {cell for cell, ch in cells.items() if ch in ".LF"}
        self.size = max(len(rows), max(len(row) for row in rows))

    def moved(self, cell, action):
        dr, dc = MOVES.get(action, (0, 0))
        target = (cell[0] + dr, cell[1] + dc)
        return target if target in self.floor else cell

    def beside(self, cell, station):
        r, c = self.stations[station]
        return abs(cell[0] - r) + abs(cell[1] - c) == 1

    def station_beside(self, cell):
        """The station orthogonally adjacent to the cell, or None; layouts allow at most one."""
        return next(
            (s for s in range(len(self.stations)) if self.beside(cell, s)), None
        )

    def distances_to(self, goal):
        """Shortest-path step counts from every floor cell to the goal: a floor cell,
        or a station index, meaning any cell beside that station."""
        if isinstance(goal, tuple):
            frontier = deque([goal])
        else:
            frontier = deque(cell for cell in self.floor if self.beside(cell, goal))
        dist = dict.fromkeys(frontier, 0)
        while frontier:
            cell = frontier.popleft()
            for action in MOVES:
                nxt = self.moved(cell, action)
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    frontier.append(nxt)
        return dist
