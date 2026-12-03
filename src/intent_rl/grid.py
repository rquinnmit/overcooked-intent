"""Actions, items, station rules and the parsed map shared by the environment and the leader."""

from collections import deque

UP, DOWN, LEFT, RIGHT, STAY, INTERACT = range(6)
N_ACTIONS = 6
NO_ACTION = N_ACTIONS  # the observation's leader action before the first step
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

FRIDGE, GRILL, SERVE = range(3)
STATIONS = ("fridge", "grill", "serve")
STATION_CHARS = "RGS"
NOTHING, RAW, COOKED = range(3)
ITEMS = ("nothing", "raw patty", "cooked patty")
# The grill holds EMPTY, READY (a cooked patty), or READY + k while cooking with k steps left.
EMPTY, READY = 0, 1
COOK_TIME = 3

# R, G and S mark the fridge, grill and serve station; L and F the leader and follower starts.
LAYOUT = """
#R#####
#.....#
#.G...#
#.#...S
#.#...#
#L..F.#
#######
"""


def interact(station, held, grill, cook_time):
    """(held, grill, served) after an agent holding `held` interacts with the station."""
    if station == FRIDGE and held == NOTHING:
        return RAW, grill, False
    if station == GRILL and held == RAW and grill == EMPTY:
        return NOTHING, READY + cook_time, False
    if station == GRILL and held == NOTHING and grill == READY:
        return COOKED, EMPTY, False
    if station == SERVE and held == COOKED:
        return NOTHING, grill, True
    return held, grill, False


def grill_states(cook_time):
    """How many values the grill takes: empty, ready, and each count of steps left."""
    return READY + cook_time + 1


def tick(grill):
    """The grill one step later: a cooking patty has one step fewer left."""
    return grill - 1 if grill > READY else grill


class Layout:
    def __init__(self, text):
        rows = text.strip().splitlines()
        self.background = [row.replace("L", ".").replace("F", ".") for row in rows]
        cells = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
        cell_of = {ch: cell for cell, ch in cells.items()}
        self.stations = [cell_of[ch] for ch in STATION_CHARS]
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

    def distances_to(self, station):
        """Shortest-path step counts from every floor cell to a cell beside the station."""
        return self.distances_to_cells(
            cell for cell in self.floor if self.beside(cell, station)
        )

    def distances_to_cells(self, cells):
        """Shortest-path step counts from every floor cell to the nearest of the cells."""
        frontier = deque(cells)
        dist = dict.fromkeys(frontier, 0)
        while frontier:
            cell = frontier.popleft()
            for action in MOVES:
                nxt = self.moved(cell, action)
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    frontier.append(nxt)
        return dist
