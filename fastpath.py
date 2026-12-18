"""Fast-path helpers for the maze shortest-path solver.

These cover the cases that need no search at all: S directly next to
E (the single step is always optimal) and, as a lower bound / the
exact answer for wall-free mazes, the Manhattan distance between the
start and end cells. Keeping them in their own module lets main.py
stay focused on the BFS strategies while this trivial geometry is
shared and unit-checkable on its own.
"""


def adjacent_or_manhattan(sr, sc, er, ec):
    """Manhattan distance between (sr, sc) and (er, ec).

    This is a lower bound on any S->E path (each step changes it by
    at most one). Two cases make it the exact answer, letting the
    caller skip every search strategy:

    * distance 1 -- S is orthogonally adjacent to E, so the direct
      step is a shortest path no matter where the walls are;
    * no walls in the block (see has_wall_between) -- a monotone
      route of exactly this many steps always exists.

    Otherwise the caller uses it only to steer strategy choice
    (a large lower bound hints at a long, narrow search).
    """
    return abs(sr - er) + abs(sc - ec)


def has_wall_between(block):
    """True if the maze block contains any wall cell ('#').

    A wall-free block needs no BFS at all: the Manhattan distance
    from adjacent_or_manhattan is achievable by walking straight
    toward E, so it is the shortest path. The scan is a single
    C-level bytes search, far cheaper than building a grid.
    """
    return b"#" in block
