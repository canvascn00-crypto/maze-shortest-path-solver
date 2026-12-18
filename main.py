"""Maze shortest path: fastest solver.

Reads every ``*.in`` file (sorted) from ``MAKEFUN_INPUT_DIR``
(default ``/input``).  Each file holds several mazes separated by a
blank line; a maze is rows of ``#`` wall, ``.`` open, ``S`` start and
``E`` end.  For each input ``name.in`` we write ``name.out`` into
``MAKEFUN_OUTPUT_DIR`` (default ``/output``) with one line per maze:
the shortest 4-direction step count from S to E, or ``-1`` when E is
unreachable.

Speed strategy, cheapest first:

* S next to E, or a wall-free maze: the Manhattan distance is exact,
  no search at all (see fastpath.py).
* Otherwise bidirectional BFS expanding the smaller frontier one
  whole level at a time.  The maze bytes are used in place with
  stride ``width + 1`` so the newline at each row end acts as a wall
  for left/right moves; distances live in flat lists indexed by byte
  offset, so the inner loop is plain integer/list/bytes work.
"""

import os

from fastpath import adjacent_or_manhattan, has_wall_between

_WALL = 35  # ord('#')
_NEWLINE = 10  # ord('\n')


def _expand(frontier, dist, other, depth, grid, stride, size):
    """Expand one BFS level; return (next_frontier, best_meeting).

    ``best_meeting`` is the shortest complete S->E length found via a
    neighbour already reached by the other side, or -1 if this level
    met nothing.  Neighbours in the other side's territory are not
    enqueued: any path continuing past them is longer than the
    meeting candidate through them.
    """
    nxt = []
    append = nxt.append
    best = -1
    nd = depth + 1
    for idx in frontier:
        for nb in (idx - 1, idx + 1, idx - stride, idx + stride):
            if nb < 0 or nb >= size or dist[nb] != -1:
                continue
            od = other[nb]
            if od != -1:
                cand = nd + od
                if best == -1 or cand < best:
                    best = cand
                continue
            cell = grid[nb]
            if cell == _WALL or cell == _NEWLINE:
                continue
            dist[nb] = nd
            append(nb)
    return nxt, best


def solve(block):
    """Shortest S->E step count for one maze block (bytes), or -1."""
    nl = block.find(b"\n")
    width = nl if nl != -1 else len(block)
    height = block.count(b"\n") + 1
    if len(block) != height * (width + 1) - 1:
        # Ragged rows: pad short rows with walls so the stride
        # arithmetic below stays valid.
        rows = block.split(b"\n")
        width = max(len(row) for row in rows)
        block = b"\n".join(row.ljust(width, b"#") for row in rows)
        height = len(rows)
    stride = width + 1
    start = block.find(b"S")
    end = block.find(b"E")
    if start == -1 or end == -1:
        return -1
    sr, sc = divmod(start, stride)
    er, ec = divmod(end, stride)
    manhattan = adjacent_or_manhattan(sr, sc, er, ec)
    if manhattan <= 1 or not has_wall_between(block):
        return manhattan
    # Bidirectional BFS.  Invariant: every cell within depth_a of S
    # and within depth_b of E has its final distance recorded.  A
    # path shorter than a recorded meeting would contain a cell
    # reached by both sides, and that meeting would already have
    # been recorded, so once depth_a + depth_b >= best - 1 no
    # shorter path can still be hiding and we may stop.  Expanding
    # the smaller frontier keeps the visited region near-minimal
    # when one side opens into a wide area and the other threads a
    # corridor.
    size = len(block)
    dist_a = [-1] * size
    dist_b = [-1] * size
    dist_a[start] = 0
    dist_b[end] = 0
    frontier_a = [start]
    frontier_b = [end]
    depth_a = 0
    depth_b = 0
    best = -1
    while frontier_a and frontier_b:
        if best != -1 and depth_a + depth_b >= best - 1:
            break
        if len(frontier_a) <= len(frontier_b):
            frontier_a, cand = _expand(
                frontier_a, dist_a, dist_b, depth_a, block, stride, size
            )
            depth_a += 1
        else:
            frontier_b, cand = _expand(
                frontier_b, dist_b, dist_a, depth_b, block, stride, size
            )
            depth_b += 1
        if cand != -1 and (best == -1 or cand < best):
            best = cand
    return best


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        answers = [
            str(solve(block.strip(b"\n")))
            for block in data.split(b"\n\n")
            if block.strip()
        ]
        text = "\n".join(answers)
        if text:
            text += "\n"
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
