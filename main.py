import os
import sys

# The checker runs `python3 -P -s`, and -P keeps this script's own
# directory off sys.path, so add it explicitly before importing the
# sibling fastpath module.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastpath import adjacent_or_manhattan, has_wall_between

# Byte translation tables.
# _OPEN01: '.' 'S' 'E' -> '1', everything else (walls, newlines) -> '0',
# so a whole maze block becomes a binary string for int(..., 2).
_OPEN01 = bytes(49 if c in b".SE" else 48 for c in range(256))
# _WALL: '#' and '\n' -> 1 (blocked), everything else -> 0.
_WALL = bytes(1 if c in b"#\n" else 0 for c in range(256))
# _INV: '0' -> 1 (blocked), '1' -> 0 (open); used when converting a
# bitset back to a cell grid.
_INV = bytes(1 if c == 48 else 0 for c in range(256))
_TABLE = None


def _cell_uni(block, W, s, e):
    """Plain level-by-level BFS on a list grid padded with wall rows.

    The newline at the end of each row is a wall cell, so left/right
    moves can never wrap to another row; the padded rows guard the
    top and bottom edges.
    """
    g = [1] * W
    g += list(block.translate(_WALL))
    g += [1] * W
    s += W
    e += W
    g[s] = 1
    q = [s]
    d = 0
    while q:
        d += 1
        nq = []
        ap = nq.append
        for p in q:
            nb = p - 1
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
            nb = p + 1
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
            nb = p - W
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
            nb = p + W
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
        q = nq
    return -1


def _cell_bidir(block, W, s, e):
    """Bidirectional BFS on a list grid; expands the smaller frontier.

    Marks: 0 open, 1 wall, 2 reached from S, 3 reached from E.
    """
    g = [1] * W
    g += list(block.translate(_WALL))
    g += [1] * W
    s += W
    e += W
    g[s] = 2
    g[e] = 3
    qa = [s]
    qb = [e]
    da = db = 0
    while qa and qb:
        if len(qa) <= len(qb):
            da += 1
            lim = da + db
            nq = []
            ap = nq.append
            for p in qa:
                nb = p - 1
                m = g[nb]
                if m == 0:
                    g[nb] = 2
                    ap(nb)
                elif m == 3:
                    return lim
                nb = p + 1
                m = g[nb]
                if m == 0:
                    g[nb] = 2
                    ap(nb)
                elif m == 3:
                    return lim
                nb = p - W
                m = g[nb]
                if m == 0:
                    g[nb] = 2
                    ap(nb)
                elif m == 3:
                    return lim
                nb = p + W
                m = g[nb]
                if m == 0:
                    g[nb] = 2
                    ap(nb)
                elif m == 3:
                    return lim
            qa = nq
        else:
            db += 1
            lim = da + db
            nq = []
            ap = nq.append
            for p in qb:
                nb = p - 1
                m = g[nb]
                if m == 0:
                    g[nb] = 3
                    ap(nb)
                elif m == 2:
                    return lim
                nb = p + 1
                m = g[nb]
                if m == 0:
                    g[nb] = 3
                    ap(nb)
                elif m == 2:
                    return lim
                nb = p - W
                m = g[nb]
                if m == 0:
                    g[nb] = 3
                    ap(nb)
                elif m == 2:
                    return lim
                nb = p + W
                m = g[nb]
                if m == 0:
                    g[nb] = 3
                    ap(nb)
                elif m == 2:
                    return lim
            qb = nq
    return -1


def _continue_uni(unseen_or_vb, fa, n, W, e, d):
    """Continue a unidirectional cell BFS from a bitset frontier.

    unseen_or_vb holds every cell the S-side search may still enter
    (unvisited cells plus the E-side region, which is re-entered);
    fa is the current S frontier at distance d.
    """
    global _TABLE
    if _TABLE is None:
        _TABLE = [bytes(48 + ((i >> k) & 1) for k in range(7, -1, -1))
                  for i in range(256)]
    b = unseen_or_vb.to_bytes((n + 7) // 8, "big")
    bits = b"".join(map(_TABLE.__getitem__, b))
    pad = len(bits) - n
    g = [1] * W
    g += list(bits[pad:].translate(_INV))
    g += [1] * W
    q = []
    append = q.append
    base = n + W
    ff = fa
    while ff:
        lsb = ff & -ff
        append(base - lsb.bit_length())
        ff ^= lsb
    e += W
    while q:
        d += 1
        nq = []
        ap = nq.append
        for p in q:
            nb = p - 1
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
            nb = p + 1
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
            nb = p - W
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
            nb = p + W
            if not g[nb]:
                if nb == e:
                    return d
                g[nb] = 1
                ap(nb)
        q = nq
    return -1


def _bit_bidir(block, W, s, e, f):
    """Bidirectional BFS with the whole grid as Python-int bitsets.

    One bit per byte of the block (stride W = C+1; the newline column
    is a wall bit, so horizontal shifts never wrap). Expanding a
    frontier is a few big-int shifts/ors in C, which is fast when the
    frontier is wide but wasteful when the path is long and narrow,
    so checkpoints hand narrow/long searches over to cell BFS.
    """
    n = len(block)
    openbits = int(block.translate(_OPEN01), 2)
    fa = 1 << (n - 1 - s)
    fb = 1 << (n - 1 - e)
    va = fa
    vb = fb
    unseen = openbits ^ fa ^ fb
    da = db = 0
    limit = 1200 * f
    while fa and fb:
        da += 1
        exp = (fa << 1) | (fa >> 1) | (fa << W) | (fa >> W)
        if exp & vb:
            return da + db
        fa = exp & unseen
        unseen ^= fa
        va |= fa
        if not fa:
            break
        db += 1
        exp = (fb << 1) | (fb >> 1) | (fb << W) | (fb >> W)
        if exp & va:
            return da + db
        fb = exp & unseen
        unseen ^= fb
        vb |= fb
        if da == 32 or da == 128 or (da >= 192 and not da & 63):
            pc = fa.bit_count() + fb.bit_count()
            if da == 32:
                if pc <= 24 and (openbits ^ unseen).bit_count() <= 700:
                    return _cell_uni(block, W, s, e)
            elif da == 128:
                if pc <= 48 and (openbits ^ unseen).bit_count() <= 6000:
                    return _cell_uni(block, W, s, e)
            elif da + db > limit and pc < 250:
                return _continue_uni(unseen | vb, fa, n, W, e, da)
    return -1


def solve(block):
    """Shortest S->E path length in one maze block, or -1."""
    C = block.find(b"\n")
    if C < 0:
        C = len(block)
    W = C + 1
    s = block.find(b"S")
    e = block.find(b"E")
    sr, sc = divmod(s, W)
    er, ec = divmod(e, W)
    m = adjacent_or_manhattan(sr, sc, er, ec)
    if m == 1:
        # S next to E: the direct step is always a shortest path, so
        # skip the wall scan and every search strategy entirely.
        return 1
    if not has_wall_between(block):
        return m
    n = len(block)
    rows = (n + 1) // W
    if n > 32768:
        # Estimate the open-cell fraction from four samples; it only
        # steers the choice of strategy.
        step = n // 4
        ws = sum(block[i:i + 4096].count(b"#")
                 for i in range(0, n, step))
        f = 1 - ws / 16384
    else:
        f = 1 - block.count(b"#") / (rows * C)
    # Bitset expansion costs ~per level regardless of frontier width;
    # cell BFS costs ~per explored cell. When the Manhattan distance
    # (a lower bound on the path) is large relative to the open
    # fraction, the path is likely long/narrow and cell BFS wins.
    if m > 1400 * f:
        if 0.515 < f < 0.72:
            return _cell_bidir(block, W, s, e)
        return _cell_uni(block, W, s, e)
    return _bit_bidir(block, W, s, e, f)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for fn in sorted(os.listdir(in_dir)):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    if b"\r" in data:
        data = data.replace(b"\r\n", b"\n")
    answers = [str(solve(block)) for block in data.strip(b"\n").split(b"\n\n")
               if block]
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main()
