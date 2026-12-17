"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.
Each cell keeps its possible values as a bitmask. A work queue carries
every shrink: a cell down to one value removes that value from its row
and column, and each inequality trims the smaller cell below the larger
cell's largest remaining value and the larger cell above the smaller
cell's smallest, so bounds travel through empty cells. Rows and columns
that changed are rescanned for hidden singles (a value with only one
cell left) and naked pairs (two cells holding the same two values,
which then leave the rest of the unit). Search branches on the cell
with the fewest remaining values, ties broken by inequality degree.
"""

import os
import sys

_STRUCT = {}


def _structure(n):
    """Peers, units and unit membership for an n by n grid, cached."""
    got = _STRUCT.get(n)
    if got is not None:
        return got
    m = n * n
    peers = []
    for i in range(m):
        r, c = divmod(i, n)
        row = [r * n + j for j in range(n) if j != c]
        col = [j * n + c for j in range(n) if j != r]
        peers.append(row + col)
    units = []
    for r in range(n):
        units.append(tuple(r * n + j for j in range(n)))
    for c in range(n):
        units.append(tuple(j * n + c for j in range(n)))
    unit_of = [(i // n, n + i % n) for i in range(m)]
    got = (peers, units, unit_of)
    _STRUCT[n] = got
    return got


def solve(n, givens, pairs):
    """Return the solved domains (one singleton bitmask per cell)."""
    peers, units, unit_of = _structure(n)
    m = n * n
    full = (1 << n) - 1
    adj = [[] for _ in range(m)]
    for a, b in pairs:  # a < b
        adj[a].append((b, 1))
        adj[b].append((a, 0))
    degree = [len(x) for x in adj]

    def propagate(d, queue, dirty):
        inq = bytearray(m)
        for i in queue:
            inq[i] = 1
        while True:
            while queue:
                i = queue.pop()
                inq[i] = 0
                di = d[i]
                if not di:
                    return False
                if di & (di - 1) == 0:  # single value: leaves row+column
                    for p in peers[i]:
                        dp = d[p]
                        if dp & di:
                            dp &= ~di
                            if not dp:
                                return False
                            d[p] = dp
                            u, v = unit_of[p]
                            dirty[u] = 1
                            dirty[v] = 1
                            if not inq[p]:
                                inq[p] = 1
                                queue.append(p)
                for j, less in adj[i]:
                    dj = d[j]
                    if less:  # i < j
                        top = dj.bit_length()  # largest value left in j
                        if di.bit_length() >= top:
                            di &= (1 << (top - 1)) - 1
                            if not di:
                                return False
                            d[i] = di
                            u, v = unit_of[i]
                            dirty[u] = 1
                            dirty[v] = 1
                            if not inq[i]:
                                inq[i] = 1
                                queue.append(i)
                        low = (di & -di).bit_length()  # smallest in i
                        if (dj & -dj).bit_length() <= low:
                            dj &= full ^ ((1 << low) - 1)
                            if not dj:
                                return False
                            d[j] = dj
                            u, v = unit_of[j]
                            dirty[u] = 1
                            dirty[v] = 1
                            if not inq[j]:
                                inq[j] = 1
                                queue.append(j)
                    else:  # i > j
                        low = (dj & -dj).bit_length()  # smallest in j
                        if (di & -di).bit_length() <= low:
                            di &= full ^ ((1 << low) - 1)
                            if not di:
                                return False
                            d[i] = di
                            u, v = unit_of[i]
                            dirty[u] = 1
                            dirty[v] = 1
                            if not inq[i]:
                                inq[i] = 1
                                queue.append(i)
                        top = di.bit_length()  # largest value left in i
                        if dj.bit_length() >= top:
                            dj &= (1 << (top - 1)) - 1
                            if not dj:
                                return False
                            d[j] = dj
                            u, v = unit_of[j]
                            dirty[u] = 1
                            dirty[v] = 1
                            if not inq[j]:
                                inq[j] = 1
                                queue.append(j)
            # Rescan changed rows/columns for hidden singles, naked pairs.
            scanned = False
            for u in range(2 * n):
                if not dirty[u]:
                    continue
                dirty[u] = 0
                scanned = True
                unit = units[u]
                once = 0
                twice = 0
                for i in unit:
                    di = d[i]
                    twice |= once & di
                    once |= di
                if once != full:
                    return False
                singles = once & ~twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if d[i] & bit:
                            if d[i] != bit:
                                d[i] = bit
                                a, b = unit_of[i]
                                dirty[a] = 1
                                dirty[b] = 1
                                if not inq[i]:
                                    inq[i] = 1
                                    queue.append(i)
                            break
                    else:
                        return False
                pair_counts = {}
                for i in unit:
                    di = d[i]
                    if di.bit_count() == 2:
                        pair_counts[di] = pair_counts.get(di, 0) + 1
                for mask, cnt in pair_counts.items():
                    if cnt > 2:
                        return False
                    if cnt == 2:
                        for i in unit:
                            di = d[i]
                            if di != mask and di & mask:
                                di &= ~mask
                                if not di:
                                    return False
                                d[i] = di
                                a, b = unit_of[i]
                                dirty[a] = 1
                                dirty[b] = 1
                                if not inq[i]:
                                    inq[i] = 1
                                    queue.append(i)
            if not queue and not scanned:
                return True
            if not queue and not any(dirty):
                return True

    def search(d):
        cell = -1
        best = 99
        best_deg = -1
        for i in range(m):
            c = d[i].bit_count()
            if 1 < c < best or (c == best and degree[i] > best_deg):
                cell = i
                best = c
                best_deg = degree[i]
        if cell < 0:
            return d
        rest = d[cell]
        while rest:
            bit = rest & -rest
            rest ^= bit
            d2 = d[:]
            d2[cell] = bit
            dirty = bytearray(2 * n)
            a, b = unit_of[cell]
            dirty[a] = 1
            dirty[b] = 1
            if propagate(d2, [cell], dirty):
                got = search(d2)
                if got is not None:
                    return got
        return None

    d = [full] * m
    queue = []
    seen = bytearray(m)
    for i, g in enumerate(givens):
        if g:
            d[i] = 1 << (g - 1)
            if not seen[i]:
                seen[i] = 1
                queue.append(i)
    for a, b in pairs:
        for i in (a, b):
            if not seen[i]:
                seen[i] = 1
                queue.append(i)
    if not propagate(d, queue, bytearray(b"\x01" * (2 * n))):
        return None
    return search(d)


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        pairs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            pairs.append((r1 * n + c1, r2 * n + c2))
        d = solve(n, givens, pairs)
        digits = " 12345678"  # singleton bit v-1 has bit_length v
        for r in range(n):
            base = r * n
            out.append(" ".join(digits[d[base + c].bit_length()]
                                 for c in range(n)))
    return ("\n".join(out) + "\n").encode()


def main():
    try:
        names = [x for x in os.listdir("/input") if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        result = run(data)
        with open("/output/" + name[:-3] + ".out", "wb") as fh:
            fh.write(result)
    else:
        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
