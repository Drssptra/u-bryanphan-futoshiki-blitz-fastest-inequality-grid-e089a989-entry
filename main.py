import os
import sys
sys.setrecursionlimit(10000)

_cache = {}


def layout(n):
    got = _cache.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + j for j in range(n) if j != c]
            ps += [i * n + c for i in range(n) if i != r]
            peers.append(tuple(ps))
    units = []
    for r in range(n):
        units.append(tuple(r * n + j for j in range(n)))
    for c in range(n):
        units.append(tuple(i * n + c for i in range(n)))
    got = (tuple(peers), tuple(units))
    _cache[n] = got
    return got


def solve(n, grid, cons):
    peers, units = layout(n)
    m = n * n
    full = (1 << n) - 1
    up = [[] for _ in range(m)]    # up[a]: cells that must be > a
    down = [[] for _ in range(m)]  # down[b]: cells that must be < b
    for a, b in cons:
        up[a].append(b)
        down[b].append(a)
    up = [tuple(x) for x in up]
    down = [tuple(x) for x in down]
    degree = [len(up[i]) + len(down[i]) for i in range(m)]

    # Longest inequality chains give static bounds: a cell with a chain of
    # L cells below it is at least L+1, with U cells above at most n-U.
    lo = [-1] * m
    hi = [-1] * m

    def chain(i, adj, memo):
        v = memo[i]
        if v < 0:
            best = 0
            for j in adj[i]:
                t = chain(j, adj, memo) + 1
                if t > best:
                    best = t
            memo[i] = v = best
        return v

    dom = [full] * m
    for i in range(m):
        a = chain(i, down, lo)
        b = chain(i, up, hi)
        if a or b:
            dom[i] = full & (((1 << (n - b)) - 1) ^ ((1 << a) - 1))
        v = grid[i]
        if v:
            dom[i] &= 1 << (v - 1)

    def propagate(dom, queue):
        while True:
            while queue:
                i = queue.pop()
                d = dom[i]
                if not d:
                    return False
                if d & (d - 1) == 0:
                    nd = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd
                            if not pd:
                                return False
                            dom[p] = pd
                            queue.append(p)
                # Inequality bounds through empty cells: cells above i
                # exceed min(i); cells below i stay under max(i).
                if up[i]:
                    keep = ~(((d & -d) << 1) - 1)
                    for p in up[i]:
                        pd = dom[p]
                        npd = pd & keep
                        if npd != pd:
                            if not npd:
                                return False
                            dom[p] = npd
                            queue.append(p)
                if down[i]:
                    keep = (1 << (d.bit_length() - 1)) - 1
                    for p in down[i]:
                        pd = dom[p]
                        npd = pd & keep
                        if npd != pd:
                            if not npd:
                                return False
                            dom[p] = npd
                            queue.append(p)
            # Hidden singles: a value that fits in only one cell of a row
            # or column belongs there. Bitwise once/twice scan per unit.
            changed = False
            for unit in units:
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:
                    return False
                hs = once & ~twice
                while hs:
                    bit = hs & -hs
                    hs ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                queue.append(i)
                                changed = True
                            break
            if not changed:
                return True

    def search(dom):
        # Branch on the most constrained cell (fewest values, then the
        # most inequality neighbours).
        best = -1
        best_key = 9999
        for i in range(m):
            c = dom[i].bit_count()
            if c > 1:
                key = c * 32 - degree[i]
                if key < best_key:
                    best_key = key
                    best = i
                    if c == 2 and degree[i] >= 3:
                        break
        if best < 0:
            return dom
        d = dom[best]
        # Least-constraining value first: the value fewest peers still hold.
        vals = []
        while d:
            bit = d & -d
            d ^= bit
            score = 0
            for p in peers[best]:
                if dom[p] & bit:
                    score += 1
            vals.append((score, bit))
        vals.sort()
        for _, bit in vals:
            nd = dom[:]
            nd[best] = bit
            if propagate(nd, [best]):
                got = search(nd)
                if got is not None:
                    return got
        return None

    # Only singletons and inequality endpoints can prune anything at first.
    seed = [i for i in range(m)
            if dom[i] & (dom[i] - 1) == 0 or up[i] or down[i]]
    if not propagate(dom, seed):
        return dom
    got = search(dom)
    return got if got is not None else dom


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
        grid = nums[pos:pos + m]
        pos += m
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        dom = solve(n, grid, cons)
        for r in range(n):
            base = r * n
            out.append(" ".join(str(dom[base + c].bit_length())
                                 for c in range(n)))
    return ("\n".join(out) + "\n").encode()


def main():
    if os.path.isdir("/input"):
        names = [x for x in os.listdir("/input") if x.endswith(".in")]
        if names:
            name = sorted(names)[0]
            with open(os.path.join("/input", name), "rb") as f:
                data = f.read()
            result = run(data)
            os.makedirs("/output", exist_ok=True)
            with open(os.path.join("/output", name[:-3] + ".out"), "wb") as f:
                f.write(result)
            return
    sys.stdout.buffer.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
