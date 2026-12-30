"""Search for a short, low-stretch network on the mandatory stops."""
import math
import numpy as np
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist


def instance(points, demand, prices):
    n = len(points)
    dist = cdist(points, points)
    radius = np.linalg.norm(points, axis=1)
    weight = 1 - .36 * np.clip((radius - 8) / 18, 0, 1)
    weight *= 1 - .24 * np.arange(n) / n
    pair = np.outer(weight, weight)
    np.fill_diagonal(pair, 0)
    pair *= 2 / pair.sum()
    pair = np.divide(pair, dist, out=np.zeros_like(pair), where=dist > 0)

    edges = set()
    tree = minimum_spanning_tree(dist).tocoo()
    tree = [tuple(sorted((int(a), int(b)))) for a, b in zip(tree.row, tree.col)]
    edges.update(tree)
    for a, row in enumerate(dist):
        for b in np.argsort(row)[1:10]:
            edges.add(tuple(sorted((a, int(b)))))
    edges = sorted(edges)
    mst = np.array([edges.index(e) for e in tree], dtype=np.int64)
    u, v = np.array(edges, dtype=np.int64).T.copy()
    length = dist[u, v]
    groups = []
    for a, b in edges:
        d = points[b] - points[a]
        rel = demand - points[a]
        proj = np.clip((rel @ d) / (d @ d), 0, 1)
        rad = np.linalg.norm(rel - proj[:, None] * d, axis=1)
        # Straight service plus a taper representing easy, inexpensive bends.
        groups.append(np.flatnonzero(rad < 1.23))
    offsets = np.cumsum([0] + list(map(len, groups)))
    return pair, u, v, length, np.concatenate(groups), offsets, prices, mst


@njit
def savings(points):
    """Potential common-stem saving before a fork is actually split."""
    n = len(points)
    discount = np.zeros((n, n, n))
    for u in range(n):
        for v in range(n):
            ax, ay = points[v] - points[u]
            a = math.sqrt(ax*ax + ay*ay)
            for w in range(v):
                bx, by = points[w] - points[u]
                b = math.sqrt(bx*bx + by*by)
                dot = ax*bx + ay*by
                if dot <= -.5*a*b:
                    continue
                c = math.hypot(ax-bx, ay-by)
                if a*a-dot < -.5*a*c or b*b-dot < -.5*b*c:
                    continue
                total = math.sqrt(.5*(a*a+b*b+c*c) + math.sqrt(3.)*abs(ax*by-ay*bx))
                discount[u,v,w] = discount[u,w,v] = min(.28*min(a,b), a+b-total)
    return discount


@njit
def audit(edge, size, u, v, d, order, back, parent, stack, adj, degree, discount, flex):
    """Iterative bridge scan. Return a negative result for a disconnection."""
    n = len(order)
    degree[:] = 0
    for k in range(size):
        e = edge[k]
        a, b = u[e], v[e]
        adj[a, degree[a]] = b
        adj[b, degree[b]] = a
        degree[a] += 1
        degree[b] += 1
    rebate = 0.
    if flex > 0.:
        for i in range(n):
            best = 0.
            for j in range(degree[i]):
                for k in range(j):
                    best = max(best, discount[i, adj[i, j], adj[i, k]])
            rebate += best * (flex if degree[i] == 2 else 1.)
    order[:] = 0
    visit = 1
    order[0] = back[0] = 1
    parent[0] = -1
    top = 0
    stack[0] = 0
    loss = 0.
    while top >= 0:
        a = stack[top]
        if degree[a] == 0:
            top -= 1
            b = parent[a]
            if b >= 0:
                if back[a] > order[b]:
                    loss += d[a, b]
                back[b] = min(back[b], back[a])
            continue
        degree[a] -= 1
        b = adj[a, degree[a]]
        if order[b] == 0:
            parent[b] = a
            visit += 1
            order[b] = back[b] = visit
            top += 1
            stack[top] = b
        elif b != parent[a]:
            back[a] = min(back[a], order[b])
    return (loss if visit == n else -1.), rebate


@njit
def paths(src, result, pair, adj, degree):
    """Contract outer stops and recover shorter paths on expansion."""
    n = len(src)
    result[:, :] = src
    for k in range(n-1, 0, -1):
        width = 0
        for a in range(k):
            if result[k, a] < 1e6:
                adj[k, width] = a
                width += 1
        degree[k] = width
        for i in range(width):
            a = adj[k, i]
            for j in range(i):
                b = adj[k, j]
                via = result[k, a] + result[k, b]
                if via < result[a, b]:
                    result[a, b] = result[b, a] = via
    stretch = 0.
    for k in range(1, n):
        for j in range(degree[k]):
            a = adj[k, j]
            via = result[k, a]
            for i in range(k):
                result[k, i] = min(result[k, i], via + result[a, i])
        for i in range(k):
            result[i, k] = result[k, i]
            stretch += result[k, i] * pair[k, i]
    return stretch


@njit
def insert(old, result, a, b, cost, pair):
    """An improved path uses the new link in one direction exactly once."""
    stretch = 0.
    for i in range(len(old)):
        x, y = old[i, a] + cost, old[i, b] + cost
        for j in range(i):
            value = min(old[i, j], x + old[b, j], y + old[a, j])
            result[i, j] = result[j, i] = value
            stretch += value * pair[i, j]
    return stretch


@njit
def erase(old, result, removed, pending, seq, size, u, v, length, sides, crossing):
    """Repair only the rectangle of source-destination pairs that used this link."""
    a, b = u[removed], v[removed]
    cost = length[removed] - 1.e-8
    left, right, labels = sides
    nl = nr = 0
    for i in range(len(old)):
        delta = old[i, b] - old[i, a]
        labels[i] = 0
        if delta >= cost:
            labels[i] = 1
            left[nl] = i
            nl += 1
        elif delta <= -cost:
            labels[i] = -1
            right[nr] = i
            nr += 1
    result[:, :] = old
    if nl == 0 or nr == 0:
        return
    # Any replacement path must cross the boundary of the left set. Its
    # prefix (both ends left) and suffix (neither left) can never need a-b.
    nc = 0
    for k in range(size + int(pending >= 0)):
        e = seq[k] if k < size else pending
        s, t = u[e], v[e]
        if (labels[s] == 1) == (labels[t] == 1):
            continue
        if labels[t] == 1:
            s, t = t, s
        crossing[nc, 0] = s
        crossing[nc, 1] = t
        crossing[nc, 2] = e
        nc += 1
    for i in range(nl):
        s = left[i]
        for j in range(nr):
            t = right[j]
            best = 1.e6
            for k in range(nc):
                p, q, e = crossing[k]
                best = min(best, old[s, p] + length[e] + old[q, t])
            result[s, t] = result[t, s] = best


@njit
def update(old, result, scratch, adds, drops, count, seq, size, u, v, length, pair,
           sides, crossing):
    # Add before deleting: even intermediate graphs stay connected. Neither
    # scratch buffer aliases the incumbent, so rejected edits cost no rollback.
    src = old
    parity = (int(adds[0] >= 0) + int(drops[0] >= 0)) % 2
    for i in range(count):
        e = adds[i]
        if e >= 0:
            dst = scratch if parity == 0 else result
            insert(src, dst, u[e], v[e], length[e], pair)
            src = dst
            parity = 1 - parity
    for i in range(count):
        e = drops[i]
        if e >= 0:
            dst = scratch if parity == 0 else result
            pending = drops[1] if i == 0 and count == 2 else -1
            erase(src, dst, e, pending, seq, size, u, v, length, sides, crossing)
            src = dst
            parity = 1 - parity
    total = 0.
    for i in range(len(pair)):
        for j in range(i):
            total += result[i, j]*pair[i, j]
    return total


@njit
def toggle(e, sign, u, v, length, cells, offsets, value, hits, d):
    a, b = u[e], v[e]
    d[a, b] = d[b, a] = length[e] if sign > 0 else 1e6
    gain = 0.
    for i in range(offsets[e], offsets[e + 1]):
        c = cells[i]
        if hits[c] == (1 - sign) // 2:
            gain += sign * value[c]
        hits[c] += sign
    return gain


@njit(nogil=True)
def solve(pair, u, v, length, cells, offsets, value, mst, target, risk, seed, steps,
          discount, factor):
    np.random.seed(seed)
    n, m = len(pair), len(u)
    d = np.full((n, n), 1e6)
    for i in range(n):
        d[i, i] = 0.
    old = np.zeros_like(d)
    result = np.zeros_like(d)
    scratch = np.zeros_like(d)
    sides = np.empty((3, n), np.int32)
    crossing = np.empty((m, 3), np.int32)
    hits = np.zeros(len(value), dtype=np.int32)
    order = np.empty(n, np.int32)
    back, parent, stack, degree = [np.empty_like(order) for _ in range(4)]
    adj = np.empty((n, n), dtype=np.int32)
    index = np.full((n, n), -1, dtype=np.int32)
    near = np.empty((n, n), dtype=np.int32)
    width = np.zeros(n, dtype=np.int32)
    for e in range(m):
        for a, b in ((u[e], v[e]), (v[e], u[e])):
            index[a, b] = e
            near[a, width[a]] = e
            width[a] += 1
    seq = np.empty(m, dtype=np.int32)
    active = np.zeros(m, dtype=np.int32)
    size = n - 1
    total, reward = 0., 0.
    for i in range(size):
        e = mst[i]
        seq[i] = e
        active[e] = 1
        total += length[e]
        reward += toggle(e, 1, u, v, length, cells, offsets, value, hits, d)
    best = seq.copy()
    best_size = size
    score = optimum = 1e20
    drops = np.full(2, -1, np.int32)
    adds = np.full(2, -1, np.int32)
    for step in range(steps):
        temp = 2.45 * math.exp(-5.35 * step / steps)
        op = np.random.randint(100)
        count = 1
        i = np.random.randint(size)
        e = seq[i]
        a, b = u[e], v[e]
        if np.random.randint(2):
            a, b = b, a
        add = np.random.randint(m)
        if op < 11:
            e = -1
            i = size
        elif op < 24:
            if size == n - 1:
                continue
            add = -1
        elif op < 58:
            add = near[a, np.random.randint(width[a])]
        elif op < 83:
            j = np.random.randint(size)
            if i == j:
                continue
            f = seq[j]
            x, y = u[f], v[f]
            if a == x or a == y or b == x or b == y:
                continue
            add, other = index[a, x], index[b, y]
            if add < 0 or other < 0 or active[other]:
                continue
            count = 2
            drops[1], adds[1] = f, other
        if add >= 0 and active[add]:
            continue
        drops[0], adds[0] = e, add
        new_size = size + int(e < 0) - int(add < 0)
        seq[i] = add if add >= 0 else seq[size - 1]
        if count == 2:
            seq[j] = other
        span, gain = total, reward
        for k in range(count):
            f, g = drops[k], adds[k]
            if f >= 0:
                span -= length[f]
                gain += toggle(f, -1, u, v, length, cells, offsets, value, hits, d)
            if g >= 0:
                span += length[g]
                gain += toggle(g, 1, u, v, length, cells, offsets, value, hits, d)
        cut, credit = audit(seq, new_size, u, v, d, order, back, parent, stack,
                            adj, degree, discount, min(.82, 2.4*risk) if factor > 0 else 0.)
        threshold = score - temp * math.log(1e-18 + np.random.random())
        trial = span - gain - factor*credit + 1.22 * max(0., cut - risk * span)
        if cut >= 0 and trial < threshold:
            if score >= 1e19:
                detour = paths(d, result, pair, adj, degree)
            elif e < 0:
                detour = insert(old, result, u[add], v[add], length[add], pair)
            else:
                detour = update(old, result, scratch, adds, drops, count, seq, new_size,
                                u, v, length, pair, sides, crossing)
            trial += 620 * max(0., detour - target)
            if trial < threshold:
                for k in range(count):
                    f, g = drops[k], adds[k]
                    if f >= 0:
                        active[f] = 0
                    if g >= 0:
                        active[g] = 1
                score, size, total, reward = trial, new_size, span, gain
                old, result = result, old
                if score < optimum:
                    optimum, best_size = score, size
                    best[:size] = seq[:size]
                continue
        for k in range(count):
            f, g = drops[k], adds[k]
            if g >= 0:
                toggle(g, -1, u, v, length, cells, offsets, value, hits, d)
            if f >= 0:
                toggle(f, 1, u, v, length, cells, offsets, value, hits, d)
        seq[i] = e
        if count == 2:
            seq[j] = drops[1]
    return best[:best_size], optimum
