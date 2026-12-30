"""Tighten the whole graph through one service disc per covered cell."""
import numpy as np
from numba import njit


@njit
def saddle(x, a, b, tension, centres, first, fixed, passes):
    # Dual projection bounds each edge's force; primal projection enforces
    # the service discs. Terminals stay fixed, all other junctions can move.
    dual = np.zeros((len(a), 2))
    step = np.zeros(len(x))
    old = x.copy()
    grad = np.zeros_like(x)
    for i in range(len(a)):
        step[a[i]] += 1
        step[b[i]] += 1
    for i in range(fixed, len(x)):
        step[i] = .87 / max(1., step[i])
    for _ in range(passes):
        grad[:] = 0.
        for i in range(len(a)):
            u, v = a[i], b[i]
            dx = dual[i, 0] + .54 * (old[u, 0] - old[v, 0])
            dy = dual[i, 1] + .54 * (old[u, 1] - old[v, 1])
            scale = max(1., np.sqrt(dx*dx + dy*dy) / tension[i])
            dx /= scale
            dy /= scale
            dual[i, 0] = dx
            dual[i, 1] = dy
            grad[u, 0] += dx
            grad[u, 1] += dy
            grad[v, 0] -= dx
            grad[v, 1] -= dy
        for i in range(fixed, len(x)):
            px = x[i, 0] - step[i] * grad[i, 0]
            py = x[i, 1] - step[i] * grad[i, 1]
            if i >= first:
                dx = px - centres[i-first, 0]
                dy = py - centres[i-first, 1]
                r = np.sqrt(dx*dx + dy*dy)
                if r > .99998:
                    px = centres[i-first, 0] + .99998 * dx / r
                    py = centres[i-first, 1] + .99998 * dy / r
            old[i, 0] = 2 * px - x[i, 0]
            old[i, 1] = 2 * py - x[i, 1]
            x[i, 0] = px
            x[i, 1] = py
    return x


@njit
def witnesses(x, edges, people, radius):
    best = np.full(len(people), radius*radius)
    edge = np.full(len(people), -1)
    t = np.zeros(len(people))
    for e in range(len(edges)):
        u, v = edges[e]
        sx, sy = x[u]
        dx, dy = x[v, 0] - sx, x[v, 1] - sy
        norm = max(1e-18, dx*dx + dy*dy)
        for i in range(len(people)):
            rx, ry = people[i, 0] - sx, people[i, 1] - sy
            s = min(1., max(0., (dx*rx + dy*ry) / norm))
            d2 = (rx - dx*s)**2 + (ry - dy*s)**2
            if d2 < best[i]:
                t[i], best[i], edge[i] = s, d2, e
    return edge, t


def wire(x, edges, tension, people, radius):
    """Add one movable contact per eligible disc, in order along its nearest arc."""
    edge, t = witnesses(x, edges, people, radius)
    cells = np.flatnonzero(edge >= 0)
    order = cells[np.lexsort((t[cells], edge[cells]))]
    source, dest = edges.T
    previous = source.copy()
    start = np.empty(len(order), dtype=int)
    for j, i in enumerate(order):
        e = edge[i]
        start[j], previous[e] = previous[e], len(x) + j
    e = edge[order]
    extra = x[source[e]] + t[order, None] * (x[dest[e]] - x[source[e]])
    a = np.r_[start, previous]
    b = np.r_[np.arange(len(x), len(x)+len(order)), dest]
    return np.vstack((x, extra)), a, b, np.r_[tension[e], tension], order


def tighten(x, edges, tension, people, fixed, passes=900):
    points, a, b, weight, order = wire(x, edges, tension, people, 1.)
    y = saddle(points, a, b, weight, people[order], len(x), fixed, passes)
    return y, np.column_stack((a, b))
