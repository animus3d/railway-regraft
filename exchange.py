"""Continuous network tightening with a population quota, not a fixed cell set."""
import numpy as np
from numba import njit
from cable import wire


@njit
def select(cost, mass, target, order):
    """Weighted quickselect for the marginal cost of covering one more person."""
    left, right = 0, len(cost)-1
    while left < right:
        mid = (left + right) // 2
        pivot = cost[order[mid]]
        low, high, j = left, right, left
        smaller = equal = 0.
        while j <= high:
            k = order[j]
            if cost[k] < pivot:
                smaller += mass[k]
                order[low], order[j] = k, order[low]
                low += 1
                j += 1
            elif cost[k] > pivot:
                order[high], order[j] = k, order[high]
                high -= 1
            else:
                equal += mass[k]
                j += 1
        if smaller >= target:
            right = low - 1
        elif smaller + equal >= target:
            return pivot
        else:
            target -= smaller + equal
            left = high + 1
    return cost[order[left]]


@njit
def exchange(x, a, b, weight, centres, mass, first, fixed, goal, scale, passes):
    dual = np.zeros((len(a), 2))
    step = np.zeros(len(x))
    old = x.copy()
    best = x.copy()
    grad = np.zeros_like(x)
    distance = np.empty(len(mass))
    cost = np.empty(len(mass))
    order = np.arange(len(mass))
    for i in range(len(a)):
        step[a[i]] += 1
        step[b[i]] += 1
    for i in range(fixed, len(x)):
        step[i] = .87 * scale / max(1., step[i])
    optimum = np.inf
    for iteration in range(passes):
        grad[:] = 0.
        for i in range(len(a)):
            u, v = a[i], b[i]
            dx = dual[i, 0] + .54/scale * (old[u, 0] - old[v, 0])
            dy = dual[i, 1] + .54/scale * (old[u, 1] - old[v, 1])
            norm = max(1., np.sqrt(dx*dx + dy*dy) / weight[i])
            dx /= norm
            dy /= norm
            dual[i, 0] = dx
            dual[i, 1] = dy
            grad[u, 0] += dx
            grad[u, 1] += dy
            grad[v, 0] -= dx
            grad[v, 1] -= dy
        # The primal projection must choose enough discs. The separable
        # correction energy gives a fractional-knapsack ordering for that choice.
        for j in range(len(mass)):
            i = first + j
            rx = x[i, 0] - step[i] * grad[i, 0] - centres[j, 0]
            ry = x[i, 1] - step[i] * grad[i, 1] - centres[j, 1]
            distance[j] = np.sqrt(rx*rx + ry*ry)
            cost[j] = max(0., distance[j] - .99998)**2 / max(mass[j], .1)
        cutoff = select(cost, mass, goal, order)
        for i in range(fixed, len(x)):
            px = x[i, 0] - step[i] * grad[i, 0]
            py = x[i, 1] - step[i] * grad[i, 1]
            if i >= first:
                j = i - first
                r = distance[j]
                if r > .99998 and cost[j] <= cutoff:
                    px = centres[j, 0] + .99998 * (px - centres[j, 0]) / r
                    py = centres[j, 1] + .99998 * (py - centres[j, 1]) / r
            old[i, 0] = 2 * px - x[i, 0]
            old[i, 1] = 2 * py - x[i, 1]
            x[i, 0] = px
            x[i, 1] = py
        if iteration % 5 == 4:
            total = 0.
            for i in range(len(a)):
                dx = x[a[i], 0] - x[b[i], 0]
                dy = x[a[i], 1] - x[b[i], 1]
                total += weight[i]*np.sqrt(dx*dx + dy*dy)
            if total < optimum:
                best[:] = x
                optimum = total
    return best


def refine(x, edges, tension, people, pop, fixed, cover, scale, passes=1000):
    points, a, b, w, order = wire(x, edges, tension, people, 1.65)
    y = exchange(points, a, b, w, people[order], pop[order], len(x),
                 fixed, cover * pop.sum(), scale, passes)
    return np.clip(y, -30.5, 30.5), np.column_stack((a, b))
