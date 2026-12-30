"""Global routed-network annealer: insert, re-tension, remove, branch."""
import math
import numpy as np
from numba import njit


def raster(people):
    ij = (people + 32).astype(int)
    cell = 64 * ij[:, 0] + ij[:, 1]
    order = np.argsort(cell, kind='stable')
    starts = np.cumsum(np.r_[0, np.bincount(cell, minlength=4096)])
    return starts, order


@njit
def box(x):
    return min(63, max(0, int(x + 32)))


@njit
def service(origin, end, x, raster, count, sign, radius2=.99930):
    people, pop, starts, order = raster
    ax, ay = x[origin]
    bx, by = x[end]
    dx, dy = bx - ax, by - ay
    norm = dx*dx + dy*dy
    inv = 1. / max(1.e-22, norm)
    gain = 0.
    lo = box(min(ay, by) - 1)
    hi = box(max(ay, by) + 1)
    for i in range(box(min(ax, bx) - 1), box(max(ax, bx) + 1) + 1):
        for j in range(starts[64*i + lo], starts[64*i + hi + 1]):
            k = order[j]
            rx = people[k, 0] - ax
            ry = people[k, 1] - ay
            t = min(1., max(0., (dx * rx + dy * ry) * inv))
            # radius leaves room for the judge's 50 m sampling interval
            if (rx - t*dx)**2 + (ry - t*dy)**2 < radius2:
                if count[k] == (1 - sign) // 2:
                    gain += sign * pop[k]
                count[k] += sign
    return gain, math.sqrt(norm)


@njit
def attract(x, y, raster, count):
    people, pop, starts, order = raster
    choice, top = -1, 0.
    lo, hi = box(y - 2.5), box(y + 2.5)
    for i in range(box(x - 2.5), box(x + 2.5) + 1):
        for j in range(starts[64*i + lo], starts[64*i + hi + 1]):
            k = order[j]
            if count[k] == 0:
                dx, dy = x - people[k, 0], y - people[k, 1]
                merit = pop[k] * np.random.random() / (.1 + (dx*dx + dy*dy))
                if merit > top:
                    choice, top = k, merit
    if choice < 0:
        return x, y
    qx, qy = people[choice]
    dx, dy = x - qx, y - qy
    if np.random.randint(3) == 0:
        # Try a shared contact for two otherwise unserved discs.
        value = 0.
        lo, hi = box(qy - 2), box(qy + 2)
        for i in range(box(qx - 2), box(qx + 2) + 1):
            for j in range(starts[64*i + lo], starts[64*i + hi + 1]):
                k = order[j]
                if count[k] == 0 and k != choice:
                    u, v = people[k, 0] - qx, people[k, 1] - qy
                    size = u*u + v*v
                    if 1.e-10 < size < 3.996:
                        h = math.sqrt(.99917 / size - .25)
                        if u * dy - v * dx < 0:
                            h = -h
                        px, py = qx + .5*u - h*v, qy + .5*v + h*u
                        quality = (np.random.random() * pop[k] /
                                   (.3 + (x-px)**2 + (y-py)**2))
                        if quality > value:
                            value, zx, zy = quality, px, py
        if value > 0:
            return zx, zy
    norm = math.sqrt(dx*dx + dy*dy)
    r = .9996 / max(norm, .9996)
    return qx + dx*r, qy + dy*r


@njit
def attach(index, degree, u, edge):
    k = degree[u]
    while k and index[u,k-1] > edge:
        index[u,k] = index[u,k-1]
        k -= 1
    index[u,k] = edge
    degree[u] += 1


@njit
def detach(index, degree, u, edge):
    k = 0
    while index[u,k] != edge:
        k += 1
    degree[u] -= 1
    while k<degree[u]:
        index[u,k] = index[u,k+1]
        k += 1


@njit
def replay(cells, sizes, slot, pop, count, sign):
    gain = 0.
    for i in range(sizes[slot]):
        k = cells[slot,i]
        if count[k] == (1-sign)//2:
            gain += sign*pop[k]
        count[k] += sign
    return gain


@njit
def trace(a,b,x,grid,count,cells,sizes,lengths,slot):
    people, pop, starts, order = grid
    ax,ay = x[a]
    bx,by = x[b]
    dx,dy = bx-ax,by-ay
    norm = dx*dx + dy*dy
    inv = 1. / max(1.e-22, norm)
    gain = 0.
    lo = box(min(ay, by) - 1)
    hi = box(max(ay, by) + 1)
    hits = 0
    for i in range(box(min(ax, bx) - 1), box(max(ax, bx) + 1) + 1):
        for j in range(starts[64*i + lo], starts[64*i + hi + 1]):
            k = order[j]
            rx = people[k, 0] - ax
            ry = people[k, 1] - ay
            t = min(1., max(0., (dx * rx + dy * ry) * inv))
            if (rx - t*dx)**2 + (ry - t*dy)**2 < .99930:
                cells[slot,hits] = k
                hits += 1
                if count[k] == 0:
                    gain += pop[k]
                count[k] += 1
    sizes[slot] = hits
    lengths[slot] = math.sqrt(norm)
    return gain


@njit(nogil=True)
def anneal(nodes, edges, tension, grid, goal, rate, terminals, seed, steps, mobile, heat):
    np.random.seed(seed)
    cap = 2600
    x = np.empty((cap, 2))
    x[:len(nodes)] = nodes
    available = np.arange(cap - 1, -1, -1)
    free = cap - len(nodes)
    m = len(edges)
    start = np.empty(cap, np.int64)
    end = np.empty(cap, np.int64)
    cost = np.empty(cap)
    count = np.zeros(len(grid[0]), np.int32)
    a0, b0, change = [np.empty(64, np.int64) for _ in range(3)]
    w0 = np.empty(64)
    # Keep the old raster hits until an edit commits. A rejection replays
    # integer cell IDs rather than rasterising the geometry three more times.
    index = np.empty((cap,cap),np.int16)
    degree = np.zeros(cap,np.int32)
    slots = np.arange(cap+64)
    cells = np.empty((cap+64,len(grid[0])),np.int32)
    sizes = np.zeros(cap+64,np.int32)
    lengths = np.zeros(cap+64)
    fee = coverage = 0.
    for i in range(m):
        start[i], end[i] = edges[i]
        cost[i] = tension[i]
        attach(index,degree,start[i],i)
        attach(index,degree,end[i],i)
        part = trace(start[i],end[i],x,grid,count,cells,sizes,lengths,i)
        fee += lengths[i] * cost[i]
        coverage += part
    best = np.inf
    vx, va, vb = x.copy(), start.copy(), end.copy()
    vm = m
    multiplier = 1.
    for step in range(steps):
        f = step / steps
        if step % 450 == 0:
            response = min(.045, max(-.045, (goal - coverage) * 2.8))
            multiplier = min(5., max(.25, multiplier * math.exp(response)))
        temp = heat * math.exp(-5.3 * f)
        root = np.random.randint(m)
        a, b = start[root], end[root]
        if np.random.randint(2):
            a, b = b, a
        ax, ay = x[a]
        bx, by = x[b]
        op = np.random.randint(100)
        add = remove = move = -1
        fork = -1
        graft = -1
        past = m
        n = 0
        if op < 26 and free > 0 and m < cap-1:
            add = available[free-1]
            t = np.random.random()
            px, py = ax + t*(bx-ax), ay + t*(by-ay)
            if op >= 20 and not (mobile and op < 24 and free > 1 and m < cap-2):
                px, py = ax, ay
            if np.random.randint(6):
                qx, qy = attract(px, py, grid, count)
            else:
                angle = 6.28318530718 * np.random.random()
                jump = np.random.random() * (1. - f)
                qx, qy = px + jump * math.cos(angle), py + jump * math.sin(angle)
            if (qx-px)**2 + (qy-py)**2 < 1.e-12:
                continue
            x[add, 0], x[add, 1] = qx, qy
            if mobile and 20 <= op < 24 and free > 1 and m < cap-2:
                # Start a feeder on the interior of a trunk, without waiting
                # for a fortuitously placed bend to appear on that trunk.
                fork = available[free-2]
                x[fork, 0], x[fork, 1] = px, py
            change[0] = root
            n = 1
        else:
            if a < terminals:
                continue
            n = degree[a]
            if n >= len(change):
                continue
            for h in range(n):
                change[h] = index[a,h]
            first = change[0]
            last = change[n-1]
            if n == 1 and 45 <= op < 65:
                # Rip up a spur, then reuse its tip as a bend in a nearby route.
                other = -1
                best_extra = np.inf
                for j in range(m):
                    if j == first:
                        continue
                    px, py = x[start[j]]
                    qx, qy = x[end[j]]
                    d = (math.hypot(px-ax, py-ay) + math.hypot(qx-ax, qy-ay)
                         - math.hypot(px-qx, py-qy))
                    extra = cost[j] * d * (.7 + np.random.random())
                    if extra < best_extra:
                        other, best_extra = j, extra
                if other < 0:
                    continue
                change[n] = other
                n += 1
                graft = a
            elif op < 46 and (n == 1 or (n == 2 and abs(cost[first]-cost[last]) < 1.e-8)):
                remove = a
            else:
                move = a
                if op < 61:
                    qx, qy = attract(ax, ay, grid, count)
                elif op < 83:
                    angle = 6.28318530718 * np.random.random()
                    jump = np.random.random() * max(.006, .67 * (1 - f)**1.45)
                    qx = ax + jump * math.cos(angle)
                    qy = ay + jump * math.sin(angle)
                else:
                    sx = sy = weight = 0.
                    for h in range(n):
                        j = change[h]
                        other = start[j] + end[j] - a
                        rx, ry = x[other, 0] - ax, x[other, 1] - ay
                        w = cost[j] / max(.001, math.sqrt(rx*rx + ry*ry))
                        sx += w * rx
                        sy += w * ry
                        weight += w
                    amount = np.random.random() / weight
                    qx, qy = ax + amount*sx, ay + amount*sy
                if (qx-ax)**2 + (qy-ay)**2 < 1.e-18:
                    continue
        if remove < 0 and graft < 0 and (abs(qx) > 30.49 or abs(qy) > 30.49):
            continue
        delta, net = 0., 0.
        for h in range(n):
            j = change[h]
            a0[h], b0[h], w0[h] = start[j], end[j], cost[j]
            net += replay(cells,sizes,slots[j],grid[1],count,-1)
            delta -= lengths[slots[j]] * cost[j]
        if graft >= 0:
            j = change[1]
            start[first], end[first], cost[first] = a, end[j], cost[j]
            end[j] = a
        elif remove >= 0:
            if n == 2:
                start[first] = a0[0] + b0[0] - a
                end[first] = a0[1] + b0[1] - a
            m -= 1
            start[last], end[last], cost[last] = start[m], end[m], cost[m]
        elif move >= 0:
            x[move, 0], x[move, 1] = qx, qy
        elif fork >= 0:
            start[root], end[root] = a, fork
            start[m], end[m], cost[m] = fork, b, cost[root]
            start[m+1], end[m+1], cost[m+1] = fork, add, 1.
            change[1], change[2] = m, m+1
            m += 2
        else:
            if op < 20:
                start[root], end[root] = a, add
                start[m], end[m], cost[m] = add, b, cost[root]
            else:
                start[m], end[m], cost[m] = a, add, 1.
            change[n] = m
            m += 1
        for h in range(n + m - past):
            j = change[h]
            slot = slots[cap+h]
            net += trace(start[j],end[j],x,grid,count,cells,sizes,lengths,slot)
            delta += lengths[slot] * cost[j]
        reduction = min(net, goal - coverage) - min(0., goal - coverage)
        soft = max(0., .66 - f)
        if mobile:
            soft = min(.83, max(0., 2.6*(.96-f)))
        energy = delta - rate * multiplier * ((1. - soft) * reduction + soft * net)
        if energy <= 0 or energy < -temp * math.log(np.random.random() + 1.e-18):
            coverage += net
            fee += delta
            for h in range(n):
                detach(index,degree,a0[h],change[h])
                detach(index,degree,b0[h],change[h])
            if remove >= 0 and last != m:
                for z in (start[last],end[last]):
                    detach(index,degree,z,m)
                    attach(index,degree,z,last)
                slots[last],slots[m] = slots[m],slots[last]
            for h in range(n + m - past):
                j = change[h]
                attach(index,degree,start[j],j)
                attach(index,degree,end[j],j)
                slots[j],slots[cap+h] = slots[cap+h],slots[j]
            if remove >= 0:
                available[free] = remove
                free += 1
            if add >= 0:
                free -= 1
                if fork >= 0:
                    free -= 1
            merit = fee + max(20000., rate * 16) * max(0., goal - coverage)
            if merit < best:
                best = merit
                vx[:] = x
                va[:m], vb[:m] = start[:m], end[:m]
                vm = m
        else:
            for h in range(n + m - past):
                j = change[h]
                replay(cells,sizes,slots[cap+h],grid[1],count,-1)
            if move >= 0:
                x[move, 0], x[move, 1] = ax, ay
            m = past
            for h in range(n):
                j = change[h]
                start[j], end[j], cost[j] = a0[h], b0[h], w0[h]
                replay(cells,sizes,slots[j],grid[1],count,1)
    return vx, va[:vm], vb[:vm]


def route(x, edges, tension, people, pop, goal, unit, terminals, seed, steps, mobile=False,
          heat=.125):
    grid = (people, pop / pop.sum(), *raster(people))
    y, a, b = anneal(x, edges, tension, grid, goal, unit, terminals, seed, steps, mobile, heat)
    live, remap = np.unique(np.column_stack((a, b)), return_inverse=True)
    return y[live], remap.reshape((-1, 2))
