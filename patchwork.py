"""Choose coordinated route edits with a global service quota."""
import math
import warnings
import networkx as nx
import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial import cKDTree
from scipy.sparse import csc_matrix, hstack, vstack, eye

from routing import raster, service, box


def chains(edges, fixed):
    g = nx.Graph()
    g.add_edges_from(edges)
    ends = {u for u in g if u < fixed or g.degree(u) != 2}
    done = set()
    for start in sorted(ends):
        for v in g[start]:
            if (start, v) in done:
                continue
            path = [start, v]
            while v not in ends:
                u, v = v, next(w for w in g[v] if w != path[-2])
                path.append(v)
            done.add((path[-1], path[-2]))
            if start >= fixed and g.degree(start) == 1:
                path.reverse()
            yield np.array(path), path[-1] >= fixed and g.degree(path[-1]) == 1


def intersections(people):
    # Useful moves often land exactly where two coverage circles meet.
    a, b = cKDTree(people).query_pairs(1.9999, output_type='ndarray').T
    p = (people[a] + people[b]) * .5
    d = people[a] - people[b]
    h = np.sqrt(.99995 / (d*d).sum(axis=1) - .25)
    offset = d[:,::-1]*np.array([-1,1])*h[:,None]
    return np.vstack((p + offset, p - offset))


@njit
def tally(x, path, grid):
    count = np.zeros(len(grid[0]), np.int32)
    for i in range(len(path)):
        service(path[i,0], path[i,1], x, grid, count, 1, .99999)
    return count


@njit
def propose(x, path, leaf, grid, count, contacts, slopes, price):
    targets, starts, order = contacts
    n = len(x)-2
    best = np.full((3, len(slopes)), -1.e20)
    moves = np.zeros((3, len(slopes), 7))
    for i in range(len(path)-1):
        a = path[i]
        ax, ay = x[a]
        loss = span = 0.
        stop = i
        for j in range(i+1, len(path)):
            b = path[j]
            bx, by = x[b]
            gain, length = service(path[j-1], b, x, grid, count, -1, .99999)
            loss += gain
            span += length
            stop = j
            tail = leaf and j == len(path)-1
            dx, dy = bx-ax, by-ay
            norm = dx*dx + dy*dy
            lo, hi = box(min(ay,by)-2.), box(max(ay,by)+2.)
            for ix in range(box(min(ax,bx)-2.), box(max(ax,bx)+2.)+1):
                first = starts[ix*64+lo]
                last = starts[ix*64+hi+1]
                for z in range(first-1, last):
                    empty = z < first
                    if empty and ix != box(min(ax,bx)-2.):
                        continue
                    if empty:
                        px, py = ax, ay
                    else:
                        px, py = targets[order[z]]
                        if abs(px) > 30.49 or abs(py) > 30.49:
                            continue
                    x[n,0], x[n,1] = px, py
                    for mode in range(3):
                        if mode == 1 and not tail:
                            continue
                        if mode == 2 and (j > i+1 or empty):
                            continue
                        left = a
                        if mode == 2:
                            t = min(1., max(0., ((px-ax)*dx+(py-ay)*dy) / max(norm,1.e-20)))
                            x[n+1,0], x[n+1,1] = ax+t*dx, ay+t*dy
                            left = n+1
                            delta = math.hypot(px-x[left,0], py-x[left,1])
                            weighted = delta
                            if delta < .001 or delta > 2.:
                                continue
                        else:
                            delta = math.hypot(px-ax,py-ay)-span
                            if mode == 0:
                                delta += math.hypot(px-bx,py-by)
                            weighted = price*delta
                            if delta > 2.:
                                continue
                        gain, _ = service(left, n, x, grid, count, 1, .99999)
                        if mode != 1:
                            s, tdist = (a, b) if mode == 2 else (n, b)
                            add, _ = service(s, tdist, x, grid, count, 1, .99999)
                            gain += add
                            service(s, tdist, x, grid, count, -1, .99999)
                        service(left, n, x, grid, count, -1, .99999)
                        net = loss + gain
                        if net <= 1.e-10 and weighted >= -.001:
                            continue
                        for k in range(len(slopes)):
                            merit = slopes[k]*net-weighted
                            if merit > best[mode,k]:
                                best[mode,k] = merit
                                moves[mode,k,0] = i
                                moves[mode,k,1] = j
                                moves[mode,k,2] = px
                                moves[mode,k,3] = py
                                moves[mode,k,4] = x[left,0]
                                moves[mode,k,5] = x[left,1]
                                moves[mode,k,6] = delta
            if span > 8. or j >= i+7:
                break
        for j in range(i+1, stop+1):
            service(path[j-1], path[j], x, grid, count, 1, .99999)
    return moves, best


def alternatives(x, path, leaf, grid, count, contacts, slopes, tension):
    n = len(x)
    empty = np.empty((0,2))
    base = np.column_stack((path[:-1], path[1:]))
    yield empty, base, 0., 0.
    moves, merit = propose(np.vstack((x, np.zeros((2,2)))), path, leaf, grid,
                           count, contacts, slopes, tension)
    for mode, variants in enumerate(moves):
        for i,j,px,py,sx,sy,cost in np.unique(variants[merit[mode]>1.e-5],axis=0):
            i, j = int(i), int(j)
            if mode == 2:
                arc = [[path[i],n+1], [n+1,path[j]], [n+1,n]]
                extra = np.array([[px,py],[sx,sy]])
            elif px == sx and py == sy:
                arc = [] if mode else [[path[i], path[j]]]
                extra = empty
            else:
                arc = [[path[i], n]] if mode else [[path[i], n], [n, path[j]]]
                extra = np.array([[px,py]])
            arcs = np.vstack((base[:i], np.array(arc,dtype=int).reshape(-1,2), base[j:]))
            yield extra, arcs, cost, 0. if mode == 2 else cost


def assemble(x, edges, fixed, people, pop, contacts, rate, load, weak, toll, fine,
             target, direct_gap, cut_gap, risk):
    grid = (people, pop/pop.sum(), *raster(people))
    count = tally(x, edges, grid)
    lookup = {tuple(sorted(e)):i for i,e in enumerate(edges)}
    groups, options, derivatives = [], [], []
    rows, cols = [], []
    slopes = rate*np.geomspace(.2, 8., 18)
    for group, (path, leaf) in enumerate(chains(edges, fixed)):
        e = lookup[tuple(sorted(path[:2]))]
        tension = 1. + load[e]*toll + weak[e]*fine
        for extra, arcs, cost, change in alternatives(x, path, leaf, grid, count,
                                                     contacts, slopes, tension):
            cells = np.flatnonzero(tally(np.vstack((x,extra)),arcs,grid))
            rows.extend(cells)
            cols.extend([len(groups)]*len(cells))
            groups.append(group)
            options.append((extra, arcs))
            derivatives.append((cost, load[e]*change, weak[e]*change - risk*cost))
    n, m = len(x), len(groups)
    layout = csc_matrix((np.ones(m), (groups, np.arange(m))))
    incidence = csc_matrix((np.ones(len(rows)), (rows,cols)), shape=(len(pop),m))
    # Cells common to every option of one chain need no decision variable.
    possible = incidence.getnnz(axis=1) > 0
    certain = np.zeros(len(pop), dtype=bool)
    for start, end in zip(np.r_[0, np.flatnonzero(np.diff(groups))+1],
                          np.r_[np.flatnonzero(np.diff(groups))+1, m]):
        certain |= np.array(incidence[:,start:end].sum(axis=1)).ravel() == end-start
    valid = possible & ~certain
    num = valid.sum()
    if not num:
        return x, edges
    mass = grid[1]
    quota = min(target, mass[count>0].sum()) - mass[certain].sum()
    cost, stretch, exposure = np.array(derivatives).T
    # With the current shortest paths fixed, their linear cost is a safe
    # upper bound. All bridges are unchanged except for changes in length.
    a = vstack([layout, stretch, exposure, np.zeros(m)])
    b = vstack([csc_matrix((layout.shape[0]+2, num)), mass[valid]*1.e5])
    matrix = vstack([hstack([a,b]), hstack([incidence[valid],-eye(num)])])
    lower = np.r_[np.ones(layout.shape[0]), -np.inf, -np.inf, quota*1.e5, np.zeros(num)]
    upper = np.r_[np.ones(layout.shape[0]), max(0.,direct_gap), max(0.,cut_gap), np.inf,
                  np.full(num, np.inf)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        sol = milp(np.r_[cost,np.zeros(num)], integrality=np.r_[np.ones(m),np.zeros(num)],
                   bounds=Bounds(0.,1.), constraints=LinearConstraint(matrix,lower,upper),
                   options={'threads':1, 'node_limit':24, 'mip_rel_gap':.002})
    if sol.x is None or sol.fun > -.001:
        return x, edges
    nodes, arcs = [x], []
    cursor = n
    for k in np.flatnonzero(sol.x[:m]>.5):
        extra, links = options[k]
        nodes.append(extra)
        arcs.append(np.where(links < n, links, links + cursor - n))
        cursor += len(extra)
    live, remap = np.unique(np.vstack(arcs), return_inverse=True)
    return np.vstack(nodes)[live], remap.reshape(-1,2)
