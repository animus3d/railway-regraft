"""Move the branches off mandatory terminals and estimate route tensions."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from numba import njit
import networkx as nx


def forces(x, edges, pair):
    n, k = len(x), len(pair)
    pos = np.zeros((n, n), dtype=np.int32)
    a, b = edges.T
    lengths = np.linalg.norm(x[a] - x[b], axis=1)
    graph = coo_matrix((np.maximum(lengths, 1.e-9), (a, b)), shape=(n, n)).tocsr()
    pos[a, b] = pos[b, a] = np.arange(len(edges))
    d, prev = shortest_path(graph, directed=False, method='D', indices=np.arange(k),
                            return_predecessors=True)
    # With shortest paths fixed, stretch is a linear function of link lengths.
    load = np.zeros(len(edges))
    for i in range(k):
        tree = np.zeros(n)
        tree[:i] = pair[i, :i]
        for j in np.argsort(-d[i])[:-1]:
            parent = prev[i, j]
            load[pos[j, parent]] += tree[j]
            tree[parent] += tree[j]
    return load, np.sum(d[:, :k] * pair) / 2


@njit
def center(p, q, r, a, b, c):
    x = (p + q + r) / 3.
    for _ in range(35):
        u = a / max(1.e-8, np.sqrt((x[0]-p[0])**2 + (x[1]-p[1])**2))
        v = b / max(1.e-8, np.sqrt((x[0]-q[0])**2 + (x[1]-q[1])**2))
        w = c / max(1.e-8, np.sqrt((x[0]-r[0])**2 + (x[1]-r[1])**2))
        x = (u * p + v * q + w * r) / (u + v + w)
    return x


def split(x, edges, pair, aim, risk):
    n = len(pair)
    prices, direct = forces(x, edges, pair)
    for _ in range(22):
        g = nx.Graph()
        g.add_edges_from(edges)
        cut = {tuple(sorted(e)) for e in nx.bridges(g)}
        vulnerable = sum(np.linalg.norm(x[a] - x[b]) for a, b in cut)
        span = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1).sum()
        rank, choice = .045, None
        toll = np.clip(120. + 3200. * (direct - aim), 40, 360)
        for u in range(n):
            slots = np.flatnonzero((edges == u).any(axis=1))
            if len(slots) < 2:
                continue
            # Splitting a hub preserves every existing edge's bridge status.
            # The new stem is a bridge only if neither branch can reach the
            # remaining neighbours without the hub.
            components = None
            if len(slots) > 2:
                g.remove_node(u)
                components = {v:k for k, group in enumerate(nx.connected_components(g))
                              for v in group}
                g.add_edges_from(edges[slots])
            for offset, i in enumerate(slots):
                for j in slots[:offset]:
                    a, b = edges[i].sum()-u, edges[j].sum()-u
                    p, q, r = x[u], x[a], x[b]
                    if (q-p) @ (r-p) < -.48 * np.linalg.norm(q-p)*np.linalg.norm(r-p):
                        continue
                    # A shared stem need not carry traffic between its two children.
                    costs = 1 + toll * np.array([abs(prices[i]-prices[j]), prices[i], prices[j]])
                    z = center(p, q, r, *costs)
                    d = np.linalg.norm(x[[u, a, b]] - z, axis=1)
                    if d.min() < .03:
                        continue
                    old = np.linalg.norm(x[[u, a, b]] - p, axis=1)
                    gain = (old - d) @ costs
                    stem = True
                    if components is not None:
                        stem = not any(components[w] in (components[a], components[b])
                                       for w in g[u] if w != a and w != b)
                    exposed = vulnerable + stem * d[0]
                    if tuple(sorted((u, a))) in cut:
                        exposed += d[1] - old[1]
                    if tuple(sorted((u, b))) in cut:
                        exposed += d[2] - old[2]
                    target = risk * (span + d.sum() - old.sum())
                    gain -= 1.65 * (max(0., exposed - target) - max(0., vulnerable - risk*span))
                    if gain > rank:
                        rank, choice = gain, (u, a, b, i, j, z)
        if choice is None:
            break
        u, a, b, i, j, z = choice
        k = len(x)
        updated = np.vstack((edges, [u, k]))
        updated[i], updated[j] = [a, k], [b, k]
        nodes = np.vstack((x, z))
        load, new_direct = forces(nodes, updated, pair)
        if new_direct > aim + .012 and new_direct > direct:
            break
        x, edges, prices, direct = nodes, updated, load, new_direct
    return x, edges, prices, direct


def unfold(x, edges, pair):
    """Expose optional Y splits for a final simultaneous junction optimization."""
    graph = nx.Graph()
    graph.add_edges_from(edges)
    sites = list(x)
    arcs = list(map(tuple, edges.tolist()))
    for u in list(graph):
        if graph.degree(u) < 2 or (u >= len(pair) and graph.degree(u) < 3):
            continue
        rays = []
        for i, link in enumerate(arcs):
            if u not in link:
                continue
            v = sum(link)-u
            direction = sites[v]-sites[u]
            length = np.linalg.norm(direction)
            if length > .01:
                rays.append((i,v,direction/length, length))
        top, best = .0, None
        for k, (i,v,p,a) in enumerate(rays):
            for j,w,q,b in rays[:k]:
                score = (.42 + p @ q) * min(a,b)
                if score > top:
                    top, best = score, (i,v,j,w)
        if best is None:
            continue
        i,v,j,w = best
        z = len(sites)
        arcs[i], arcs[j] = (v,z), (w,z)
        arcs.append((u,z))
        sites.append(x[u])
    x, edges = np.asarray(sites), np.asarray(arcs)
    graph = nx.Graph()
    graph.add_edges_from(edges)
    leaves = [u for u in graph if u >= len(pair) and graph.degree(u) == 1]
    while leaves:
        u = leaves.pop()
        v = next(iter(graph[u]))
        graph.remove_node(u)
        if v >= len(pair) and graph.degree(v) == 1:
            leaves.append(v)
    bridges = {tuple(sorted(e)) for e in nx.bridges(graph)}
    weak = np.array([tuple(sorted(e)) in bridges for e in edges])
    load, _ = forces(x, edges, pair)
    return x, edges, load, weak
