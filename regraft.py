"""Local Steiner subtree exchanges at a routed incumbent."""
import math
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from numba import njit
from routing import raster, service
from junctions import center
from patchwork import tally


@njit
def vulnerability(x, edges, fixed, adj, attr, i=-1, j=-1, a=-1, p=-1,
                  b=-1, c=-1, u=-1, v=-1):
    """Iterative low-link audit excluding bridges ending in feeder-only trees."""
    n = len(x)-1
    degree, seen, low, parent, sub, stack = attr
    degree[:] = 0
    seen[:] = 0
    sub[:] = 0
    sub[:fixed] = 1
    for k in range(len(edges)):
        if k == i or k == j:
            continue
        s, t = edges[k]
        if b >= 0 and (p == s or p == t):
            continue
        adj[s,degree[s]], adj[t,degree[t]] = t,s
        degree[s] += 1
        degree[t] += 1
    for s,t in ((a,n),(u,n),(v,n),(b,c)):
        if s < 0:
            continue
        adj[s,degree[s]], adj[t,degree[t]] = t,s
        degree[s] += 1
        degree[t] += 1
    stack[0] = top = 0
    seen[0] = low[0] = tick = 1
    parent[0] = -1
    exposed = 0.
    while top>=0:
        s = stack[top]
        if degree[s]:
            degree[s] -= 1
            t = adj[s,degree[s]]
            if not seen[t]:
                parent[t] = s
                tick += 1
                low[t] = seen[t] = tick
                top += 1
                stack[top] = t
            elif parent[s]!=t:
                low[s] = min(low[s],seen[t])
        else:
            top -= 1
            t = parent[s]
            if t>=0:
                low[t] = min(low[t],low[s])
                sub[t] += sub[s]
                if low[s]>seen[t] and 0<sub[s]<fixed:
                    exposed += math.hypot(x[s,0]-x[t,0],x[s,1]-x[t,1])
    return exposed if tick==len(x)-int(b>=0) else 1.e8


def bridge_km(x, edges, fixed):
    width = np.bincount(edges.ravel()).max()
    adj = np.empty((len(x),width), np.int32)
    attr = np.empty((6,len(x)), np.int32)
    return vulnerability(x, edges, fixed, adj, attr)


@njit
def screen(x, edges, grid, count, fixed, rate, risk):
    """Move an arm to any nearby corridor, also suppressing its old fork."""
    n = len(x)-1
    m = len(edges)
    degree = np.zeros(n, np.int32)
    adj = np.zeros((n, 3), np.int32)
    dist = np.empty(m)
    for i in range(m):
        u, v = edges[i]
        for a,b in ((u,v), (v,u)):
            if degree[a] < 3:
                adj[a, degree[a]] = b
            degree[a] += 1
        dist[i] = np.hypot(x[u,0]-x[v,0],x[u,1]-x[v,1])
    proposals = []
    table = np.empty((n+1,n+1), np.int32)
    state = np.empty((6,n+1), np.int32)
    total = dist.sum()
    for t in range(2*m):
        i = t//2
        p, a = edges[i,t%2], edges[i,1-t%2]
        if degree[p] < 2 or dist[i]<.06:
            continue
        b = c = -1
        removed = dist[i]
        loss, _ = service(p,a,x,grid,count,-1,.99999)
        if p >= fixed and degree[p] == 3:
            for h in range(3):
                v = adj[p,h]
                if v != a:
                    b,c = c,v
                    part,d = service(v,p,x,grid,count,-1,.99999)
                    loss += part
                    removed += d
            part,d = service(b,c,x,grid,count,1,.99999)
            removed -= d
            loss += part
        ax,ay = x[a]
        for j in range(m):
            u,v = edges[j]
            if u == p or v == p or u == a or v == a:
                continue
            if b >= 0 and ((u==b and v==c) or (u==c and v==b)):
                continue
            dx,dy = x[v,0]-x[u,0], x[v,1]-x[u,1]
            rx,ry = ax-x[u,0], ay-x[u,1]
            h = min(1.,max(0.,(dx*rx+dy*ry)/max(1.e-16,dist[j]**2)))
            if (rx-dx*h)**2+(ry-dy*h)**2 > (removed+1.8)**2:
                continue
            x[n] = center(x[u],x[v],x[a],1.,1.,1.)
            gain, _ = service(u,v,x,grid,count,-1,.99999)
            extra = -dist[j]
            for w in (a,u,v):
                part,d = service(n,w,x,grid,count,1,.99999)
                gain += part
                extra += d
            for w in (a,u,v):
                service(n,w,x,grid,count,-1,.99999)
            service(u,v,x,grid,count,1,.99999)
            change = loss+gain
            delta = extra-removed
            merit = delta - 1.15*rate*change
            if merit < 1. and abs(delta) > .008:
                cut = vulnerability(x, edges, fixed, table, state, i,j,a,p,b,c,u,v)
                merit += 1.25*max(0.,cut-risk*(total+delta))
            else:
                continue
            if merit < 1.:
                proposals.append((merit, delta, change, p, a, b, c, u, v, x[n,0], x[n,1]))
        if b >= 0:
            service(b,c,x,grid,count,-1,.99999)
            service(b,p,x,grid,count,1,.99999)
            service(c,p,x,grid,count,1,.99999)
        service(p,a,x,grid,count,1,.99999)
    return proposals


def regraft(x, edges, fixed, people, pop, pair, rate, detour, risk, limit):
    grid = people, pop/pop.sum(), *raster(people)
    count = tally(x, edges, grid)
    offers = screen(np.vstack((x,np.zeros((1,2)))),edges,grid,count,fixed,rate,risk)
    graph = nx.Graph()
    graph.add_edges_from(edges)
    best = []
    signatures = set()
    for merit,delta,change,p,a,b,c,u,v,px,py in sorted(offers)[:3*limit]:
        if len(best)>=limit:
            break
        if b >= 0 and graph.has_edge(b,c):
            continue
        # A fresh fork has three incident arms. A suppressed old fork
        # contributes the fourth change, linking its two retained arms.
        g = graph.copy()
        g.remove_edge(u,v)
        g.remove_edge(p,a)
        if b >= 0:
            g.remove_node(p)
            g.add_edge(b,c)
        for w in (a,u,v):
            g.add_edge(len(x),w)
        if not nx.is_connected(g):
            continue
        nodes, ix = np.unique(np.asarray(list(g.edges)),return_inverse=True)
        arcs = ix.reshape(-1,2)
        y = np.vstack((x,[px,py]))[nodes]
        i,j = arcs.T
        lengths = np.linalg.norm(y[i]-y[j],axis=1)
        adj = coo_matrix((lengths,(i,j)),shape=(len(y),len(y))).tocsr()
        dist = shortest_path(adj,directed=False,indices=np.arange(fixed))[:,:fixed]
        stretch = (dist*pair).sum()*.5
        if stretch>detour+.033:
            continue
        key = (round(delta,4), round(stretch,5), round(change,6))
        if key in signatures:
            continue
        signatures.add(key)
        value = merit + 370.*max(0.,stretch-detour)
        best.append((value, y, arcs))
    return sorted(best,key=lambda z:z[0])
