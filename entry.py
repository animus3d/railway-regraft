"""Design a railway from a demand raster and mandatory terminals only."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from skeleton import instance, solve, savings
from junctions import split, forces, unfold
from routing import route
from cable import tighten
from backbone import backbone
from exchange import refine
from rebuild import rebuild
from regraft import bridge_km


def estimate(pop, people, peaks):
    y, counts = np.unique(people[:, 1], return_counts=True)
    row = np.sort(people[people[:, 1] == y[counts.argmax()], 0])
    dx = np.median(np.diff(row)) if len(row) > 1 else .75
    dy = np.median(np.diff(y)) if len(y) > 1 else .93
    area = np.clip(dx * dy, .29, .9)
    millions, weights = pop.sum() / 1e6, pop / pop.sum()
    dense = weights[pop > 4000 * area].sum()
    centre = np.linalg.norm(weights @ people)
    inner = weights[np.linalg.norm(people, axis=1) < 10].sum()
    fringe = np.mean(np.linalg.norm(peaks, axis=1) > 20)
    # Large, centrally concentrated markets tend to have more complete rail service.
    cover = (.555 + .64 * (dense - .5) + .302 * (inner - .45)
             + .016 * (millions - 3) - .014 * max(0, centre - 3)
             - .65 * max(0, .5 - dense) - .22 * max(0, dense - .655))
    occupied = np.clip(len(pop)*area/3600, 0, 1)
    edge = np.clip((centre - 6.)/6.5, 0, 1)
    # A displaced population centre and a long suburban tail both reduce
    # the plausible reach of a radial system centred at the main station.
    saturation = max(.730, .835 - .245*fringe - .225*(1 - occupied))
    cover = np.clip(min(cover, saturation) - .164*edge, .52 - .083*edge, .82)
    small = np.clip((4.3 - millions) / 1.6, 0, 1)
    medium = np.clip((10 - millions) / 3, 0, 1) * (1 - small)
    risk = (.026 + small * (.28 + .94 * (.64 - dense))
            + .69 * medium * max(0, fringe - .17)
            + medium * 1.1 * max(0., .63-dense)
            + (.002 - .016 * np.clip((.28 - fringe) / .16, 0, 1)) * (1 - medium - small))
    risk = np.clip(max(risk, .55*edge), .01, .428+.042*edge)
    detour = 1.367 + .335 * risk + .026 * small + .011 * medium + .105*edge
    # Where a few large stops represent much of the entire population,
    # prioritise a high-frequency, strongly connected trunk over spurs.
    share = weights[cKDTree(people).query(peaks)[1]].sum()
    # A compact market with very few outlying terminals can have a fully
    # meshed core even when demand is diffuse across the individual stops.
    core = max(0., 1. - 10.*fringe)
    concentration = min(1., (share/.08)**6 * (1 - .65*edge) + core)
    risk = (1 - concentration)*risk + concentration*.014
    detour = (1 - concentration)*detour + concentration*1.285
    # The dense-hub prior should also protect coverage. Interpolate from
    # unavoidable service at the peaks to the population inside a typical
    # station catchment, allowing half a raster cell for registration error.
    radius = cKDTree(peaks).query(people)[0]
    base = weights[radius <= 1.].sum()
    station = .5*(weights[radius <= 2.].sum() + weights[radius <= 2.5].sum())
    cover = max(cover, min(.80, base + concentration * (station-base)))
    # For hub-dominated trips, the catchments also limit what a railway can
    # reasonably reach. Allow a tenth of the remaining market for interchanges.
    cover = min(cover, 1. - .9*concentration*(1. - max(.5,station)))
    risk = min(risk, 1. - concentration)
    ordered = np.sort(pop)[::-1]
    marginal = max(.1, ordered[np.searchsorted(ordered.cumsum(), cover * pop.sum())])
    prices = np.minimum(.41, .183 * pop / marginal) * area
    return cover, detour, risk, prices


def evaluate(x, edges, people, pop, pair):
    n = len(pair)
    a, b = edges.T
    length = np.linalg.norm(x[a] - x[b], axis=1)
    steps = np.maximum(1, (length / .05).astype(int))
    origin = np.cumsum(steps + 1) - steps - 1
    line = np.repeat(np.arange(len(a)), steps + 1)
    t = (np.arange(len(line)) - origin[line]) / steps[line]
    points = x[a[line]] + t[:,None]*(x[b[line]]-x[a[line]])
    adj = coo_matrix((length, (a, b)), shape=(len(x), len(x))).tocsr()
    detour = np.sum(shortest_path(adj, directed=False, indices=np.arange(n))[:, :n] * pair) / 2
    coverage = pop[cKDTree(points).query(people)[0] <= 1].sum() / pop.sum()
    exposed = bridge_km(x,edges,n)
    return length.sum(), coverage, detour, exposed


def paired(worker, fn, items):
    """Use exactly two independent search streams; merge in seed order."""
    for batch in batched(items,2):
        if len(batch)==2:
            future = worker.submit(fn,batch[1])
        yield fn(batch[0])
        if len(batch)==2:
            yield future.result()


def starts(data, peaks, people, pop, cover, detour, risk, rate, worker):
    pair, u, v, _, _, _, prices, mst = data
    scale = np.clip((cover-.41)/.31, .26, 1.15)
    potential = savings(peaks)
    def prepare(edges, budget, seed):
        x, edges, load, direct = split(peaks, edges, pair, detour - .016, budget)
        length, served, stretch, loss = evaluate(x, edges, people, pop, pair)
        quality = (length - .82*rate*scale*min(cover, served)
                   + 320*max(0., stretch - detour + .024)
                   + 1.6*max(0., loss - risk*length))
        beta = (98 + 60*(seed % 2)) * np.clip((cover-.575)/.16, .20, 1.)
        return quality, x, edges, load, direct, beta

    for group, fraction in enumerate((.35, .62, .85, 1.03, 1.26, 1.52)):
        band = []
        def skeleton(k):
            seed = group*8 + k
            budget = risk * (.96, 1.02, 1.09)[seed % 3]
            slack = (.012, .030, .050)[(k + group//2) % 3]
            chosen, _ = solve(*data[:6], prices*fraction*scale, mst, detour - slack,
                              budget, seed + 571, 260000, potential, (.0,.52,.86,.0)[k%4])
            edges = np.column_stack((u[chosen], v[chosen]))
            return edges, budget, seed
        for job in paired(worker,skeleton,range(8)):
            band.append(prepare(*job))
        band.sort(key=lambda row: row[0])
        for row in band[:4]:
            yield row[1:]
    if len(peaks) > 3 and np.linalg.matrix_rank(peaks-peaks[0]) == 2:
        p = np.column_stack((people, pop))
        def launch(fn, items):
            return paired(worker,fn,items)
        for seed, edges in enumerate(backbone(peaks, p, prices*scale, detour-.025, risk, launch)):
            yield prepare(edges, risk, seed)[1:]


def network(x, edges, count):
    """Contract coincident adjacent contacts while keeping peak indices stable."""
    x = np.clip(x, -30.5, 30.5)
    groups = np.arange(len(x))
    for u, v in edges[np.all(x[edges[:, 0]] == x[edges[:, 1]], axis=1)]:
        i, j = groups[u], groups[v]
        groups[groups == max(i, j)] = min(i, j)
    live, remap = np.unique(groups, return_inverse=True)
    arcs = sorted({tuple(sorted((a, b))) for a, b in remap[edges] if a != b})
    return dict(nodes=x[live].tolist(), links=np.asarray(arcs).tolist(), peaks=list(range(count)))


def design(city, checkpoint=None):
    peaks = np.asarray(city['peaks'], dtype=float)
    p = np.asarray(city['people'], dtype=float)
    people, pop = p[:, :2].copy(), p[:, 2].copy()
    cover, detour, risk, prices = estimate(pop, people, peaks)
    data = instance(peaks, people, prices)
    pair = data[0]
    best = np.inf
    answer = None
    pool = []

    def consider(x, links):
        nonlocal best, answer
        length, served, stretch, loss = evaluate(x, links, people, pop, pair)
        obj = (length + 1200 * max(0., stretch - detour)
               + 3 * max(0., loss - risk * length) + 3600 * max(0., cover - served))
        if obj < best:
            answer = network(x, links, len(peaks))
            best = obj
            if checkpoint is not None:
                checkpoint(answer)
        return obj, stretch, loss/length

    rate = np.median(prices * pop.sum() / np.maximum(.1, pop)) * 1.6

    def anneal(job):
        seed,(x, edges, load, direct, beta) = job
        x,edges = route(x, edges, 1 + load*beta, people, pop, cover, rate,
                        len(peaks), seed + 217, 750000, seed%3 != 0)
        return x,edges,beta

    def align(x, edges, beta):
        load, direct = forces(x, edges, pair)
        basin = (x, edges, load, direct, beta)
        x, edges = tighten(x, edges, 1 + load * beta, people, len(peaks), 1250)
        obj = consider(x, edges)[0]
        pool.append((obj, *basin))

    with ThreadPoolExecutor(max_workers=1) as worker:
        candidates = starts(data, peaks, people, pop, cover, detour, risk, rate, worker)
        for candidate in paired(worker,anneal,enumerate(candidates)):
            align(*candidate)
    for restart in range(8):
        # Reheat one of the best routings after recomputing shortest-path loads.
        pool.sort(key=lambda row: row[0])
        _, x, edges, load, direct, beta = pool[restart % 2]
        beta *= np.clip(1. + (direct - detour)*9., .65, 1.75)
        align(*anneal((len(pool),(x,edges,load,direct,beta))))

    pool.sort(key=lambda row: row[0])
    for _, x, edges, load, direct, beta in pool[:8]:
        for scale in (.21, .48):
            consider(*refine(x, edges, 1+load*beta, people, pop, len(peaks), cover, scale))
        x, edges, load, weak = unfold(x, edges, pair)
        # Balance the value of a kilometre in a bridge against one in a cycle.
        # A stem can collapse if it costs more in exposure than it saves in track.
        low, high, penalty = 0., 1.6, 0.
        toll = beta * np.clip(1 + 17*(direct-detour), .1, 2.)
        for iteration in range(6):
            tension = 1 + toll * load + penalty * weak
            _, stretch, exposed = consider(*tighten(x, edges, tension, people, len(peaks), 800))
            if exposed > risk:
                low = penalty
            else:
                high = penalty
            if iteration >= 2 and high == 0. and stretch < detour:
                break
            penalty = .5*(low+high)
            toll = np.clip(toll + 2500*(stretch-detour), 0., 520.)
        consider(*refine(x, edges, tension, people, pop, len(peaks), cover, .28))
    for rounds in (25,7):
        x, edges = np.asarray(answer['nodes']), np.asarray(answer['links'])
        if rounds == 7:
            # Compare a neighbouring point on the service frontier. The bridge
            # budget over all terminals is most conservative on long outskirts.
            cover *= .998
            risk *= 1. + .125*np.mean(np.linalg.norm(peaks,axis=1)>20.)
            best = consider(x, edges)[0]
        size = np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1).sum()
        for x, edges in rebuild(answer, pair, people, pop, cover, detour, risk, rate,
                                evaluate, rounds):
            span = np.linalg.norm(x[edges[:,0]] - x[edges[:,1]], axis=1).sum()
            if span < size:
                consider(x, edges)
    return answer


if __name__ == "__main__":
    def save(result):
        with open(sys.argv[2], "w") as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)

    with open(sys.argv[1]) as f:
        city = json.load(f)
    design(city, save)
