"""Ruin and reconstruct neighborhoods of a routed railway."""
import numpy as np
import networkx as nx
from junctions import forces
from routing import route
from cable import tighten
from exchange import refine
from patchwork import assemble, intersections
from routing import raster
from regraft import regraft


def compact(x, edges, fixed, tol):
    """Remove inactive contacts before changing routes."""
    g = nx.Graph()
    g.add_edges_from(edges)
    todo = list(range(fixed, len(x)))
    while todo:
        u = todo.pop()
        if u not in g or g.degree(u) != 2:
            continue
        v, w = g[u]
        if g.has_edge(v, w):
            continue
        a = x[v] - x[u]
        b = x[u] - x[w]
        extra = np.hypot(*a) + np.hypot(*b) - np.hypot(*(a+b))
        if extra < tol:
            g.remove_node(u)
            g.add_edge(v, w)
            if v >= fixed:
                todo.append(v)
            if w >= fixed:
                todo.append(w)
    nodes, ix = np.unique(np.array(list(g.edges)), return_inverse=True)
    return x[nodes], ix.reshape(-1, 2)


def roles(edges, fixed):
    g = nx.Graph()
    g.add_edges_from(edges)
    todo = [v for v in g if v >= fixed and g.degree(v) == 1]
    while todo:
        u = todo.pop()
        v = next(iter(g[u]))
        g.remove_node(u)
        if v >= fixed and g.degree(v) == 1:
            todo.append(v)
    weak = {tuple(sorted(e)) for e in nx.bridges(g)}
    return (np.array([tuple(sorted(e)) in weak for e in edges]),
            np.array([u not in g or v not in g for u,v in edges]))


def ruin(x, edges, pair, rng, radius):
    fixed = len(pair)
    anchor = edges[rng.integers(len(edges))]
    centre = x[anchor].mean(axis=0)
    inside = np.linalg.norm(x-centre, axis=1) < radius
    g = nx.Graph()
    g.add_edges_from(edges)
    todo = [u for u in g if u >= fixed and inside[u] and g.degree(u) == 1]
    while todo:
        u = todo.pop()
        v = next(iter(g[u]))
        g.remove_node(u)
        if v >= fixed and g.degree(v) == 1 and inside[v]:
            todo.append(v)
    for u in list(g):
        if u >= fixed and inside[u] and g.degree(u) == 2:
            v, w = g[u]
            if not g.has_edge(v,w):
                g.remove_node(u)
                g.add_edge(v,w)
    nodes, ix = np.unique(np.array(list(g.edges)), return_inverse=True)
    return x[nodes], ix.reshape(-1, 2)


def rebuild(net, pair, people, pop, cover, detour, risk, rate, evaluate, rounds=25):
    rng = np.random.default_rng(10557)
    fixed = len(pair)
    x = np.array(net['nodes'])
    edges = np.array(net['links'])
    best = np.inf
    def assess(x, edges):
        length, served, direct, cut = evaluate(x, edges, people, pop, pair)
        value = (length + 1200 * max(0., direct - detour) +
                 3 * max(0., cut - risk*length) + 3600 * max(0., cover - served))
        return value, direct, cut - risk*length
    best, direct, gap = assess(x, edges)
    hub = compact(x, edges, fixed, 1.e-8)
    beta = np.clip(120 + 4200*(direct - detour), 0, 260)
    penalty = np.clip(.22 + .15*gap, 0., .8)
    targets = intersections(people)
    contacts = targets, *raster(targets)
    candidates = []
    search_root = None
    for turn in range(rounds):
        x, edges = hub
        if max(len(x),len(edges)) >= 2000:
            break
        if turn >= 18:
            if search_root is not hub:
                search_root = hub
                candidates = regraft(x, edges, fixed, people, pop, pair, rate, detour, risk, 65)
            if not candidates:
                break
            _, x, edges = candidates.pop(0)
            if turn % 2:
                load, _ = forces(x, edges, pair)
                weak, _ = roles(edges, fixed)
                tension = 1 + load*beta + penalty*weak
                x, edges = route(x, edges, tension, people, pop, cover, rate, fixed,
                                 571 + turn, 310000, True, .031)
        elif turn % 3 == 0:
            load, direct = forces(x, edges, pair)
            weak, _ = roles(edges, fixed)
            length = np.linalg.norm(x[edges[:,0]]-x[edges[:,1]], axis=1)
            x, edges = assemble(x, edges, fixed, people, pop, contacts, rate, load,
                                weak, beta, penalty, cover, detour-direct,
                                risk*length.sum()-length[weak].sum(), risk)
        else:
            if turn % 3 == 2:
                x, edges = ruin(x, edges, pair, rng, rng.uniform(4., 12.))
            x, edges = compact(x, edges, fixed, .00015)
            load, _ = forces(x, edges, pair)
            weak, _ = roles(edges, fixed)
            tension = 1 + load*beta + penalty*weak
            x, edges = route(x, edges, tension, people, pop, cover, rate, fixed,
                             571 + turn, 440000, True, .022 if turn%3==1 else .068)
        load, _ = forces(x, edges, pair)
        weak, _ = roles(edges, fixed)
        toll, fine = beta, penalty
        for step in range(5):
            tension = 1. + load*toll + fine*weak
            if step == 0:
                y, arcs = refine(x, edges, tension, people, pop, fixed, cover, .25, 800)
            else:
                y, arcs = tighten(x, edges, tension, people, fixed, 800)
            merit, direct, gap = assess(y, arcs)
            if merit < best:
                best = merit
                hub = compact(y, arcs, fixed, 1.e-8)
                yield y, arcs
            toll = np.clip(toll + 4200*(direct-detour), 0., 410.)
            fine = np.clip(fine + .075*gap, 0., 1.7)
        beta = np.clip(.5*beta + .5*toll, 0., 360.)
        penalty = np.clip(.5*penalty + .5*fine, 0., .9)
