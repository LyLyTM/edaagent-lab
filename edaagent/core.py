"""Exact small-scale model of feedback-driven placement + routing.

Reconstruction (abstract-only) of the mechanism in "LLM Agents Can Beat
Commercial EDA Tool from Scratch" (arXiv:2612.35488): an agent that only
sees PPA / verification feedback designs placement and routing jointly,
instead of running a fixed sequential flow (place for HPWL, then route).

Model
-----
* Die = W x H grid of unit sites.  A placement assigns each of n cells a
  distinct site.  Cells are unit size; macros / blockages are out of scope.
* A net is a tuple of cell indices with an integer weight and a critical
  flag (timing).  HPWL is the half-perimeter of the pin bounding box.
* Routing proxy: each net is routed as a Manhattan MST over its pins,
  every MST edge drawn as an L path (horizontal first, then vertical).
  Edge usage over the grid graph gives congestion; usage above the track
  capacity is a DRC-style overflow violation.  This is a proxy, not a
  real detailed router: no vias, no layer assignment, no rip-up.
* PPA proxy metrics per placement:
    area   = bounding-box area of occupied sites
    wire   = total routed (MST) length, weighted
    delay  = max over critical nets of (routed length + 2 * overflow
             edges touched by that net); 0 if no critical net
    power  = wire + 3 * sum_e C(usage_e, 2)   (congestion switching)
    overflow = sum_e max(0, usage_e - capacity)
  Scalar feedback cost = wire + lam*overflow + mu*delay + nu*area.

Everything is integer arithmetic; ratios are Fraction.  Exhaustive
enumeration over permutations gives exact optima for n=5 on 4x4
(524160 placements); larger instances use feedback-only search
(random / hill climbing / simulated annealing) that sees only the
scalar (or vector) feedback, never the netlist structure directly --
the analogue of an agent guided solely by PPA feedback.
"""

from fractions import Fraction
from itertools import permutations
import math
import random


class Design:
    """A netlist on a W x H die. nets: list of (pins, weight, critical)."""

    def __init__(self, width, height, n_cells, nets, capacity=2):
        self.W = width
        self.H = height
        self.n = n_cells
        self.nets = tuple((tuple(p), int(w), bool(c)) for p, w, c in nets)
        self.capacity = capacity
        self.sites = tuple((x, y) for y in range(height) for x in range(width))

    def xy(self, placement):
        return [self.sites[s] for s in placement]


def random_design(rng, width, height, n_cells, n_nets, crit_frac=Fraction(1, 4)):
    nets = []
    for _ in range(n_nets):
        k = 2 if rng.random() < 0.7 else 3
        pins = tuple(sorted(rng.sample(range(n_cells), k)))
        weight = rng.choice((1, 1, 1, 2, 3))
        critical = rng.random() < float(crit_frac)
        nets.append((pins, weight, critical))
    if not any(c for _, _, c in nets):
        p, w, _ = nets[0]
        nets[0] = (p, w, True)
    return Design(width, height, n_cells, nets)


def _mst_edges(points):
    """Prim MST over Manhattan distance; returns list of (i, j, dist)."""
    m = len(points)
    if m < 2:
        return []
    in_tree = [False] * m
    in_tree[0] = True
    edges = []
    for _ in range(m - 1):
        best = None
        for i in range(m):
            if not in_tree[i]:
                continue
            xi, yi = points[i]
            for j in range(m):
                if in_tree[j]:
                    continue
                d = abs(xi - points[j][0]) + abs(yi - points[j][1])
                if best is None or d < best[2]:
                    best = (i, j, d)
        edges.append(best)
        in_tree[best[1]] = True
    return edges


def _l_path_edges(a, b):
    """Grid edges of the horizontal-first L path from a to b.

    Edge key: (x, y, dir) with dir 0 = east from (x,y), 1 = north.
    """
    x, y = a
    bx, by = b
    out = []
    while x != bx:
        if bx > x:
            out.append((x, y, 0))
            x += 1
        else:
            x -= 1
            out.append((x, y, 0))
    while y != by:
        if by > y:
            out.append((x, y, 1))
            y += 1
        else:
            y -= 1
            out.append((x, y, 1))
    return out


def evaluate(design, placement):
    """Return dict of integer PPA-proxy metrics for a placement.

    Edge keys are ints ((y*W+x)*2+dir) for speed; semantics identical
    to _l_path_edges.  DRC usage counts nets, not net weights.
    """
    W = design.W
    sites = design.sites
    cx = [sites[s][0] for s in placement]
    cy = [sites[s][1] for s in placement]
    hpwl = 0
    wire = 0
    usage = {}
    crit_nets = []
    for pins, w, crit in design.nets:
        if len(pins) == 2:
            a, b = pins
            x, y, bx, by = cx[a], cy[a], cx[b], cy[b]
            length = abs(x - bx) + abs(y - by)
            hpwl += w * length
            pairs = ((x, y, bx, by),)
        else:
            pts = [(cx[p], cy[p]) for p in pins]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            hpwl += w * (max(xs) - min(xs) + max(ys) - min(ys))
            pairs = []
            length = 0
            for i, j, d in _mst_edges(pts):
                length += d
                pairs.append((pts[i][0], pts[i][1], pts[j][0], pts[j][1]))
        edges = []
        for x, y, bx, by in pairs:
            while x != bx:
                if bx > x:
                    edges.append((y * W + x) * 2)
                    x += 1
                else:
                    x -= 1
                    edges.append((y * W + x) * 2)
            while y != by:
                if by > y:
                    edges.append((y * W + x) * 2 + 1)
                    y += 1
                else:
                    y -= 1
                    edges.append((y * W + x) * 2 + 1)
        wire += w * length
        if crit:
            crit_nets.append((edges, length))
        for e in edges:
            usage[e] = usage.get(e, 0) + 1
    cap = design.capacity
    overflow = 0
    congestion_pairs = 0
    for u in usage.values():
        if u > cap:
            overflow += u - cap
        congestion_pairs += u * (u - 1) // 2
    delay = 0
    for edges, length in crit_nets:
        hot = sum(1 for e in set(edges) if usage[e] > cap)
        if length + 2 * hot > delay:
            delay = length + 2 * hot
    area = (max(cx) - min(cx) + 1) * (max(cy) - min(cy) + 1)
    return {
        "hpwl": hpwl,
        "wire": wire,
        "overflow": overflow,
        "delay": delay,
        "area": area,
        "power": wire + 3 * congestion_pairs,
        "congestion_pairs": congestion_pairs,
    }


def scalar_cost(metrics, lam=4, mu=2, nu=0):
    return (metrics["wire"] + lam * metrics["overflow"]
            + mu * metrics["delay"] + nu * metrics["area"])


def enumerate_all(design):
    """Exact census: list of (placement, metrics) over all placements."""
    out = []
    for placement in permutations(range(design.W * design.H), design.n):
        out.append((placement, evaluate(design, placement)))
    return out


def best_of(census, key):
    return min(census, key=lambda pm: key(pm[1]))


def pareto_frontier(census, keys):
    """Nondominated metric tuples (minimisation) over the census."""
    seen = {}
    for _, m in census:
        t = tuple(m[k] for k in keys)
        seen[t] = seen.get(t, 0) + 1
    pts = sorted(seen)
    frontier = []
    for t in pts:
        if any(all(f[i] <= t[i] for i in range(len(t))) and f != t
               for f in frontier):
            continue
        frontier = [f for f in frontier
                    if not all(t[i] <= f[i] for i in range(len(t)))]
        frontier.append(t)
    return frontier, seen


# ---------------------------------------------------------------- search
# Feedback-only agents: they propose placements and observe feedback.
# They never inspect design.nets.

def _neighbours(design, placement, rng):
    """All single-move / swap neighbours (deterministic order)."""
    occupied = set(placement)
    free = [s for s in range(design.W * design.H) if s not in occupied]
    out = []
    for i in range(design.n):
        for s in free:
            p = list(placement)
            p[i] = s
            out.append(tuple(p))
    for i in range(design.n):
        for j in range(i + 1, design.n):
            p = list(placement)
            p[i], p[j] = p[j], p[i]
            out.append(tuple(p))
    return out


def random_search(design, budget, rng, lam=4, mu=2, nu=0):
    best, best_cost = None, None
    sites = list(range(design.W * design.H))
    for _ in range(budget):
        placement = tuple(rng.sample(sites, design.n))
        c = scalar_cost(evaluate(design, placement), lam, mu, nu)
        if best_cost is None or c < best_cost:
            best, best_cost = placement, c
    return best, best_cost, budget


def hill_climb(design, rng, lam=4, mu=2, nu=0, start=None, budget=100000):
    """Steepest-descent on scalar feedback only. Returns (best, cost, evals)."""
    sites = list(range(design.W * design.H))
    cur = start or tuple(rng.sample(sites, design.n))
    cur_cost = scalar_cost(evaluate(design, cur), lam, mu, nu)
    evals = 1
    while evals < budget:
        improved = None
        for nb in _neighbours(design, cur, rng):
            c = scalar_cost(evaluate(design, nb), lam, mu, nu)
            evals += 1
            if c < cur_cost and (improved is None or c < improved[1]):
                improved = (nb, c)
        if improved is None:
            break
        cur, cur_cost = improved
    return cur, cur_cost, evals


def anneal(design, budget, rng, lam=4, mu=2, nu=0, start=None,
           t0=3.0, t1=0.05):
    """Simulated annealing on scalar feedback only."""
    sites = list(range(design.W * design.H))
    cur = start or tuple(rng.sample(sites, design.n))
    cur_cost = scalar_cost(evaluate(design, cur), lam, mu, nu)
    best, best_cost = cur, cur_cost
    for step in range(budget):
        temp = t0 * (t1 / t0) ** (step / max(1, budget - 1))
        p = list(cur)
        i = rng.randrange(design.n)
        s = rng.choice(sites)
        if s in cur:
            j = cur.index(s)
            p[i], p[j] = p[j], p[i]
        else:
            p[i] = s
        cand = tuple(p)
        c = scalar_cost(evaluate(design, cand), lam, mu, nu)
        if c <= cur_cost or rng.random() < math.exp(-(c - cur_cost) / temp):
            cur, cur_cost = cand, c
            if c < best_cost:
                best, best_cost = cand, c
    return best, best_cost, budget


def anneal_vector(design, budget, rng, start=None, t0=3.0, t1=0.05):
    """Annealing with per-metric (vector) feedback: a move is accepted on
    the scalarised cost, but the agent also keeps a Pareto archive and
    restarts from an archive member when stuck -- the analogue of seeing
    which PPA metric / DRC count is failing instead of one number."""
    sites = list(range(design.W * design.H))
    cur = start or tuple(rng.sample(sites, design.n))
    cur_m = evaluate(design, cur)
    cur_cost = scalar_cost(cur_m)
    archive = [(cur, cur_m)]
    best, best_cost = cur, cur_cost
    since_improve = 0
    for step in range(budget):
        temp = t0 * (t1 / t0) ** (step / max(1, budget - 1))
        p = list(cur)
        i = rng.randrange(design.n)
        s = rng.choice(sites)
        if s in cur:
            j = cur.index(s)
            p[i], p[j] = p[j], p[i]
        else:
            p[i] = s
        cand = tuple(p)
        m = evaluate(design, cand)
        c = scalar_cost(m)
        if c <= cur_cost or rng.random() < math.exp(-(c - cur_cost) / temp):
            cur, cur_m, cur_cost = cand, m, c
            if c < best_cost:
                best, best_cost = cand, c
                since_improve = 0
            # maintain Pareto archive on (wire, overflow, delay)
            t = (m["wire"], m["overflow"], m["delay"])
            if not any(a[1]["wire"] <= t[0] and a[1]["overflow"] <= t[1]
                       and a[1]["delay"] <= t[2] for a in archive):
                archive = [a for a in archive
                           if not (t[0] <= a[1]["wire"]
                                   and t[1] <= a[1]["overflow"]
                                   and t[2] <= a[1]["delay"])]
                archive.append((cand, m))
        since_improve += 1
        if since_improve > budget // 4 and archive:
            cur, cur_m = rng.choice(archive)
            cur_cost = scalar_cost(cur_m)
            since_improve = 0
    return best, best_cost, budget


# ------------------------------------------------------------------ 3D
def evaluate_3d(design, placement3d, via_cost=2):
    """Two stacked dies, same W x H footprint each.

    placement3d: tuple of (die, site).  Wire = in-die Manhattan MST per
    net computed on projected coordinates + via_cost per extra die a net
    touches.  Overflow counted per die on L paths of projected pins.
    Footprint = W*H (one die), independent of cell count.
    """
    coords = [design.sites[s] for _, s in placement3d]
    dies = [d for d, _ in placement3d]
    hpwl = wire = 0
    usage = {}
    net_info = []
    for pins, w, crit in design.nets:
        pts = [coords[p] for p in pins]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        hpwl += w * (max(xs) - min(xs) + max(ys) - min(ys))
        edges = []
        length = 0
        for i, j, d in _mst_edges(pts):
            length += d
            die = dies[pins[i]]
            edges.extend((die,) + e for e in _l_path_edges(pts[i], pts[j]))
        vias = len({dies[p] for p in pins}) - 1
        length += via_cost * vias
        wire += w * length
        net_info.append((edges, length, crit))
        for e in edges:
            usage[e] = usage.get(e, 0) + 1
    cap = design.capacity
    overflow = sum(max(0, u - cap) for u in usage.values())
    delay = 0
    for edges, length, crit in net_info:
        if crit:
            hot = sum(1 for e in set(edges) if usage[e] > cap)
            delay = max(delay, length + 2 * hot)
    return {"hpwl": hpwl, "wire": wire, "overflow": overflow,
            "delay": delay, "footprint": design.W * design.H,
            "area": design.W * design.H}


def enumerate_3d(design):
    """Exact census over (die, site) assignments, die-swap symmetry broken
    by fixing cell 0 on die 0.  Sites must be distinct within a die."""
    slots = [(d, s) for d in (0, 1) for s in range(design.W * design.H)]
    out = []
    placement = [None] * design.n
    used = set()

    def rec(cell):
        if cell == design.n:
            p = tuple(placement)
            out.append((p, evaluate_3d(design, p)))
            return
        for slot in slots:
            if slot in used or (cell == 0 and slot[0] != 0):
                continue
            used.add(slot)
            placement[cell] = slot
            rec(cell + 1)
            used.discard(slot)

    rec(0)
    return out
