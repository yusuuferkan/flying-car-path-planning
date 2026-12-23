"""Path planners on the 3-D city grid, and the energy model they all minimise.

Energy model (arbitrary units, about "metres of level flight"):
- horizontal flight costs 1 per metre, 1.5 per metre inside a slow (speed-restricted) zone;
- climbing costs 3 per metre, descending 0.5 per metre.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

UP, DOWN, SLOW = 3.0, 0.5, 1.5
# 8 horizontal moves plus straight up and straight down
MOVES = [(dx, dy, 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy] + [(0, 0, 1), (0, 0, -1)]


@dataclass
class PlanResult:
    path: list | None
    expanded: int = 0
    seconds: float = 0.0
    info: dict = field(default_factory=dict)


def step_cost(slow: np.ndarray, a, b, cell_m: float, layer_m: float) -> float:
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    # half of the move is flown in each cell, so a move that crosses a slow-zone border pays half the penalty
    frac = 0.5 * (bool(slow[a[0], a[1]]) + bool(slow[b[0], b[1]]))
    c = cell_m * math.hypot(dx, dy) * (1.0 + (SLOW - 1.0) * frac)
    if dz > 0:
        c += UP * layer_m * dz
    elif dz < 0:
        c += DOWN * layer_m * -dz
    return c


def heuristic(a, b, cell_m: float, layer_m: float) -> float:
    """Octile distance plus the cheapest possible altitude change: admissible and consistent."""
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    h = cell_m * (max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy))
    dz = b[2] - a[2]
    return h + (UP * layer_m * dz if dz > 0 else DOWN * layer_m * -dz)


def astar(blocked: np.ndarray, slow: np.ndarray, start, goal, cell_m=10.0, layer_m=30.0,
          weight: float = 1.0) -> PlanResult:
    """A* over the 10-connected grid. `blocked` is what the planner believes is occupied.

    weight > 1 gives weighted A* (faster, at most `weight` times the optimal energy).
    """
    t0 = time.perf_counter()
    start, goal = tuple(start), tuple(goal)
    nx, ny, nz = blocked.shape
    if blocked[start] or blocked[goal]:
        return PlanResult(None, 0, time.perf_counter() - t0)
    g = {start: 0.0}
    parent = {start: None}
    openq = [(weight * heuristic(start, goal, cell_m, layer_m), 0.0, start)]
    closed = set()
    expanded = 0
    while openq:
        _, gc, cur = heapq.heappop(openq)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return PlanResult(path[::-1], expanded, time.perf_counter() - t0, {"energy": gc})
        closed.add(cur)
        expanded += 1
        x, y, z = cur
        for dx, dy, dz in MOVES:
            n = (x + dx, y + dy, z + dz)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny and 0 <= n[2] < nz) or blocked[n] or n in closed:
                continue
            if dx and dy and (blocked[x + dx, y, z] or blocked[x, y + dy, z]):
                continue  # no corner cutting between two blocked cells
            ng = gc + step_cost(slow, cur, n, cell_m, layer_m)
            if ng < g.get(n, math.inf):
                g[n] = ng
                parent[n] = cur
                heapq.heappush(openq, (ng + weight * heuristic(n, goal, cell_m, layer_m), ng, n))
    return PlanResult(None, expanded, time.perf_counter() - t0)


# ---------------------------------------------------------------- continuous geometry helpers

def segment_free(blocked: np.ndarray, a, b, step: float = 0.25) -> bool:
    """True if the straight segment a-b (in cell coordinates, cell centres at integers) is free."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.ceil(np.max(np.abs(b - a)) / step)) + 1)
    pts = np.rint(a[None] + (b - a)[None] * np.linspace(0, 1, n)[:, None]).astype(int)
    s = blocked.shape
    if (pts < 0).any() or (pts >= np.array(s)).any():
        return False
    return not blocked[pts[:, 0], pts[:, 1], pts[:, 2]].any()


def path_energy(path, slow: np.ndarray, cell_m=10.0, layer_m=30.0) -> float:
    """Energy of a polyline in cell coordinates (works for grid and any-angle paths)."""
    e = 0.0
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        horiz = cell_m * math.hypot(b[0] - a[0], b[1] - a[1])
        if horiz > 0:
            k = max(2, int(math.ceil(horiz / cell_m * 4)))
            pts = np.rint(a[None, :2] + (b - a)[None, :2] * (np.arange(k) + 0.5)[:, None] / k).astype(int)
            frac_slow = slow[pts[:, 0], pts[:, 1]].mean()
            e += horiz * (1 + (SLOW - 1) * frac_slow)
        dz = (b[2] - a[2]) * layer_m
        e += UP * dz if dz > 0 else DOWN * -dz
    return float(e)


def path_length(path, cell_m=10.0, layer_m=30.0) -> float:
    p = np.asarray(path, float) * np.array([cell_m, cell_m, layer_m])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def smooth(path, blocked: np.ndarray, slow: np.ndarray, cell_m=10.0, layer_m=30.0):
    """Line-of-sight shortcutting of a grid path (any-angle post-processing, like Theta*).

    A shortcut is taken only if it is collision free and does not cost more energy.
    """
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if segment_free(blocked, path[i], path[j]):
                direct = path_energy([path[i], path[j]], slow, cell_m, layer_m)
                along = path_energy(path[i:j + 1], slow, cell_m, layer_m)
                if direct <= along + 1e-9:
                    break
            j -= 1
        out.append(path[j])
        i = j
    return out


def rrt_star(blocked: np.ndarray, slow: np.ndarray, start, goal, cell_m=10.0, layer_m=30.0,
             iters: int = 4000, step: float = 6.0, goal_bias: float = 0.1, seed: int = 0) -> PlanResult:
    """RRT* in continuous 3-D cell coordinates, minimising the same energy model."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    hi = np.array(blocked.shape, float) - 1
    cap = 2 * iters + 2  # a node and possibly a goal connection per iteration
    nodes = np.zeros((cap, 3))
    cost = np.zeros(cap)
    parent = np.full(cap, -1)
    nodes[0] = start
    n = 1
    goal = np.asarray(goal, float)
    best_goal = -1
    gamma = 2.0 * step

    def e(a, b):
        return path_energy([a, b], slow, cell_m, layer_m)

    for it in range(iters):
        q = goal if rng.random() < goal_bias else rng.uniform(0, hi)
        d = np.linalg.norm(nodes[:n] - q, axis=1)
        near_i = int(np.argmin(d))
        v = q - nodes[near_i]
        L = np.linalg.norm(v)
        new = q if L <= step else nodes[near_i] + v / L * step
        if not segment_free(blocked, nodes[near_i], new):
            continue
        r = min(gamma * (math.log(n + 1) / (n + 1)) ** (1 / 3) * 4, step * 1.5)
        dn = np.linalg.norm(nodes[:n] - new, axis=1)
        near = np.flatnonzero(dn <= max(r, 1.5))
        # choose the cheapest collision-free parent
        bp, bc = near_i, cost[near_i] + e(nodes[near_i], new)
        for k in near:
            c = cost[k] + e(nodes[k], new)
            if c < bc and segment_free(blocked, nodes[k], new):
                bp, bc = k, c
        nodes[n], cost[n], parent[n] = new, bc, bp
        # rewire neighbours through the new node
        for k in near:
            c = bc + e(new, nodes[k])
            if c < cost[k] and segment_free(blocked, new, nodes[k]):
                parent[k], cost[k] = n, c  # descendants keep stale costs; fine for a planner baseline
        if np.linalg.norm(new - goal) < 1e-9:
            if best_goal < 0 or cost[n] < cost[best_goal]:
                best_goal = n
        elif np.linalg.norm(new - goal) <= step and segment_free(blocked, new, goal):
            c = bc + e(new, goal)
            if best_goal < 0 or c < cost[best_goal]:
                n += 1
                nodes[n], cost[n], parent[n] = goal, c, n - 1
                best_goal = n
        n += 1
    if best_goal < 0:
        return PlanResult(None, n, time.perf_counter() - t0)
    path, k = [], best_goal
    while k >= 0:
        path.append(tuple(nodes[k]))
        k = parent[k]
    path = path[::-1]
    return PlanResult(path, n, time.perf_counter() - t0, {"energy": path_energy(path, slow, cell_m, layer_m)})
