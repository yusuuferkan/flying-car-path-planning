"""Flying through a city the vehicle has not mapped: a ray-cast lidar, an occupancy map, and two agents.

- `fly_replanning`: senses with the lidar, keeps an occupancy grid, plans with A* treating unknown
  space as free, and replans whenever a newly seen obstacle blocks the rest of its path.
- `fly_reactive`: the 2023 competition logic, cleaned up. It climbs to a fixed cruise altitude,
  heads straight for the goal and goes around obstacles it sees in its 3x3 local map
  (Bug2 wall following). It keeps no map.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .planners import astar, path_energy, path_length
from .world import City

UNKNOWN, FREE, OCC = -1, 0, 1


@dataclass
class Lidar:
    range_m: float = 150.0
    azimuth_deg: float = 4.0
    elevations_deg: tuple = (-30.0, -15.0, 0.0, 15.0, 30.0)
    step_m: float = 5.0
    miss_prob: float = 0.0   # chance that an occupied cell is not seen along a ray (sensor dropout)

    def __post_init__(self):
        az = np.deg2rad(np.arange(0, 360, self.azimuth_deg))
        el = np.deg2rad(np.asarray(self.elevations_deg))
        A, E = np.meshgrid(az, el)
        self.dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
        self.t = np.arange(1, int(self.range_m / self.step_m) + 1) * self.step_m

    def scan(self, city: City, pos, rng=None):
        """Cells seen free and cells seen occupied from `pos` (grid indices)."""
        p = np.array([pos[0] * city.cell_m, pos[1] * city.cell_m, city.altitude(pos[2])])
        pts = p[None, None, :] + self.dirs[:, None, :] * self.t[None, :, None]       # rays x steps x 3
        idx = np.stack([np.rint(pts[..., 0] / city.cell_m), np.rint(pts[..., 1] / city.cell_m),
                        np.floor(pts[..., 2] / city.layer_m)], -1).astype(int)
        shape = np.array(city.occ.shape)
        inside = ((idx >= 0) & (idx < shape)).all(-1)
        ci = np.clip(idx, 0, shape - 1)
        hit = city.occ[ci[..., 0], ci[..., 1], ci[..., 2]] & inside
        if self.miss_prob > 0 and rng is not None:
            hit &= rng.random(hit.shape) >= self.miss_prob
        stop = np.cumsum(hit | ~inside, axis=1)
        seen = (stop == 0) | ((stop == 1) & hit & (np.cumsum(hit, axis=1) == 1))
        seen_free = seen & ~hit & inside
        seen_occ = seen & hit
        return idx[seen_free], idx[seen_occ]


@dataclass
class Flight:
    success: bool
    path: list
    energy: float
    length_m: float
    steps: int
    replans: int = 0
    plan_seconds: float = 0.0
    expanded: int = 0
    collisions: int = 0
    reason: str = ""
    known_frac: float = 0.0
    snapshots: list = field(default_factory=list)


def _layers_only(shape, layer, start, goal):
    """Mask that allows only one cruise layer, plus vertical columns over start and goal."""
    allowed = np.zeros(shape, bool)
    allowed[:, :, layer] = True
    allowed[start[0], start[1], :] = True
    allowed[goal[0], goal[1], :] = True
    return ~allowed


def fly_replanning(city: City, start, goal, lidar: Lidar | None = None, cruise_layer: int | None = None,
                   max_steps: int = 3000, seed: int = 0, record_every: int = 0) -> Flight:
    lidar = lidar or Lidar()
    rng = np.random.default_rng(seed)
    belief = np.full(city.occ.shape, UNKNOWN, np.int8)
    belief[city.nofly] = OCC                  # no-fly zones are published, so they are known up front
    extra = _layers_only(city.occ.shape, cruise_layer, start, goal) if cruise_layer is not None else None

    def sense(p):
        f, o = lidar.scan(city, p, rng)
        if len(f):
            belief[f[:, 0], f[:, 1], f[:, 2]] = np.where(belief[f[:, 0], f[:, 1], f[:, 2]] == OCC, OCC, FREE)
        if len(o):
            belief[o[:, 0], o[:, 1], o[:, 2]] = OCC

    def plan(p):
        blocked = belief == OCC
        if extra is not None:
            blocked = blocked | extra
        return astar(blocked, city.slow, p, goal, city.cell_m, city.layer_m)

    pos = tuple(start)
    sense(pos)
    res = plan(pos)
    replans, secs, exp = 1, res.seconds, res.expanded
    route, i = res.path, 0
    traveled, collisions, snaps = [pos], 0, []
    for step in range(max_steps):
        if pos == tuple(goal):
            break
        if route is None:
            return _done(False, traveled, city, replans, secs, exp, collisions, "no path in belief", belief, snaps)
        rest = np.array(route[i + 1:])
        if (belief[rest[:, 0], rest[:, 1], rest[:, 2]] == OCC).any():
            res = plan(pos)
            replans += 1
            secs += res.seconds
            exp += res.expanded
            route, i = res.path, 0
            continue
        nxt = tuple(route[i + 1])
        if city.occ[nxt]:
            collisions += 1      # only possible if the sensor missed the cell
            belief[nxt] = OCC
            continue
        pos, i = nxt, i + 1
        traveled.append(pos)
        sense(pos)
        if record_every and step % record_every == 0:
            snaps.append((belief.copy(), list(traveled), list(route[i:])))
    ok = pos == tuple(goal)
    return _done(ok, traveled, city, replans, secs, exp, collisions, "" if ok else "step limit", belief, snaps)


def _done(ok, traveled, city, replans, secs, exp, collisions, reason, belief, snaps):
    return Flight(ok, traveled, path_energy(traveled, city.slow, city.cell_m, city.layer_m),
                  path_length(traveled, city.cell_m, city.layer_m), len(traveled) - 1, replans, secs, exp,
                  collisions, reason, float((belief != UNKNOWN).mean()), snaps)


# 8 directions, counter-clockwise from +x
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def fly_reactive(city: City, start, goal, cruise_layer: int = 3, max_factor: float = 8.0) -> Flight:
    """Bug2 at a fixed cruise altitude, using only the 8 neighbouring cells (a 3x3 local map).

    This mirrors the competition code: take off to 80-120 m, turn to face the target, fly
    straight, and when the local map shows an obstacle ahead, go around it and re-aim.
    """
    t0 = time.perf_counter()
    occ = city.occ
    x, y, z = start
    path = [(x, y, z)]

    def vertical(to):
        nonlocal z
        while z != to:
            z += 1 if to > z else -1
            if occ[x, y, z]:
                return False
            path.append((x, y, z))
        return True

    if not vertical(cruise_layer):
        return _reactive_done(False, path, city, t0, "blocked on climb")
    gx, gy = goal[0], goal[1]
    sx, sy = x, y
    limit = int(max_factor * math.hypot(gx - sx, gy - sy)) + 100

    def free(cx, cy, d):
        dx, dy = DIRS[d]
        nx_, ny_ = cx + dx, cy + dy
        if not (0 <= nx_ < occ.shape[0] and 0 <= ny_ < occ.shape[1]) or occ[nx_, ny_, z]:
            return False
        if dx and dy and (occ[cx + dx, cy, z] or occ[cx, cy + dy, z]):
            return False
        return True

    def solid(cx, cy, d):
        dx, dy = DIRS[d]
        nx_, ny_ = cx + dx, cy + dy
        return not (0 <= nx_ < occ.shape[0] and 0 <= ny_ < occ.shape[1]) or occ[nx_, ny_, z]

    def mline_step(cx, cy, only_free=False):
        # of the three moves around the goal bearing, the one that stays closest to the m-line
        t = toward(cx, cy)
        best = None
        for d in (t, (t + 1) % 8, (t - 1) % 8):
            if only_free and not free(cx, cy, d):
                continue
            nx_, ny_ = cx + DIRS[d][0], cy + DIRS[d][1]
            if math.hypot(gx - nx_, gy - ny_) >= math.hypot(gx - cx, gy - cy):
                continue
            key = (round(abs(side(nx_, ny_)), 6), math.hypot(gx - nx_, gy - ny_))
            if best is None or key < best[0]:
                best = (key, d)
        if best is None:
            return None if only_free else t
        return best[1]

    def toward(cx, cy):
        return int(round(math.atan2(gy - cy, gx - cx) / (math.pi / 4))) % 8

    def side(cx, cy):
        # signed distance from (cx, cy) to the start-goal line, in cells
        vx, vy = gx - sx, gy - sy
        n = math.hypot(vx, vy) or 1.0
        return (vx * (cy - sy) - vy * (cx - sx)) / n

    def crossed_mline(px, py, cx, cy):
        a, b = side(px, py), side(cx, cy)
        return abs(b) <= 0.5 or (a > 0) != (b > 0)

    mode, heading, hit_d = "go", toward(x, y), math.inf
    for _ in range(limit):
        if (x, y) == (gx, gy):
            break
        d_goal = math.hypot(gx - x, gy - y)
        if mode == "go":
            d = mline_step(x, y, only_free=True)
            if d is not None:
                heading = d
                x, y = x + DIRS[d][0], y + DIRS[d][1]
                path.append((x, y, z))
                continue
            d = mline_step(x, y)
            dx, dy = DIRS[d]
            if dx and dy:
                # diagonal move refused: if the obstacle only touches diagonally, step along an axis first
                if not solid(x, y, (d - 1) % 8) and not solid(x, y, (d + 1) % 8) and solid(x, y, d):
                    d = (d - 1) % 8
                    x, y = x + DIRS[d][0], y + DIRS[d][1]
                    path.append((x, y, z))
                    continue
                d = (d - 1) % 8 if solid(x, y, (d - 1) % 8) else (d + 1) % 8
            # wall cell is in direction d (axis-aligned); put it on the right-hand side
            heading = (d + 2) % 8
            while not free(x, y, heading):
                heading = (heading + 2) % 8
            mode, hit_d, traced = "wall", d_goal, set()
            continue
        px, py = path[-2][:2] if len(path) > 1 else (x, y)
        if crossed_mline(px, py, x, y) and d_goal < hit_d - 1e-9 and mline_step(x, y, only_free=True) is not None:
            mode = "go"
            continue
        if (x, y, heading) in traced:
            # Bug2's termination test: a full lap of the obstacle without a valid leave point
            return _reactive_done(False, path, city, t0, "circled the obstacle (goal unreachable at this altitude)")
        traced.add((x, y, heading))
        # classic right-hand rule on the 4-connected grid: right, straight, left, back
        for k in (-2, 0, 2, 4):
            if free(x, y, (heading + k) % 8):
                heading = (heading + k) % 8
                break
        else:
            return _reactive_done(False, path, city, t0, "trapped")
        x, y = x + DIRS[heading][0], y + DIRS[heading][1]
        path.append((x, y, z))
    if (x, y) != (gx, gy):
        return _reactive_done(False, path, city, t0, "step limit (looping)")
    if not vertical(goal[2]):
        return _reactive_done(False, path, city, t0, "blocked on descent")
    return _reactive_done(True, path, city, t0, "")


def _reactive_done(ok, path, city, t0, reason):
    return Flight(ok, path, path_energy(path, city.slow, city.cell_m, city.layer_m),
                  path_length(path, city.cell_m, city.layer_m), len(path) - 1, 0, time.perf_counter() - t0, 0, 0,
                  reason)
