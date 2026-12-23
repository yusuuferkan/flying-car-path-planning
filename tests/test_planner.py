import heapq
import math

import numpy as np
import pytest

from uamplanner.mission import EnergyReservePolicy, run_mission
from uamplanner.navigation import OCC, Lidar, fly_reactive, fly_replanning
from uamplanner.planners import MOVES, astar, heuristic, path_energy, rrt_star, segment_free, smooth, step_cost
from uamplanner.world import City, generate, mission_pair


def dijkstra(blocked, slow, s, g, cell_m=10.0, layer_m=30.0):
    nx, ny, nz = blocked.shape
    dist = {s: 0.0}
    q = [(0.0, s)]
    while q:
        d, u = heapq.heappop(q)
        if u == g:
            return d
        if d > dist[u]:
            continue
        x, y, z = u
        for dx, dy, dz in MOVES:
            v = (x + dx, y + dy, z + dz)
            if not (0 <= v[0] < nx and 0 <= v[1] < ny and 0 <= v[2] < nz) or blocked[v]:
                continue
            if dx and dy and (blocked[x + dx, y, z] or blocked[x, y + dy, z]):
                continue
            nd = d + step_cost(slow, u, v, cell_m, layer_m)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(q, (nd, v))
    return math.inf


def small_city(seed):
    return generate(seed, n=30, nofly_zones=1)


@pytest.mark.parametrize("seed", range(5))
def test_astar_matches_dijkstra(seed):
    c = small_city(seed)
    s, g = mission_pair(c, seed, min_dist=10)
    r = astar(c.occ, c.slow, s, g)
    assert r.path is not None
    assert r.info["energy"] == pytest.approx(dijkstra(c.occ, c.slow, s, g))
    assert r.info["energy"] == pytest.approx(path_energy(r.path, c.slow))


def test_heuristic_is_consistent():
    rng = np.random.default_rng(0)
    slow = np.zeros((20, 20), bool)
    g = (15, 3, 2)
    for _ in range(500):
        a = tuple(int(v) for v in rng.integers(1, 19, 2)) + (int(rng.integers(0, 4)),)
        for m in MOVES:
            b = (a[0] + m[0], a[1] + m[1], a[2] + m[2])
            if b[2] < 0:
                continue
            assert heuristic(a, g, 10, 30) <= step_cost(slow, a, b, 10, 30) + heuristic(b, g, 10, 30) + 1e-9


def test_weighted_astar_bound():
    c = small_city(1)
    s, g = mission_pair(c, 1, min_dist=10)
    opt = astar(c.occ, c.slow, s, g).info["energy"]
    w = astar(c.occ, c.slow, s, g, weight=2.0).info["energy"]
    assert opt <= w <= 2.0 * opt + 1e-9


def test_smoothing_is_free_and_never_worse():
    for seed in range(5):
        c = small_city(seed)
        s, g = mission_pair(c, seed, min_dist=10)
        p = astar(c.occ, c.slow, s, g).path
        sm = smooth(p, c.occ, c.slow)
        assert sm[0] == p[0] and sm[-1] == p[-1]
        assert all(segment_free(c.occ, a, b) for a, b in zip(sm[:-1], sm[1:]))
        assert path_energy(sm, c.slow) <= path_energy(p, c.slow) + 1e-6


def test_rrt_star_finds_collision_free_path():
    c = small_city(2)
    s, g = mission_pair(c, 2, min_dist=10)
    r = rrt_star(c.occ, c.slow, s, g, iters=1500, seed=0)
    assert r.path is not None
    assert all(segment_free(c.occ, a, b) for a, b in zip(r.path[:-1], r.path[1:]))
    assert r.info["energy"] >= astar(c.occ, c.slow, s, g).info["energy"] * 0.9  # cannot beat the grid optimum by much


def wall_city():
    """A single tall wall with a gap at the far end, so a straight line to the goal is blocked."""
    n = 30
    h = np.zeros((n, n))
    h[15, 0:25] = 500
    return City(h, np.zeros((n, n), bool), np.zeros((n, n), bool), [(2, 2)], [(3, 3)], nz=3)


def test_lidar_does_not_see_through_walls():
    c = wall_city()
    free, occ = Lidar(range_m=300).scan(c, (5, 10, 1))
    seen = {tuple(p) for p in free} | {tuple(p) for p in occ}
    assert (15, 10, 1) in {tuple(p) for p in occ}
    assert (25, 10, 1) not in seen  # directly behind the wall


def test_replanning_reaches_goal_without_collisions():
    c = wall_city()
    f = fly_replanning(c, (5, 10, 1), (25, 10, 1))
    assert f.success and f.collisions == 0
    assert all(not c.occ[p] for p in f.path)
    assert f.replans >= 2  # the wall is discovered on the way


def test_bug2_goes_around_the_wall():
    c = wall_city()
    f = fly_reactive(c, (5, 10, 1), (25, 10, 1), cruise_layer=1)
    assert f.success
    assert all(not c.occ[p] for p in f.path)


def test_bug2_reports_unreachable_goal():
    c = wall_city()
    c.occ[15, :, :] = True  # close the gap: the two halves are disconnected
    f = fly_reactive(c, (5, 10, 1), (25, 10, 1), cruise_layer=1)
    assert not f.success


@pytest.mark.parametrize("seed", range(3))
def test_energy_reserve_policy_never_strands(seed):
    c = small_city(seed)
    rng = np.random.default_rng(seed)
    from uamplanner.world import random_free_pad
    start = random_free_pad(c, rng)
    stops = [random_free_pad(c, rng) for _ in range(4)]
    log = run_mission(c, start, stops, EnergyReservePolicy(), capacity=2000.0)
    assert not log.stranded and log.delivered == 4


def test_emergency_diverts_to_hospital():
    c = small_city(0)
    s, g = mission_pair(c, 0, min_dist=10)
    log = run_mission(c, s, [g, s], EnergyReservePolicy(), capacity=1e6, emergency_at=1)
    assert log.events[-2][0] == "EMERGENCY"
    assert log.events[-1][0] == "hospital"
    assert tuple(log.route[-1][:2]) in {tuple(h) for h in c.hospitals}
