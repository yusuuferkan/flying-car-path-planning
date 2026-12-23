"""Run every experiment in the README and write results/benchmark.json.

    python scripts/benchmark.py --maps 200 --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from uamplanner.mission import (EnergyReservePolicy, FixedThresholdPolicy, nearest_by_distance, nearest_by_energy,
                                plan_energy, run_mission)
from uamplanner.navigation import Lidar, fly_reactive, fly_replanning
from uamplanner.planners import astar, path_energy, rrt_star, smooth
from uamplanner.world import generate, mission_pair, random_free_pad

COMPETITION_LAYER = 3  # 90-120 m: the competition code climbed to 80-120 m and stayed there


def known_map(seed: int, rrt: bool) -> dict:
    c = generate(seed)
    s, g = mission_pair(c, seed)
    out = {}
    base = astar(c.occ, c.slow, s, g)
    out["astar"] = dict(ok=base.path is not None, energy=base.info.get("energy", math.nan), sec=base.seconds,
                        expanded=base.expanded)
    if base.path is not None:
        t = time.perf_counter()
        sm = smooth(base.path, c.occ, c.slow)
        out["astar_smooth"] = dict(ok=True, energy=path_energy(sm, c.slow), sec=base.seconds + time.perf_counter() - t,
                                   expanded=base.expanded)
    for w in (1.5, 3.0):
        r = astar(c.occ, c.slow, s, g, weight=w)
        out[f"wastar_{w}"] = dict(ok=r.path is not None, energy=r.info.get("energy", math.nan), sec=r.seconds,
                                  expanded=r.expanded)
    if rrt:
        r = rrt_star(c.occ, c.slow, s, g, iters=3000, seed=seed)
        out["rrt_star"] = dict(ok=r.path is not None, energy=r.info.get("energy", math.nan), sec=r.seconds,
                               expanded=r.expanded)
    return out


def unknown_map(seed: int) -> dict:
    c = generate(seed)
    s, g = mission_pair(c, seed)
    opt = astar(c.occ, c.slow, s, g).info.get("energy", math.nan)
    out = {"oracle": opt}
    runs = {
        "replan_3d": lambda: fly_replanning(c, s, g, seed=seed),
        "replan_layer3": lambda: fly_replanning(c, s, g, cruise_layer=COMPETITION_LAYER, seed=seed),
        "bug2_layer3": lambda: fly_reactive(c, s, g, cruise_layer=COMPETITION_LAYER),
        "bug2_layer1": lambda: fly_reactive(c, s, g, cruise_layer=1),
    }
    for k, fn in runs.items():
        t = time.perf_counter()
        f = fn()
        out[k] = dict(ok=f.success, energy=f.energy, length=f.length_m, replans=f.replans,
                      plan_sec=f.plan_seconds, wall_sec=time.perf_counter() - t, collisions=f.collisions,
                      reason=f.reason)
    return out


RANGES = (30, 60, 100, 150, 300)


def sensor_range(seed: int) -> dict:
    c = generate(seed)
    s, g = mission_pair(c, seed)
    opt = astar(c.occ, c.slow, s, g).info.get("energy", math.nan)
    out = {}
    for rng_m in RANGES:
        f = fly_replanning(c, s, g, lidar=Lidar(range_m=rng_m), seed=seed)
        out[str(rng_m)] = dict(ok=f.success, ratio=f.energy / opt, replans=f.replans, known=f.known_frac)
    return out


def diversion(seed: int, n: int = 5) -> list:
    c = generate(seed)
    rng = np.random.default_rng(20_000 + seed)
    rows = []
    for _ in range(n):
        p = random_free_pad(c, rng)
        for kind, sites in (("charger", c.chargers), ("hospital", c.hospitals)):
            d = nearest_by_distance(p, sites)
            e_d = plan_energy(c, p, (d[0], d[1], 1))[0]
            best, e_b = nearest_by_energy(c, p, sites)
            rows.append(dict(kind=kind, differs=tuple(best) != tuple(d), e_distance=e_d, e_energy=e_b))
    return rows


def mission(seed: int) -> dict:
    c = generate(seed)
    rng = np.random.default_rng(30_000 + seed)
    start = random_free_pad(c, rng)
    stops = [random_free_pad(c, rng) for _ in range(6)]
    # capacity: enough for roughly a third of the tour, so every policy has to recharge
    legs = list(zip([start] + stops[:-1], stops))
    tour = sum(plan_energy(c, a, b)[0] for a, b in legs)
    # the longest leg plus the trip to a charger after it must fit in a full battery, otherwise
    # no policy can finish; above that floor, a third of the tour forces several recharges
    worst = max(plan_energy(c, a, b)[0] + nearest_by_energy(c, b, c.chargers)[1]
                + nearest_by_energy(c, a, c.chargers)[1] for a, b in legs)
    cap = max(tour / 3, worst)
    out = {}
    for pol in (FixedThresholdPolicy(), EnergyReservePolicy()):
        log = run_mission(c, start, stops, pol, cap)
        out[pol.name] = dict(delivered=log.delivered, total=log.total, stranded=log.stranded, charges=log.charges,
                             energy=log.energy)
    return out


def summarise(rows: list[dict], keys) -> dict:
    res = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        ok = np.array([v["ok"] for v in vals])
        res[k] = {"n": len(vals), "success": float(ok.mean())}
        for m in ("sec", "expanded", "plan_sec", "wall_sec", "replans", "collisions", "length"):
            if m in vals[0]:
                res[k][m + "_median"] = float(np.median([v[m] for v, o in zip(vals, ok) if o])) if ok.any() else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=200)
    ap.add_argument("--rrt-maps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()
    seeds = list(range(a.maps))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        km = list(ex.map(known_map, seeds, [s < a.rrt_maps for s in seeds]))
        print(f"known map done {time.time() - t0:.0f}s", flush=True)
        um = list(ex.map(unknown_map, seeds))
        print(f"unknown map done {time.time() - t0:.0f}s", flush=True)
        sr = list(ex.map(sensor_range, seeds[:100]))
        dv = [r for rows in ex.map(diversion, seeds) for r in rows]
        mi = list(ex.map(mission, seeds))
    print(f"all done {time.time() - t0:.0f}s", flush=True)

    res = {"maps": a.maps, "rrt_maps": a.rrt_maps}
    kk = ["astar", "astar_smooth", "wastar_1.5", "wastar_3.0", "rrt_star"]
    res["known"] = summarise(km, kk)
    for k in kk:
        rat = [r[k]["energy"] / r["astar"]["energy"] for r in km if k in r and r[k]["ok"] and r["astar"]["ok"]]
        res["known"][k]["energy_vs_astar_mean"] = float(np.mean(rat))
        res["known"][k]["energy_vs_astar_p90"] = float(np.percentile(rat, 90))

    uk = ["replan_3d", "replan_layer3", "bug2_layer3", "bug2_layer1"]
    res["unknown"] = summarise(um, uk)
    for k in uk:
        rat = [r[k]["energy"] / r["oracle"] for r in um if r[k]["ok"]]
        res["unknown"][k]["energy_vs_oracle_mean"] = float(np.mean(rat))
        res["unknown"][k]["energy_vs_oracle_median"] = float(np.median(rat))
        res["unknown"][k]["energy_vs_oracle_p90"] = float(np.percentile(rat, 90))
        res["unknown"][k]["fail_reasons"] = sorted({r[k]["reason"] for r in um if not r[k]["ok"]})

    res["sensor_range"] = {}
    for rng_m in RANGES:
        v = [r[str(rng_m)] for r in sr]
        res["sensor_range"][str(rng_m)] = dict(
            success=float(np.mean([x["ok"] for x in v])),
            energy_vs_oracle_mean=float(np.mean([x["ratio"] for x in v if x["ok"]])),
            replans_median=float(np.median([x["replans"] for x in v])),
            map_known_mean=float(np.mean([x["known"] for x in v])))

    res["diversion"] = {}
    for kind in ("charger", "hospital"):
        v = [r for r in dv if r["kind"] == kind and math.isfinite(r["e_distance"]) and r["e_energy"] > 0]
        diff = [r for r in v if r["differs"]]
        res["diversion"][kind] = dict(
            n=len(v), nearest_differs=len(diff) / len(v),
            extra_energy_when_differs_mean=float(np.mean([r["e_distance"] / r["e_energy"] - 1 for r in diff])) if diff else 0.0,
            extra_energy_overall_mean=float(np.mean([r["e_distance"] / r["e_energy"] - 1 for r in v])))

    res["mission"] = {}
    for name in mi[0]:
        v = [r[name] for r in mi]
        res["mission"][name] = dict(
            stranded=float(np.mean([x["stranded"] for x in v])),
            delivered_share=float(np.sum([x["delivered"] for x in v]) / np.sum([x["total"] for x in v])),
            charges_mean=float(np.mean([x["charges"] for x in v])),
            energy_completed_mean=float(np.mean([x["energy"] for x in v if not x["stranded"]] or [math.nan])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
