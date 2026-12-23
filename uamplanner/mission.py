"""Mission layer: which pad to divert to, and when to stop for a charge.

The 2023 competition code picked the nearest hospital or charger by straight-line (haversine)
distance and diverted to a charger whenever the battery fell below 45 %. Both are easy to beat
once there is a planner that can price a route:

- `nearest_by_energy` prices every candidate pad with A* and takes the cheapest one;
- `EnergyReservePolicy` continues only while the battery covers the next leg *plus* the cheapest
  way to a charger from the end of that leg, with a safety margin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .planners import astar
from .world import City


def _pad3(p, layer=1):
    return (p[0], p[1], layer)


def plan_energy(city: City, a, b) -> tuple[float, list | None]:
    r = astar(city.occ, city.slow, a, b, city.cell_m, city.layer_m)
    return (r.info["energy"], r.path) if r.path is not None else (math.inf, None)


def nearest_by_distance(pos, sites):
    return min(sites, key=lambda s: math.hypot(s[0] - pos[0], s[1] - pos[1]))


def nearest_by_energy(city: City, pos, sites):
    costs = [plan_energy(city, tuple(pos), _pad3(s))[0] for s in sites]
    i = int(np.argmin(costs))
    return sites[i], costs[i]


@dataclass
class FixedThresholdPolicy:
    """Divert to the straight-line-nearest charger once the battery drops below `threshold`."""
    threshold: float = 0.45
    name: str = "fixed 45 % threshold, nearest by distance"

    def must_charge(self, city, pos, battery, capacity, next_leg_cost, next_stop):
        return battery / capacity < self.threshold

    def charger(self, city, pos):
        s = nearest_by_distance(pos, city.chargers)
        return s, plan_energy(city, pos, _pad3(s))[0]


@dataclass
class EnergyReservePolicy:
    """Fly the next leg only if the battery also covers the cheapest charger after it, plus a margin."""
    margin: float = 0.10
    name: str = "energy reserve, nearest by energy"

    def must_charge(self, city, pos, battery, capacity, next_leg_cost, next_stop):
        _, after = nearest_by_energy(city, next_stop, city.chargers)
        return battery < next_leg_cost + after + self.margin * capacity

    def charger(self, city, pos):
        return nearest_by_energy(city, pos, city.chargers)


@dataclass
class MissionLog:
    delivered: int
    total: int
    stranded: bool
    charges: int
    energy: float
    events: list = field(default_factory=list)
    route: list = field(default_factory=list)


def run_mission(city: City, start, stops, policy, capacity: float, emergency_at: int | None = None) -> MissionLog:
    """Visit `stops` in order on a known map. States: ACTIVE, LOW_BATTERY, EMERGENCY.

    An emergency (raised before stop `emergency_at`) sends the vehicle to the hospital that is
    cheapest to reach and ends the mission, as in the competition rules.
    """
    pos, battery, used, charges, delivered = tuple(start), capacity, 0.0, 0, 0
    events, route = [], [pos]

    def fly(target, why):
        nonlocal pos, battery, used
        cost, path = plan_energy(city, pos, target)
        if path is None or cost > battery:
            events.append(("STRANDED", why, round(battery, 1)))
            return False
        battery -= cost
        used += cost
        route.extend(path[1:])
        pos = tuple(target)
        events.append((why, tuple(target[:2]), round(battery, 1)))
        return True

    for k, stop in enumerate(stops):
        stop = tuple(stop)
        if emergency_at is not None and k == emergency_at:
            h, _ = nearest_by_energy(city, pos, city.hospitals)
            events.append(("EMERGENCY", "divert to hospital", tuple(h)))
            ok = fly(_pad3(h), "hospital")
            return MissionLog(delivered, len(stops), not ok, charges, used, events, route)
        leg, _ = plan_energy(city, pos, stop)
        if policy.must_charge(city, pos, battery, capacity, leg, stop):
            c, _ = policy.charger(city, pos)
            events.append(("LOW_BATTERY", "divert to charger", tuple(c)))
            if not fly(_pad3(c), "charger"):
                return MissionLog(delivered, len(stops), True, charges, used, events, route)
            battery, charges = capacity, charges + 1
        if not fly(stop, "delivery"):
            return MissionLog(delivered, len(stops), True, charges, used, events, route)
        delivered += 1
    return MissionLog(delivered, len(stops), False, charges, used, events, route)
