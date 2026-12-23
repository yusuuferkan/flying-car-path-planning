# flying-car-path-planning

Energy-aware 3-D path planning for an urban air vehicle (a "flying car" or air taxi) in a
synthetic city. The repo compares a planner that maps the city with lidar as it flies against the
reactive logic we wrote for a 2023 flying-car simulation competition, and against planners that
are given the whole map.

![Three ways to cross the same city](results/figures/paths.png)

**Short version.** Over 500 random cities, the vehicle starts with no map, builds one with a
simulated lidar and replans with A*. It arrives using on average **2.6 % more energy** than a
planner that knew the whole city in advance. The reactive approach from our competition code
(climb to 80–120 m, head for the target, go around whatever is in the way) uses **58 % more**.
That is not because of the reactive rules themselves: holding a single cruise altitude alone
costs 30 %. A small change to the mission logic matters even more. With the same battery,
"go charge when below 45 %" left the vehicle stranded in **62 %** of delivery tours. "Fly the
next leg only if you can still reach a charger afterwards" was stranded in **0.2 %**.

## Background

In 2023 our team entered a flying-car simulation competition. The entry was one Python
script on top of the organisers' ROS simulator library. Its logic:

- take off to 80–120 m;
- turn toward the target using the magnetometer;
- fly straight;
- when the 3×3 local obstacle map shows something ahead, run a hand-written escape manoeuvre,
  then re-aim at the target;
- if the battery drops below 45 %, divert to the charger nearest by straight-line distance;
- on an emergency, divert to the nearest hospital.

That code depends on the organisers' simulator and is not runnable on its own, so it is not
included here. This repo rebuilds the problem from scratch and asks how far a mapping planner is
from that reactive approach, and why. It uses only numpy and matplotlib, every number below is
reproducible with one command, and there are tests.

## What is in the box

| Module | Contents |
|---|---|
| `uamplanner/world.py` | Seeded Manhattan-style city on an 80×80 grid of 10 m cells, with 5 altitude layers of 30 m each. Building heights follow a gamma distribution plus 15 % towers taller than the airspace. It also places no-fly zones (every altitude), speed-restricted zones, hospitals and chargers. |
| `uamplanner/planners.py` | Energy model, A* (10-connected: 8 horizontal moves plus up and down, no corner cutting), weighted A*, line-of-sight path smoothing, RRT* in continuous 3-D. |
| `uamplanner/navigation.py` | Ray-cast lidar (360° × 5 elevation angles, 150 m) feeding an occupancy grid. Replanning A* treats unknown space as free (optimistic) and replans when a newly seen obstacle blocks the remaining path. Bug2 at a fixed altitude stands in for the competition logic: right-hand wall following on the 4-connected grid, leaving the wall at the start–goal line. |
| `uamplanner/mission.py` | Mission state machine (ACTIVE / LOW_BATTERY / EMERGENCY). Pads can be picked by distance or by planned energy. Two charging policies: a fixed 45 % threshold, and an energy reserve. |
| `scripts/benchmark.py` | Every experiment below → `results/benchmark.json`. |
| `scripts/figures.py` | The figures in this README. |

**Energy model** (in units of "metres of level flight"):

| Manoeuvre | Cost |
|---|---|
| Level flight | 1 per metre |
| Level flight inside a speed-restricted zone | 1.5 per metre |
| Climbing | 3 per metre |
| Descending | 0.5 per metre |

So going over a 60 m building costs about as much as a 180 m detour. The A* heuristic (octile
distance plus the cheapest possible altitude change) is consistent; a test checks this against
every move. A* is also checked against Dijkstra on random cities.

## Results

500 seeded cities, one start–goal pair each, all at least 400 m apart. RRT* was run on the first
100 cities. Times are on a laptop CPU, single-threaded per flight. Source:
`results/benchmark.json`.

![Benchmark summary](results/figures/results.png)

### Known map: how good is each planner?

| Planner | Success | Energy vs A* | Median time | Nodes expanded |
|---|---:|---:|---:|---:|
| A* | 100 % | 1.000 | 5 ms | 433 |
| A* + line-of-sight smoothing | 100 % | **0.961** | 8 ms | 433 |
| Weighted A*, w = 1.5 | 100 % | 1.034 | 1 ms | 82 |
| Weighted A*, w = 3 | 100 % | 1.070 | 1 ms | 67 |
| RRT*, 3000 iterations | 100 % | 1.196 | 2.65 s | 2205 samples |

- Smoothing a grid path by shortcutting saves about 4 %. This is the cost of moving in only
  8 directions.
- Weighted A* expands 5× fewer nodes for 3 % more energy.
- RRT* is clearly worse here, at 500× the time. On a grid this size, a search-based planner is
  the right tool; RRT* earns its keep in higher-dimensional or kinodynamic problems, which this
  is not.

### Unknown map: lidar + replanning vs the competition logic

Energy is relative to the oracle: A* with the full map, same start and goal.

| Approach | Success | Energy vs oracle (mean / median / p90) | Median replans |
|---|---:|---:|---:|
| Lidar + replanning A*, free to change altitude | 100 % | **1.026** / 1.000 / 1.066 | 6 |
| Lidar + replanning A*, locked to 90–120 m | 100 % | 1.304 / 1.300 / 1.428 | 3 |
| Bug2 at 90–120 m (competition logic) | 99.6 % | 1.584 / 1.473 / 2.017 | – |
| Bug2 at 30–60 m | 99.4 % | 1.528 / 1.365 / 2.223 | – |

Most of the gap between the competition logic and the planner is **altitude policy**:

- Climbing to 90–120 m every flight costs energy that most routes do not need.
- Locking the *planner* to that band alone accounts for 30 of the 58 points.
- The rest comes from the reactive part: Bug2 hugs every obstacle it meets, and has no memory.

The 2–3 Bug2 failures per 500 maps are a known weakness of Bug2 on a grid. When the start–goal
line has to be approximated on a grid, the leave condition can miss, and the vehicle declares
the goal unreachable even though it is not.

![What the vehicle knows while it flies](results/figures/replanning.png)

**Lidar range.** For the replanning planner, extra energy over the oracle by lidar range:

| Range | 30 m | 60 m | 100 m | 150 m | 300 m |
|---|---:|---:|---:|---:|---:|
| Extra energy | 7.1 % | 5.5 % | 4.3 % | 3.7 % | 3.4 % |

Returns flatten after about 150 m: buildings hide what lies behind them, so extra range adds
little new map.

### Which charger or hospital?

From 2500 random positions, the pad nearest by straight-line distance is not the cheapest one to
reach in **6 %** of cases for chargers and **6 %** for hospitals. In those cases it costs
**12 %** (chargers) and **9 %** (hospitals) more energy. That is small on average, but it is a
free fix once a planner exists.

### When to stop for a charge

Each tour visits 6 random delivery pads on a known map. The battery is sized to about a third of
the tour, but never below what the hardest leg needs, so a sensible policy can always finish.

| Policy | Stranded | Deliveries made | Charges per tour |
|---|---:|---:|---:|
| Below 45 % → charger nearest by distance (competition rule) | **61.8 %** | 69.8 % | 0.97 |
| Fly a leg only if, after it, the cheapest charger is still in reach, plus a 10 % margin | **0.2 %** | 99.9 % | 2.90 |

A fixed percentage cannot know how long the next leg is. The reserve policy charges three times
as often, which is the price of never running out.

![Same tour, two charging policies](results/figures/mission.png)

## Limitations

- The model is a grid with point-mass kinematics: no wind, dynamics or turning radius, and no
  other traffic. The energy model is a plausible shape, not a calibrated vehicle model.
- The lidar is perfect apart from occlusion: it has no noise and no false returns.
- The Bug2 baseline is my reconstruction of the *strategy* of the 2023 code, not a port of it.
  The original escape manoeuvre was a set of hand-tuned rules for the competition's own local map.
- The cities are synthetic. Plugging in a real height map, such as an OpenStreetMap building
  layer, is the obvious next step.

## Run it

```bash
pip install -e ".[test]"
pytest -q
python scripts/benchmark.py --maps 500 --rrt-maps 100 --workers 8   # about 2 minutes on 8 cores
python scripts/figures.py
```

## License

MIT
