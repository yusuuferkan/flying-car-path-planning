"""Figures for the README. Reads results/benchmark.json and re-runs a few example flights.

    python scripts/figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from uamplanner.mission import EnergyReservePolicy, FixedThresholdPolicy, run_mission  # noqa: E402
from uamplanner.navigation import UNKNOWN, OCC, fly_reactive, fly_replanning  # noqa: E402
from uamplanner.planners import astar, path_energy, smooth  # noqa: E402
from uamplanner.world import generate, mission_pair, random_free_pad  # noqa: E402

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = Path("results/figures")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def draw_city(ax, c, layer=None):
    h = c.heights if layer is None else c.occ[:, :, layer] * 200.0
    ax.imshow(np.clip(h, 0, 200).T, origin="lower", cmap="Greys", vmin=-40, vmax=260, interpolation="nearest")
    ax.contourf(c.nofly.T.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], origin="lower")
    ax.contour(c.nofly.T.astype(float), levels=[0.5], colors=INK, linewidths=0.8, origin="lower")
    ax.contour(c.slow.T.astype(float), levels=[0.5], colors=INK2, linewidths=0.8, linestyles="--", origin="lower")
    for x, y in c.hospitals:
        ax.plot(x, y, marker="P", ms=8, color=INK, mec="white", mew=1)
    for x, y in c.chargers:
        ax.plot(x, y, marker="s", ms=6, color=INK, mec="white", mew=1)
    ax.set_xticks([]), ax.set_yticks([])


def fig_paths(seed=7):
    c = generate(seed)
    s, g = mission_pair(c, seed)
    opt = astar(c.occ, c.slow, s, g)
    sm = smooth(opt.path, c.occ, c.slow)
    rp = fly_replanning(c, s, g, seed=seed)
    bug = fly_reactive(c, s, g, cruise_layer=3)
    runs = [("A* on the full map, smoothed (oracle)", sm, S1, path_energy(sm, c.slow)),
            ("Lidar + replanning A* (map unknown)", rp.path, S3, rp.energy),
            ("Bug2 at 90-120 m (2023 logic, cleaned up)", bug.path, S2, bug.energy)]
    fig = plt.figure(figsize=(11, 5.2))
    ax = fig.add_axes([0.0, 0.0, 0.52, 1.0])
    draw_city(ax, c)
    for name, p, col, e in runs:
        p = np.asarray(p, float)
        ax.plot(p[:, 0], p[:, 1], color=col, lw=2, solid_capstyle="round",
                ls=(0, (4, 3)) if col == S1 else "-", zorder=3 if col == S1 else 2)
    ax.plot(*s[:2], "o", ms=9, color="white", mec=INK, mew=1.5)
    ax.plot(*g[:2], "*", ms=14, color="white", mec=INK, mew=1.2)
    ax.set_title("Top view: building height in grey, hatched = no-fly, dashed = slow zone,\n"
                 "plus = hospital, square = charger", fontsize=9, color=INK2, loc="left")
    ax2 = fig.add_axes([0.6, 0.12, 0.38, 0.76])
    for name, p, col, e in runs:
        p = np.asarray(p, float)
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]) * c.cell_m
        alt = (p[:, 2] + 0.5) * c.layer_m
        ls = (0, (4, 3)) if col == S1 else "-"
        ax2.plot(d, alt, color=col, lw=2, ls=ls, zorder=3 if col == S1 else 2)
    ax2.set_xlabel("distance flown (m)")
    ax2.set_ylabel("altitude (m)")
    ax2.grid(axis="y", color=GRID)
    ax2.set_ylim(0, c.nz * c.layer_m)
    ax2.set_title("Altitude profile", loc="left", color=INK)
    ax.legend(handles=[plt.Line2D([], [], color=col, lw=2, ls=(0, (4, 3)) if col == S1 else "-",
                                  label=f"{n}: energy {e:,.0f}") for n, _, col, e in runs], loc="upper left",
              bbox_to_anchor=(0, -0.01), fontsize=8, frameon=False, ncol=1)
    fig.savefig(OUT / "paths.png")
    plt.close(fig)


def fig_replanning(seed=7):
    c = generate(seed)
    s, g = mission_pair(c, seed)
    f = fly_replanning(c, s, g, seed=seed, record_every=1)
    picks = [0, len(f.snapshots) // 3, 2 * len(f.snapshots) // 3, len(f.snapshots) - 1]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    cmap = ListedColormap(["#f3f3f3", "white", "#4d4d4d"])  # unknown, free, occupied
    for ax, k in zip(axs, picks):
        belief, trav, route = f.snapshots[k]
        z = trav[-1][2]
        layer = belief[:, :, z]
        img = np.where(layer == UNKNOWN, 0, np.where(layer == OCC, 2, 1))
        ax.imshow(img.T, origin="lower", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        t, r = np.asarray(trav), np.asarray(route)
        if len(r) > 1:
            ax.plot(r[:, 0], r[:, 1], color=S1, lw=1.5, ls=(0, (2, 2)))
        ax.plot(t[:, 0], t[:, 1], color=S3, lw=2)
        ax.plot(*g[:2], "*", ms=12, color="white", mec=INK)
        ax.set_title(f"step {len(trav) - 1}, layer {z} ({z * 30}-{z * 30 + 30} m)", fontsize=9, color=INK, loc="left")
        ax.set_xticks([]), ax.set_yticks([])
    axs[0].legend(handles=[plt.Line2D([], [], color=S3, lw=2, label="flown"),
                           plt.Line2D([], [], color=S1, lw=1.5, ls=(0, (2, 2)), label="current plan"),
                           plt.Rectangle((0, 0), 1, 1, fc="#f3f3f3", ec=INK2, label="unknown"),
                           plt.Rectangle((0, 0), 1, 1, fc="#4d4d4d", label="seen occupied")],
                  loc="upper left", bbox_to_anchor=(0, -0.02), ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"What the vehicle knows: lidar-built map at its current altitude ({f.replans} plans in total)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.savefig(OUT / "replanning.png")
    plt.close(fig)


def hbar(ax, labels, vals, title, ref=None, fmt="{:.2f}x"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.6, color=S1, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=8)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)


def fig_results(res):
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), gridspec_kw={"wspace": 0.75})
    k = res["known"]
    names = {"astar": "A*", "astar_smooth": "A* + line-of-sight smoothing", "wastar_1.5": "weighted A* (w=1.5)",
             "wastar_3.0": "weighted A* (w=3)", "rrt_star": "RRT* (3000 iterations)"}
    hbar(axs[0], [names[n] for n in names], [k[n]["energy_vs_astar_mean"] for n in names],
         "Known map: energy relative to A*", ref=1.0)
    u = res["unknown"]
    un = {"replan_3d": "lidar + replanning A*, 3-D", "replan_layer3": "lidar + replanning A*, 90-120 m only",
          "bug2_layer3": "Bug2, 90-120 m (2023 logic)", "bug2_layer1": "Bug2, 30-60 m"}
    hbar(axs[1], [un[n] for n in un], [u[n]["energy_vs_oracle_mean"] for n in un],
         "Unknown map: energy relative to the oracle", ref=1.0)
    sr = res["sensor_range"]
    r = [int(x) for x in sr]
    axs[2].plot(r, [(sr[str(x)]["energy_vs_oracle_mean"] - 1) * 100 for x in r], color=S3, lw=2, marker="o", ms=6)
    axs[2].set_xlabel("lidar range (m)")
    axs[2].set_ylabel("extra energy vs oracle (%)")
    axs[2].set_ylim(bottom=0)
    axs[2].grid(axis="y", color=GRID)
    axs[2].set_title("Replanning A*: value of sensor range", loc="left", fontsize=10, color=INK)
    fig.savefig(OUT / "results.png")
    plt.close(fig)


def fig_mission(seed=3):
    c = generate(seed)
    rng = np.random.default_rng(30_000 + seed)
    start = random_free_pad(c, rng)
    stops = [random_free_pad(c, rng) for _ in range(6)]
    from uamplanner.mission import nearest_by_energy, plan_energy
    legs = list(zip([start] + stops[:-1], stops))
    tour = sum(plan_energy(c, a, b)[0] for a, b in legs)
    worst = max(plan_energy(c, a, b)[0] + nearest_by_energy(c, b, c.chargers)[1]
                + nearest_by_energy(c, a, c.chargers)[1] for a, b in legs)
    cap = max(tour / 3, worst)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax, pol, col in zip(axs, (FixedThresholdPolicy(), EnergyReservePolicy()), (S2, S1)):
        log = run_mission(c, start, stops, pol, cap)
        draw_city(ax, c)
        r = np.asarray(log.route)
        ax.plot(r[:, 0], r[:, 1], color=col, lw=2)
        for i, st in enumerate(stops):
            ax.annotate(str(i + 1), st[:2], fontsize=8, color=INK, ha="center", va="center",
                        bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=INK, lw=0.8))
        ax.plot(*start[:2], "o", ms=9, color="white", mec=INK, mew=1.5)
        status = "STRANDED" if log.stranded else "completed"
        ax.set_title(f"{pol.name}\n{log.delivered}/{log.total} deliveries, {log.charges} charges, {status}",
                     loc="left", fontsize=9, color=INK)
    fig.savefig(OUT / "mission.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads(Path("results/benchmark.json").read_text())
    fig_paths()
    fig_replanning()
    fig_results(res)
    fig_mission()


if __name__ == "__main__":
    main()
