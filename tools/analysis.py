"""
tools/analysis.py
=================

Aggregate the benchmark results, compute the extra statistics quoted in the
report and render the report figures.

Outputs
-------
results/analysis.json          aggregated numbers
figures/fig_path3d.pdf/.png    3-D path + top view
figures/fig_trajectory.pdf/.png x(t), y(t), z(t) through the path points
figures/fig_kinematics.pdf/.png speed, acceleration and clearance profiles
figures/fig_statistics.pdf/.png benchmark statistics

Usage
-----
    python tools/analysis.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from flight_environment import FlightEnvironment  # noqa: E402
from path_planner import AStarPlanner, clearance, sample_polyline  # noqa: E402
from trajectory_generator import TrajectoryPlanner  # noqa: E402

START = np.array([1.0, 2.0, 0.0])
GOAL = np.array([18.0, 18.0, 3.0])
STRAIGHT = float(np.linalg.norm(GOAL - START))

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.0,
        "axes.labelsize": 8.0,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
    }
)

COLORS = {
    "path": "#c0392b",
    "cylinder": "#8fb8d4",
    "start": "#1e8449",
    "goal": "#d35400",
    "blue": "#1f4e79",
    "red": "#a93226",
    "green": "#1e8449",
    "gray": "#5d6d7e",
}


def read_csv(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_floats(rows, key):
    return np.array([float(row[key]) for row in rows], dtype=float)


def build_seed0():
    np.random.seed(0)
    env = FlightEnvironment(50)
    planner = AStarPlanner(env, START, GOAL, resolution=0.1, margin=0.30)
    path = planner.plan()
    generator = TrajectoryPlanner(path, 3.0, 2.0, cylinders=env.cylinders).plan()
    return env, path, generator, planner.stats, generator.stats


def straight_line_collision_rate(n_seeds: int = 100) -> float:
    """Fraction of random environments in which the straight line is blocked."""
    collisions = 0
    samples = START + np.linspace(0.0, 1.0, 1201)[:, None] * (GOAL - START)
    for seed in range(n_seeds):
        np.random.seed(seed)
        env = FlightEnvironment(50)
        if float(clearance(samples, env.cylinders).min()) < 0.0:
            collisions += 1
    return collisions / n_seeds


def figure_path(env, path, path_stats):
    """3-D view and top view of the planned path."""
    figure = plt.figure(figsize=(7.1, 2.36))
    grid = figure.add_gridspec(1, 2, width_ratios=(1.18, 1.0), wspace=0.02)
    axis = figure.add_subplot(grid[0, 0], projection="3d")

    theta = np.linspace(0, 2 * np.pi, 40)
    for cx, cy, height, radius in env.cylinders:
        z = np.linspace(0, height, 3)
        theta_grid, z_grid = np.meshgrid(theta, z)
        axis.plot_surface(
            cx + radius * np.cos(theta_grid),
            cy + radius * np.sin(theta_grid),
            z_grid,
            color=COLORS["cylinder"],
            alpha=0.6,
            linewidth=0,
            shade=True,
        )
        axis.plot(cx + radius * np.cos(theta), cy + radius * np.sin(theta),
                  np.full_like(theta, height), color="#3d6c8c", linewidth=0.4)
    axis.plot(path[:, 0], path[:, 1], path[:, 2], color=COLORS["path"], linewidth=2.0)
    axis.scatter(*START, color=COLORS["start"], s=26, marker="o", depthshade=False)
    axis.scatter(*GOAL, color=COLORS["goal"], s=52, marker="*", depthshade=False)
    axis.text(START[0], START[1], START[2], " S", fontsize=7, color=COLORS["start"])
    axis.text(GOAL[0], GOAL[1], GOAL[2], " G", fontsize=7, color=COLORS["goal"])
    axis.set_xlim(0, 20)
    axis.set_ylim(0, 20)
    axis.set_zlim(0, 5)
    axis.set_box_aspect((1, 1, 0.42))
    axis.set_xlabel("x [m]", labelpad=-3)
    axis.set_ylabel("y [m]", labelpad=-3)
    axis.set_zlabel("z [m]", labelpad=-3)
    axis.set_xticks([0, 5, 10, 15, 20])
    axis.set_yticks([0, 5, 10, 15, 20])
    axis.set_zticks([0, 2.5, 5])
    axis.view_init(elev=25, azim=-57)
    axis.set_title("(a) 3-D view", pad=0)
    axis.tick_params(pad=-1)

    top = figure.add_subplot(grid[0, 1])
    for cx, cy, height, radius in env.cylinders:
        top.add_patch(
            Circle((cx, cy), radius, facecolor=COLORS["cylinder"], edgecolor="#3d6c8c",
                   linewidth=0.4, alpha=0.85)
        )
    top.plot(path[:, 0], path[:, 1], color=COLORS["path"], linewidth=1.8, zorder=3)
    top.scatter(*START[:2], color=COLORS["start"], s=26, zorder=4)
    top.scatter(*GOAL[:2], color=COLORS["goal"], s=52, marker="*", zorder=4)
    top.text(START[0] + 0.5, START[1] + 0.4, "S", fontsize=7, color=COLORS["start"])
    top.text(GOAL[0] + 0.4, GOAL[1] - 0.9, "G", fontsize=7, color=COLORS["goal"])
    top.set_xlim(0, 20)
    top.set_ylim(0, 20)
    top.set_aspect("equal")
    top.set_xlabel("x [m]")
    top.set_ylabel("y [m]")
    top.set_title("(b) top view", pad=2)
    top.grid(True, linestyle=":", linewidth=0.4, alpha=0.6)

    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.9)
    return figure


def figure_trajectory(generator, path):
    """x(t), y(t), z(t) with the discrete path points."""
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 1.70), sharey=False)
    names = ("x", "y", "z")
    colors = (COLORS["blue"], COLORS["red"], COLORS["green"])
    for axis, name, color, column in zip(axes, names, colors, range(3)):
        axis.plot(generator.t, generator.position[:, column], color=color, linewidth=1.3)
        axis.plot(
            generator.waypoint_times,
            generator.waypoints[:, column],
            linestyle="none",
            marker="x",
            markersize=5.5,
            markeredgewidth=1.2,
            color="k",
            label="path points",
        )
        axis.set_xlabel("time [s]")
        axis.set_ylabel(f"{name} [m]")
        axis.grid(True, linestyle=":", linewidth=0.4, alpha=0.7)
        axis.set_title(f"({chr(97 + column)}) {name}(t)", pad=2)
    axes[0].legend(loc="upper left", frameon=False)
    figure.tight_layout(pad=0.2)
    return figure


def figure_kinematics(generator, env):
    """Speed, acceleration norm and clearance along the trajectory."""
    t = generator.t
    speed = np.linalg.norm(generator.velocity, axis=1)
    acceleration = np.linalg.norm(generator.acceleration, axis=1)
    clearance_profile = clearance(generator.position, env.cylinders)

    figure, axes = plt.subplots(1, 3, figsize=(7.0, 1.70))
    axes[0].plot(t, speed, color=COLORS["blue"], linewidth=1.3)
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel(r"$||v||$ [m/s]")
    axes[0].set_title("(a) speed", pad=2)
    axes[0].grid(True, linestyle=":", linewidth=0.4, alpha=0.7)

    axes[1].plot(t, acceleration, color=COLORS["red"], linewidth=1.3)
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel(r"$||a||$ [m/s$^2$]")
    axes[1].set_title("(b) acceleration", pad=2)
    axes[1].grid(True, linestyle=":", linewidth=0.4, alpha=0.7)

    axes[2].plot(t, clearance_profile, color=COLORS["green"], linewidth=1.3)
    axes[2].axhline(0.20, color=COLORS["gray"], linestyle="--", linewidth=0.9,
                    label="collision margin 0.2 m")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("clearance [m]")
    axes[2].set_title("(c) clearance", pad=2)
    axes[2].legend(loc="lower right", frameon=True)
    axes[2].grid(True, linestyle=":", linewidth=0.4, alpha=0.7)

    figure.tight_layout(pad=0.2)
    return figure


def figure_statistics(benchmark_rows, sweep_rows, resolution_summary):
    """Benchmark statistics."""
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 1.70))

    ratio = as_floats(benchmark_rows, "length_ratio")
    adjusted = np.array(
        [
            int(row["start_adjusted"]) or int(row["goal_adjusted"])
            for row in benchmark_rows
        ]
    )
    axes[0].hist(ratio[adjusted == 0], bins=14, color=COLORS["blue"], alpha=0.85,
                 edgecolor="white", linewidth=0.4)
    axes[0].axvline(1.0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    axes[0].set_xlabel(r"$L_{\mathrm{path}} / L_{\mathrm{straight}}$")
    axes[0].set_ylabel("count")
    axes[0].set_title("(a) path length ratio", pad=2)
    axes[0].grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.7)

    resolutions = sorted(resolution_summary, key=float)
    times = [resolution_summary[r]["time_mean"] * 1000 for r in resolutions]
    stds = [resolution_summary[r]["time_std"] * 1000 for r in resolutions]
    axes[1].errorbar(
        [float(r) for r in resolutions],
        times,
        yerr=stds,
        marker="o",
        markersize=3.5,
        color=COLORS["red"],
        capsize=2,
        linewidth=1.0,
    )
    axes[1].set_xlabel("grid resolution [m]")
    axes[1].set_ylabel("planning time [ms]")
    axes[1].set_title("(b) planning time", pad=2)
    axes[1].grid(True, linestyle=":", linewidth=0.4, alpha=0.7)

    clearance_values = as_floats(benchmark_rows, "traj_clearance")
    axes[2].hist(clearance_values, bins=14, color=COLORS["green"], alpha=0.85,
                 edgecolor="white", linewidth=0.4)
    axes[2].axvline(0.2, color=COLORS["gray"], linestyle="--", linewidth=0.9)
    axes[2].set_xlabel("minimum clearance [m]")
    axes[2].set_ylabel("count")
    axes[2].set_title("(c) trajectory clearance", pad=2)
    axes[2].grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.7)

    figure.tight_layout(pad=0.2)
    return figure


def main() -> None:
    out_dir = os.path.join(ROOT, "results")
    fig_dir = os.path.join(ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    benchmark = read_csv(os.path.join(out_dir, "benchmark.csv"))
    sweep = read_csv(os.path.join(out_dir, "resolution_sweep.csv"))

    # Per-resolution averages.
    resolution_summary = {}
    for resolution in sorted({float(row["resolution"]) for row in sweep}):
        subset = [row for row in sweep if abs(float(row["resolution"]) - resolution) < 1e-9]
        times = as_floats(subset, "plan_time")
        lengths = as_floats(subset, "path_length")
        expansions = as_floats(subset, "expansions")
        resolution_summary[f"{resolution:.2f}"] = {
            "time_mean": float(times.mean()),
            "time_std": float(times.std(ddof=1)),
            "length_mean": float(lengths.mean()),
            "expansions_mean": float(expansions.mean()),
            "n": len(subset),
        }

    adjusted = [
        row for row in benchmark
        if int(row["start_adjusted"]) or int(row["goal_adjusted"])
    ]
    clean_ratio = np.array(
        [
            float(row["length_ratio"])
            for row in benchmark
            if not (int(row["start_adjusted"]) or int(row["goal_adjusted"]))
        ]
    )

    env, path, generator, path_stats, traj_stats = build_seed0()
    speed = np.linalg.norm(generator.velocity, axis=1)
    acceleration = np.linalg.norm(generator.acceleration, axis=1)
    jerk = float(np.abs(np.gradient(generator.acceleration, generator.t, axis=0)).max())

    analysis = {
        "straight_line_collision_rate": straight_line_collision_rate(100),
        "adjusted_endpoint_cases": len(adjusted),
        "clean_ratio_mean": float(clean_ratio.mean()),
        "clean_ratio_std": float(clean_ratio.std(ddof=1)),
        "clean_ratio_max": float(clean_ratio.max()),
        "seed0": {
            "path": path_stats,
            "trajectory": traj_stats,
            "max_speed": float(speed.max()),
            "max_acceleration": float(acceleration.max()),
            "max_jerk": jerk,
        },
        "resolution": resolution_summary,
        "n_benchmark": len(benchmark),
    }
    with open(os.path.join(out_dir, "analysis.json"), "w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2,
                  default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj))

    figures = {
        "fig_path3d": figure_path(env, path, path_stats),
        "fig_trajectory": figure_trajectory(generator, path),
        "fig_kinematics": figure_kinematics(generator, env),
        "fig_statistics": figure_statistics(benchmark, sweep, resolution_summary),
    }
    for name, figure in figures.items():
        for suffix in ("pdf", "png"):
            figure.savefig(os.path.join(fig_dir, f"{name}.{suffix}"), dpi=300,
                           bbox_inches="tight")
        plt.close(figure)

    print(json.dumps(analysis, ensure_ascii=False, indent=2,
                     default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj)))


if __name__ == "__main__":
    main()
