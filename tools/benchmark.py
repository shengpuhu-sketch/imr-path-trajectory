"""
tools/benchmark.py
==================

Statistical benchmark of the planner and the trajectory generator on randomly
generated environments.

For every random seed the script records

* success / failure of path planning and trajectory generation,
* planning time, number of expanded A* nodes, number of waypoints,
* path length and its ratio to the straight-line distance,
* minimum clearance of the polyline and of the smooth trajectory,
* trajectory duration, peak velocity / acceleration and waypoint deviation.

The per-seed records are written to ``results/benchmark.csv`` and an aggregated
summary to ``results/benchmark_summary.json``.

Usage
-----
    python tools/benchmark.py --seeds 100
    python tools/benchmark.py --seeds 100 --resolutions 0.2 0.15 0.1 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from flight_environment import FlightEnvironment  # noqa: E402
from path_planner import AStarPlanner  # noqa: E402
from trajectory_generator import TrajectoryPlanner  # noqa: E402

START = np.array([1.0, 2.0, 0.0])
GOAL = np.array([18.0, 18.0, 3.0])


def run_case(seed: int, resolution: float = 0.1, margin: float = 0.30) -> dict:
    """Plan and smooth one random environment; return a metric dictionary."""
    np.random.seed(seed)
    env = FlightEnvironment(50)

    record: dict = {
        "seed": seed,
        "resolution": resolution,
        "margin": margin,
        "success": 0,
        "plan_time": np.nan,
        "expansions": np.nan,
        "waypoints": np.nan,
        "path_length": np.nan,
        "straight_length": float(np.linalg.norm(GOAL - START)),
        "length_ratio": np.nan,
        "path_clearance": np.nan,
        "traj_time": np.nan,
        "traj_length": np.nan,
        "traj_duration": np.nan,
        "max_velocity": np.nan,
        "max_acceleration": np.nan,
        "waypoint_deviation": np.nan,
        "traj_clearance": np.nan,
        "start_adjusted": 0,
        "goal_adjusted": 0,
    }

    try:
        planner = AStarPlanner(env, START, GOAL, resolution=resolution, margin=margin)
        path = planner.plan()
        stats = planner.stats
    except Exception as exc:  # noqa: BLE001 - benchmark must keep going
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    record.update(
        {
            "success": 1,
            "plan_time": stats["plan_time"],
            "expansions": stats["expansions"],
            "waypoints": stats["n_waypoints"],
            "path_length": stats["path_length"],
            "grid_path_length": stats["grid_path_length"],
            "shortcut_gain": stats["shortcut_gain"],
            "length_ratio": stats["path_length"] / record["straight_length"],
            "path_clearance": stats["min_clearance"],
            "start_adjusted": int(stats["start_adjusted"]),
            "goal_adjusted": int(stats["goal_adjusted"]),
        }
    )

    try:
        generator = TrajectoryPlanner(
            path, v_max=3.0, a_max=2.0, cylinders=env.cylinders
        )
        traj_start = time.perf_counter()
        generator.plan()
        traj_time = time.perf_counter() - traj_start
        trajectory = generator.stats
        collided = any(env.is_collide(point) for point in generator.position)
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"trajectory: {type(exc).__name__}: {exc}"
        return record

    record.update(
        {
            "traj_time": traj_time,
            "traj_length": trajectory["length"],
            "traj_duration": trajectory["duration"],
            "max_velocity": trajectory["max_axis_velocity"],
            "max_acceleration": trajectory["max_axis_acceleration"],
            "waypoint_deviation": trajectory["max_waypoint_deviation"],
            "traj_clearance": trajectory.get("min_clearance", np.nan),
        }
    )
    record["traj_collision"] = int(collided)
    return record


def summarise(records: list[dict], keys: list[str]) -> dict:
    """Mean / std / median / min / max for every numeric key."""
    summary = {}
    for key in keys:
        values = np.array(
            [r[key] for r in records if np.isfinite(r.get(key, np.nan))], dtype=float
        )
        if values.size == 0:
            continue
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100, help="number of random seeds")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--resolution", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.30)
    parser.add_argument(
        "--resolutions",
        type=float,
        nargs="*",
        default=None,
        help="also sweep these resolutions and write results/resolution_sweep.csv",
    )
    args = parser.parse_args()

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    records = []
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        record = run_case(seed, resolution=args.resolution, margin=args.margin)
        records.append(record)
        status = "ok" if record.get("success") and not record.get("traj_collision", 0) else "FAIL"
        print(
            f"seed {seed:3d}  {status:4s}  "
            f"t={record['plan_time'] * 1000 if np.isfinite(record['plan_time']) else -1:6.1f} ms  "
            f"L={record['path_length'] if np.isfinite(record['path_length']) else -1:6.2f} m  "
            f"ratio={record['length_ratio'] if np.isfinite(record['length_ratio']) else -1:5.3f}  "
            f"clear={record['traj_clearance'] if np.isfinite(record['traj_clearance']) else -1:5.2f} m"
        )

    fieldnames = sorted({key for record in records for key in record})
    with open(os.path.join(out_dir, "benchmark.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    numeric_keys = [
        "plan_time",
        "expansions",
        "waypoints",
        "path_length",
        "grid_path_length",
        "shortcut_gain",
        "length_ratio",
        "path_clearance",
        "traj_length",
        "traj_duration",
        "max_velocity",
        "max_acceleration",
        "waypoint_deviation",
        "traj_clearance",
    ]
    success = sum(r.get("success", 0) for r in records)
    collisions = sum(r.get("traj_collision", 0) for r in records)
    summary = {
        "n_cases": len(records),
        "success_rate": success / len(records),
        "trajectory_collisions": collisions,
        "resolution": args.resolution,
        "margin": args.margin,
        "metrics": summarise(records, numeric_keys),
    }
    with open(
        os.path.join(out_dir, "benchmark_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.resolutions:
        sweep = []
        for resolution in args.resolutions:
            for seed in range(args.start_seed, min(args.start_seed + 20, args.start_seed + args.seeds)):
                record = run_case(seed, resolution=resolution, margin=args.margin)
                sweep.append(record)
                print(
                    f"[sweep {resolution:.2f}] seed {seed:3d}  "
                    f"t={record['plan_time'] * 1000:7.1f} ms  "
                    f"L={record['path_length']:.2f} m  nodes={record['expansions']:.0f}"
                )
        fieldnames = sorted({key for record in sweep for key in record})
        with open(
            os.path.join(out_dir, "resolution_sweep.csv"), "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sweep)


if __name__ == "__main__":
    main()
