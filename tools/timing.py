"""
tools/timing.py
===============

Isolated timing of the two stages.  Planning and trajectory generation are
measured in separate passes because a long mixed workload can make the CPU
clock down and distort the wall-clock numbers.

Outputs
-------
results/timing.json
    Mean / median / std of the planning time, the trajectory time and the
    number of expanded A* nodes.
"""

from __future__ import annotations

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


def summarise(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main() -> None:
    n_seeds = 100
    planning_times = []
    trajectory_times = []
    expansions = []
    cases = []

    for seed in range(n_seeds):
        np.random.seed(seed)
        env = FlightEnvironment(50)
        planner = AStarPlanner(env, START, GOAL, resolution=0.1, margin=0.30)
        begin = time.perf_counter()
        path = planner.plan()
        planning_times.append(time.perf_counter() - begin)
        expansions.append(planner.stats["expansions"])
        cases.append({"path": path, "cylinders": env.cylinders.copy(), "seed": seed})

    for case in cases:
        generator = TrajectoryPlanner(
            case["path"], v_max=3.0, a_max=2.0, cylinders=case["cylinders"]
        )
        begin = time.perf_counter()
        generator.plan()
        trajectory_times.append(time.perf_counter() - begin)

    result = {
        "n_cases": n_seeds,
        "plan_time": summarise(planning_times),
        "trajectory_time": summarise(trajectory_times),
        "expansions": summarise(expansions),
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "timing.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
