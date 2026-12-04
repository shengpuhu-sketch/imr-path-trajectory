"""
main.py
=======

Entry point of the path-planning and trajectory-planning experiment.

Running ``python main.py`` from the project root

1. builds a random cylinder forest with ``FlightEnvironment(50)``,
2. plans a collision-free path with :class:`path_planner.AStarPlanner`,
3. visualises the path with ``FlightEnvironment.plot_cylinders``,
4. generates a smooth minimum-jerk trajectory through the path points,
5. plots x(t), y(t), z(t) together with the discrete path points,

and finally shows both result figures.  The figures are also saved to
``figures/`` so that they can be included in the report.
"""

from __future__ import annotations

import os
import time

import matplotlib.pyplot as plt
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import AStarPlanner
from trajectory_generator import TrajectoryPlanner, plot_trajectory

# Fixed seed => the same environment is generated on every run, which makes the
# experiments reproducible.  Set IMR_SEED=random to sample a new environment.
_SEED_ENV = os.environ.get("IMR_SEED", "0")
if _SEED_ENV.lower() != "random":
    np.random.seed(int(_SEED_ENV))

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(HERE, "figures")


def main() -> None:
    os.makedirs(FIGURE_DIR, exist_ok=True)

    env = FlightEnvironment(50)
    start = (1, 2, 0)
    goal = (18, 18, 3)

    # ------------------------------------------------------------------ #
    # 1) Path planning
    # ------------------------------------------------------------------ #
    planner = AStarPlanner(env, start, goal, resolution=0.10, margin=0.30)
    wall_time = time.perf_counter()
    path = planner.plan()
    plan_time = time.perf_counter() - wall_time
    stats = planner.stats

    print("=" * 62)
    print("Path planning")
    print("-" * 62)
    print(f"  grid resolution      : {stats['resolution']:.2f} m")
    print(f"  planning margin      : {stats['margin']:.2f} m")
    print(f"  expanded nodes       : {stats['expansions']}")
    print(f"  planning time        : {plan_time * 1000:.1f} ms")
    print(f"  path length          : {stats['path_length']:.2f} m")
    print(f"  waypoints            : {stats['n_waypoints']}")
    print(f"  minimum clearance    : {stats['min_clearance']:.2f} m")

    # ------------------------------------------------------------------ #
    # 2) Path visualisation (required FlightEnvironment.plot_cylinders call)
    # ------------------------------------------------------------------ #
    # plot_cylinders() calls plt.show() internally; suppress it once so that
    # both figures can be displayed together at the end of the script.
    _show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        env.plot_cylinders(path)
    finally:
        plt.show = _show

    figure_path = plt.gcf()
    axis = figure_path.axes[0]
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title(
        f"A* + line-of-sight path (L = {stats['path_length']:.2f} m, "
        f"{stats['n_waypoints']} waypoints)"
    )
    axis.view_init(elev=24, azim=-58)
    axis.lines[0].set_color("#d62728")
    axis.lines[0].set_linewidth(2.4)
    axis.text(start[0], start[1], start[2], "  start", color="#2ca02c", fontsize=9)
    axis.text(goal[0], goal[1], goal[2], "  goal", color="#d62728", fontsize=9)
    figure_path.savefig(
        os.path.join(FIGURE_DIR, "path_result.png"), dpi=300, bbox_inches="tight"
    )

    # ------------------------------------------------------------------ #
    # 3) Trajectory planning
    # ------------------------------------------------------------------ #
    generator = TrajectoryPlanner(
        path, v_max=3.0, a_max=2.0, cylinders=env.cylinders
    )
    wall_time = time.perf_counter()
    generator.plan()
    trajectory_time = time.perf_counter() - wall_time
    trajectory = generator.stats

    print()
    print("Trajectory planning")
    print("-" * 62)
    print(f"  computation time     : {trajectory_time * 1000:.1f} ms")
    print(f"  trajectory length    : {trajectory['length']:.2f} m")
    print(f"  duration             : {trajectory['duration']:.2f} s")
    print(f"  max axis velocity    : {trajectory['max_axis_velocity']:.3f} m/s")
    print(f"  max axis acceleration: {trajectory['max_axis_acceleration']:.3f} m/s^2")
    print(f"  waypoint deviation   : {trajectory['max_waypoint_deviation']:.2e} m")
    if "min_clearance" in trajectory:
        print(f"  minimum clearance    : {trajectory['min_clearance']:.2f} m")
    print("=" * 62)

    plot_trajectory(
        generator,
        save_path=os.path.join(FIGURE_DIR, "trajectory_result.png"),
        show=False,
    )

    # Show the 3-D path figure and the trajectory figure.
    plt.show()


if __name__ == "__main__":
    main()
