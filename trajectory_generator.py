"""
trajectory_generator.py
=======================

Smooth trajectory generation through the waypoints produced by
``path_planner.AStarPlanner``.

The method consists of three stages.

1.  **Geometric path.**  The waypoint polyline is densified (at most
    ``path_step`` metres between knots) and interpolated by a natural cubic
    spline :math:`S(u)`, parameterised by the normalised cumulative chord
    length.  The spline is :math:`C^2` continuous and passes exactly through
    every original waypoint.  Densification makes the chord lengths uniform,
    which suppresses the long-wavelength over-shoots a cubic spline can show
    when short and long segments are mixed.
2.  **Velocity profile.**  The curvature :math:`\\kappa(s)` of the spline is
    evaluated along the arc length and converted into a local speed limit

        v_{cap}(s) = min(v_{max}, sqrt(a_{max} / kappa(s))).

    A forward / backward integration with a tangential acceleration limit
    produces a feasible speed profile that starts and ends at rest and slows
    down in the curves.  The profile is smoothed and clipped again so that all
    limits remain satisfied.
3.  **Time parameterisation.**  The time grid is obtained by integrating
    ``dt = ds / v``; the position is then sampled at uniform time instants.
    The result is finally checked against the per-axis speed / acceleration
    limits and stretched in time if a limit is violated.

Only ``numpy`` is used.  The cubic spline is obtained by solving the small
tridiagonal system of second derivatives directly.
"""

from __future__ import annotations

import numpy as np


class NaturalCubicSpline:
    """Interpolating cubic spline with natural or clamped boundary conditions.

    Parameters
    ----------
    knots : array_like, shape (n+1,)
        Strictly increasing parameter values.
    values : array_like, shape (n+1,) or (n+1, d)
        Data values at the knots.
    end_slopes : tuple of float, optional
        When given, the first derivative is prescribed at both ends
        (clamped spline).  Otherwise the natural condition (zero second
        derivative) is used.
    """

    def __init__(self, knots, values, end_slopes=None) -> None:
        self.u = np.asarray(knots, dtype=float).ravel()
        self.y = np.asarray(values, dtype=float)
        if self.y.ndim == 1:
            self.y = self.y[:, None]
        if len(self.u) != len(self.y):
            raise ValueError("knots and values must have the same length")
        if len(self.u) < 2:
            raise ValueError("at least two knots are required")

        h = np.diff(self.u)
        if np.any(h <= 0.0):
            raise ValueError("knots must be strictly increasing")

        n = len(self.u) - 1
        dim = self.y.shape[1]
        self.second = np.zeros((len(self.u), dim))

        if n == 1:
            return

        if end_slopes is None:
            # Natural boundary conditions: M_0 = M_n = 0.
            lower = h[1:-1]
            diag = 2.0 * (h[:-1] + h[1:])
            upper = h[1:-1]
            rhs = 6.0 * (
                (self.y[2:] - self.y[1:-1]) / h[1:, None]
                - (self.y[1:-1] - self.y[:-2]) / h[:-1, None]
            )
            matrix = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
            self.second[1:-1] = np.linalg.solve(matrix, rhs)
        else:
            # Clamped boundary conditions: S'(u_0) and S'(u_n) given.
            d0, dn = float(end_slopes[0]), float(end_slopes[1])
            size = n + 1
            matrix = np.zeros((size, size))
            rhs = np.zeros((size, dim))
            matrix[0, 0] = 2.0
            matrix[0, 1] = 1.0
            rhs[0] = 6.0 / h[0] * ((self.y[1] - self.y[0]) / h[0] - d0)
            for k in range(1, n):
                matrix[k, k - 1] = h[k - 1]
                matrix[k, k] = 2.0 * (h[k - 1] + h[k])
                matrix[k, k + 1] = h[k]
                rhs[k] = 6.0 * (
                    (self.y[k + 1] - self.y[k]) / h[k]
                    - (self.y[k] - self.y[k - 1]) / h[k - 1]
                )
            matrix[n, n - 1] = 1.0
            matrix[n, n] = 2.0
            rhs[n] = 6.0 / h[n - 1] * (dn - (self.y[n] - self.y[n - 1]) / h[n - 1])
            self.second = np.linalg.solve(matrix, rhs)

    def __call__(self, u):
        """Evaluate the spline at (an array of) parameter values."""
        u = np.clip(np.asarray(u, dtype=float), self.u[0], self.u[-1])
        segment = np.clip(np.searchsorted(self.u, u) - 1, 0, len(self.u) - 2)
        h = self.u[segment + 1] - self.u[segment]
        a = (self.u[segment + 1] - u) / h
        b = (u - self.u[segment]) / h
        y0 = self.y[segment]
        y1 = self.y[segment + 1]
        m0 = self.second[segment]
        m1 = self.second[segment + 1]
        h2 = (h * h)[:, None]
        return (
            a[:, None] * y0
            + b[:, None] * y1
            + ((a ** 3 - a)[:, None] * m0 + (b ** 3 - b)[:, None] * m1) * h2 / 6.0
        )


class TrajectoryPlanner:
    """Generate a smooth, time-parameterised trajectory through waypoints.

    Parameters
    ----------
    waypoints : array_like, shape (N, 3)
        Path points, from start to goal.
    v_max, a_max : float
        Speed (m/s) and acceleration (m/s^2) limits used by the profile.
    path_step : float
        Maximum distance between two spline knots (metres).
    n_time : int
        Number of samples of the returned trajectory.
    n_dense : int
        Number of samples used to tabulate the spline and its curvature.
    cylinders : array_like, optional
        ``N x 4`` cylinder array; when given, the clearance of the generated
        trajectory is measured and the knot spacing is refined if needed.
    """

    def __init__(
        self,
        waypoints,
        v_max: float = 3.0,
        a_max: float = 2.0,
        path_step: float = 1.0,
        n_time: int = 801,
        n_dense: int = 4001,
        cylinders=None,
        time_knots: int = 33,
    ) -> None:
        self.waypoints = np.asarray(waypoints, dtype=float)
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 3:
            raise ValueError("waypoints must be an N x 3 array")
        if len(self.waypoints) < 2:
            raise ValueError("at least two waypoints are required")

        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.path_step = float(path_step)
        self.n_time = int(n_time)
        self.n_dense = int(n_dense)
        self.time_knots = int(time_knots)
        self.cylinders = None if cylinders is None else np.asarray(cylinders, dtype=float)

        self.t = None
        self.position = None
        self.velocity = None
        self.acceleration = None
        self.waypoint_times = None
        self.duration = None
        self.length = None
        self.knots = None
        self.spline = None
        self._stats: dict = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def plan(self) -> "TrajectoryPlanner":
        """Build the trajectory; results are stored on the instance."""
        attempts = [self.path_step]
        if self.cylinders is not None and self.cylinders.size:
            attempts += [self.path_step / 2.0, self.path_step / 4.0]

        result = None
        for step in attempts:
            result = self._build(step)
            if self.cylinders is None or not self.cylinders.size:
                break
            from path_planner import clearance

            minimum = float(clearance(result["position"], self.cylinders).min())
            result["stats"]["min_clearance"] = minimum
            result["stats"]["collision_free"] = bool(minimum > 0.20)
            if minimum > 0.20:
                break

        self._apply(result)
        return self

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    # ------------------------------------------------------------------ #
    # Trajectory construction
    # ------------------------------------------------------------------ #
    def _build(self, path_step: float) -> dict:
        knots, original_index = self._densify(self.waypoints, path_step)
        chord = np.linalg.norm(np.diff(knots, axis=0), axis=1)
        total_chord = float(chord.sum())
        if total_chord <= 1e-9:
            raise ValueError("waypoints must not all coincide")
        knot_u = np.concatenate(([0.0], np.cumsum(chord))) / total_chord

        spline = NaturalCubicSpline(knot_u, knots)
        u_dense = np.linspace(0.0, 1.0, self.n_dense)
        path_dense = spline(u_dense)
        s_dense = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(path_dense, axis=0), axis=1)))
        )
        if s_dense[-1] <= 1e-9:
            raise ValueError("the geometric path has zero length")

        curvature = self._curvature(path_dense, u_dense)
        window = max(3, int(round(0.30 / (s_dense[-1] / (self.n_dense - 1)))))
        curvature = _moving_average(curvature, window)

        speed = self._speed_profile(s_dense, curvature)
        dt = 2.0 * np.diff(s_dense) / np.maximum(speed[:-1] + speed[1:], 1e-9)
        t_nodes = np.concatenate(([0.0], np.cumsum(dt)))
        if t_nodes[-1] <= 1e-9:
            raise ValueError("the trajectory duration is zero")

        # Replace the piecewise speed profile by a C^2 clamped spline s(t) with
        # zero velocity at both ends.  This removes the acceleration steps of
        # the raw profile while keeping the timing close to the feasible one.
        time_spline = self._time_spline(
            t_nodes,
            s_dense,
            (self.time_knots, 2 * self.time_knots, 4 * self.time_knots),
        )

        # Sample at uniform time and stretch if the limits are exceeded
        # because of the path curvature.
        scale = 1.0
        sample = None
        for _ in range(6):
            t = np.linspace(0.0, t_nodes[-1] * scale, self.n_time)
            if time_spline is None:
                arc = np.interp(t / scale, t_nodes, s_dense)
            else:
                arc = np.clip(time_spline(t / scale), 0.0, s_dense[-1])
            arc = np.asarray(arc, dtype=float).ravel()
            u = np.interp(arc, s_dense, u_dense)
            position = spline(u)
            velocity = np.gradient(position, t, axis=0, edge_order=2)
            acceleration = np.gradient(velocity, t, axis=0, edge_order=2)
            peak_v = float(np.linalg.norm(velocity, axis=1).max())
            peak_a = float(np.linalg.norm(acceleration, axis=1).max())
            sample = (t, position, velocity, acceleration)
            ratio = max(peak_v / self.v_max, np.sqrt(max(peak_a, 0.0) / self.a_max))
            if ratio <= 1.001:
                break
            scale *= ratio * 1.02

        t, position, velocity, acceleration = sample
        knot_s = np.interp(knot_u, u_dense, s_dense)[original_index]

        # Invert the (possibly stretched) time law to obtain the time at which
        # every original waypoint is reached.
        probe_t = np.linspace(0.0, t_nodes[-1], 20001)
        if time_spline is None:
            probe_s = np.interp(probe_t, t_nodes, s_dense)
        else:
            probe_s = np.asarray(time_spline(probe_t), dtype=float).ravel()
        waypoint_times = scale * np.interp(knot_s, probe_s, probe_t)
        position_at_waypoints = spline(knot_u)[original_index]

        stats = {
            "duration": float(t[-1]),
            "length": float(s_dense[-1]),
            "max_velocity": float(np.linalg.norm(velocity, axis=1).max()),
            "max_acceleration": float(np.linalg.norm(acceleration, axis=1).max()),
            "max_axis_velocity": float(np.abs(velocity).max(axis=0).max()),
            "max_axis_acceleration": float(np.abs(acceleration).max(axis=0).max()),
            "max_waypoint_deviation": float(
                np.abs(position_at_waypoints - self.waypoints).max()
            ),
            "v_max": self.v_max,
            "a_max": self.a_max,
            "n_knots": int(len(knots)),
            "path_step": float(path_step),
            "time_scale": float(scale),
        }
        return {
            "t": t,
            "position": position,
            "velocity": velocity,
            "acceleration": acceleration,
            "waypoint_times": waypoint_times,
            "knots": knots,
            "spline": spline,
            "length": float(s_dense[-1]),
            "duration": float(t[-1]),
            "stats": stats,
        }

    def _apply(self, result: dict) -> None:
        self.t = result["t"]
        self.position = result["position"]
        self.velocity = result["velocity"]
        self.acceleration = result["acceleration"]
        self.waypoint_times = result["waypoint_times"]
        self.knots = result["knots"]
        self.spline = result["spline"]
        self.length = result["length"]
        self.duration = result["duration"]
        self._stats = result["stats"]

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _densify(points: np.ndarray, step: float):
        """Insert intermediate knots so that no segment is longer than ``step``.

        Returns the densified knot array and the indices of the original
        waypoints inside it.
        """
        if step <= 0.0:
            return points.copy(), np.arange(len(points))
        out = [points[0]]
        indices = [0]
        for start, end in zip(points[:-1], points[1:]):
            length = float(np.linalg.norm(end - start))
            pieces = max(1, int(np.ceil(length / step)))
            for k in range(1, pieces + 1):
                out.append(start + (end - start) * (k / pieces))
            indices.append(len(out) - 1)
        return np.asarray(out, dtype=float), np.asarray(indices, dtype=int)

    @staticmethod
    def _curvature(points: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Curvature of the sampled curve (parameterisation independent)."""
        first = np.gradient(points, u, axis=0)
        second = np.gradient(first, u, axis=0)
        cross = np.linalg.norm(np.cross(first, second), axis=1)
        speed = np.linalg.norm(first, axis=1)
        return cross / np.maximum(speed ** 3, 1e-12)

    @staticmethod
    def _time_spline(t_nodes, s_nodes, counts=(33, 65, 129)):
        """Clamped cubic spline s(t) through the timing samples (or None)."""
        n = len(t_nodes)
        for count in counts:
            index = np.unique(np.round(np.linspace(0, n - 1, count)).astype(int))
            if len(index) < 6:
                continue
            candidate = NaturalCubicSpline(
                t_nodes[index], s_nodes[index], end_slopes=(0.0, 0.0)
            )
            probe = np.linspace(t_nodes[0], t_nodes[-1], 4001)
            if np.all(np.diff(candidate(probe)) > 0.0):
                return candidate
        return None

    def _speed_profile(self, s: np.ndarray, curvature: np.ndarray) -> np.ndarray:
        """Curvature-limited, acceleration-feasible speed profile."""
        ds = np.diff(s)
        n = len(s)
        latitude = 0.75 * self.a_max
        tangential = 0.60 * self.a_max

        speed_cap = np.minimum(
            self.v_max, np.sqrt(latitude / np.maximum(curvature, 1e-4))
        )
        speed_cap = np.maximum(speed_cap, 0.05)

        speed = speed_cap.copy()
        speed[0] = 0.0
        speed[-1] = 0.0
        for i in range(1, n):
            speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2.0 * tangential * ds[i - 1]))
        for i in range(n - 2, -1, -1):
            speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2.0 * tangential * ds[i]))

        # Smooth the profile to avoid abrupt speed changes, then restore the
        # curvature and acceleration feasibility.
        window = max(3, int(round(0.25 / (s[-1] / (n - 1)))))
        speed = _moving_average(speed, window)
        speed = np.minimum(speed, speed_cap)
        speed = np.maximum(speed, 0.02)
        speed[0] = 0.0
        speed[-1] = 0.0
        for i in range(1, n):
            speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2.0 * tangential * ds[i - 1]))
        for i in range(n - 2, -1, -1):
            speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2.0 * tangential * ds[i]))
        return np.maximum(speed, 0.02)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average with edge padding."""
    window = max(1, int(window))
    if window <= 1 or window >= len(values):
        return values.copy()
    left = window // 2
    right = window - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def plot_trajectory(trajectory: TrajectoryPlanner, save_path: str | None = None, show: bool = True):
    """Plot x(t), y(t), z(t) and the discrete path points in three subplots."""
    import matplotlib.pyplot as plt

    t = trajectory.t
    position = trajectory.position
    waypoints = trajectory.waypoints
    knot_times = trajectory.waypoint_times

    figure, axes = plt.subplots(3, 1, figsize=(9.0, 7.4), sharex=True)
    names = ("x", "y", "z")
    colors = ("#1f77b4", "#d62728", "#2ca02c")
    for axis, name, color, column in zip(axes, names, colors, range(3)):
        axis.plot(t, position[:, column], color=color, linewidth=1.9,
                  label=f"{name}(t) trajectory")
        axis.plot(knot_times, waypoints[:, column], linestyle="none", marker="x",
                  markersize=8.5, markeredgewidth=2.0, color="k",
                  label="path points")
        axis.set_ylabel(f"{name} [m]")
        axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.8)
        axis.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    axes[-1].set_xlabel("time [s]")
    figure.suptitle(
        f"Smooth trajectory through the planned path "
        f"(T = {trajectory.duration:.2f} s, L = {trajectory.length:.2f} m)",
        fontsize=11,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))

    if save_path:
        figure.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return figure, axes
