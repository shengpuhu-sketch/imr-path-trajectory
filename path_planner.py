"""
path_planner.py
===============

Collision-free path planning for the vertical-cylinder forest of
``FlightEnvironment``.

Pipeline
--------
1.  A uniform 2-D occupancy grid (0.1 m by default) is rasterised from the
    cylinders.  Each cylinder is inflated by ``FlightEnvironment.is_collide``'s
    safety margin (0.2 m) plus an extra planning margin, so every free grid
    cell is guaranteed to be at a safe distance from the obstacles.
2.  A* search with an octile (8-connected) heuristic finds a collision-free
    grid path between the start and the goal.
3.  A line-of-sight simplification ("string pulling") removes redundant
    waypoints and turns the staircase-shaped grid path into a near-shortest
    polyline.  Every shortcut is collision checked before it is accepted.
4.  The 2-D polyline is lifted to 3-D.  Because the cylinders are vertical and
    full height in this environment, the collision constraint degenerates to
    the XY plane; the altitude is distributed linearly in arc length between
    the start height and the goal height, which minimises the 3-D path length
    for a monotone height change.

Only ``numpy`` and the Python standard library are used.  ``env.is_outside``
and ``env.is_collide`` are used to validate the final polyline.
"""

from __future__ import annotations

import heapq
import time

import numpy as np

_SQRT2 = float(np.sqrt(2.0))


class AStarPlanner:
    """Grid A* + line-of-sight shortcutting for ``FlightEnvironment``.

    Parameters
    ----------
    env : FlightEnvironment
        Environment providing ``cylinders``, ``space_size``, ``is_outside``
        and ``is_collide``.
    start, goal : sequence of 3 floats
        Start / goal positions (x, y, z) in metres.
    resolution : float
        Grid spacing in metres.
    margin : float
        Extra clearance (metres) added on top of the collision margin used by
        ``is_collide``.  A larger margin leaves room for the trajectory
        smoother to cut corners safely.
    safety_eps : float
        Collision margin used by ``FlightEnvironment.is_collide`` (0.2 m).
    sample_step : float
        Sampling step used by the collision checks of straight segments.
    """

    #: Eight-connected neighbourhood: (dx, dy, step length in cells).
    _NEIGHBOURS = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, _SQRT2),
        (-1, 1, _SQRT2),
        (1, -1, _SQRT2),
        (1, 1, _SQRT2),
    )

    def __init__(
        self,
        env,
        start,
        goal,
        resolution: float = 0.1,
        margin: float = 0.30,
        safety_eps: float = 0.20,
        sample_step: float = 0.05,
        max_expansions: int = 1_000_000,
    ) -> None:
        self.env = env
        self.start = np.asarray(start, dtype=float).reshape(3)
        self.goal = np.asarray(goal, dtype=float).reshape(3)
        self.res = float(resolution)
        self.margin = float(margin)
        self.eps = float(safety_eps)
        self.step = float(sample_step)
        self.max_expansions = int(max_expansions)

        self.space = np.asarray(env.space_size, dtype=float)
        self.nx = int(round(self.space[0] / self.res))
        self.ny = int(round(self.space[1] / self.res))

        self._grid = None          # (ny+1, nx+1) boolean occupancy map
        self._stats: dict = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def plan(self) -> np.ndarray:
        """Plan a collision-free path.

        Returns
        -------
        numpy.ndarray
            ``N x 3`` array of waypoints, from ``start`` to ``goal``.
        """
        t_begin = time.perf_counter()

        start_free = self._point_free(self.start)
        goal_free = self._point_free(self.goal)

        # If the grid is disconnected with the nominal clearance, retry with a
        # smaller inflation margin before giving up.
        cells = None
        s_cell = g_cell = None
        nominal_margin = self.margin
        for attempt in range(4):
            self.margin = nominal_margin * (0.5 ** attempt)
            self._build_grid()
            s_ix, s_iy = self._to_cell(self.start[:2])
            g_ix, g_iy = self._to_cell(self.goal[:2])
            s_cell = self._nearest_free(s_ix, s_iy, self.goal[:2] - self.start[:2])
            g_cell = self._nearest_free(g_ix, g_iy, self.start[:2] - self.goal[:2])
            cells = self._astar(s_cell[0], s_cell[1], g_cell[0], g_cell[1])
            if cells is not None:
                break
        if cells is None:
            raise RuntimeError("A* could not find a path between start and goal.")

        # Grid path -> metric coordinates.  The true start / goal replace the
        # snapped grid points whenever they are collision free themselves.
        pts = self._cells_to_points(cells)
        if s_cell == self._to_cell(self.start[:2]) and start_free:
            pts[0] = self.start[:2]
        elif start_free:
            pts = np.vstack((self.start[:2], pts))
        if g_cell == self._to_cell(self.goal[:2]) and goal_free:
            pts[-1] = self.goal[:2]
        elif goal_free:
            pts = np.vstack((pts, self.goal[:2]))

        # Line-of-sight simplification followed by an explicit validation with
        # the environment's own collision checker.
        waypoints_2d = self._simplify(pts)
        path = self._lift(waypoints_2d)
        if not self._is_valid(path):
            # Safety net: the raw grid path is guaranteed to be collision free
            # with respect to the planned occupancy map.
            path = self._lift(pts)
            if not self._is_valid(path):
                raise RuntimeError("Planned path failed the collision check.")

        path_length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        grid_length = float(
            np.sum(np.linalg.norm(np.diff(self._lift(pts), axis=0), axis=1))
        )
        self._stats = {
            "resolution": self.res,
            "margin": self.margin,
            "expansions": self._stats["expansions"],
            "plan_time": time.perf_counter() - t_begin,
            "path_length": path_length,
            "grid_path_length": grid_length,
            "shortcut_gain": 1.0 - path_length / max(grid_length, 1e-9),
            "n_waypoints": int(len(path)),
            "min_clearance": float(min_clearance(path, self.env.cylinders)),
            "start_adjusted": bool(np.linalg.norm(path[0] - self.start) > 1e-9),
            "goal_adjusted": bool(np.linalg.norm(path[-1] - self.goal) > 1e-9),
        }
        return path

    @property
    def stats(self) -> dict:
        """Statistics of the last call to :meth:`plan`."""
        return dict(self._stats)

    # ------------------------------------------------------------------ #
    # Grid construction
    # ------------------------------------------------------------------ #
    def _build_grid(self) -> None:
        xs = np.arange(self.nx + 1) * self.res
        ys = np.arange(self.ny + 1) * self.res
        grid_x, grid_y = np.meshgrid(xs, ys)
        blocked = np.zeros(grid_x.shape, dtype=bool)
        for cx, cy, height, radius in self.env.cylinders:
            if height <= 0.0:
                continue
            reach = radius + self.eps + self.margin
            blocked |= (grid_x - cx) ** 2 + (grid_y - cy) ** 2 <= reach * reach
        self._grid = blocked

    def _to_cell(self, xy) -> tuple[int, int]:
        ix = int(round(float(xy[0]) / self.res))
        iy = int(round(float(xy[1]) / self.res))
        return min(max(ix, 0), self.nx), min(max(iy, 0), self.ny)

    def _nearest_free(self, ix: int, iy: int, direction=None) -> tuple[int, int]:
        """Return the closest free cell to ``(ix, iy)`` (spiral search).

        When several cells are equally close, the one lying closest to
        ``direction`` (usually the start -> goal direction) is preferred; this
        avoids a spurious step backwards at the beginning of the path.
        """
        if not self._grid[iy, ix]:
            return ix, iy
        if direction is None:
            direction = np.zeros(2)
        direction = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        direction = direction / norm if norm > 1e-9 else np.zeros(2)

        max_ring = max(self.nx, self.ny)
        for ring in range(1, max_ring + 1):
            candidates = []
            for dx in range(-ring, ring + 1):
                for dy in (-ring, ring):
                    if 0 <= ix + dx <= self.nx and 0 <= iy + dy <= self.ny:
                        if not self._grid[iy + dy, ix + dx]:
                            candidates.append((ix + dx, iy + dy))
            for dy in range(-ring + 1, ring):
                for dx in (-ring, ring):
                    if 0 <= ix + dx <= self.nx and 0 <= iy + dy <= self.ny:
                        if not self._grid[iy + dy, ix + dx]:
                            candidates.append((ix + dx, iy + dy))
            if candidates:
                def score(cell):
                    offset = np.array([cell[0] - ix, cell[1] - iy], dtype=float)
                    distance = float(offset @ offset)
                    alignment = float(offset @ direction) / np.sqrt(distance)
                    return (distance, -alignment)

                return min(candidates, key=score)
        raise RuntimeError("No free cell found around the requested point.")

    # ------------------------------------------------------------------ #
    # A* search
    # ------------------------------------------------------------------ #
    def _heuristic_map(self, g_ix: int, g_iy: int) -> np.ndarray:
        dx = np.abs(np.arange(self.nx + 1) - g_ix) * self.res
        dy = np.abs(np.arange(self.ny + 1) - g_iy) * self.res
        dx = dx[None, :]
        dy = dy[:, None]
        small = np.minimum(dx, dy)
        large = np.maximum(dx, dy)
        return (large + (_SQRT2 - 1.0) * small).ravel()

    def _astar(self, s_ix: int, s_iy: int, g_ix: int, g_iy: int):
        width = self.nx + 1
        blocked = self._grid.ravel()
        n_cells = blocked.size
        start = s_iy * width + s_ix
        goal = g_iy * width + g_ix
        if blocked[start] or blocked[goal]:
            return None

        heuristic = self._heuristic_map(g_ix, g_iy)
        g_cost = np.full(n_cells, np.inf)
        parent = np.full(n_cells, -1, dtype=np.int32)
        closed = np.zeros(n_cells, dtype=bool)
        g_cost[start] = 0.0

        heap = [(heuristic[start], start)]
        push, pop = heapq.heappush, heapq.heappop
        nx, ny = self.nx, self.ny
        res = self.res
        expansions = 0
        found = False

        while heap:
            _, current = pop(heap)
            if closed[current]:
                continue
            closed[current] = True
            expansions += 1
            if current == goal:
                found = True
                break
            if expansions > self.max_expansions:
                break

            cx = current % width
            cy = current // width
            base = g_cost[current]
            for dxi, dyi, step in self._NEIGHBOURS:
                nxi = cx + dxi
                nyi = cy + dyi
                if nxi < 0 or nxi > nx or nyi < 0 or nyi > ny:
                    continue
                nid = nyi * width + nxi
                if blocked[nid] or closed[nid]:
                    continue
                if dxi and dyi:  # no corner cutting through blocked cells
                    if blocked[cy * width + nxi] or blocked[nyi * width + cx]:
                        continue
                candidate = base + step * res
                if candidate < g_cost[nid]:
                    g_cost[nid] = candidate
                    parent[nid] = current
                    push(heap, (candidate + heuristic[nid], nid))

        if not found:
            self._stats = {"expansions": expansions}
            return None

        cells = []
        node = goal
        while node != -1:
            cells.append(int(node))
            node = int(parent[node])
        cells.reverse()
        self._stats = {"expansions": expansions}
        return cells

    def _cells_to_points(self, cells) -> np.ndarray:
        width = self.nx + 1
        cells = np.asarray(cells, dtype=np.int64)
        ix = cells % width
        iy = cells // width
        return np.column_stack((ix * self.res, iy * self.res)).astype(float)

    # ------------------------------------------------------------------ #
    # Line-of-sight shortcutting
    # ------------------------------------------------------------------ #
    def _segment_clear_2d(self, p, q, extra: float | None = None) -> bool:
        """True when the XY segment ``p -> q`` stays clear of all cylinders."""
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        delta = q - p
        length = float(np.hypot(delta[0], delta[1]))
        n_samples = max(2, int(np.ceil(length / self.step)) + 1)
        t = np.linspace(0.0, 1.0, n_samples)[:, None]
        samples = p + t * delta

        # The environment is axis aligned and starts at the origin.
        if np.any(samples < -1e-9) or np.any(samples > self.space[:2] + 1e-9):
            return False

        cylinders = np.asarray(self.env.cylinders, dtype=float)
        if cylinders.size == 0:
            return True
        reach = cylinders[:, 3] + self.eps + (self.margin if extra is None else extra)
        dx = samples[:, 0][:, None] - cylinders[:, 0][None, :]
        dy = samples[:, 1][:, None] - cylinders[:, 1][None, :]
        return not bool(np.any(dx * dx + dy * dy <= reach[None, :] ** 2))

    def _simplify(self, pts: np.ndarray, max_passes: int = 6) -> np.ndarray:
        """Greedy string pulling: drop every vertex whose neighbours see each other."""
        if len(pts) <= 2:
            return pts.copy()

        keep = list(range(len(pts)))
        for _ in range(max_passes):
            changed = False
            out = [keep[0]]
            i = 1
            while i < len(keep) - 1:
                if self._segment_clear_2d(pts[out[-1]], pts[keep[i + 1]]):
                    changed = True
                    i += 1
                else:
                    out.append(keep[i])
                    i += 1
            out.append(keep[-1])
            keep = out
            if not changed:
                break

        # Final greedy pass: from every anchor jump to the farthest visible
        # vertex of the (now short) polyline.
        way = [pts[keep[0]]]
        anchor = 0
        while anchor < len(keep) - 1:
            target = anchor + 1
            for cand in range(len(keep) - 1, anchor, -1):
                if self._segment_clear_2d(pts[keep[anchor]], pts[keep[cand]]):
                    target = cand
                    break
            way.append(pts[keep[target]])
            anchor = target
        return np.asarray(way, dtype=float)

    # ------------------------------------------------------------------ #
    # 3-D lifting and validation
    # ------------------------------------------------------------------ #
    def _lift(self, pts_2d: np.ndarray) -> np.ndarray:
        """Attach an altitude that varies linearly with the arc length."""
        pts_2d = np.asarray(pts_2d, dtype=float)
        if len(pts_2d) == 1:
            return np.column_stack((pts_2d, np.array([self.start[2]])))
        seg = np.linalg.norm(np.diff(pts_2d, axis=0), axis=1)
        arc = np.concatenate(([0.0], np.cumsum(seg)))
        total = arc[-1]
        z0, z1 = float(self.start[2]), float(self.goal[2])
        if total <= 1e-12:
            z = np.linspace(z0, z1, len(pts_2d))
        else:
            z = z0 + (z1 - z0) * arc / total
        z = np.clip(z, 0.0, self.space[2])
        return np.column_stack((pts_2d, z))

    def _point_free(self, point) -> bool:
        point = np.asarray(point, dtype=float)
        return not (self.env.is_outside(point) or self.env.is_collide(point))

    def _is_valid(self, path: np.ndarray) -> bool:
        """Sample the polyline densely and query the environment's checkers."""
        for a, b in zip(path[:-1], path[1:]):
            length = float(np.linalg.norm(b - a))
            n_samples = max(2, int(np.ceil(length / self.step)) + 1)
            for s in np.linspace(0.0, 1.0, n_samples):
                point = a + s * (b - a)
                if self.env.is_outside(point) or self.env.is_collide(point):
                    return False
        return True


# ---------------------------------------------------------------------- #
# Helpers shared by the analysis scripts
# ---------------------------------------------------------------------- #
def sample_polyline(path, step: float = 0.02) -> np.ndarray:
    """Sample a polyline at (approximately) constant arc-length spacing."""
    path = np.asarray(path, dtype=float)
    if len(path) == 1:
        return path.copy()
    chunks = [path[0][None, :]]
    for a, b in zip(path[:-1], path[1:]):
        length = float(np.linalg.norm(b - a))
        n = max(2, int(np.ceil(length / step)) + 1)
        s = np.linspace(0.0, 1.0, n)[1:, None]
        chunks.append(a + s * (b - a))
    return np.vstack(chunks)


def clearance(points, cylinders) -> np.ndarray:
    """Distance from every point to the nearest cylinder surface.

    Points above a cylinder top are not considered to collide with it (this
    mirrors ``FlightEnvironment.is_collide``).  Distances are negative for
    points inside a cylinder.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    cylinders = np.asarray(cylinders, dtype=float)
    if cylinders.size == 0:
        return np.full(len(points), np.inf)
    dx = points[:, 0][:, None] - cylinders[:, 0][None, :]
    dy = points[:, 1][:, None] - cylinders[:, 1][None, :]
    dist = np.hypot(dx, dy) - cylinders[:, 3][None, :]
    inside_height = (points[:, 2][:, None] >= 0.0) & (
        points[:, 2][:, None] <= cylinders[:, 2][None, :]
    )
    dist = np.where(inside_height, dist, np.inf)
    return dist.min(axis=1)


def min_clearance(points, cylinders) -> float:
    """Minimum clearance of a densely sampled polyline / trajectory."""
    return float(clearance(sample_polyline(points), cylinders).min())


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    from flight_environment import FlightEnvironment

    np.random.seed(0)
    environment = FlightEnvironment(50)
    planner = AStarPlanner(environment, (1, 2, 0), (18, 18, 3))
    planned_path = planner.plan()
    print(planner.stats)
    print(planned_path)
