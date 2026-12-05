"""Navigation: occupancy grid, A* path planning and pure-pursuit path following.

The planner turns a goal into body-velocity commands for the locomotion
controller, closing the loop: map -> path -> (vx, yaw rate) -> gait -> torques.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

import numpy as np

from quadlab.controller import Command
from quadlab.model import Box


@dataclass
class GridMap:
    occ: np.ndarray  # (ny, nx) bool, True = blocked (already inflated)
    origin: tuple[float, float]  # world (x, y) of cell (0, 0) centre
    res: float

    @classmethod
    def from_boxes(
        cls,
        boxes: list[Box],
        bounds: tuple[float, float, float, float] = (-0.6, 5.2, -1.6, 1.8),
        res: float = 0.05,
        inflate: float = 0.30,
    ) -> GridMap:
        x0, x1, y0, y1 = bounds
        nx, ny = round((x1 - x0) / res) + 1, round((y1 - y0) / res) + 1
        xs = x0 + np.arange(nx) * res
        ys = y0 + np.arange(ny) * res
        gx, gy = np.meshgrid(xs, ys)
        occ = np.zeros((ny, nx), bool)
        for b in boxes:
            c, s = np.cos(-b.yaw), np.sin(-b.yaw)
            lx = c * (gx - b.x) - s * (gy - b.y)
            ly = s * (gx - b.x) + c * (gy - b.y)
            dx = np.maximum(np.abs(lx) - b.hx, 0.0)
            dy = np.maximum(np.abs(ly) - b.hy, 0.0)
            occ |= np.hypot(dx, dy) <= inflate
        return cls(occ, (x0, y0), res)

    def to_cell(self, xy: np.ndarray | tuple[float, float]) -> tuple[int, int]:
        ix = round((xy[0] - self.origin[0]) / self.res)
        iy = round((xy[1] - self.origin[1]) / self.res)
        return iy, ix

    def to_world(self, cell: tuple[int, int]) -> np.ndarray:
        return np.array([self.origin[0] + cell[1] * self.res, self.origin[1] + cell[0] * self.res])

    def free(self, cell: tuple[int, int]) -> bool:
        iy, ix = cell
        return 0 <= iy < self.occ.shape[0] and 0 <= ix < self.occ.shape[1] and not self.occ[iy, ix]

    def line_free(self, a: np.ndarray, b: np.ndarray) -> bool:
        n = int(np.ceil(np.linalg.norm(b - a) / (0.5 * self.res))) + 1
        return all(self.free(self.to_cell(a + (b - a) * t)) for t in np.linspace(0.0, 1.0, n))


def astar(grid: GridMap, start: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
    """8-connected A* with the octile-distance heuristic. Returns world waypoints."""
    s, g = grid.to_cell(start), grid.to_cell(goal)
    if not grid.free(s) or not grid.free(g):
        raise ValueError("start or goal is inside an (inflated) obstacle")

    def h(c: tuple[int, int]) -> float:
        dy, dx = abs(c[0] - g[0]), abs(c[1] - g[1])
        return (dx + dy) + (np.sqrt(2) - 2) * min(dx, dy)

    moves = [(dy, dx, float(np.hypot(dy, dx))) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    open_set: list[tuple[float, tuple[int, int]]] = [(h(s), s)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    cost = {s: 0.0}
    closed: set[tuple[int, int]] = set()
    while open_set:
        _, cur = heapq.heappop(open_set)
        if cur == g:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return [grid.to_world(c) for c in reversed(path)]
        if cur in closed:
            continue
        closed.add(cur)
        for dy, dx, w in moves:
            nb = (cur[0] + dy, cur[1] + dx)
            if not grid.free(nb):
                continue
            new = cost[cur] + w
            if new < cost.get(nb, np.inf):
                cost[nb] = new
                came[nb] = cur
                heapq.heappush(open_set, (new + h(nb), nb))
    raise ValueError("no path found")


def shortcut(grid: GridMap, path: list[np.ndarray]) -> list[np.ndarray]:
    """Greedy line-of-sight smoothing: keep only the waypoints needed to stay collision free."""
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not grid.line_free(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def densify(path: list[np.ndarray], step: float = 0.05) -> np.ndarray:
    pts = [path[0]]
    for a, b in itertools.pairwise(path):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(pts)


class PurePursuit:
    r"""Pure pursuit: steer towards a look-ahead point on the path.

    For a look-ahead point at bearing :math:`\alpha` and distance :math:`L_d`,
    the arc through it has curvature :math:`\kappa = 2\sin\alpha / L_d`, so the
    yaw-rate command is :math:`\omega = v\,\kappa`.
    """

    def __init__(
        self,
        path: np.ndarray,
        lookahead: float = 0.45,
        speed: float = 0.5,
        max_yaw_rate: float = 1.2,
        goal_tol: float = 0.12,
        gait: str = "trot",
    ) -> None:
        self.path = np.asarray(path)
        self.ld, self.v, self.wmax, self.tol, self.gait = lookahead, speed, max_yaw_rate, goal_tol, gait
        self.idx = 0
        self.done = False
        self.target = self.path[0]

    def command(self, pos: np.ndarray, yaw: float) -> Command:
        xy = np.asarray(pos)[:2]
        goal = self.path[-1]
        if np.linalg.norm(goal - xy) < self.tol or self.done:
            self.done = True
            return Command(gait="stand")
        d = np.linalg.norm(self.path[self.idx :] - xy, axis=1)
        self.idx += int(np.argmin(d))
        ahead = np.flatnonzero(np.linalg.norm(self.path[self.idx :] - xy, axis=1) >= self.ld)
        self.target = self.path[self.idx + ahead[0]] if len(ahead) else goal
        dx, dy = self.target - xy
        alpha = np.arctan2(dy, dx) - yaw
        alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
        dist = float(np.linalg.norm(goal - xy))
        v = self.v * min(1.0, dist / 0.6) * max(0.0, np.cos(alpha)) ** 2
        v = max(v, 0.08) if abs(alpha) < 1.0 else 0.0
        ld = max(np.hypot(dx, dy), 1e-3)
        w = 2.0 * max(v, 0.25) * np.sin(alpha) / ld
        return Command(vx=float(v), yaw_rate=float(np.clip(w, -self.wmax, self.wmax)), gait=self.gait)
