"""Support polygon and static stability margin.

The static stability margin (SSM) is the signed shortest distance from the
ground projection of the CoM (or the ZMP) to the edges of the support polygon:
positive inside (statically stable), negative outside.
"""

from __future__ import annotations

import numpy as np


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull of 2D points (Andrew's monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points)[:, :2]})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper: list[tuple[float, float]] = []
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return np.array(lower[:-1] + upper[:-1])


def support_polygon(feet_world: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """Convex hull of the feet in contact (ground projection)."""
    return convex_hull(np.asarray(feet_world)[np.asarray(contact, dtype=bool), :2])


def _segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = np.clip(np.dot(pt - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(pt - (a + t * ab)))


def stability_margin(point_xy: np.ndarray, polygon: np.ndarray) -> float:
    """Signed distance from ``point_xy`` to the polygon boundary (+ inside)."""
    pt = np.asarray(point_xy, dtype=float)[:2]
    poly = np.asarray(polygon, dtype=float)
    if len(poly) == 0:
        return -np.inf
    if len(poly) == 1:
        return -float(np.linalg.norm(pt - poly[0]))
    if len(poly) == 2:
        return -_segment_distance(pt, poly[0], poly[1])
    n = len(poly)
    dists = [_segment_distance(pt, poly[k], poly[(k + 1) % n]) for k in range(n)]
    inside = all(
        (poly[(k + 1) % n, 0] - poly[k, 0]) * (pt[1] - poly[k, 1])
        - (poly[(k + 1) % n, 1] - poly[k, 1]) * (pt[0] - poly[k, 0])
        >= 0
        for k in range(n)
    )
    d = min(dists)
    return d if inside else -d


def polygon_area(polygon: np.ndarray) -> float:
    poly = np.asarray(polygon)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
