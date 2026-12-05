r"""Swing-foot trajectories.

Horizontal motion uses a cubic Bezier curve with control points
:math:`(p_0, p_0, p_f, p_f)`, which reduces to
:math:`p(s) = p_0 + (p_f - p_0)(3s^2 - 2s^3)` and has zero velocity at lift-off
and touchdown. Height rises to the apex in the first half of swing and falls in
the second half along the same profile.
"""

from __future__ import annotations

import numpy as np


def bezier_blend(s: float) -> tuple[float, float]:
    """Blend factor and its derivative d/ds for the cubic Bezier above."""
    s = float(np.clip(s, 0.0, 1.0))
    return 3 * s * s - 2 * s**3, 6 * s - 6 * s * s


def swing_trajectory(
    p0: np.ndarray, pf: np.ndarray, s: float, height: float, duration: float
) -> tuple[np.ndarray, np.ndarray]:
    """Desired foot position and velocity at swing progress ``s`` in [0, 1]."""
    b, db = bezier_blend(s)
    pos = p0 + (pf - p0) * b
    vel = (pf - p0) * db / duration
    apex = max(p0[2], pf[2]) + height
    if s < 0.5:
        bz, dbz = bezier_blend(2 * s)
        pos[2] = p0[2] + (apex - p0[2]) * bz
        vel[2] = (apex - p0[2]) * dbz * 2 / duration
    else:
        bz, dbz = bezier_blend(2 * s - 1)
        pos[2] = apex + (pf[2] - apex) * bz
        vel[2] = (pf[2] - apex) * dbz * 2 / duration
    return pos, vel
