r"""Raibert-style foot placement.

.. math::

    p_f = p_{hip}(t_{td}) + \frac{T_{st}}{2} v_{cmd} + k_v (v - v_{cmd})
          + \frac{1}{2}\sqrt{\frac{h}{g}}\, (v \times \omega_{cmd})

The first term puts the foot under the shoulder at touchdown, the second makes
the stance foot sweep symmetrically about it, the third is Raibert's velocity
feedback and the last compensates centripetal acceleration when turning.
"""

from __future__ import annotations

import numpy as np

from quadlab.dynamics import rz
from quadlab.params import GRAVITY


def raibert_foothold(
    body_pos: np.ndarray,
    yaw: float,
    vel_world: np.ndarray,
    vcmd_world: np.ndarray,
    yaw_rate_cmd: float,
    foot_offset_body: np.ndarray,
    t_remaining: float,
    stance_time: float,
    height: float,
    ground_z: float,
    k_v: float = 0.08,
    max_offset: float = 0.18,
) -> np.ndarray:
    """World-frame touchdown target of one foot (foot-centre height = ground_z)."""
    yaw_td = yaw + yaw_rate_cmd * t_remaining
    hip_td = body_pos[:2] + vcmd_world[:2] * t_remaining + (rz(yaw_td) @ foot_offset_body)[:2]
    off = 0.5 * stance_time * vcmd_world[:2] + k_v * (vel_world[:2] - vcmd_world[:2])
    off += 0.5 * np.sqrt(max(height, 0.05) / GRAVITY) * np.cross(vel_world, [0.0, 0.0, yaw_rate_cmd])[:2]
    norm = np.linalg.norm(off)
    if norm > max_offset:
        off *= max_offset / norm
    return np.array([hip_td[0] + off[0], hip_td[1] + off[1], ground_z])
