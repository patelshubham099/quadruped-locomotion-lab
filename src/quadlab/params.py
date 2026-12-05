"""Robot parameters for the QL-12 quadruped.

All units are SI (m, kg, s, N, N*m, rad). The proportions are in the same class
as research robot dogs such as the MIT Mini Cheetah or Unitree Go1, but the
numbers are this project's own design, not a copy of any commercial robot.

Frames
------
* Body frame: x forward, y left, z up, origin at the trunk centre.
* Leg order everywhere: FL, FR, RL, RR (front-left, front-right, rear-left, rear-right).
* Joint order per leg: hip abduction/adduction (about x), hip flexion (about y),
  knee (about y). The 12-vector of joints is ``[FL_abd, FL_hip, FL_knee, FR_abd, ...]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEG_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")
JOINT_NAMES: tuple[str, ...] = ("abd", "hip", "knee")
GRAVITY = 9.81


def _default_side() -> np.ndarray:
    return np.array([1.0, -1.0, 1.0, -1.0])


def _default_front() -> np.ndarray:
    return np.array([1.0, 1.0, -1.0, -1.0])


@dataclass(frozen=True)
class RobotParams:
    """Geometry, mass and actuator data for the quadruped."""

    name: str = "QL-12"
    # trunk
    trunk_mass: float = 5.2
    trunk_size: tuple[float, float, float] = (0.38, 0.12, 0.10)  # full box lengths
    # leg geometry
    hip_x: float = 0.1881  # hip abduction axis, forward offset from trunk centre
    hip_y: float = 0.04675  # hip abduction axis, lateral offset from trunk centre
    l_abd: float = 0.08  # lateral offset abduction axis -> thigh (hip flexion) joint
    l_thigh: float = 0.213
    l_calf: float = 0.213
    foot_radius: float = 0.02
    # link masses (calf includes the foot)
    m_hip: float = 0.55
    m_thigh: float = 0.85
    m_calf: float = 0.16
    # joint limits
    abd_range: tuple[float, float] = (-0.80, 0.80)
    hip_range: tuple[float, float] = (-1.20, 3.40)
    knee_range: tuple[float, float] = (-2.70, -0.60)
    # actuator (motor + single-stage planetary, see quadlab.actuator)
    torque_limit: float = 33.5  # joint-side peak torque [N*m]
    speed_limit: float = 27.3  # joint-side no-load speed [rad/s] (see actuator.py)
    gear_ratio: float = 9.0
    rotor_inertia: float = 6.0e-5  # motor rotor inertia [kg*m^2]
    joint_damping: float = 0.02  # viscous damping at the joint [N*m*s/rad]
    # environment
    friction: float = 0.8
    # nominal standing posture
    nominal_height: float = 0.30  # trunk centre above ground [m]
    side: np.ndarray = field(default_factory=_default_side)
    front: np.ndarray = field(default_factory=_default_front)

    # ------------------------------------------------------------------ derived
    @property
    def leg_mass(self) -> float:
        return self.m_hip + self.m_thigh + self.m_calf

    @property
    def total_mass(self) -> float:
        return self.trunk_mass + 4.0 * self.leg_mass

    @property
    def armature(self) -> float:
        """Reflected rotor inertia at the joint, J_r * N^2 [kg*m^2]."""
        return self.rotor_inertia * self.gear_ratio**2

    @property
    def leg_reach(self) -> float:
        return self.l_thigh + self.l_calf

    def hip_offsets(self) -> np.ndarray:
        """(4, 3) positions of the abduction axes in the body frame."""
        return np.stack([np.array([f * self.hip_x, s * self.hip_y, 0.0]) for f, s in zip(self.front, self.side)])

    def nominal_foot_offsets(self) -> np.ndarray:
        """(4, 3) nominal foot positions in the body frame (directly under the thighs)."""
        feet = self.hip_offsets().copy()
        feet[:, 1] += self.side * self.l_abd
        feet[:, 2] = -(self.nominal_height - self.foot_radius)
        return feet

    def trunk_inertia(self) -> np.ndarray:
        """Diagonal inertia of the trunk modelled as a solid box [kg*m^2]."""
        a, b, c = self.trunk_size
        m = self.trunk_mass
        return np.diag([m * (b**2 + c**2) / 12, m * (a**2 + c**2) / 12, m * (a**2 + b**2) / 12])
