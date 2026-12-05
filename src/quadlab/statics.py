r"""Leg statics: the joint torques needed to hold a foot force.

By virtual work, a ground reaction force :math:`f` acting on the foot is balanced
by the joint torques :math:`\tau = -J^\top f` (with :math:`f` and :math:`J` in the
body frame). With the world-frame force :math:`f_w` and body rotation :math:`R`,
:math:`\tau = -J^\top R^\top f_w`.
"""

from __future__ import annotations

import numpy as np

from quadlab.kinematics import leg_jacobian, leg_jacobians
from quadlab.params import GRAVITY, RobotParams


def joint_torques_for_force(q: np.ndarray, side: float, force_body: np.ndarray, p: RobotParams) -> np.ndarray:
    """Joint torques that balance a ground reaction force on one foot."""
    return -leg_jacobian(q, side, p).T @ force_body


def all_leg_torques(q12: np.ndarray, forces_world: np.ndarray, rot: np.ndarray, p: RobotParams) -> np.ndarray:
    """12 joint torques for (4, 3) world-frame foot forces."""
    jac = leg_jacobians(q12, p)
    return np.concatenate([-jac[i].T @ (rot.T @ forces_world[i]) for i in range(4)])


def foot_force_from_torque(q: np.ndarray, side: float, tau: np.ndarray, p: RobotParams) -> np.ndarray:
    """Inverse statics: the ground force implied by measured joint torques."""
    return -np.linalg.solve(leg_jacobian(q, side, p).T, tau)


def static_stand_forces(foot_xy: np.ndarray, com_xy: np.ndarray, mass: float, stance: np.ndarray) -> np.ndarray:
    """Minimum-norm vertical forces of the stance feet that hold the robot still.

    Solves sum f_i = m g and sum f_i (p_i - c) = 0 (moment balance about the CoM)
    in the least-squares sense.
    """
    idx = np.flatnonzero(stance)
    a = np.vstack([np.ones(len(idx)), (foot_xy[idx] - com_xy).T])
    b = np.array([mass * GRAVITY, 0.0, 0.0])
    fz = np.linalg.lstsq(a, b, rcond=None)[0]
    out = np.zeros(len(stance))
    out[idx] = fz
    return out
