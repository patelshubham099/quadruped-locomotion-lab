r"""Leg kinematics: forward kinematics, analytic inverse kinematics and the foot Jacobian.

For one leg with side sign :math:`s` (+1 left, -1 right) and joint angles
:math:`q = (q_1, q_2, q_3)` (abduction, hip, knee), the foot position relative
to the abduction axis, expressed in the body frame, is

.. math::

    p = R_x(q_1)\begin{bmatrix} -l_2 \sin q_2 - l_3 \sin(q_2+q_3) \\ s\,l_1 \\
        -l_2 \cos q_2 - l_3 \cos(q_2+q_3)\end{bmatrix}

with :math:`l_1` the abduction offset, :math:`l_2` the thigh and :math:`l_3`
the calf length. The derivation and the inverse are written out in
``docs/calculations.md``.
"""

from __future__ import annotations

import numpy as np

from quadlab.params import RobotParams


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def leg_fk(q: np.ndarray, side: float, p: RobotParams) -> np.ndarray:
    """Foot position relative to the abduction axis (body-frame axes)."""
    q1, q2, q3 = q
    l1, l2, l3 = p.l_abd, p.l_thigh, p.l_calf
    v = np.array([-l2 * np.sin(q2) - l3 * np.sin(q2 + q3), side * l1, -l2 * np.cos(q2) - l3 * np.cos(q2 + q3)])
    return _rx(q1) @ v


def knee_position(q: np.ndarray, side: float, p: RobotParams) -> np.ndarray:
    """Knee position relative to the abduction axis."""
    q1, q2, _ = q
    v = np.array([-p.l_thigh * np.sin(q2), side * p.l_abd, -p.l_thigh * np.cos(q2)])
    return _rx(q1) @ v


def thigh_joint_position(q: np.ndarray, side: float, p: RobotParams) -> np.ndarray:
    """Hip-flexion joint position relative to the abduction axis."""
    return _rx(q[0]) @ np.array([0.0, side * p.l_abd, 0.0])


def leg_jacobian(q: np.ndarray, side: float, p: RobotParams) -> np.ndarray:
    """3x3 analytic Jacobian dp/dq of :func:`leg_fk`."""
    q1, q2, q3 = q
    l1, l2, l3 = p.l_abd, p.l_thigh, p.l_calf
    s2, c2 = np.sin(q2), np.cos(q2)
    s23, c23 = np.sin(q2 + q3), np.cos(q2 + q3)
    v = np.array([-l2 * s2 - l3 * s23, side * l1, -l2 * c2 - l3 * c23])
    c1, s1 = np.cos(q1), np.sin(q1)
    r = _rx(q1)
    d1 = np.array([0.0, -s1 * v[1] - c1 * v[2], c1 * v[1] - s1 * v[2]])
    d2 = r @ np.array([-l2 * c2 - l3 * c23, 0.0, l2 * s2 + l3 * s23])
    d3 = r @ np.array([-l3 * c23, 0.0, l3 * s23])
    return np.column_stack([d1, d2, d3])


def leg_ik(pos: np.ndarray, side: float, p: RobotParams) -> np.ndarray:
    """Analytic inverse kinematics (knee-backward branch, knee angle < 0).

    Targets outside the workspace are clipped to the reachable boundary.
    """
    x, y, z = pos
    l1, l2, l3 = p.l_abd, p.l_thigh, p.l_calf
    r2 = y * y + z * z
    big_l = np.sqrt(max(r2 - l1 * l1, 1e-9))
    q1 = np.arctan2(z, y) - np.arctan2(-big_l, side * l1)
    q1 = (q1 + np.pi) % (2 * np.pi) - np.pi
    d2 = x * x + big_l * big_l
    cos_k = (d2 - l2 * l2 - l3 * l3) / (2 * l2 * l3)
    q3 = -np.arccos(np.clip(cos_k, -1.0, 1.0))
    q2 = np.arctan2(-x, big_l) - np.arctan2(l3 * np.sin(q3), l2 + l3 * np.cos(q3))
    return np.array([q1, q2, q3])


def foot_positions_body(q12: np.ndarray, p: RobotParams) -> np.ndarray:
    """(4, 3) foot positions relative to the trunk centre, body frame."""
    hips = p.hip_offsets()
    q = np.asarray(q12).reshape(4, 3)
    return np.stack([hips[i] + leg_fk(q[i], p.side[i], p) for i in range(4)])


def leg_jacobians(q12: np.ndarray, p: RobotParams) -> np.ndarray:
    """(4, 3, 3) stack of the four leg Jacobians."""
    q = np.asarray(q12).reshape(4, 3)
    return np.stack([leg_jacobian(q[i], p.side[i], p) for i in range(4)])


def nominal_joint_angles(p: RobotParams) -> np.ndarray:
    """12 joint angles that put every foot at its nominal standing position."""
    hips = p.hip_offsets()
    feet = p.nominal_foot_offsets()
    return np.concatenate([leg_ik(feet[i] - hips[i], p.side[i], p) for i in range(4)])


def manipulability(q: np.ndarray, side: float, p: RobotParams) -> float:
    """Yoshikawa manipulability sqrt(det(J J^T)); goes to zero at singularities."""
    j = leg_jacobian(q, side, p)
    return float(np.sqrt(max(np.linalg.det(j @ j.T), 0.0)))


def _point_jacobian(q: np.ndarray, la: float, lb: float, lat: float) -> np.ndarray:
    """Jacobian of R_x(q1) [-la s2 - lb s23, lat, -la c2 - lb c23] w.r.t. q."""
    q1, q2, q3 = q
    s2, c2 = np.sin(q2), np.cos(q2)
    s23, c23 = np.sin(q2 + q3), np.cos(q2 + q3)
    vy, vz = lat, -la * c2 - lb * c23
    c1, s1 = np.cos(q1), np.sin(q1)
    j = np.empty((3, 3))
    j[:, 0] = (0.0, -s1 * vy - c1 * vz, c1 * vy - s1 * vz)
    a2x, a2z = -la * c2 - lb * c23, la * s2 + lb * s23
    a3x, a3z = -lb * c23, lb * s23
    j[:, 1] = (a2x, -s1 * a2z, c1 * a2z)
    j[:, 2] = (a3x, -s1 * a3z, c1 * a3z)
    return j


def leg_link_coms(q: np.ndarray, side: float, p: RobotParams) -> np.ndarray:
    """(3, 3) CoM positions of the hip, thigh and calf links relative to the abduction axis."""
    from quadlab.model import link_inertials

    inert = link_inertials(p)
    q1, q2, q3 = q
    r1 = _rx(q1)
    c2, s2, c23, s23 = np.cos(q2), np.sin(q2), np.cos(q2 + q3), np.sin(q2 + q3)
    hip = r1 @ (inert["hip"][1] * np.array([1.0, side, 1.0]))
    a_t = -inert["thigh"][1][2]
    a_c = -inert["calf"][1][2]
    thigh = r1 @ np.array([-a_t * s2, side * p.l_abd, -a_t * c2])
    calf = r1 @ np.array([-p.l_thigh * s2 - a_c * s23, side * p.l_abd, -p.l_thigh * c2 - a_c * c23])
    return np.stack([hip, thigh, calf])


def leg_gravity_torque(q: np.ndarray, side: float, gravity_body: np.ndarray, p: RobotParams) -> np.ndarray:
    r"""Joint torques that hold one leg's own weight, :math:`\tau_g = -\sum_k J_{c,k}^\top m_k g`.

    ``gravity_body`` is the gravity vector expressed in the body frame, ``R^T [0, 0, -9.81]``.
    The CoM Jacobians are analytic (same structure as :func:`leg_jacobian`).
    """
    a_hip = 0.5 * p.l_abd  # hip-link CoM lateral offset (see model.link_inertials)
    a_t = 0.5 * p.l_thigh
    a_c = 0.55 * p.l_calf
    tau = -p.m_hip * _point_jacobian(q, 0.0, 0.0, side * a_hip).T @ gravity_body
    tau -= p.m_thigh * _point_jacobian(q, a_t, 0.0, side * p.l_abd).T @ gravity_body
    tau -= p.m_calf * _point_jacobian(q, p.l_thigh, a_c, side * p.l_abd).T @ gravity_body
    return tau
