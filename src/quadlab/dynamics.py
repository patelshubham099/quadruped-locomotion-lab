r"""Floating-base and centroidal dynamics helpers.

* :func:`composite_rigid_body` lumps the whole robot into one rigid body
  (mass, CoM, inertia about the CoM) for a given joint configuration.
* :func:`srb_matrices` builds the linear single-rigid-body (SRB) model used by
  the convex MPC (Di Carlo et al., 2018):

.. math::

    \dot{\Theta} \approx R_z(\psi)^\top \omega,\quad \dot p = v,\quad
    \dot\omega = \hat I^{-1} \sum_i r_i \times f_i,\quad
    \dot v = \frac{1}{m}\sum_i f_i + g
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from quadlab.kinematics import _rx
from quadlab.model import link_inertials
from quadlab.params import GRAVITY, RobotParams


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def link_frames(q12: np.ndarray, p: RobotParams) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(mass, CoM position, inertia tensor) of every body in the trunk frame."""
    inert = link_inertials(p)
    out = [(p.trunk_mass, np.zeros(3), p.trunk_inertia())]
    q = np.asarray(q12).reshape(4, 3)
    for i, hip in enumerate(p.hip_offsets()):
        s = p.side[i]
        q1, q2, q3 = q[i]
        r_hip = _rx(q1)
        r_thigh = r_hip @ _ry(q2)
        r_calf = r_thigh @ _ry(q3)
        o_thigh = hip + r_hip @ np.array([0.0, s * p.l_abd, 0.0])
        o_calf = o_thigh + r_thigh @ np.array([0.0, 0.0, -p.l_thigh])
        for name, rot, org in (("hip", r_hip, hip), ("thigh", r_thigh, o_thigh), ("calf", r_calf, o_calf)):
            m, com, ii = inert[name]
            if name == "hip":
                com = com * np.array([1.0, s, 1.0])
            out.append((m, org + rot @ com, rot @ np.diag(ii) @ rot.T))
    return out


def composite_rigid_body(q12: np.ndarray, p: RobotParams) -> tuple[float, np.ndarray, np.ndarray]:
    """Total mass, CoM (trunk frame) and inertia about the CoM of the whole robot."""
    bodies = link_frames(q12, p)
    m = sum(b[0] for b in bodies)
    com = np.sum([b[0] * b[1] for b in bodies], axis=0) / m
    inertia = np.zeros((3, 3))
    for mi, ci, ii in bodies:
        d = ci - com
        inertia += ii + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return float(m), com, inertia


def control_inertia(q12: np.ndarray, p: RobotParams, leg_fraction: float = 0.25) -> np.ndarray:
    """Inertia used by the SRB controllers.

    The trunk and hip modules rotate rigidly with the body and count fully. The
    thighs and calves do not: stance legs are pinned to the ground and swing
    legs are servoed, so only ``leg_fraction`` of their (parallel-axis) inertia
    is felt by the body. Using the full composite inertia overestimates roll
    inertia ~4x and makes the MPC over-react; using none under-estimates it.
    0.25 came out of a sweep (docs/calculations.md, "Which inertia for the SRB model").
    """
    bodies = link_frames(q12, p)
    _, com, _ = composite_rigid_body(q12, p)
    inertia = np.zeros((3, 3))
    for k, (mi, ci, ii) in enumerate(bodies):
        w = 1.0 if (k == 0 or (k - 1) % 3 == 0) else leg_fraction
        d = ci - com
        inertia += w * (ii + mi * (d @ d * np.eye(3) - np.outer(d, d)))
    return inertia


def srb_matrices(
    yaw: float, r_feet: np.ndarray, mass: float, inertia_body: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time SRB model x_dot = A x + B f.

    State (13): roll, pitch, yaw, p (3), omega_world (3), v (3), g.
    Input (12): world-frame ground reaction forces of the four feet.
    ``r_feet`` (4, 3): foot positions relative to the CoM, world frame.
    """
    a = np.zeros((13, 13))
    r = rz(yaw)
    a[0:3, 6:9] = r.T
    a[3:6, 9:12] = np.eye(3)
    a[11, 12] = -1.0
    i_world = r @ inertia_body @ r.T
    i_inv = np.linalg.inv(i_world)
    b = np.zeros((13, 12))
    for k in range(4):
        b[6:9, 3 * k : 3 * k + 3] = i_inv @ skew(r_feet[k])
        b[9:12, 3 * k : 3 * k + 3] = np.eye(3) / mass
    return a, b


def discretize_srb(a: np.ndarray, b: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact ZOH discretisation for the SRB model, whose A is nilpotent (A^3 = 0).

    exp(A dt) = I + A dt + A^2 dt^2 / 2 and B_d = (I dt + A dt^2 / 2 + A^2 dt^3 / 6) B,
    which equals :func:`discretize` to machine precision but is ~50x faster.
    """
    a2 = a @ a
    eye = np.eye(a.shape[0])
    return eye + a * dt + a2 * (dt * dt / 2), (eye * dt + a * (dt * dt / 2) + a2 * (dt**3 / 6)) @ b


def discretize(a: np.ndarray, b: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretisation via the matrix exponential (general A)."""
    n, m = b.shape
    big = np.zeros((n + m, n + m))
    big[:n, :n] = a
    big[:n, n:] = b
    e = expm(big * dt)
    return e[:n, :n], e[:n, n:]


def zmp_from_com(com: np.ndarray, com_acc: np.ndarray, ground_z: float = 0.0) -> np.ndarray:
    """Zero-moment point of the cart-table (point-mass) model on flat ground."""
    h = com[2] - ground_z
    return com[:2] - h / GRAVITY * com_acc[:2]
