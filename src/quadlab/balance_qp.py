r"""Quasi-static balance controller (QP force distribution).

A PD law on the body pose gives the desired linear and angular acceleration.
The stance-leg forces :math:`f` are then found from

.. math::

    \min_f\ (A f - b)^\top S (A f - b) + \alpha \lVert f \rVert^2
    \quad \text{s.t. friction pyramid, } f_z \in [f_{min}, f_{max}]

with :math:`A = \begin{bmatrix} I & \cdots & I \\ [r_1]_\times & \cdots & [r_4]_\times\end{bmatrix}`
and :math:`b = [m(\ddot p_d - g);\ I_w \dot\omega_d]` (Focchi et al., 2017; Bledt et al., 2018).
"""

from __future__ import annotations

import numpy as np

from quadlab.dynamics import skew
from quadlab.params import GRAVITY
from quadlab.qp import DenseQP, friction_bounds, friction_constraints


class BalanceQP:
    def __init__(
        self,
        mass: float,
        inertia_body: np.ndarray,
        mu: float = 0.6,
        fz_min: float = 5.0,
        fz_max: float = 180.0,
        alpha: float = 1e-3,
        kp_pos: tuple[float, float, float] = (60.0, 60.0, 400.0),
        kd_pos: tuple[float, float, float] = (20.0, 20.0, 40.0),
        kp_rot: tuple[float, float, float] = (300.0, 300.0, 100.0),
        kd_rot: tuple[float, float, float] = (20.0, 20.0, 10.0),
    ) -> None:
        self.m = mass
        self.inertia = inertia_body
        self.mu, self.fz_min, self.fz_max, self.alpha = mu, fz_min, fz_max, alpha
        self.kp_pos, self.kd_pos = np.array(kp_pos), np.array(kd_pos)
        self.kp_rot, self.kd_rot = np.array(kp_rot), np.array(kd_rot)
        self.s = np.diag([1.0, 1.0, 1.0, 10.0, 10.0, 5.0])
        self.qp = DenseQP(12, friction_constraints(4, mu))
        self.last = np.zeros(12)

    def solve(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        rot: np.ndarray,
        omega_world: np.ndarray,
        pos_ref: np.ndarray,
        vel_ref: np.ndarray,
        rot_ref: np.ndarray,
        omega_ref: np.ndarray,
        r_feet: np.ndarray,
        contact: np.ndarray,
    ) -> np.ndarray:
        acc_d = self.kp_pos * (pos_ref - pos) + self.kd_pos * (vel_ref - vel)
        r_err = rot_ref @ rot.T
        ang = 0.5 * np.array([r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]])
        alpha_d = self.kp_rot * ang + self.kd_rot * (omega_ref - omega_world)
        i_world = rot @ self.inertia @ rot.T
        b = np.concatenate([self.m * (acc_d + np.array([0.0, 0.0, GRAVITY])), i_world @ alpha_d])
        a = np.zeros((6, 12))
        for k in range(4):
            a[0:3, 3 * k : 3 * k + 3] = np.eye(3)
            a[3:6, 3 * k : 3 * k + 3] = skew(r_feet[k])
        hess = 2 * (a.T @ self.s @ a + self.alpha * np.eye(12))
        grad = -2 * a.T @ self.s @ b
        lo, hi = friction_bounds(contact, self.fz_min, self.fz_max)
        f = self.qp.solve(hess, grad, lo, hi)
        if f is not None:
            self.last = f
        return self.last.reshape(4, 3).copy()
