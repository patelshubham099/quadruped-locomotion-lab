r"""Convex model-predictive control on the single-rigid-body model.

Follows Di Carlo, Wensing, Katz, Bledt and Kim, "Dynamic Locomotion in the MIT
Cheetah 3 Through Convex Model-Predictive Control" (IROS 2018). The SRB model
is discretised exactly (matrix exponential) and the horizon is condensed:

.. math::

    X = A_{qp} x_0 + B_{qp} U,\qquad
    \min_U (X - X_{ref})^\top L (X - X_{ref}) + \alpha \lVert U - U_{ref} \rVert^2

where :math:`U_{ref}` shares the body weight equally among the planned stance
feet (a small change from the paper, which regularises towards zero force),
subject to the friction pyramid and the gait's contact schedule
(:math:`f_i = 0` for feet planned to be in swing). This is a dense QP with
:math:`12N` variables, solved with OSQP and warm-started between calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quadlab.dynamics import discretize_srb, srb_matrices
from quadlab.params import GRAVITY
from quadlab.qp import friction_bounds, friction_constraints, solve_qp


def _default_weights() -> np.ndarray:
    #               roll pitch yaw   x    y    z   wx   wy   wz   vx   vy   vz   g
    return np.array([5.0, 5.0, 10.0, 5.0, 5.0, 50.0, 0.5, 0.5, 0.5, 1.0, 1.0, 0.5, 0.0])


@dataclass
class MPCConfig:
    horizon: int = 12
    dt: float = 0.024
    mu: float = 0.6
    fz_max: float = 180.0
    alpha: float = 4e-5
    weights: np.ndarray = field(default_factory=_default_weights)


class ConvexMPC:
    def __init__(self, mass: float, inertia_body: np.ndarray, cfg: MPCConfig | None = None) -> None:
        self.cfg = cfg or MPCConfig()
        self.m = mass
        self.inertia = inertia_body
        self.last = np.zeros((4, 3))
        self.last_plan: np.ndarray | None = None
        self.solve_count = 0
        self.fail_count = 0

    def solve(self, x0: np.ndarray, x_ref: np.ndarray, contact_table: np.ndarray, r_feet: np.ndarray) -> np.ndarray:
        """Return the (4, 3) world-frame forces to apply now.

        ``x0`` (13,), ``x_ref`` (N, 13), ``contact_table`` (N, 4), ``r_feet`` (4, 3).
        """
        cfg = self.cfg
        n = cfg.horizon
        a_c, b_c = srb_matrices(x0[2], r_feet, self.m, self.inertia)
        a_d, b_d = discretize_srb(a_c, b_c, cfg.dt)
        nx, nu = 13, 12
        a_qp = np.zeros((nx * n, nx))
        powers = [np.eye(nx)]
        for _ in range(n):
            powers.append(a_d @ powers[-1])
        ab = [p_ @ b_d for p_ in powers[:n]]
        b_qp = np.zeros((nx * n, nu * n))
        for i in range(n):
            a_qp[nx * i : nx * (i + 1)] = powers[i + 1]
            for j in range(i + 1):
                b_qp[nx * i : nx * (i + 1), nu * j : nu * (j + 1)] = ab[i - j]
        # Forces of feet planned to be in swing are zero: drop those columns so
        # the QP only carries the forces that can be non-zero.
        active = np.repeat(np.asarray(contact_table, bool).ravel(), 3)
        u = np.zeros(nu * n)
        self.solve_count += 1
        if not active.any():
            self.last = np.zeros((4, 3))
            return self.last.copy()
        b_red = b_qp[:, active]
        lw = np.tile(cfg.weights, n)
        bl = b_red * lw[:, None]
        hess = 2 * (b_red.T @ bl + cfg.alpha * np.eye(b_red.shape[1]))
        err0 = a_qp @ x0 - x_ref.ravel()
        # Regularise towards the weight-sharing force (not towards zero), which
        # removes the end-of-horizon sag a plain alpha*||U||^2 term causes.
        table = np.asarray(contact_table, bool)
        f_ref = np.zeros((n, 4, 3))
        n_st = np.maximum(table.sum(axis=1), 1)
        f_ref[:, :, 2] = (self.m * GRAVITY / n_st)[:, None] * table
        grad = 2 * bl.T @ err0 - 2 * cfg.alpha * f_ref.reshape(-1)[active]
        n_feet = int(active.sum() // 3)
        lo, hi = friction_bounds(np.ones(n_feet, bool), 0.0, cfg.fz_max)
        u_red = solve_qp(hess, grad, friction_constraints(n_feet, cfg.mu), lo, hi)
        if u_red is None:
            self.fail_count += 1
            return self.last.copy()
        u[active] = u_red
        self.last = u[:12].reshape(4, 3)
        self.last_plan = (a_qp @ x0 + b_qp @ u).reshape(n, nx)
        return self.last.copy()


def make_state(rpy: np.ndarray, pos: np.ndarray, omega_world: np.ndarray, vel: np.ndarray) -> np.ndarray:
    return np.concatenate([rpy, pos, omega_world, vel, [GRAVITY]])
