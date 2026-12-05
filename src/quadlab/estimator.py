r"""Body state estimator: IMU + leg kinematics fused in a linear Kalman filter.

Based on the Cheetah 3 estimator (Bledt et al., IROS 2018). The orientation
comes from the IMU attitude filter; this filter estimates

.. math:: x = [p,\ v,\ p_{f,1},\dots,p_{f,4}] \in \mathbb{R}^{18}

**Predict** with the IMU acceleration :math:`a_w = R a_{imu} + g`:
:math:`p \leftarrow p + v\,dt + \tfrac12 a_w dt^2`, :math:`v \leftarrow v + a_w dt`,
feet constant.

**Update** with, for every leg,

* relative foot position :math:`p_{f,i} - p = R\,p^b_i(q)` (forward kinematics),
* foot velocity :math:`0 - v = R(\omega^b \times p^b_i + J_i \dot q_i)` (stance only),
* foot height :math:`p_{f,i,z} = r_{foot}` (stance only, flat-ground assumption).

Swing feet get a huge process noise, so they follow the kinematics freely and
are re-anchored where they touch down. Measurements of a leg near touchdown or
lift-off are down-weighted with a trust factor.
"""

from __future__ import annotations

import numpy as np

from quadlab.kinematics import foot_positions_body, leg_jacobians
from quadlab.params import GRAVITY, RobotParams


class LegInertialEstimator:
    def __init__(
        self,
        p: RobotParams,
        dt: float,
        sigma_acc: float = 0.5,
        sigma_foot_pos: float = 0.002,
        sigma_kin: float = 0.005,
        sigma_vel: float = 0.1,
        sigma_height: float = 0.005,
        flat_ground: bool = True,
    ) -> None:
        self.p, self.dt = p, dt
        self.sig = dict(acc=sigma_acc, foot=sigma_foot_pos, kin=sigma_kin, vel=sigma_vel, h=sigma_height)
        self.flat_ground = flat_ground
        self.x = np.zeros(18)
        self.P = np.eye(18) * 1e-3
        self.initialized = False
        rows = []
        for i in range(4):
            for k in range(3):  # relative foot position: p_f - p
                h = np.zeros(18)
                h[6 + 3 * i + k], h[k] = 1.0, -1.0
                rows.append(h)
            for k in range(3):  # stance foot velocity: -v
                h = np.zeros(18)
                h[3 + k] = -1.0
                rows.append(h)
            if flat_ground:  # stance foot height
                h = np.zeros(18)
                h[6 + 3 * i + 2] = 1.0
                rows.append(h)
        self._h = np.array(rows)

    def reset(self, pos: np.ndarray, rot: np.ndarray, q12: np.ndarray) -> None:
        self.x[:] = 0.0
        self.x[0:3] = pos
        feet = foot_positions_body(q12, self.p)
        for i in range(4):
            self.x[6 + 3 * i : 9 + 3 * i] = pos + rot @ feet[i]
        self.P = np.eye(18) * 1e-4
        self.initialized = True

    @property
    def position(self) -> np.ndarray:
        return self.x[0:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:6].copy()

    def step(
        self,
        rot: np.ndarray,
        gyro: np.ndarray,
        acc_imu: np.ndarray,
        q12: np.ndarray,
        qd12: np.ndarray,
        contact: np.ndarray,
        trust: np.ndarray,
    ) -> None:
        dt = self.dt
        # ---------------- predict
        a_w = rot @ acc_imu + np.array([0.0, 0.0, -GRAVITY])
        f = np.eye(18)
        f[0:3, 3:6] = np.eye(3) * dt
        self.x[0:3] += self.x[3:6] * dt + 0.5 * a_w * dt * dt
        self.x[3:6] += a_w * dt
        q = np.zeros((18, 18))
        q[0:3, 0:3] = np.eye(3) * (0.5 * dt * dt * self.sig["acc"]) ** 2 + np.eye(3) * 1e-8
        q[3:6, 3:6] = np.eye(3) * (dt * self.sig["acc"]) ** 2
        for i in range(4):
            sf = self.sig["foot"] if contact[i] else 10.0
            q[6 + 3 * i : 9 + 3 * i, 6 + 3 * i : 9 + 3 * i] = np.eye(3) * (sf**2) * dt
        self.P = f @ self.P @ f.T + q
        # ---------------- measurements (H is constant; only y and R change)
        hm = self._h
        feet_b = foot_positions_body(q12, self.p)
        jac = leg_jacobians(q12, self.p)
        qd = np.asarray(qd12).reshape(4, 3)
        tr = np.where(np.asarray(contact, bool), np.clip(trust, 1e-3, 1.0), 1e-3)
        y = np.zeros(hm.shape[0])
        rdiag = np.zeros(hm.shape[0])
        per = 7 if self.flat_ground else 6
        for i in range(4):
            b = per * i
            y[b : b + 3] = rot @ feet_b[i]
            y[b + 3 : b + 6] = rot @ (np.cross(gyro, feet_b[i]) + jac[i] @ qd[i])
            rdiag[b : b + 3] = self.sig["kin"] ** 2
            rdiag[b + 3 : b + 6] = (self.sig["vel"] / tr[i]) ** 2
            if self.flat_ground:
                y[b + 6] = self.p.foot_radius
                rdiag[b + 6] = (self.sig["h"] / tr[i]) ** 2
        r = np.diag(rdiag)
        innov = y - hm @ self.x
        s = hm @ self.P @ hm.T + r
        k_gain = np.linalg.solve(s, hm @ self.P).T
        self.x += k_gain @ innov
        ikh = np.eye(18) - k_gain @ hm
        self.P = ikh @ self.P @ ikh.T + k_gain @ r @ k_gain.T
        self.P = 0.5 * (self.P + self.P.T)


def stance_trust(stance_progress: np.ndarray, window: float = 0.15) -> np.ndarray:
    """Trust in [0, 1]: ramps up after touchdown and down before lift-off."""
    s = np.asarray(stance_progress)
    return np.clip(np.minimum(s, 1.0 - s) / window, 0.0, 1.0)
