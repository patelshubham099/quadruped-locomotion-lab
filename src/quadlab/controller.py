"""Locomotion controller: gait scheduling, foot placement, swing control and stance forces.

Every control tick (500 Hz):

1. the gait scheduler decides which feet are in stance and which in swing;
2. swing feet get a Raibert foothold and a Bezier swing trajectory, tracked by a
   Cartesian PD law mapped to joint torques with ``tau = J^T F``;
3. stance feet get ground reaction forces from the convex MPC (every 30 ms) or,
   while standing, from the balance QP; they are mapped to joint torques with
   ``tau = -J^T R^T f``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quadlab.balance_qp import BalanceQP
from quadlab.dynamics import composite_rigid_body, control_inertia, rz
from quadlab.foothold import raibert_foothold
from quadlab.gait import GaitScheduler
from quadlab.kinematics import foot_positions_body, leg_gravity_torque, leg_jacobians, nominal_joint_angles
from quadlab.mpc import ConvexMPC, MPCConfig, make_state
from quadlab.params import GRAVITY, RobotParams
from quadlab.swing import swing_trajectory


def rot_to_rpy(r: np.ndarray) -> np.ndarray:
    """ZYX Euler angles (roll, pitch, yaw) of a rotation matrix."""
    return np.array(
        [np.arctan2(r[2, 1], r[2, 2]), -np.arcsin(np.clip(r[2, 0], -1.0, 1.0)), np.arctan2(r[1, 0], r[0, 0])]
    )


def rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    cr, sr = np.cos(rpy[0]), np.sin(rpy[0])
    cp, sp = np.cos(rpy[1]), np.sin(rpy[1])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return rz(rpy[2]) @ ry @ rx


@dataclass
class Command:
    """High-level command, body frame velocities."""

    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    gait: str = "trot"
    height: float | None = None
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0  # body yaw offset while standing


@dataclass
class RobotState:
    pos: np.ndarray
    vel: np.ndarray  # world frame
    rot: np.ndarray  # body -> world
    omega: np.ndarray  # body frame angular velocity
    q: np.ndarray
    qd: np.ndarray


@dataclass
class ControllerConfig:
    kp_swing: np.ndarray = field(default_factory=lambda: np.array([700.0, 700.0, 700.0]))
    kd_swing: np.ndarray = field(default_factory=lambda: np.array([18.0, 18.0, 18.0]))
    max_acc: float = 1.5  # command ramp [m/s^2]
    max_yaw_acc: float = 4.0  # [rad/s^2]
    k_raibert: float = 0.08
    terrain_adaptive: bool = True


class LocomotionController:
    def __init__(
        self,
        p: RobotParams,
        dt: float,
        mpc_cfg: MPCConfig | None = None,
        cfg: ControllerConfig | None = None,
    ) -> None:
        self.p, self.dt = p, dt
        self.cfg = cfg or ControllerConfig()
        q0 = nominal_joint_angles(p)
        self.mass, self.com_body, self.full_inertia = composite_rigid_body(q0, p)
        self.inertia = control_inertia(q0, p)
        self.mpc = ConvexMPC(self.mass, self.inertia, mpc_cfg)
        self.balance = BalanceQP(self.mass, self.inertia)
        self.gait = GaitScheduler("stand")
        self.mpc_every = max(1, round(self.mpc.cfg.dt / dt))
        self.hips = p.hip_offsets()
        self.foot_nominal = p.nominal_foot_offsets()
        self.liftoff = np.zeros((4, 3))
        self.foothold = np.zeros((4, 3))
        self.swing_des = np.zeros((4, 3))
        self.prev_contact = np.ones(4, bool)
        self.touchdown_z = np.full(4, p.foot_radius)
        self.forces = np.zeros((4, 3))
        self.vcmd = np.zeros(3)
        self.ticks = 0
        self.stand_ref: np.ndarray | None = None
        self.stand_yaw = 0.0

    # ------------------------------------------------------------------ helpers
    def _filter_command(self, cmd: Command) -> None:
        target = np.array([cmd.vx, cmd.vy, cmd.yaw_rate])
        lim = np.array([self.cfg.max_acc, self.cfg.max_acc, self.cfg.max_yaw_acc]) * self.dt
        self.vcmd += np.clip(target - self.vcmd, -lim, lim)

    @property
    def ground_z(self) -> float:
        if not self.cfg.terrain_adaptive:
            return 0.0
        return float(np.mean(self.touchdown_z) - self.p.foot_radius)

    # --------------------------------------------------------------------- main
    def update(self, s: RobotState, cmd: Command) -> np.ndarray:
        p = self.p
        self.gait.request(cmd.gait)
        moving = cmd.gait != "stand"
        if not moving:
            self.vcmd[:] = 0.0
        else:
            self._filter_command(cmd)
        contact = self.gait.contact()
        rot = s.rot
        rpy = rot_to_rpy(rot)
        feet_b = foot_positions_body(s.q, p)
        feet_w = s.pos + feet_b @ rot.T
        for i in range(4):
            if self.prev_contact[i] and not contact[i]:
                self.liftoff[i] = feet_w[i]
            if contact[i] and not self.prev_contact[i]:
                self.touchdown_z[i] = feet_w[i, 2]
        self.prev_contact = contact.copy()
        height = cmd.height if cmd.height is not None else p.nominal_height
        ground = self.ground_z
        yaw = rpy[2]
        vcmd_w = rz(yaw) @ np.array([self.vcmd[0], self.vcmd[1], 0.0])
        yaw_rate = self.vcmd[2]
        com = s.pos + rot @ self.com_body
        com_dz = float((rot @ self.com_body)[2])
        omega_w = rot @ s.omega
        g = self.gait.gait
        t_left = self.gait.swing_time_left()
        for i in range(4):
            if not contact[i]:
                self.foothold[i] = raibert_foothold(
                    s.pos,
                    yaw,
                    s.vel,
                    vcmd_w,
                    yaw_rate,
                    self.foot_nominal[i],
                    t_left[i],
                    g.stance_time,
                    height,
                    ground + p.foot_radius,
                    k_v=self.cfg.k_raibert,
                )
        # ------------------------------------------------ stance forces
        if self.gait.gait.name == "stand":
            if self.stand_ref is None:
                self.stand_ref = np.array([com[0], com[1]])
                self.stand_yaw = yaw
            rot_ref = rpy_to_rot(np.array([cmd.roll, cmd.pitch, self.stand_yaw + cmd.yaw]))
            pos_ref = np.array([self.stand_ref[0], self.stand_ref[1], ground + height + com_dz])
            self.forces = self.balance.solve(
                com, s.vel, rot, omega_w, pos_ref, np.zeros(3), rot_ref, np.zeros(3), feet_w - com, contact
            )
        else:
            self.stand_ref = None
            if self.ticks % self.mpc_every == 0:
                n, dtm = self.mpc.cfg.horizon, self.mpc.cfg.dt
                r_feet = np.where(contact[:, None], feet_w, self.foothold) - com
                x0 = make_state(rpy, com, omega_w, s.vel)
                x_ref = np.zeros((n, 13))
                for k in range(n):
                    tk = (k + 1) * dtm
                    x_ref[k] = make_state(
                        np.array([cmd.roll, cmd.pitch, yaw + yaw_rate * tk]),
                        np.array([com[0] + vcmd_w[0] * tk, com[1] + vcmd_w[1] * tk, ground + height + com_dz]),
                        np.array([0.0, 0.0, yaw_rate]),
                        vcmd_w,
                    )
                self.forces = self.mpc.solve(x0, x_ref, self.gait.contact_table(n, dtm), r_feet)
        # ------------------------------------------------ joint torques
        jac = leg_jacobians(s.q, p)
        qd = s.qd.reshape(4, 3)
        tau = np.zeros((4, 3))
        sp = self.gait.swing_progress()
        g_body = rot.T @ np.array([0.0, 0.0, -GRAVITY])
        for i in range(4):
            tau_g = leg_gravity_torque(s.q[3 * i : 3 * i + 3], p.side[i], g_body, p)
            if contact[i]:
                tau[i] = -jac[i].T @ (rot.T @ self.forces[i]) + tau_g
                self.swing_des[i] = feet_w[i]
            else:
                pd_w, vd_w = swing_trajectory(self.liftoff[i], self.foothold[i], sp[i], g.swing_height, g.swing_time)
                self.swing_des[i] = pd_w
                pd_b = rot.T @ (pd_w - s.pos)
                vd_b = rot.T @ (vd_w - s.vel) - np.cross(s.omega, feet_b[i])
                v_b = jac[i] @ qd[i]
                f = self.cfg.kp_swing * (pd_b - feet_b[i]) + self.cfg.kd_swing * (vd_b - v_b)
                tau[i] = jac[i].T @ f + tau_g
        self.gait.step(self.dt)
        self.ticks += 1
        return tau.ravel()
