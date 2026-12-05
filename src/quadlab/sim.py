"""MuJoCo simulation harness: physics, sensors with noise, motor limits and logging."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np

from quadlab.actuator import Actuator, default_actuator
from quadlab.controller import Command, ControllerConfig, LocomotionController, RobotState, rot_to_rpy
from quadlab.estimator import LegInertialEstimator, stance_trust
from quadlab.kinematics import foot_positions_body, knee_position, nominal_joint_angles, thigh_joint_position
from quadlab.model import Box, build_mjcf
from quadlab.mpc import MPCConfig
from quadlab.params import LEG_NAMES, RobotParams


@dataclass
class Push:
    t_start: float
    duration: float
    force: tuple[float, float, float]  # world frame [N] at the trunk centre


@dataclass
class SensorNoise:
    acc: float = 0.15  # [m/s^2]
    gyro: float = 0.01  # [rad/s]
    orientation: float = 0.003  # [rad]
    q: float = 0.0005  # [rad]
    qd: float = 0.05  # [rad/s]


@dataclass
class SimLog:
    fields: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def add(self, **kw: object) -> None:
        for k, v in kw.items():
            self.fields.setdefault(k, []).append(np.asarray(v, dtype=float).copy())

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.array(v) for k, v in self.fields.items()}


CommandFn = Callable[[float], Command]


class QuadrupedSim:
    def __init__(
        self,
        params: RobotParams | None = None,
        scene: str = "flat",
        obstacles: list[Box] | None = None,
        dt: float = 0.002,
        use_estimator: bool = False,
        noise: SensorNoise | None = None,
        seed: int = 0,
        mpc_cfg: MPCConfig | None = None,
        ctrl_cfg: ControllerConfig | None = None,
        actuator: Actuator | None = None,
        start_xy: tuple[float, float] = (0.0, 0.0),
        start_yaw: float = 0.0,
    ) -> None:
        self.p = params or RobotParams()
        self.scene = scene
        self.xml = build_mjcf(self.p, scene, obstacles, timestep=dt)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.dt = dt
        self.use_estimator = use_estimator
        self.noise = noise if noise is not None else SensorNoise()
        self.rng = np.random.default_rng(seed)
        self.actuator = actuator or default_actuator()
        self.ctrl = LocomotionController(self.p, dt, mpc_cfg, ctrl_cfg)
        self.est = LegInertialEstimator(self.p, dt, flat_ground=(scene in ("flat", "nav")))
        self.trunk_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.foot_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot"): i for i, n in enumerate(LEG_NAMES)
        }
        q0 = nominal_joint_angles(self.p)
        self.data.qpos[0:3] = [start_xy[0], start_xy[1], self.p.nominal_height + 0.002]
        self.data.qpos[3:7] = [np.cos(start_yaw / 2), 0.0, 0.0, np.sin(start_yaw / 2)]
        self.data.qpos[7:19] = q0
        mujoco.mj_forward(self.model, self.data)
        self.est.reset(self.data.qpos[0:3].copy(), self._rot_true(), q0)
        self.t = 0.0
        self.fallen = False

    # ------------------------------------------------------------- state access
    def _rot_true(self) -> np.ndarray:
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, self.data.qpos[3:7])
        return r.reshape(3, 3)

    def true_state(self) -> RobotState:
        d = self.data
        return RobotState(
            pos=d.qpos[0:3].copy(),
            vel=d.qvel[0:3].copy(),
            rot=self._rot_true(),
            omega=d.qvel[3:6].copy(),
            q=d.qpos[7:19].copy(),
            qd=d.qvel[6:18].copy(),
        )

    def _sensor(self, name: str) -> np.ndarray:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        adr, dim = self.model.sensor_adr[sid], self.model.sensor_dim[sid]
        return self.data.sensordata[adr : adr + dim].copy()

    def sensed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Noisy (rot, gyro, acc, q, qd) as the robot's own sensors would report them."""
        n, rng = self.noise, self.rng
        quat = self._sensor("imu_quat")
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, quat)
        rot = r.reshape(3, 3)
        if n.orientation > 0:
            dv = rng.normal(0, n.orientation, 3)
            th = np.linalg.norm(dv)
            if th > 0:
                k = dv / th
                kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                rot = rot @ (np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx)
        gyro = self._sensor("imu_gyro") + rng.normal(0, n.gyro, 3)
        acc = self._sensor("imu_acc") + rng.normal(0, n.acc, 3)
        q = self.data.qpos[7:19] + rng.normal(0, n.q, 12)
        qd = self.data.qvel[6:18] + rng.normal(0, n.qd, 12)
        return rot, gyro, acc, q, qd

    def contact_forces(self) -> np.ndarray:
        """(4, 3) world-frame ground reaction forces on the feet."""
        out = np.zeros((4, 3))
        f6 = np.zeros(6)
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.foot_geoms:
                leg, sign = self.foot_geoms[g1], -1.0
            elif g2 in self.foot_geoms:
                leg, sign = self.foot_geoms[g2], 1.0
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, k, f6)
            frame = c.frame.reshape(3, 3)
            out[leg] += sign * frame.T @ f6[:3]
        return out

    # --------------------------------------------------------------------- run
    def run(
        self,
        duration: float,
        command: Command | CommandFn,
        pushes: list[Push] | None = None,
        record_hz: float = 100.0,
        stop_on_fall: bool = True,
    ) -> dict[str, np.ndarray]:
        pushes = pushes or []
        log = SimLog()
        rec_every = max(1, round(1.0 / (record_hz * self.dt)))
        steps = round(duration / self.dt)
        hips = self.p.hip_offsets()
        for k in range(steps):
            t = self.t
            cmd = command(t) if callable(command) else command
            rot_s, gyro, acc, q_s, qd_s = self.sensed()
            contact_plan = self.ctrl.gait.contact()
            self.est.step(rot_s, gyro, acc, q_s, qd_s, contact_plan, stance_trust(self.ctrl.gait.stance_progress()))
            truth = self.true_state()
            if self.use_estimator:
                state = RobotState(self.est.position, self.est.velocity, rot_s, gyro, q_s, qd_s)
            else:
                state = truth
            tau = self.ctrl.update(state, cmd)
            tau = np.clip(tau, -self.actuator.torque_available(truth.qd), self.actuator.torque_available(truth.qd))
            self.data.ctrl[:] = tau
            self.data.xfrc_applied[self.trunk_id, :] = 0.0
            push_now = np.zeros(3)
            for pu in pushes:
                if pu.t_start <= t < pu.t_start + pu.duration:
                    push_now += np.array(pu.force)
            self.data.xfrc_applied[self.trunk_id, 0:3] = push_now
            mujoco.mj_step(self.model, self.data)
            self.t += self.dt
            if k % rec_every == 0:
                rpy = rot_to_rpy(truth.rot)
                feet_b = foot_positions_body(truth.q, self.p)
                qq = truth.q.reshape(4, 3)
                pts = []
                for i in range(4):
                    pts.append(truth.pos + truth.rot @ hips[i])
                    pts.append(truth.pos + truth.rot @ (hips[i] + thigh_joint_position(qq[i], self.p.side[i], self.p)))
                    pts.append(truth.pos + truth.rot @ (hips[i] + knee_position(qq[i], self.p.side[i], self.p)))
                    pts.append(truth.pos + truth.rot @ feet_b[i])
                grf = self.contact_forces()
                log.add(
                    t=t,
                    pos=truth.pos,
                    quat=self.data.qpos[3:7],
                    rpy=rpy,
                    vel=truth.vel,
                    vel_body=truth.rot.T @ truth.vel,
                    omega=truth.omega,
                    q=truth.q,
                    qd=truth.qd,
                    tau=tau,
                    grf=grf,
                    contact=np.linalg.norm(grf, axis=1) > 1.0,
                    contact_plan=contact_plan,
                    cmd=self.ctrl.vcmd,
                    cmd_raw=[cmd.vx, cmd.vy, cmd.yaw_rate],
                    est_pos=self.est.position,
                    est_vel=self.est.velocity,
                    com=self.data.subtree_com[self.trunk_id],
                    points=np.array(pts),
                    foothold=self.ctrl.foothold,
                    swing_des=self.ctrl.swing_des,
                    mpc_force=self.ctrl.forces,
                    push=push_now,
                )
            if (
                truth.pos[2] < 0.12 + self.ctrl.ground_z
                or abs(rot_to_rpy(truth.rot)[0]) > 1.0
                or abs(rot_to_rpy(truth.rot)[1]) > 1.0
            ):
                self.fallen = True
                if stop_on_fall:
                    break
        out = log.arrays()
        out["fallen"] = np.array(self.fallen)
        return out
