"""Generate the MuJoCo (MJCF) and URDF models of the robot from :class:`RobotParams`.

Generating the models from one parameter set keeps the simulator, the analytic
calculations and the controller in agreement: change a link length in
``params.py`` and every layer follows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quadlab.params import LEG_NAMES, RobotParams


@dataclass(frozen=True)
class Box:
    """A static box obstacle: centre (x, y, z) and half sizes (hx, hy, hz)."""

    x: float
    y: float
    z: float
    hx: float
    hy: float
    hz: float
    yaw: float = 0.0
    pitch: float = 0.0


# --------------------------------------------------------------------- inertia
def link_inertials(p: RobotParams) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Mass, local CoM and diagonal inertia of each link type (side sign applied later)."""
    hip_i = np.array([3.5e-4, 5.0e-4, 3.5e-4]) * (p.m_hip / 0.55)
    lt, lc = p.l_thigh, p.l_calf
    thigh_i = np.array([p.m_thigh * lt**2 / 12, p.m_thigh * lt**2 / 12, 3.0e-4])
    calf_i = np.array([p.m_calf * lc**2 / 12, p.m_calf * lc**2 / 12, 3.0e-5])
    return {
        "hip": (p.m_hip, np.array([0.0, 0.5 * p.l_abd, 0.0]), hip_i),
        "thigh": (p.m_thigh, np.array([0.0, 0.0, -0.5 * lt]), thigh_i),
        "calf": (p.m_calf, np.array([0.0, 0.0, -0.55 * lc]), calf_i),
    }


def _fmt(v: np.ndarray | tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _obstacle_geoms(boxes: list[Box], rgba: str) -> str:
    out = []
    for k, b in enumerate(boxes):
        out.append(
            f'    <geom name="obs{k}" type="box" pos="{_fmt((b.x, b.y, b.z))}" '
            f'size="{_fmt((b.hx, b.hy, b.hz))}" euler="0 {b.pitch:.6g} {b.yaw:.6g}" '
            f'rgba="{rgba}" class="terrain"/>'
        )
    return "\n".join(out)


def rough_terrain(seed: int = 0, max_height: float = 0.03) -> list[Box]:
    """A patch of 0.25 m tiles with random heights in [0, max_height] for x in [0.8, 3.8] m."""
    rng = np.random.default_rng(seed)
    tiles = []
    tile = 0.125
    for ix in range(12):
        for iy in range(-4, 4):
            h = float(rng.uniform(0.0, max_height))
            if h < 0.003:
                continue
            x = 0.8 + tile + 2 * tile * ix
            y = tile + 2 * tile * iy
            tiles.append(Box(x, y, h / 2, tile, tile, h / 2))
    return tiles


def slope_terrain(angle_deg: float = 8.0, start: float = 1.0, length: float = 2.0) -> list[Box]:
    """A ramp of ``angle_deg`` starting at x=start, followed by a flat plateau."""
    a = np.deg2rad(angle_deg)
    hz = 0.05
    mid = np.array([start + 0.5 * length * np.cos(a), 0.0, 0.5 * length * np.sin(a)])
    normal = np.array([-np.sin(a), 0.0, np.cos(a)])
    c = mid - hz * normal
    top = length * np.sin(a)
    plateau_x0 = start + length * np.cos(a)
    return [
        Box(float(c[0]), 0.0, float(c[2]), 0.5 * length, 1.0, hz, pitch=-a),
        Box(plateau_x0 + 0.75, 0.0, top / 2, 0.75, 1.0, top / 2),
    ]


def navigation_obstacles() -> list[Box]:
    """Obstacle course used by the navigation demo (also used to build the grid map)."""
    return [
        Box(1.2, 0.35, 0.15, 0.15, 0.65, 0.15),
        Box(2.3, -0.55, 0.15, 0.2, 0.55, 0.15),
        Box(2.4, 1.15, 0.15, 0.6, 0.15, 0.15),
        Box(3.4, 0.15, 0.15, 0.15, 0.45, 0.15),
    ]


# ------------------------------------------------------------------------ MJCF
def build_mjcf(
    p: RobotParams | None = None,
    scene: str = "flat",
    obstacles: list[Box] | None = None,
    timestep: float = 0.002,
) -> str:
    """Return the MJCF XML string of the robot in a scene.

    ``scene`` is one of ``flat``, ``rough``, ``slope`` or ``nav``.
    """
    p = p or RobotParams()
    if obstacles is None:
        obstacles = {
            "flat": [],
            "rough": rough_terrain(),
            "slope": slope_terrain(),
            "nav": navigation_obstacles(),
        }[scene]
    inert = link_inertials(p)
    ti = np.diag(p.trunk_inertia())
    a, b, c = (x / 2 for x in p.trunk_size)
    legs = []
    for i, name in enumerate(LEG_NAMES):
        s = p.side[i]
        hip = p.hip_offsets()[i]
        mh, ch, ih = inert["hip"]
        mt, ct, it = inert["thigh"]
        mc, cc, ic = inert["calf"]
        ch = ch * np.array([1.0, s, 1.0])
        legs.append(f"""
      <body name="{name}_hip" pos="{_fmt(hip)}">
        <inertial pos="{_fmt(ch)}" mass="{mh:.6g}" diaginertia="{_fmt(ih)}"/>
        <joint name="{name}_abd" axis="1 0 0" range="{_fmt(p.abd_range)}" class="leg"/>
        <geom type="cylinder" size="0.04 0.025" pos="0 {s * 0.5 * p.l_abd:.4f} 0" euler="1.5708 0 0" class="visual" material="motor"/>
        <body name="{name}_thigh" pos="0 {s * p.l_abd:.6g} 0">
          <inertial pos="{_fmt(ct)}" mass="{mt:.6g}" diaginertia="{_fmt(it)}"/>
          <joint name="{name}_hip" axis="0 1 0" range="{_fmt(p.hip_range)}" class="leg"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-p.l_thigh:.6g}" size="0.022" material="thigh" class="limb"/>
          <geom type="cylinder" size="0.042 0.03" euler="1.5708 0 0" class="visual" material="motor"/>
          <body name="{name}_calf" pos="0 0 {-p.l_thigh:.6g}">
            <inertial pos="{_fmt(cc)}" mass="{mc:.6g}" diaginertia="{_fmt(ic)}"/>
            <joint name="{name}_knee" axis="0 1 0" range="{_fmt(p.knee_range)}" class="leg"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-p.l_calf + p.foot_radius:.6g}" size="0.014" material="calf" class="limb"/>
            <geom name="{name}_foot" type="sphere" pos="0 0 {-p.l_calf:.6g}" size="{p.foot_radius:.6g}" class="foot"/>
            <site name="{name}_foot_site" pos="0 0 {-p.l_calf:.6g}" size="0.005"/>
          </body>
        </body>
      </body>""")
    motors = "\n".join(
        f'    <motor name="{n}_{j}_motor" joint="{n}_{j}" ctrlrange="{-p.torque_limit:.6g} {p.torque_limit:.6g}"/>'
        for n in LEG_NAMES
        for j in ("abd", "hip", "knee")
    )
    start_z = p.nominal_height
    return f"""<mujoco model="{p.name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast" cone="pyramidal"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.1 0.15 0.25" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.70 0.72 0.75" width="512" height="512" mark="edge" markrgb="0.6 0.62 0.65"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <material name="trunk" rgba="0.95 0.45 0.10 1"/>
    <material name="thigh" rgba="0.18 0.20 0.24 1"/>
    <material name="calf" rgba="0.30 0.33 0.38 1"/>
    <material name="motor" rgba="0.10 0.10 0.12 1"/>
    <material name="foot" rgba="0.05 0.05 0.05 1"/>
  </asset>
  <default>
    <joint damping="{p.joint_damping:.6g}" armature="{p.armature:.6g}"/>
    <geom contype="1" conaffinity="0" friction="{p.friction:.6g} 0.02 0.01"/>
    <default class="leg"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
    <default class="limb"><geom mass="0" contype="0" conaffinity="0"/></default>
    <default class="foot"><geom mass="0" material="foot" condim="3" priority="1" friction="{p.friction:.6g} 0.02 0.01"/></default>
    <default class="terrain"><geom contype="1" conaffinity="1" condim="3"/></default>
  </default>
  <worldbody>
    <light name="sun" pos="2 -2 4" dir="-0.4 0.4 -1" directional="true" diffuse="0.7 0.7 0.7" castshadow="true"/>
    <camera name="overview" pos="2.3 -3.6 3.4" xyaxes="1 0 0 0 0.69 0.72"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" class="terrain"/>
{_obstacle_geoms(obstacles, "0.55 0.6 0.68 1")}
    <body name="trunk" pos="0 0 {start_z:.6g}">
      <camera name="track" mode="trackcom" pos="0.55 -1.05 0.45" xyaxes="0.89 0.45 0 -0.18 0.36 0.92"/>
      <camera name="side" mode="trackcom" pos="0 -1.2 0.15" xyaxes="1 0 0 0 0.12 1"/>
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{p.trunk_mass:.6g}" diaginertia="{_fmt(ti)}"/>
      <geom name="trunk" type="box" size="{a:.6g} {b:.6g} {c:.6g}" material="trunk" mass="0"/>
      <geom type="box" size="{a * 0.55:.4f} {b * 0.8:.4f} 0.012" pos="0 0 {c:.4f}" rgba="0.12 0.12 0.14 1" class="visual"/>
      <geom type="box" size="0.015 {b * 0.7:.4f} 0.02" pos="{a:.4f} 0 0.01" rgba="0.1 0.6 0.9 1" class="visual"/>
      <site name="imu" pos="0 0 0" size="0.01"/>
{"".join(legs)}
    </body>
  </worldbody>
  <actuator>
{motors}
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
  </sensor>
</mujoco>
"""


# ------------------------------------------------------------------------ URDF
def build_urdf(p: RobotParams | None = None) -> str:
    """Return a URDF of the robot (floating base implied) for ROS / other simulators."""
    p = p or RobotParams()
    inert = link_inertials(p)
    ti = np.diag(p.trunk_inertia())

    def inertial(m: float, com: np.ndarray, i: np.ndarray) -> str:
        return (
            f'<inertial><origin xyz="{_fmt(com)}" rpy="0 0 0"/><mass value="{m:.6g}"/>'
            f'<inertia ixx="{i[0]:.6g}" iyy="{i[1]:.6g}" izz="{i[2]:.6g}" ixy="0" ixz="0" iyz="0"/></inertial>'
        )

    sx, sy, sz = p.trunk_size
    parts = [
        f'<?xml version="1.0"?>\n<robot name="{p.name}">',
        f'  <link name="trunk">{inertial(p.trunk_mass, np.zeros(3), ti)}'
        f'<visual><geometry><box size="{sx} {sy} {sz}"/></geometry></visual>'
        f'<collision><geometry><box size="{sx} {sy} {sz}"/></geometry></collision></link>',
    ]
    lims = {"abd": p.abd_range, "hip": p.hip_range, "knee": p.knee_range}
    for i, n in enumerate(LEG_NAMES):
        s = p.side[i]
        hip = p.hip_offsets()[i]
        mh, ch, ih = inert["hip"]
        mt, ct, it = inert["thigh"]
        mc, cc, ic = inert["calf"]
        chain = [
            ("abd", "trunk", f"{n}_hip", hip, "1 0 0", (mh, ch * np.array([1, s, 1]), ih)),
            ("hip", f"{n}_hip", f"{n}_thigh", np.array([0, s * p.l_abd, 0]), "0 1 0", (mt, ct, it)),
            ("knee", f"{n}_thigh", f"{n}_calf", np.array([0, 0, -p.l_thigh]), "0 1 0", (mc, cc, ic)),
        ]
        for jn, parent, child, org, axis, (m, com, ii) in chain:
            lo, hi = lims[jn]
            geom = ""
            if jn == "hip":
                geom = (
                    f'<visual><origin xyz="0 0 {-p.l_thigh / 2:.6g}"/><geometry><cylinder radius="0.022" '
                    f'length="{p.l_thigh:.6g}"/></geometry></visual>'
                )
            if jn == "knee":
                geom = (
                    f'<visual><origin xyz="0 0 {-p.l_calf / 2:.6g}"/><geometry><cylinder radius="0.014" '
                    f'length="{p.l_calf:.6g}"/></geometry></visual>'
                )
            parts.append(f'  <link name="{child}">{inertial(m, com, ii)}{geom}</link>')
            parts.append(
                f'  <joint name="{n}_{jn}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{_fmt(org)}" rpy="0 0 0"/><axis xyz="{axis}"/>'
                f'<limit lower="{lo}" upper="{hi}" effort="{p.torque_limit}" velocity="{p.speed_limit}"/>'
                f'<dynamics damping="{p.joint_damping}"/></joint>'
            )
        parts.append(
            f'  <link name="{n}_foot"><inertial><mass value="1e-3"/><inertia ixx="1e-7" iyy="1e-7" izz="1e-7" ixy="0" ixz="0" iyz="0"/></inertial>'
            f'<collision><geometry><sphere radius="{p.foot_radius}"/></geometry></collision></link>'
        )
        parts.append(
            f'  <joint name="{n}_foot_fixed" type="fixed"><parent link="{n}_calf"/><child link="{n}_foot"/>'
            f'<origin xyz="0 0 {-p.l_calf:.6g}" rpy="0 0 0"/></joint>'
        )
    parts.append("</robot>\n")
    return "\n".join(parts)
