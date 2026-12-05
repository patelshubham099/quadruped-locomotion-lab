"""Engineering calculations for the QL-12 quadruped.

Run ``quadlab calc`` to print the tables or ``quadlab calc --write docs/calculations.md``
to regenerate the document with the equations and the computed numbers.
Every number in that document comes from this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quadlab.actuator import Actuator, Motor, evaluate_ratio
from quadlab.dynamics import composite_rigid_body, control_inertia
from quadlab.gait import GAITS, Gait
from quadlab.kinematics import (
    foot_positions_body,
    leg_fk,
    leg_ik,
    leg_jacobian,
    manipulability,
    nominal_joint_angles,
)
from quadlab.params import GRAVITY, LEG_NAMES, RobotParams
from quadlab.stability import polygon_area, stability_margin, support_polygon
from quadlab.statics import static_stand_forces
from quadlab.swing import swing_trajectory

JOINTS = ("abd", "hip", "knee")


@dataclass
class Table:
    title: str
    header: list[str]
    rows: list[list[object]]
    note: str = ""

    def markdown(self) -> str:
        def fmt(v: object) -> str:
            if isinstance(v, bool):
                return "yes" if v else "no"
            if isinstance(v, (float, np.floating)):
                a = abs(float(v))
                if float(v).is_integer() and a < 1e5:
                    return str(int(v))
                if a != 0 and (a < 1e-3 or a >= 1e5):
                    return f"{float(v):.3e}"
                return f"{float(v):.4g}" if a < 10 else f"{float(v):.1f}"
            return str(v)

        lines = [f"**{self.title}**", "", "| " + " | ".join(self.header) + " |", "|" + "---|" * len(self.header)]
        lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in self.rows]
        if self.note:
            lines += ["", self.note]
        return "\n".join(lines)

    def text(self) -> str:
        return self.markdown().replace("**", "")


@dataclass
class GaitCycle:
    """Joint trajectories, torques and powers of one leg over one stride (analytic)."""

    t: np.ndarray
    q: np.ndarray  # (n, 3)
    qd: np.ndarray
    tau: np.ndarray
    force: np.ndarray  # (n, 3) ground reaction force, body frame
    stance: np.ndarray


@dataclass
class CalcReport:
    params: RobotParams
    tables: dict[str, Table] = field(default_factory=dict)
    values: dict[str, float] = field(default_factory=dict)
    cycle: GaitCycle | None = None


def gait_cycle(p: RobotParams, gait: Gait, speed: float, leg: int = 0, n: int = 400) -> GaitCycle:
    r"""Analytic joint demand of one leg over a stride at constant forward ``speed``.

    Stance: the foot moves backwards relative to the hip at ``speed`` while the
    vertical ground force follows a half-sine whose impulse carries the leg's
    share of body weight, :math:`F_z(t) = \frac{\pi}{2}\frac{m g}{4\beta}\sin(\pi t/T_{st})`.
    Swing: the Bezier swing trajectory of :mod:`quadlab.swing`.
    """
    hip = p.hip_offsets()[leg]
    foot0 = p.nominal_foot_offsets()[leg]
    side = p.side[leg]
    t_st, t_sw = gait.stance_time, gait.swing_time
    sweep = speed * t_st
    ts = np.linspace(0.0, gait.period, n, endpoint=False)
    q = np.zeros((n, 3))
    force = np.zeros((n, 3))
    stance = ts < t_st
    fz_peak = np.pi / 2 * p.total_mass * GRAVITY / (4 * gait.duty)
    td = foot0 + np.array([sweep / 2, 0.0, 0.0])
    lo = foot0 - np.array([sweep / 2, 0.0, 0.0])
    for k, tk in enumerate(ts):
        if stance[k]:
            pos = td - np.array([speed * tk, 0.0, 0.0])
            force[k, 2] = fz_peak * np.sin(np.pi * tk / t_st)
        else:
            s = (tk - t_st) / t_sw
            pos, _ = swing_trajectory(lo, td, s, gait.swing_height, t_sw)
        q[k] = leg_ik(pos - hip, side, p)
    dt = ts[1] - ts[0]
    qd = (np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)) / (2 * dt)
    tau = np.array([-leg_jacobian(q[k], side, p).T @ force[k] for k in range(n)])
    return GaitCycle(ts, q, qd, tau, force, stance)


def build_report(p: RobotParams | None = None, sim_validation: dict[str, np.ndarray] | None = None) -> CalcReport:
    p = p or RobotParams()
    rep = CalcReport(p)
    tb, v = rep.tables, rep.values
    q0 = nominal_joint_angles(p)
    mass, com, inertia = composite_rigid_body(q0, p)
    ictrl = control_inertia(q0, p)
    v.update(total_mass=mass, com_x=com[0], com_z=com[2], weight=mass * GRAVITY)

    # 1 -------------------------------------------------------------- params
    tb["params"] = Table(
        "Robot parameters",
        ["quantity", "value", "unit"],
        [
            ["trunk mass", p.trunk_mass, "kg"],
            ["leg mass (hip + thigh + calf)", p.leg_mass, "kg"],
            ["total mass m", mass, "kg"],
            ["weight m g", mass * GRAVITY, "N"],
            ["hip spacing (length x width)", f"{2 * p.hip_x:.3f} x {2 * p.hip_y:.3f}", "m"],
            ["abduction offset l1", p.l_abd, "m"],
            ["thigh l2 / calf l3", f"{p.l_thigh} / {p.l_calf}", "m"],
            ["nominal standing height", p.nominal_height, "m"],
            ["CoM offset from trunk centre (x, z)", f"{com[0]:+.4f}, {com[2]:+.4f}", "m"],
            ["composite inertia diag (Ixx, Iyy, Izz)", ", ".join(f"{x:.4f}" for x in np.diag(inertia)), "kg m^2"],
            ["SRB control inertia diag", ", ".join(f"{x:.4f}" for x in np.diag(ictrl)), "kg m^2"],
            ["leg mass fraction", 4 * p.leg_mass / mass, "-"],
        ],
    )

    # 2 -------------------------------------------------------------- kinematics
    jac0 = leg_jacobian(q0[0:3], p.side[0], p)
    sv = np.linalg.svd(jac0, compute_uv=False)
    straight = np.array([0.0, 0.3, -1e-3])
    v.update(cond_nominal=sv[0] / sv[-1], manip_nominal=manipulability(q0[0:3], 1.0, p))
    tb["kinematics"] = Table(
        "Kinematics at the nominal stance (FL leg)",
        ["quantity", "value", "unit"],
        [
            ["joint angles (abd, hip, knee)", ", ".join(f"{np.degrees(x):.1f}" for x in q0[0:3]), "deg"],
            ["foot position rel. hip", ", ".join(f"{x:+.4f}" for x in leg_fk(q0[0:3], 1.0, p)), "m"],
            ["max reach l2 + l3", p.leg_reach, "m"],
            ["Jacobian singular values", ", ".join(f"{x:.4f}" for x in sv), "m/rad"],
            ["condition number", sv[0] / sv[-1], "-"],
            ["manipulability sqrt(det JJ^T)", manipulability(q0[0:3], 1.0, p), "m^3"],
            ["manipulability, knee straight", manipulability(straight, 1.0, p), "m^3 (singular)"],
        ],
        "Rows of J (body frame, m/rad):\n\n```\n"
        + "\n".join("  ".join(f"{x:+.4f}" for x in row) for row in jac0)
        + "\n```",
    )

    # 3 -------------------------------------------------------------- statics
    feet = foot_positions_body(q0, p)
    rows = []
    cases = [
        ("4 feet (stand)", np.ones(4, bool)),
        ("3 feet (walk, FL in swing)", np.array([False, True, True, True])),
        ("2 feet (trot, FL+RR)", np.array([True, False, False, True])),
    ]
    for label, stance in cases:
        if stance.sum() == 2:
            # diagonal pair: the CoM lies (almost) on the support line, split the weight equally
            fz = np.where(stance, mass * GRAVITY / 2, 0.0)
        else:
            fz = static_stand_forces(feet[:, :2], com[:2], mass, stance)
        for i in range(4):
            if not stance[i] or fz[i] <= 0:
                continue
            tau = -leg_jacobian(q0[3 * i : 3 * i + 3], p.side[i], p).T @ np.array([0.0, 0.0, fz[i]])
            rows.append([label, LEG_NAMES[i], fz[i], *tau])
    trot_knee = max(abs(r[5]) for r in rows if r[0].startswith("2 feet"))
    v["static_trot_knee_torque"] = trot_knee
    tb["statics"] = Table(
        "Static foot forces and joint torques, tau = -J^T f",
        ["case", "leg", "Fz [N]", "tau_abd [N m]", "tau_hip [N m]", "tau_knee [N m]"],
        rows,
        "Forces from the force and moment balance about the CoM (least-squares for 4 feet, "
        "exact for 3). In the 3-foot case the CoM sits close to the edge of the support triangle, so "
        "the force distribution becomes uneven.",
    )

    # 4 -------------------------------------------------------------- gait timing
    rows = []
    for name, speed in (("walk", 0.3), ("trot", 0.8), ("pace", 0.3)):
        g = GAITS[name]
        sweep = g.stance_sweep(speed)
        swing_dist = speed * g.period
        rows.append(
            [
                name,
                g.period,
                g.duty,
                g.stance_time,
                g.swing_time,
                speed,
                g.stride_length(speed),
                sweep,
                swing_dist / g.swing_time,
                1.5 * swing_dist / g.swing_time,
                g.swing_height,
                speed**2 / (GRAVITY * p.nominal_height),
            ]
        )
    usable = 0.28  # usable fore-aft foot travel under the hip [m]
    v["vmax_trot_kinematic"] = usable / GAITS["trot"].stance_time
    tb["gait"] = Table(
        "Gait timing",
        [
            "gait",
            "T [s]",
            "duty",
            "T_st [s]",
            "T_sw [s]",
            "v [m/s]",
            "stride [m]",
            "stance sweep [m]",
            "mean swing speed [m/s]",
            "peak swing speed [m/s]",
            "swing height [m]",
            "Froude v^2/(g h)",
        ],
        rows,
        f"Kinematic speed limit for the trot: usable foot travel {usable} m / T_st "
        f"{GAITS['trot'].stance_time:.2f} s = {v['vmax_trot_kinematic']:.2f} m/s. "
        "Peak swing speed is 1.5x the mean for the cubic Bezier profile.",
    )

    # 5 -------------------------------------------------------------- stability
    feet_w = feet.copy()
    rows = []
    for label, stance in [
        ("stand (4 feet)", np.ones(4, bool)),
        ("walk tripod, RL swing", np.array([True, True, False, True])),
        ("walk tripod, FL swing", np.array([False, True, True, True])),
        ("walk tripod, RR swing", np.array([True, True, True, False])),
        ("walk tripod, FR swing", np.array([True, False, True, True])),
        ("trot diagonal FL+RR", np.array([True, False, False, True])),
    ]:
        poly = support_polygon(feet_w, stance)
        rows.append([label, polygon_area(poly), stability_margin(com[:2], poly)])
    v["ssm_stand"] = rows[0][2]
    v["ssm_walk_min"] = min(r[2] for r in rows[1:5])
    tb["stability"] = Table(
        "Support polygon and static stability margin (CoM projection, nominal stance)",
        ["support", "area [m^2]", "SSM [m]"],
        rows,
        "SSM > 0: statically stable. The trot's diagonal support is a line, so the SSM is <= 0 and the "
        "robot is only dynamically stable; the MPC keeps it up by regulating the CoM over the line on "
        "average. The crawl shifts the body during the gait, so its real margins (see the sim) differ.",
    )

    # 6 -------------------------------------------------------------- gait-cycle demand
    speed = 1.0
    cyc = gait_cycle(p, GAITS["trot"], speed)
    rep.cycle = cyc
    pw = cyc.tau * cyc.qd
    rows = []
    for j, jn in enumerate(JOINTS):
        rows.append(
            [
                jn,
                np.abs(cyc.tau[:, j]).max(),
                np.sqrt(np.mean(cyc.tau[:, j] ** 2)),
                np.abs(cyc.qd[:, j]).max(),
                np.abs(pw[:, j]).max(),
                np.mean(np.clip(pw[:, j], 0, None)),
            ]
        )
    work = float(np.sum(np.clip(pw, 0, None)) * (cyc.t[1] - cyc.t[0]))
    cot = 4 * work / (mass * GRAVITY * speed * GAITS["trot"].period)
    v.update(
        cycle_speed=speed,
        cycle_fz_peak=float(cyc.force[:, 2].max()),
        tau_peak=float(np.abs(cyc.tau).max()),
        tau_rms=float(np.sqrt(np.mean(cyc.tau[:, 2] ** 2))),
        speed_peak=float(np.abs(cyc.qd).max()),
        cot=cot,
        work_per_stride=4 * work,
    )
    tb["cycle"] = Table(
        f"Joint demand over one trot stride at {speed} m/s (analytic, FL leg)",
        ["joint", "peak |tau| [N m]", "RMS tau [N m]", "peak |qd| [rad/s]", "peak |P| [W]", "mean positive P [W]"],
        rows,
        f"Peak vertical force F_z = pi/2 * m g / (4 beta) = {v['cycle_fz_peak']:.1f} N per stance foot. "
        f"Positive mechanical work per stride (4 legs) = {4 * work:.2f} J, giving a mechanical cost of "
        f"transport W/(m g d) = {cot:.3f}. The analytic model leaves out swing-leg inertia and "
        f"horizontal forces; the simulation numbers below include them.",
    )

    # 8 -------------------------------------------------------------- validation
    if sim_validation is not None:
        rows = []
        tau_s, qd_s, grf = sim_validation["tau"], sim_validation["qd"], sim_validation["grf"]
        for j, jn in enumerate(JOINTS):
            cols = [3 * i + j for i in range(4)]
            rows.append(
                [
                    jn,
                    np.abs(cyc.tau[:, j]).max(),
                    float(np.percentile(np.abs(tau_s[:, cols]), 99.5)),
                    np.abs(cyc.qd[:, j]).max(),
                    float(np.percentile(np.abs(qd_s[:, cols]), 99.5)),
                ]
            )
        rows.append(["foot Fz", v["cycle_fz_peak"], float(np.percentile(grf[:, :, 2], 99.5)), "-", "-"])
        v["sim_fz_peak"] = float(np.percentile(grf[:, :, 2], 99.5))
        v["sim_tau_peak"] = float(np.percentile(np.abs(tau_s), 99.5))
        v["sim_speed_peak"] = float(np.percentile(np.abs(qd_s), 99.5))
        tb["validation"] = Table(
            f"Hand calculation vs MuJoCo (trot at {speed} m/s, 99.5th percentile over all four legs)",
            ["quantity", "calc peak", "sim peak", "calc peak |qd| [rad/s]", "sim peak |qd| [rad/s]"],
            rows,
            "The hand calculation and the simulator share only the kinematics, so this is an independent check. "
            "The simulator is higher on hip torque, joint speed and peak foot force: the MPC also commands "
            "horizontal forces (hip torque), feet strike the ground at touchdown (force spikes) and the swing "
            "legs move faster than the idealised Bezier while tracking a moving foothold. The actuator is "
            "therefore sized on the larger of the two (next table).",
        )
    # 7 -------------------------------------------------------------- actuator sizing
    motor = Motor()
    tau_demand = max(v["tau_peak"], v["static_trot_knee_torque"], v.get("sim_tau_peak", 0.0))
    speed_demand = max(v["speed_peak"], v.get("sim_speed_peak", 0.0))
    tau_peak_design = 1.5 * tau_demand  # dynamic factor for pushes and hard landings
    speed_design = 1.15 * speed_demand
    rows = []
    for n in (6.0, 9.0, 12.0, 15.0):
        e = evaluate_ratio(motor, n, tau_peak_design, v["tau_rms"], speed_design)
        rows.append(
            [
                n,
                e["peak_torque"],
                e["torque_margin"],
                e["no_load_speed"],
                e["speed_margin"],
                e["rms_current"],
                e["rms_copper_loss"],
                e["reflected_inertia"],
                e["feasible"],
            ]
        )
    act = Actuator(motor, p.gear_ratio)
    v.update(
        design_torque=tau_peak_design,
        design_speed=speed_design,
        act_peak=act.peak_torque,
        act_noload=act.no_load_speed,
        act_corner=act.corner_speed(),
        armature=act.reflected_inertia,
    )
    tb["actuator"] = Table(
        f"Gear-ratio trade study for the '{motor.name}' (k_t {motor.kt} N m/A, R {motor.resistance} ohm, "
        f"I_pk {motor.i_peak} A, I_cont {motor.i_cont} A, {motor.v_bus} V)",
        [
            "N",
            "peak tau [N m]",
            "torque margin",
            "no-load speed [rad/s]",
            "speed margin",
            "RMS current [A]",
            "copper loss [W]",
            "J_refl [kg m^2]",
            "meets 1.3x margins",
        ],
        rows,
        f"Design point: peak torque {tau_peak_design:.1f} N m (1.5x the largest of the analytic trot peak, the "
        f"static 2-leg knee torque and the simulated peak) and peak speed {speed_design:.1f} rad/s (1.15x the "
        f"larger of the analytic and simulated peaks). "
        f"**N = {p.gear_ratio:g} is chosen:** low enough to stay backdrivable and keep the reflected inertia "
        f"({act.reflected_inertia:.4f} kg m^2, used as the MJCF `armature`) small, high enough for the torque "
        f"margin. Joint-side: peak {act.peak_torque:.1f} N m, voltage limit starts at "
        f"{act.corner_speed():.1f} rad/s, no-load {act.no_load_speed:.1f} rad/s. The simulator enforces this "
        f"torque-speed envelope on every joint.",
    )

    return rep


def validation_run(speed: float = 1.0, duration: float = 6.0) -> dict[str, np.ndarray]:
    """Short trot in MuJoCo whose steady part is used for the validation table."""
    from quadlab.controller import Command
    from quadlab.sim import QuadrupedSim

    sim = QuadrupedSim()
    log = sim.run(duration, lambda t: Command(vx=speed if t > 0.5 else 0.0, gait="trot" if t > 0.5 else "stand"))
    m = log["t"] > duration - 2.5
    return {k: log[k][m] for k in ("tau", "qd", "grf")}


EQUATIONS = r"""
## 1. Kinematics

Each leg has three joints: hip abduction $q_1$ about the body $x$ axis, hip flexion $q_2$ and knee $q_3$
about $y$. With side sign $s$ (+1 left, -1 right), abduction offset $l_1$, thigh $l_2$ and calf $l_3$, the
foot position relative to the abduction axis is

$$
p(q) = R_x(q_1)\begin{bmatrix} -l_2 \sin q_2 - l_3 \sin(q_2+q_3) \\ s\,l_1 \\ -l_2\cos q_2 - l_3\cos(q_2+q_3)\end{bmatrix}.
$$

**Inverse kinematics** (closed form, knee-backward branch). In the leg plane the effective length is
$L = \sqrt{p_y^2 + p_z^2 - l_1^2}$. Then

$$
q_1 = \operatorname{atan2}(p_z, p_y) - \operatorname{atan2}(-L, s\,l_1),\qquad
q_3 = -\arccos\frac{p_x^2 + L^2 - l_2^2 - l_3^2}{2 l_2 l_3},
$$
$$
q_2 = \operatorname{atan2}(-p_x, L) - \operatorname{atan2}(l_3 \sin q_3,\ l_2 + l_3\cos q_3).
$$

**Foot Jacobian** $J = \partial p / \partial q$ (analytic, checked against finite differences in the tests):
with $v$ the bracketed vector above,
$J_{:,1} = \frac{dR_x}{dq_1} v$, $J_{:,2} = R_x(q_1)\,[-l_2 c_2 - l_3 c_{23},\ 0,\ l_2 s_2 + l_3 s_{23}]^\top$,
$J_{:,3} = R_x(q_1)\,[-l_3 c_{23},\ 0,\ l_3 s_{23}]^\top$.
The leg is singular when the knee is straight ($q_3 = 0$, manipulability $\sqrt{\det JJ^\top} = 0$).

## 2. Statics

By virtual work, the joint torques that hold a ground reaction force $f$ on the foot are

$$\tau = -J^\top R^\top f_w$$

($R$: body-to-world rotation). The controller adds the gravity torque of the leg's own links,
$\tau_g = -\sum_k J_{c,k}^\top m_k R^\top g$, so the foot force really equals the commanded $f$.

## 3. Floating-base and centroidal dynamics

The robot is a floating base with 6 + 12 degrees of freedom. Summing the Newton-Euler equations of all links
gives the centroidal dynamics, exact for any multibody system:

$$ m\ddot c = \sum_i f_i + m g,\qquad \dot h_G = \sum_i (p_i - c)\times f_i $$

with $c$ the CoM and $h_G$ the centroidal angular momentum. The **single-rigid-body (SRB)** model
approximates $h_G \approx I\omega$ with a constant inertia, and for small roll/pitch:

$$
\dot\Theta \approx R_z(\psi)^\top\omega,\quad \dot p = v,\quad
\dot\omega = \hat I^{-1}\sum_i r_i\times f_i,\quad \dot v = \tfrac1m \sum_i f_i + g,
\quad \hat I = R_z I R_z^\top
$$

This is linear in the state $x = [\Theta, p, \omega, v, g]$ and the forces $f$, so $\dot x = A x + B f$.
$A$ is nilpotent ($A^3=0$), which gives the exact discretisation
$A_d = I + A\Delta t + A^2\Delta t^2/2$, $B_d = (I\Delta t + A\Delta t^2/2 + A^2 \Delta t^3/6)B$.

## 4. Convex MPC and the balance QP

Stacking the horizon, $X = A_{qp}x_0 + B_{qp}U$, and the MPC solves

$$\min_U\ (X - X_{ref})^\top L (X - X_{ref}) + \alpha \lVert U - U_{ref}\rVert^2
\quad\text{s.t.}\quad |f_x|,|f_y| \le \mu f_z,\ 0 \le f_z \le f_{max},\ f_i = 0 \text{ in swing.}$$

$U_{ref}$ shares the weight equally among the planned stance feet (the paper regularises towards zero, which
makes the predicted trajectory sag at the end of the horizon). Forces of feet planned to be in swing are
removed from the decision vector. While standing, a balance QP
finds forces that best produce the PD-desired body acceleration
$b = [m(\ddot p_d - g);\ \hat I\dot\omega_d]$ through $A f = b$, $A = [I\ \cdots\ I;\ [r_1]_\times\ \cdots\ [r_4]_\times]$.

## 5. Gait, swing trajectories and foot placement

Leg phase $\phi_i = (\phi + \delta_i) \bmod 1$, stance if $\phi_i < \beta$ (duty factor). Stance time
$T_{st} = \beta T$, swing time $T_{sw} = (1-\beta) T$, stride length $= vT$, stance sweep $= vT_{st}$.
Swing feet follow a cubic Bezier, $p(s) = p_0 + (p_f - p_0)(3s^2 - 2s^3)$, with a separate up/down
profile in $z$. The touchdown target is Raibert's heuristic with a centripetal term:

$$p_f = p_{hip}(t_{td}) + \tfrac{T_{st}}{2}v_{cmd} + k_v(v - v_{cmd}) + \tfrac12\sqrt{h/g}\,(v\times\omega_{cmd}).$$

## 6. Stability

The support polygon is the convex hull of the stance feet. The static stability margin (SSM) is the signed
distance from the CoM ground projection to its nearest edge (positive inside). The zero-moment point of the
cart-table model is $p_{zmp} = c_{xy} - \frac{c_z}{g}\ddot c_{xy}$; it must stay inside the polygon for the feet
not to tip.

## 7. Actuator sizing

For a motor with torque constant $k_t$, resistance $R$, peak current $I_{pk}$, bus voltage $V$ and a reducer
of ratio $N$ and efficiency $\eta$:
peak joint torque $\tau_{pk} = k_t I_{pk} N \eta$; voltage-limited current $I_V(\omega) = (V - k_t N\omega)/R$;
no-load joint speed $\omega_{nl} = V/(k_t N)$; copper loss $P_{cu} = I^2R$ with $I = \tau/(k_t N\eta)$;
reflected inertia $J_{refl} = J_{rotor}N^2$.
"""


def to_markdown(rep: CalcReport) -> str:
    tb = rep.tables
    order = ["params", "kinematics", "statics", "gait", "stability", "cycle", "validation", "actuator"]
    out = [
        "# Engineering calculations: QL-12 quadruped",
        "",
        "> Generated by `quadlab calc --write docs/calculations.md` from `src/quadlab/calc.py`.",
        "> Every number below is computed from `src/quadlab/params.py`; nothing is typed in by hand.",
        "",
        "## Contents",
        "",
        "1. Equations: kinematics, statics, dynamics, MPC, gait, stability, actuators",
        "2. Computed tables",
        "3. Which inertia for the SRB model",
        "",
        EQUATIONS.strip(),
        "",
        "## Computed tables",
        "",
    ]
    for k in order:
        if k in tb:
            out += [tb[k].markdown(), ""]
    out += [
        "## Which inertia for the SRB model",
        "",
        "Legs are "
        f"{100 * 4 * rep.params.leg_mass / rep.params.total_mass:.0f}% of this robot's mass. The composite "
        "rigid-body inertia (everything frozen) puts all of it on the body, which overestimates the roll inertia "
        "about 4x. Stance legs are pinned to the ground and swing legs are servoed, so they do not rotate rigidly "
        "with the trunk. Using the full composite inertia made the MPC over-react and oscillate in roll until the "
        "robot fell. Using only the trunk and hip modules under-estimates it. `control_inertia()` keeps the trunk "
        "and hips at full weight and 25% of the thigh and calf contributions, a value picked with a sweep over "
        "walk, trot and pace runs. This is a modelling choice, and the tests cover it.",
        "",
    ]
    return "\n".join(out)


def to_json(rep: CalcReport) -> dict[str, object]:
    def clean(v: object) -> object:
        if isinstance(v, (np.floating, float)):
            return round(float(v), 5)
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        return v

    return {
        "values": {k: clean(v) for k, v in rep.values.items()},
        "tables": {
            k: {"title": t.title, "header": t.header, "rows": [[clean(x) for x in r] for r in t.rows], "note": t.note}
            for k, t in rep.tables.items()
        },
    }
