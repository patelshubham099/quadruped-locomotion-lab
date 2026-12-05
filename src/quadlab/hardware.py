r"""Hardware design calculations: actuator, electrical, thermal, power, wiring, buses.

Everything is computed from datasheet values (:mod:`quadlab.hw_parts`) and the simulated
joint torques/speeds of :mod:`quadlab.scenarios`, so the hardware numbers stay consistent
with the controller that was actually tested.

Conventions
-----------
* joint torque :math:`\tau`, joint speed :math:`\omega`, ratio :math:`N`, gearbox efficiency
  :math:`\eta`; motor torque :math:`\tau_m = \tau/(N\eta)` (motoring, conservative for regen)
* copper loss from the vendor motor constant: :math:`P_{cu} = (\tau_m/K_m)^2`
* phase current :math:`I = \tau_m / K_t`
* no-load speed from the vendor no-load figure (scales with voltage):
  :math:`n_0(V) = n_{0,spec} V / V_{spec}`
* electrical power per joint: :math:`P = \tau\omega/\eta + P_{cu}` when motoring,
  :math:`P = \tau\omega\,\eta + P_{cu}` when braking (energy returned to the bus)

Values marked ``ASSUMPTION`` are engineering estimates, not datasheet values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from quadlab.hw_parts import (
    AK10_9_V3,
    AK70_10,
    AWG_TABLE,
    CONNECTORS,
    FUSE_40A,
    HRB_8S,
    MJPOWER_SS,
    MOTEUS_R411,
    PI3HAT,
    RI80_KV75,
    RI100_KV105,
    RO80_LITE,
    RO80_STD,
    SKF_61810,
    DriverSpec,
    MotorSpec,
)

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("abd", "hip", "knee")

# --- sim robot requirements (from quadlab.params / quadlab.actuator)
SIM_MASS = 11.44
SIM_PEAK_TORQUE = 33.5
SIM_NO_LOAD_SPEED = 27.35
SIM_ARMATURE = 6.0e-5 * 81
GEAR_RATIO = 9.0

# --- ASSUMPTIONS (documented in docs/hardware.md)
STAGE_EFFICIENCY = 0.977  # per planetary stage; two stages -> 0.9545 = the sim's 0.955
DRIVER_IDLE_W = 1.0  # per moteus, quiescent + gate drive (not published)
DRIVER_EFF = 0.97  # inverter conduction/switching efficiency at load
LOGIC_W = 8.0  # Raspberry Pi 4 + pi3hat under control-loop load
AUX_W = 4.0  # aux 5 V / 12 V rails, LEDs, fans (light use)
RATED_DELTA_T = 75.0  # winding temperature rise at the vendor continuous rating [K]
AMBIENT = 30.0  # [degC]
WINDING_LIMIT = 120.0  # design limit, well below insulation class F (155 degC)
V_CELL_NOM, V_CELL_MIN, V_CELL_MAX = 3.7, 3.0, 4.2
DIY_GEARBOX_KG = 0.14  # two steel 3:1 planetary stages (ASSUMPTION, from gear volumes)
DIY_HOUSING_KG = 0.10  # 6061 housing + carrier (ASSUMPTION)
USABLE_DOD = 0.8  # use 80 % of the rated energy (LiPo longevity)


@dataclass
class Actuator:
    motor: MotorSpec
    driver: DriverSpec
    ratio: float = GEAR_RATIO
    stage_eff: float = STAGE_EFFICIENCY
    stages: int = 2

    @property
    def eta(self) -> float:
        return self.stage_eff**self.stages

    def peak_torque(self) -> float:
        i = min(self.motor.i_peak, self.driver.i_peak)
        return min(self.motor.tau_peak, self.motor.kt * i) * self.ratio * self.eta

    def cont_torque(self) -> float:
        return self.motor.tau_rated * self.ratio * self.eta

    def no_load_speed(self, v_bus: float) -> float:
        """Joint no-load speed [rad/s] at a bus voltage."""
        rpm = self.motor.no_load_rpm * v_bus / self.motor.v_spec
        return rpm * 2 * math.pi / 60 / self.ratio

    def ke(self) -> float:
        """Back-EMF constant from the no-load figure [V*s/rad, motor side]."""
        return self.motor.v_spec / (self.motor.no_load_rpm * 2 * math.pi / 60)

    def phase_current(self, joint_torque: np.ndarray | float) -> np.ndarray:
        return np.abs(np.asarray(joint_torque)) / (self.ratio * self.eta * self.motor.kt)

    def copper_loss(self, joint_torque: np.ndarray | float) -> np.ndarray:
        tm = np.abs(np.asarray(joint_torque)) / (self.ratio * self.eta)
        return (tm / self.motor.km) ** 2

    def reflected_inertia(self) -> float:
        return self.motor.rotor_inertia * self.ratio**2

    def torque_at_speed(self, w_joint: float, v_bus: float) -> float:
        """Voltage-limited joint torque at a joint speed (simple DC model, R = R_ll)."""
        w_m = abs(w_joint) * self.ratio
        i_v = max(0.0, (v_bus - self.ke() * w_m) / self.motor.r_ll)
        i = min(i_v, self.motor.i_peak, self.driver.i_peak)
        return min(i * self.motor.kt, self.motor.tau_peak) * self.ratio * self.eta


def chosen_actuator() -> Actuator:
    return Actuator(RO80_LITE, MOTEUS_R411)


# ---------------------------------------------------------------------------- battery / bus
@dataclass
class Bus:
    cells: int = HRB_8S.cells

    @property
    def v_nom(self) -> float:
        return self.cells * V_CELL_NOM

    @property
    def v_min(self) -> float:
        return self.cells * V_CELL_MIN

    @property
    def v_max(self) -> float:
        return self.cells * V_CELL_MAX


def battery_choice() -> list[dict[str, Any]]:
    """Why 8S: compare series counts against the driver limit and the joint speed demand."""
    act = chosen_actuator()
    rows = []
    for s in (6, 8, 10, 12):
        b = Bus(s)
        regen_margin = MOTEUS_R411.v_max - b.v_max
        rows.append(
            {
                "cells": s,
                "v_nom": b.v_nom,
                "v_min": b.v_min,
                "v_max": b.v_max,
                "no_load_joint_speed_nom": act.no_load_speed(b.v_nom),
                "no_load_joint_speed_min": act.no_load_speed(b.v_min),
                "regen_margin_v": regen_margin,
                "ok": bool(act.no_load_speed(b.v_min) >= SIM_NO_LOAD_SPEED and regen_margin >= 5.0),
                "why": _bus_reason(act.no_load_speed(b.v_min) >= SIM_NO_LOAD_SPEED, regen_margin),
            }
        )
    return rows


def _bus_reason(fast_enough: bool, margin: float) -> str:
    if margin < 0:
        return "full-charge voltage exceeds the 44 V moteus limit"
    if margin < 5.0:
        return f"only {margin:.1f} V regen headroom (moteus wants max_voltage >= 5 V above supply)"
    if not fast_enough:
        return "joint too slow when the pack is empty"
    return "fast enough when empty, >= 5 V regen headroom"


# ---------------------------------------------------------------------------- trade study
def actuator_trade() -> list[dict[str, Any]]:
    """Integrated actuators vs DIY (motor + 9:1 planetary + moteus) at the 8S bus."""
    bus = Bus()
    rows: list[dict[str, Any]] = []
    for ia in (AK70_10, AK10_9_V3):
        w_nom = ia.no_load_rpm_out * bus.v_nom / ia.v_spec * 2 * math.pi / 60
        rows.append(
            {
                "option": ia.name,
                "type": "integrated",
                "source": ia.source,
                "price_usd": ia.price_usd,
                "mass_kg": ia.mass,
                "peak_torque": ia.tau_peak,
                "cont_torque": ia.tau_rated,
                "no_load_speed_8s": w_nom,
                "reflected_inertia": ia.rotor_inertia * ia.ratio**2,
                "backdrive_nm": ia.backdrive,
                "meets_torque": ia.tau_peak >= SIM_PEAK_TORQUE,
                "meets_speed": w_nom >= SIM_NO_LOAD_SPEED,
            }
        )
    extra_mass = DIY_GEARBOX_KG + DIY_HOUSING_KG + 2 * SKF_61810.mass + MOTEUS_R411.mass + 0.02
    for m in (RO80_LITE, RO80_STD, RI80_KV75, RI100_KV105):
        act = Actuator(m, MOTEUS_R411)
        diy_cost = m.price_usd + MOTEUS_R411.price_usd_qty10 + 2 * SKF_61810.price_eur / 0.923803 + 45 + 40 + 4
        backdrive = m.cogging * act.ratio / act.eta if m.cogging else None
        rows.append(
            {
                "option": f"DIY: {m.name} + 9:1 + moteus r4.11",
                "type": "DIY",
                "source": m.source,
                "price_usd": round(diy_cost, 2),
                "mass_kg": round(m.mass + extra_mass, 3),
                "peak_torque": act.peak_torque(),
                "cont_torque": act.cont_torque(),
                "no_load_speed_8s": act.no_load_speed(bus.v_nom),
                "reflected_inertia": act.reflected_inertia(),
                "backdrive_nm": backdrive,
                "meets_torque": act.peak_torque() >= SIM_PEAK_TORQUE,
                "meets_speed": act.no_load_speed(bus.v_nom) >= SIM_NO_LOAD_SPEED,
            }
        )
    return rows


# ---------------------------------------------------------------------------- sim-driven power
@dataclass
class PowerResult:
    name: str
    duration: float
    p_bus: np.ndarray  # total bus power [W] over time
    p_leg: np.ndarray  # (T, 4)
    i_joint: np.ndarray  # (T, 12) phase current
    p_cu: np.ndarray  # (T, 12)
    p_mech: np.ndarray  # (T, 12)
    t: np.ndarray
    p_joint: np.ndarray  # (T, 12) electrical power drawn per joint
    stats: dict[str, float] = field(default_factory=dict)


def power_from_log(
    name: str, log: dict[str, np.ndarray], act: Actuator | None = None, bus: Bus | None = None
) -> PowerResult:
    """Electrical power and currents implied by a simulated run."""
    act = act or chosen_actuator()
    bus = bus or Bus()
    t = np.asarray(log["t"], dtype=float)
    tau = np.asarray(log["tau"], dtype=float)
    qd = np.asarray(log["qd"], dtype=float)
    p_mech = tau * qd
    p_cu = act.copper_loss(tau)
    motoring = p_mech >= 0
    p_shaft = np.where(motoring, p_mech / act.eta, p_mech * act.eta)
    p_inv = np.where(p_shaft >= 0, p_shaft / DRIVER_EFF, p_shaft * DRIVER_EFF)
    p_joint = p_inv + p_cu / DRIVER_EFF + DRIVER_IDLE_W
    p_leg = p_joint.reshape(len(t), 4, 3).sum(axis=2)
    p_bus = p_leg.sum(axis=1) + LOGIC_W + AUX_W
    i_joint = act.phase_current(tau)
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    st = {
        "duration": dur,
        "p_avg": float(p_bus.mean()),
        "p_peak": float(p_bus.max()),
        "p_min": float(p_bus.min()),
        "p_mech_pos_avg": float(np.clip(p_mech, 0, None).sum(axis=1).mean()),
        "p_cu_avg": float(p_cu.sum(axis=1).mean()),
        "i_bus_avg_nom": float(p_bus.mean() / bus.v_nom),
        "i_bus_peak_min_v": float(p_bus.max() / bus.v_min),
        "i_bus_regen_peak": float(min(0.0, p_bus.min()) / bus.v_min),
        "i_leg_peak_min_v": float(p_leg.max() / bus.v_min),
        "i_leg_rms_nom": float(np.sqrt(np.mean((p_leg / bus.v_nom) ** 2, axis=0)).max()),
        "i_phase_peak": float(i_joint.max()),
        "i_phase_rms_max": float(np.sqrt(np.mean(i_joint**2, axis=0)).max()),
    }
    return PowerResult(name, dur, p_bus, p_leg, i_joint, p_cu, p_mech, t, p_joint, st)


def thermal_from_log(log: dict[str, np.ndarray], act: Actuator | None = None) -> list[dict[str, Any]]:
    """Per-joint RMS torque check against the continuous rating, and steady winding temperature.

    The vendor continuous rating already contains the thermal limit, so the primary check is
    :math:`\\tau_{m,rms} \\le \\tau_{rated}`. The temperature estimate uses an ASSUMED thermal
    resistance :math:`R_{th} = \\Delta T_{rated} / P_{cu,rated}`.
    """
    act = act or chosen_actuator()
    tau = np.asarray(log["tau"], dtype=float)
    tm = np.abs(tau) / (act.ratio * act.eta)
    p_rated = (act.motor.tau_rated / act.motor.km) ** 2
    r_th = RATED_DELTA_T / p_rated
    rows = []
    for j in range(12):
        tm_rms = float(np.sqrt(np.mean(tm[:, j] ** 2)))
        p_cu = float(np.mean((tm[:, j] / act.motor.km) ** 2))
        i_rms = tm_rms / act.motor.kt
        rows.append(
            {
                "joint": f"{LEGS[j // 3]}_{JOINTS[j % 3]}",
                "tau_joint_rms": float(np.sqrt(np.mean(tau[:, j] ** 2))),
                "tau_motor_rms": tm_rms,
                "rated_ratio": tm_rms / act.motor.tau_rated,
                "i_rms": i_rms,
                "p_cu_avg": p_cu,
                "winding_temp": AMBIENT + r_th * p_cu,
                "driver_ok_uncooled": i_rms <= act.driver.i_cont,
            }
        )
    return rows


def thermal_transient(p_cu: float, minutes: float = 30.0, tau_th_s: float = 600.0) -> float:
    """First-order winding temperature after ``minutes`` (ASSUMED thermal time constant)."""
    act = chosen_actuator()
    r_th = RATED_DELTA_T / (act.motor.tau_rated / act.motor.km) ** 2
    return AMBIENT + r_th * p_cu * (1 - math.exp(-minutes * 60 / tau_th_s))


def runtime_minutes(p_avg: float, battery_wh: float = HRB_8S.energy_wh, dod: float = USABLE_DOD) -> float:
    return battery_wh * dod / p_avg * 60.0


MISSION = {"trot": 0.5, "walk": 0.2, "stand": 0.2, "turn": 0.1}


def mission_power(results: dict[str, PowerResult]) -> float:
    return float(sum(w * results[k].stats["p_avg"] for k, w in MISSION.items() if k in results))


# ---------------------------------------------------------------------------- wiring
@dataclass
class Segment:
    name: str
    length_m: float  # one-way
    i_cont: float
    i_peak: float
    v_ref: float
    max_drop_frac: float = 0.02


def wire_at(seg: Segment, awg: int) -> dict[str, Any]:
    """Ampacity, round-trip resistance and drop of ``seg`` in a given gauge."""
    d = AWG_TABLE[awg]
    r = d["ohm_per_km"] / 1000 * 2 * seg.length_m  # round trip
    drop = seg.i_peak * r
    return {
        "segment": seg.name,
        "awg": awg,
        "length_m": seg.length_m,
        "i_cont": seg.i_cont,
        "i_peak": seg.i_peak,
        "ampacity": d["amps"],
        "r_roundtrip_mohm": r * 1000,
        "drop_v": drop,
        "drop_pct": 100 * drop / seg.v_ref,
        "p_loss_peak": seg.i_peak**2 * r,
    }


def size_wire(seg: Segment, derate: float = 1.25) -> dict[str, Any]:
    """Smallest AWG meeting ampacity (continuous x derate) and the voltage-drop limit at peak."""
    for awg in sorted(AWG_TABLE, reverse=True):  # thinnest first
        w = wire_at(seg, awg)
        if float(w["ampacity"]) >= seg.i_cont * derate and float(w["drop_v"]) <= seg.max_drop_frac * seg.v_ref:  # type: ignore[arg-type]
            return w
    raise ValueError(f"no gauge in table satisfies {seg}")


# ---------------------------------------------------------------------------- CAN-FD bus load
def canfd_frame_time(payload: int, f_arb: float = 1e6, f_data: float = 5e6, extended: bool = True) -> float:
    """Worst-case CAN-FD frame duration [s] with bit-rate switching (ISO 11898-1:2015 layout).

    Arbitration phase (nominal rate): SOF, ID (11 or 29 bits), SRR/IDE (ext.), RRS, FDF, res, BRS,
    plus worst-case dynamic stuffing; tail at nominal rate: CRC delimiter, ACK, ACK delimiter,
    EOF (7) and intermission (3). Data phase: ESI, DLC (4), payload, worst-case dynamic stuffing,
    stuff count (4), CRC (17 for <= 16 bytes, else 21) and its fixed stuff bits.
    """
    dlcs = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)
    n = next(d for d in dlcs if d >= payload)
    arb = 1 + 11 + (1 + 1 + 18 if extended else 1) + 1 + 1 + 1 + 1
    arb_stuffed = arb + (arb - 1) // 4
    tail = 1 + 1 + 1 + 7 + 3
    data = 1 + 4 + 8 * n
    data_stuffed = data + (data - 1) // 4
    crc = 17 if n <= 16 else 21
    data_total = data_stuffed + 4 + crc + math.ceil((4 + crc) / 4)
    return (arb_stuffed + tail) / f_arb + data_total / f_data


def can_bus_load(rate_hz: float, servos_per_bus: int, cmd_bytes: int = 24, reply_bytes: int = 24) -> float:
    """Fraction of bus time used by one command + one reply per servo per control cycle."""
    t = servos_per_bus * (canfd_frame_time(cmd_bytes) + canfd_frame_time(reply_bytes))
    return t * rate_hz


def can_table() -> list[dict[str, Any]]:
    rows = []
    for buses in (1, 2, 4):
        per = 12 // buses
        for hz in (500.0, 1000.0):
            load = can_bus_load(hz, per)
            rows.append({"buses": buses, "servos_per_bus": per, "rate_hz": hz, "load": load, "ok": load <= 0.7})
    return rows


# ---------------------------------------------------------------------------- precharge / regen
def precharge(c: float = MJPOWER_SS["c_max"], v: float | None = None, r: float = 10.0) -> dict[str, float]:
    v = v if v is not None else Bus().v_max
    tau = r * c
    return {
        "c_uF": c * 1e6,
        "v": v,
        "r_ohm": r,
        "tau_ms": tau * 1000,
        "t_99_ms": 4.6 * tau * 1000,
        "i_peak": v / r,
        "energy_j": 0.5 * c * v**2,
        "hot_plug_peak_a_30mohm": v / 0.030,
    }


def cap_only_regen_voltage(energy_j: float, c: float = MJPOWER_SS["c_max"], v0: float | None = None) -> float:
    """Bus voltage if regenerated energy had nowhere to go but the controller capacitors."""
    v0 = v0 if v0 is not None else Bus().v_max
    return math.sqrt(v0**2 + 2 * energy_j / c)


def regen_energy(res: PowerResult) -> dict[str, float]:
    """Largest continuous regenerative pulse (negative bus power) in a run."""
    p = res.p_bus
    dt = np.diff(res.t, prepend=res.t[0])
    neg = np.clip(-p, 0, None)
    best = cur = 0.0
    for e in neg * dt:
        cur = cur + e if e > 0 else 0.0
        best = max(best, cur)
    return {"peak_regen_w": float(neg.max()), "largest_pulse_j": float(best)}


def backemf_safe_speed(act: Actuator | None = None, v_limit: float = MOTEUS_R411.v_max) -> float:
    """Joint speed at which an unpowered, back-driven joint's back-EMF reaches the driver limit."""
    act = act or chosen_actuator()
    return v_limit / act.ke() / act.ratio


# ---------------------------------------------------------------------------- gears / bearings
LEWIS_Y = {12: 0.245, 15: 0.290, 17: 0.303, 20: 0.320, 24: 0.337, 30: 0.359, 40: 0.389, 60: 0.422}


def planetary_stage(
    torque_out: float,
    zs: int,
    zp: int,
    zr: int,
    module: float,
    face: float,
    n_planets: int = 3,
    sun_rpm: float = 0.0,
    k_share: float = 1.2,
    e_mod: float = 206e9,
    nu: float = 0.3,
) -> dict[str, float]:
    """Sun/planet mesh of a planetary stage (ring fixed, sun in, carrier out).

    Lewis bending stress with the Barth velocity factor and a Hertz contact stress estimate
    (20 degree pressure angle). ``torque_out`` is the carrier torque of this stage.
    """
    ratio = 1 + zr / zs
    t_sun = torque_out / (ratio * STAGE_EFFICIENCY)
    d_sun = module * zs * 1e-3
    d_pl = module * zp * 1e-3
    ft = t_sun / (d_sun / 2) / n_planets * k_share
    v = math.pi * d_sun * sun_rpm / 60
    kv = (6.1 + v) / 6.1
    y = LEWIS_Y.get(zp, 0.29)
    sigma_b = kv * ft / (face * 1e-3 * module * 1e-3 * y)
    phi = math.radians(20)
    rho1 = d_sun / 2 * math.sin(phi)
    rho2 = d_pl / 2 * math.sin(phi)
    e_star = e_mod / (2 * (1 - nu**2))
    sigma_h = math.sqrt(kv * ft / math.cos(phi) / (face * 1e-3) * e_star / math.pi * (1 / rho1 + 1 / rho2))
    return {
        "ratio": ratio,
        "assembly_ok": float((zs + zr) % n_planets == 0 and zr == zs + 2 * zp),
        "t_sun": t_sun,
        "d_sun_mm": d_sun * 1000,
        "d_ring_mm": module * zr,
        "ft_per_mesh": ft,
        "pitch_velocity": v,
        "kv": kv,
        "sigma_bending_mpa": sigma_b / 1e6,
        "sigma_contact_mpa": sigma_h / 1e6,
    }


def gearbox_design(peak_joint_torque: float, motor_rpm_max: float) -> dict[str, dict[str, float]]:
    """Two identical 3:1 stages: sun 30 / planet 15 / ring 60 teeth, module 1.0, 3 planets."""
    s2 = planetary_stage(peak_joint_torque, 30, 15, 60, 1.0, 8.0, sun_rpm=motor_rpm_max / 3)
    s1 = planetary_stage(peak_joint_torque / (3 * STAGE_EFFICIENCY), 30, 15, 60, 1.0, 6.0, sun_rpm=motor_rpm_max)
    return {"stage1": s1, "stage2": s2}


def bearing_check(
    foot_force: float,
    lever: float,
    spacing: float = 0.016,
    radial: float | None = None,
    rpm: float = 30.0,
    hours: float | None = None,
) -> dict[str, float]:
    """Output bearing pair (2x 61810-2RS1, back-to-back) under the leg's tilting moment."""
    m = foot_force * lever
    fr = radial if radial is not None else foot_force
    p = m / spacing + fr / 2
    l10 = (SKF_61810.C / p) ** 3  # million revolutions
    l10h = l10 * 1e6 / (60 * rpm)
    return {
        "moment_nm": m,
        "bearing_load_n": p,
        "static_safety": SKF_61810.C0 / p,
        "l10_mrev": l10,
        "l10_hours_at_rpm": l10h,
        "rpm": rpm,
    }


# ---------------------------------------------------------------------------- mass roll-up
def mass_rollup() -> dict[str, float]:
    act_mass = {
        "motor (RO80 Lite)": RO80_LITE.mass,
        "planetary 2-stage, steel (ASSUMPTION)": DIY_GEARBOX_KG,
        "housing + carrier, 6061 (ASSUMPTION)": DIY_HOUSING_KG,
        "2x 61810-2RS1": 2 * SKF_61810.mass,
        "moteus r4.11 + fasteners + magnet": MOTEUS_R411.mass + 0.02,
    }
    per_act = sum(act_mass.values())
    other = {
        "battery (HRB 8S 5000)": HRB_8S.mass,
        "Pi 4 + pi3hat + mjpower-ss + DC-DC": 0.046 + 0.030 + MJPOWER_SS["mass"] + 0.03,
        "wiring, connectors, fuse, e-stop (ASSUMPTION)": 0.35,
        "trunk frame + shell (ASSUMPTION)": 1.30,
        "thigh/calf links + feet (ASSUMPTION)": 4 * 0.25,
    }
    total = 12 * per_act + sum(other.values())
    return {
        "per_actuator": per_act,
        **{f"actuator: {k}": v for k, v in act_mass.items()},
        "actuators x12": 12 * per_act,
        **other,
        "total": total,
        "sim_mass": SIM_MASS,
        "delta_pct": 100 * (total - SIM_MASS) / SIM_MASS,
    }


# ---------------------------------------------------------------------------- headline summary
def actuator_summary(act: Actuator | None = None) -> dict[str, float]:
    act = act or chosen_actuator()
    bus = Bus()
    kv_check = 60 / (2 * math.pi * act.motor.kv)
    i_sim_peak = act.phase_current(SIM_PEAK_TORQUE).item()
    return {
        "ratio": act.ratio,
        "eta": act.eta,
        "kt": act.motor.kt,
        "kv": act.motor.kv,
        "ke_from_no_load": act.ke(),
        "kt_ideal_from_kv": kv_check,
        "km": act.motor.km,
        "peak_torque": act.peak_torque(),
        "cont_torque": act.cont_torque(),
        "phase_current_for_sim_peak": i_sim_peak,
        "copper_loss_at_sim_peak": float(act.copper_loss(SIM_PEAK_TORQUE)),
        "copper_loss_at_rated": (act.motor.tau_rated / act.motor.km) ** 2,
        "no_load_speed_nom": act.no_load_speed(bus.v_nom),
        "no_load_speed_min": act.no_load_speed(bus.v_min),
        "no_load_speed_max": act.no_load_speed(bus.v_max),
        "torque_at_18_5_rads_min_v": act.torque_at_speed(18.5, bus.v_min),
        "reflected_inertia": act.reflected_inertia(),
        "sim_armature": SIM_ARMATURE,
        "backdrive_cogging_nm": act.motor.cogging * act.ratio / act.eta,
        "backemf_safe_joint_speed": backemf_safe_speed(act),
        "driver_i_peak": act.driver.i_peak,
        "driver_i_cont": act.driver.i_cont,
    }


def connector_check(
    i_branch_peak: float, i_branch_cont: float, i_main_peak: float, i_main_cont: float
) -> list[dict[str, Any]]:
    x30, x90 = CONNECTORS["XT30"], CONNECTORS["XT90-S"]
    return [
        {
            "where": "leg branch (mjpower-ss -> moteus chain)",
            "connector": "XT30",
            "i_cont": i_branch_cont,
            "i_peak": i_branch_peak,
            "rating": f"{x30['cont']:.0f}/{x30['peak']:.0f} A",
            "ok": i_branch_cont <= x30["cont"] and i_branch_peak <= x30["peak"],
        },
        {
            "where": "battery -> mjpower-ss",
            "connector": "XT90-S (anti-spark)",
            "i_cont": i_main_cont,
            "i_peak": i_main_peak,
            "rating": f"{x90['cont']:.0f}/{x90['peak']:.0f} A",
            "ok": i_main_cont <= x90["cont"] and i_main_peak <= x90["peak"],
        },
    ]


def fuse_check(i_main_cont: float, i_main_peak: float) -> dict[str, Any]:
    return {
        "fuse": FUSE_40A["name"],
        "rating": FUSE_40A["rating_a"],
        "i_cont": i_main_cont,
        "i_peak": i_main_peak,
        "cont_ratio": i_main_cont / FUSE_40A["rating_a"],
        "protects_10awg": FUSE_40A["rating_a"] <= AWG_TABLE[10]["amps"],
        "below_mjpower_ss_cont": FUSE_40A["rating_a"] <= MJPOWER_SS["i_cont"],
        "v_ok": FUSE_40A["v_max"] >= Bus().v_max,
    }


def pi3hat_summary() -> dict[str, Any]:
    return {k: v for k, v in PI3HAT.items() if k != "source"}
