"""Re-run the simulated scenarios with the *chosen hardware* instead of the idealised actuator.

The hardware profile swaps in

* the real reflected rotor inertia of the CubeMars RO80 KV105 Lite (1600 g*cm^2 x 9^2),
* the real torque-speed envelope (vendor Kt and peak torque, no-load speed at the 24 V
  empty-pack voltage, two-stage planetary efficiency), and
* swing-leg gains retuned for the heavier reflected inertia (Kp 1500 N/m, Kd 50 N*s/m).

With the original gains (Kp 700, Kd 18) the robot falls once the rotor inertia exceeds about
1.2e-4 kg*m^2; the extra damping fixes it. This module is how that claim is checked.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from quadlab import scenarios
from quadlab.actuator import Actuator, Motor
from quadlab.controller import ControllerConfig
from quadlab.hardware import Bus, chosen_actuator
from quadlab.params import RobotParams

HW_KP_SWING = 1500.0
HW_KD_SWING = 50.0


def hw_sim_actuator() -> Actuator:
    """Sim actuator model matching the chosen hardware at the empty-pack bus voltage (worst case)."""
    act = chosen_actuator()
    m = act.motor
    v_min = Bus().v_min
    # the sim uses kt as its back-EMF constant; scale the voltage so the no-load speed is exact
    v_equiv = v_min * m.kt / act.ke()
    motor = Motor(
        name=m.name,
        kt=m.kt,
        resistance=m.r_ll,
        i_peak=m.tau_peak / m.kt,
        i_cont=m.i_rated,
        v_bus=v_equiv,
        rotor_inertia=m.rotor_inertia,
        mass=m.mass,
    )
    return Actuator(motor, act.ratio, act.eta)


def hw_controller_config() -> ControllerConfig:
    return ControllerConfig(kp_swing=np.full(3, HW_KP_SWING), kd_swing=np.full(3, HW_KD_SWING))


@contextlib.contextmanager
def hardware_profile() -> Iterator[None]:
    """Context manager: every scenario built inside uses the hardware profile."""
    orig = scenarios.QuadrupedSim
    rotor = chosen_actuator().motor.rotor_inertia

    class HardwareSim(orig):  # type: ignore[valid-type, misc]
        def __init__(self, *args, **kw):
            p = kw.get("params") or RobotParams()
            kw["params"] = replace(p, rotor_inertia=rotor)
            kw.setdefault("ctrl_cfg", hw_controller_config())
            kw.setdefault("actuator", hw_sim_actuator())
            super().__init__(*args, **kw)

    scenarios.QuadrupedSim = HardwareSim  # type: ignore[misc]
    try:
        yield
    finally:
        scenarios.QuadrupedSim = orig  # type: ignore[misc]


def run_hardware_suite(names: list[str] | None = None) -> dict[str, dict[str, object]]:
    """Run scenarios under the hardware profile; returns ``{name: metrics}``."""
    out: dict[str, dict[str, object]] = {}
    with hardware_profile():
        for name in names or list(scenarios.SCENARIOS):
            res = scenarios.SCENARIOS[name]()
            out[name] = scenarios.metrics(res)
    return out


def run_hardware_logs(names: list[str]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, object]]]:
    """Like :func:`run_hardware_suite` but also returns the raw logs (for the power budget)."""
    logs: dict[str, dict[str, np.ndarray]] = {}
    mets: dict[str, dict[str, object]] = {}
    with hardware_profile():
        for name in names:
            res = scenarios.SCENARIOS[name]()
            logs[name] = res.log
            m = scenarios.metrics(res)
            mets[name] = {
                k: m[k] for k in ("fallen", "distance", "peak_torque", "peak_joint_speed", "mean_power") if k in m
            }
    return logs, mets
