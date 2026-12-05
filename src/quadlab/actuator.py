r"""Actuator model and sizing: motor + single-stage planetary reducer.

The joint torques and speeds the gait needs (see :mod:`quadlab.calc`) set the
motor and gear ratio. For a motor with torque constant :math:`k_t`, phase
resistance :math:`R`, bus voltage :math:`V` and a reducer of ratio :math:`N`
and efficiency :math:`\eta`:

* peak joint torque :math:`\tau_{pk} = k_t I_{pk} N \eta`
* voltage-limited current :math:`I_V(\omega) = (V - k_t N \omega)/R`
* joint no-load speed :math:`\omega_{nl} = V / (k_t N)`
* copper loss :math:`P_{cu} = I^2 R` with :math:`I = \tau/(k_t N \eta)`
* reflected inertia :math:`J_{refl} = J_{rotor} N^2` (the MJCF ``armature``)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Motor:
    name: str = "QL-8318 outrunner (illustrative spec)"
    kt: float = 0.0975  # torque constant [N*m/A]
    resistance: float = 0.18  # phase resistance [ohm]
    i_peak: float = 40.0  # [A]
    i_cont: float = 14.0  # continuous, thermally limited [A]
    v_bus: float = 24.0  # [V]
    rotor_inertia: float = 6.0e-5  # [kg*m^2]
    mass: float = 0.38  # [kg]


@dataclass(frozen=True)
class Actuator:
    motor: Motor
    gear_ratio: float = 9.0
    efficiency: float = 0.955  # single-stage planetary

    @property
    def peak_torque(self) -> float:
        return self.motor.kt * self.motor.i_peak * self.gear_ratio * self.efficiency

    @property
    def cont_torque(self) -> float:
        return self.motor.kt * self.motor.i_cont * self.gear_ratio * self.efficiency

    @property
    def no_load_speed(self) -> float:
        return self.motor.v_bus / (self.motor.kt * self.gear_ratio)

    @property
    def reflected_inertia(self) -> float:
        return self.motor.rotor_inertia * self.gear_ratio**2

    def torque_available(self, speed: np.ndarray | float) -> np.ndarray:
        """Joint torque available at a joint speed (peak-current or voltage limited)."""
        w = np.abs(np.asarray(speed, dtype=float))
        i_v = np.clip((self.motor.v_bus - self.motor.kt * self.gear_ratio * w) / self.motor.resistance, 0.0, None)
        return np.minimum(self.motor.i_peak, i_v) * self.motor.kt * self.gear_ratio * self.efficiency

    def current(self, torque: np.ndarray | float) -> np.ndarray:
        return np.asarray(torque) / (self.motor.kt * self.gear_ratio * self.efficiency)

    def copper_loss(self, torque: np.ndarray | float) -> np.ndarray:
        return self.current(torque) ** 2 * self.motor.resistance

    def corner_speed(self) -> float:
        """Joint speed above which the voltage limit cuts the peak torque."""
        m = self.motor
        return (m.v_bus - m.i_peak * m.resistance) / (m.kt * self.gear_ratio)


def evaluate_ratio(
    motor: Motor, ratio: float, tau_peak: float, tau_rms: float, speed_peak: float, efficiency: float = 0.955
) -> dict[str, float | bool]:
    """Check one gear ratio against the gait's torque/speed demand."""
    act = Actuator(motor, ratio, efficiency)
    avail = float(act.torque_available(speed_peak))
    return {
        "ratio": ratio,
        "peak_torque": act.peak_torque,
        "torque_margin": act.peak_torque / tau_peak,
        "torque_at_peak_speed": avail,
        "no_load_speed": act.no_load_speed,
        "speed_margin": act.no_load_speed / speed_peak,
        "rms_current": float(act.current(tau_rms)),
        "rms_copper_loss": float(act.copper_loss(tau_rms)),
        "reflected_inertia": act.reflected_inertia,
        "feasible": bool(
            act.peak_torque >= 1.3 * tau_peak
            and act.no_load_speed >= 1.3 * speed_peak
            and act.current(tau_rms) <= motor.i_cont
        ),
    }


def default_actuator() -> Actuator:
    return Actuator(Motor(), 9.0)
