"""Periodic gait scheduler.

Each leg has a phase ``phi_i = (phase + offset_i) mod 1``. The leg is in stance
while ``phi_i < duty`` and in swing otherwise. Gait changes are applied at the
next phase wrap, an instant at which every foot of every gait here is on the
ground, so switching never drops a leg in mid-air.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gait:
    name: str
    period: float  # stride period T [s]
    duty: float  # stance fraction beta
    offsets: tuple[float, float, float, float]  # FL, FR, RL, RR
    swing_height: float = 0.08

    @property
    def stance_time(self) -> float:
        return self.duty * self.period

    @property
    def swing_time(self) -> float:
        return (1.0 - self.duty) * self.period

    def stride_length(self, speed: float) -> float:
        """Distance the body travels per stride; each foot steps this far."""
        return speed * self.period

    def stance_sweep(self, speed: float) -> float:
        """Distance a stance foot moves relative to the hip."""
        return speed * self.stance_time


GAITS: dict[str, Gait] = {
    "stand": Gait("stand", 0.5, 1.0, (0.0, 0.0, 0.0, 0.0), 0.0),
    # lateral-sequence walk: swing order RL -> FL -> RR -> FR, always 3 feet down
    "walk": Gait("walk", 0.8, 0.75, (0.5, 0.0, 0.75, 0.25), 0.07),
    "trot": Gait("trot", 0.36, 0.5, (0.0, 0.5, 0.5, 0.0), 0.08),
    "pace": Gait("pace", 0.32, 0.5, (0.0, 0.5, 0.0, 0.5), 0.06),
}


class GaitScheduler:
    """Keeps the gait phase and answers stance/swing questions."""

    def __init__(self, gait: str = "stand") -> None:
        self.gait = GAITS[gait]
        self._pending: Gait | None = None
        self.phase = 0.0

    def request(self, name: str) -> None:
        if name == self.gait.name:
            self._pending = None
            return
        if self.gait.name == "stand":
            self.gait = GAITS[name]
            self.phase = 0.0
        else:
            self._pending = GAITS[name]

    def step(self, dt: float) -> None:
        self.phase += dt / self.gait.period
        if self.phase >= 1.0:
            self.phase -= 1.0
            if self._pending is not None:
                self.gait = self._pending
                self._pending = None
                self.phase = 0.0

    def leg_phases(self, phase: float | None = None) -> np.ndarray:
        ph = self.phase if phase is None else phase
        return (ph + np.asarray(self.gait.offsets)) % 1.0

    def contact(self) -> np.ndarray:
        return self.leg_phases() < self.gait.duty if self.gait.duty < 1.0 else np.ones(4, bool)

    def stance_progress(self) -> np.ndarray:
        """0..1 progress through stance for stance legs (1 for swing legs)."""
        if self.gait.duty >= 1.0:
            return np.full(4, 0.5)
        ph = self.leg_phases()
        return np.where(ph < self.gait.duty, ph / self.gait.duty, 1.0)

    def swing_progress(self) -> np.ndarray:
        """0..1 progress through swing for swing legs (0 for stance legs)."""
        if self.gait.duty >= 1.0:
            return np.zeros(4)
        ph = self.leg_phases()
        return np.where(ph >= self.gait.duty, (ph - self.gait.duty) / (1.0 - self.gait.duty), 0.0)

    def swing_time_left(self) -> np.ndarray:
        return (1.0 - self.swing_progress()) * self.gait.swing_time

    def contact_table(self, horizon: int, dt: float) -> np.ndarray:
        """(horizon, 4) predicted contact flags, for the MPC."""
        if self.gait.duty >= 1.0:
            return np.ones((horizon, 4), bool)
        rows = []
        for k in range(horizon):
            ph = self.phase + k * dt / self.gait.period
            if ph >= 1.0 and self._pending is not None:
                g = self._pending
                ph2 = (ph - 1.0) * self.gait.period / g.period
                rows.append(np.ones(4, bool) if g.duty >= 1.0 else ((ph2 + np.asarray(g.offsets)) % 1.0) < g.duty)
            else:
                rows.append(self.leg_phases(ph % 1.0) < self.gait.duty)
        return np.array(rows)
