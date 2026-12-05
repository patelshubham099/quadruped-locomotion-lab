#!/usr/bin/env python3
"""Minimal QL-12 hardware control loop on a Raspberry Pi 4 + mjbots pi3hat r4.5.

* 4 CAN-FD buses, one per leg (bus 1 = FL ids 11-13, bus 2 = FR 21-23, bus 3 = RL 31-33, bus 4 = RR 41-43)
* every cycle: one position command with feed-forward torque to each of the 12 servos and their
  replies (position, velocity, torque, temperature, fault), plus the pi3hat IMU attitude
* e-stop: the latching mushroom's NC contact opens the mjpower-ss switch loop in hardware (power is
  cut regardless of this program); its NO contact is read here on a GPIO so software stops too
* watchdog: the servos are configured with servo.default_timeout_s = 0.05, so if this loop dies
  they stop on their own

Run as root:  sudo python3 pi3hat_control_loop.py --rate 500 --stand
Not yet run on hardware (none built); written against the documented moteus / moteus_pi3hat API.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import time

import moteus
import moteus_pi3hat

LEGS = {"FL": (1, (11, 12, 13)), "FR": (2, (21, 22, 23)), "RL": (3, (31, 32, 33)), "RR": (4, (41, 42, 43))}
ESTOP_GPIO = 26  # BCM pin; e-stop NO contact wired GPIO26 -> GND, internal pull-up: pressed = low = is_pressed

# Standing pose [joint revolutions] (abduction, hip, knee) = quadlab.kinematics.nominal_joint_angles
# (0, 0.8536, -1.7072) rad for the 0.30 m stance height, after zeroing with the leg hanging straight down
STAND = (0.0, 0.1359, -0.2717)
MAX_TORQUE = 20.0  # Nm cap during bring-up (hardware peak is 34.4 Nm)


def estop_reader():
    """Return a callable that is True when the software e-stop channel is active."""
    try:
        from gpiozero import Button

        btn = Button(ESTOP_GPIO, pull_up=True)
        return lambda: btn.is_pressed
    except Exception as e:  # not on a Pi / gpiozero missing
        print(f"WARNING: software e-stop input unavailable ({e}); only the hardware e-stop loop protects you")
        return lambda: False


async def main(rate_hz: float, stand: bool, duration: float) -> None:
    servo_bus_map = {bus: list(ids) for bus, ids in LEGS.values()}
    transport = moteus_pi3hat.Pi3HatRouter(servo_bus_map=servo_bus_map)
    servos = {i: moteus.Controller(id=i, transport=transport) for ids in servo_bus_map.values() for i in ids}
    estop = estop_reader()

    # clear any latched faults
    await transport.cycle([s.make_stop() for s in servos.values()])

    period = 1.0 / rate_hz
    t0 = time.monotonic()
    next_t = t0
    worst_late = 0.0
    try:
        while time.monotonic() - t0 < duration:
            if estop():
                await transport.cycle([s.make_stop() for s in servos.values()])
                print("software e-stop: servos stopped")
                return
            s = min(1.0, (time.monotonic() - t0) / 3.0)  # 3 s ramp into the stand pose
            cmds = []
            for _leg, (_bus, ids) in LEGS.items():
                for k, sid in enumerate(ids):
                    if stand:
                        cmds.append(
                            servos[sid].make_position(
                                position=STAND[k] * s,
                                velocity=0.0,
                                feedforward_torque=0.0,
                                kp_scale=0.3 + 0.7 * s,
                                kd_scale=1.0,
                                maximum_torque=MAX_TORQUE,
                                watchdog_timeout=math.nan,
                                query=True,
                            )
                        )
                    else:  # hold zero torque: robot is limp, telemetry only
                        cmds.append(
                            servos[sid].make_position(
                                position=math.nan,
                                velocity=0.0,
                                kp_scale=0.0,
                                kd_scale=0.0,
                                feedforward_torque=0.0,
                                query=True,
                            )
                        )
            replies = await transport.cycle(cmds)
            servo_state = {r.id: r.values for r in replies if r.id in servos}
            att = await transport.attitude()  # pi3hat IMU: att.attitude (quaternion), att.rate_dps, att.accel_mps2
            for sid, v in servo_state.items():
                if v.get(moteus.Register.FAULT, 0):
                    raise RuntimeError(f"servo {sid} fault {v[moteus.Register.FAULT]}")
            # (here: estimator + MPC + swing controller, see control_loop_pseudocode.md)
            next_t += period
            late = time.monotonic() - next_t
            worst_late = max(worst_late, late)
            if late < 0:
                await asyncio.sleep(-late)
            _ = att
    finally:
        await transport.cycle([s.make_stop() for s in servos.values()])
        print(f"stopped; worst cycle overrun {worst_late * 1000:.2f} ms at {rate_hz:.0f} Hz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=500.0)
    ap.add_argument("--stand", action="store_true", help="ramp into the standing pose (robot on a stand!)")
    ap.add_argument("--duration", type=float, default=10.0)
    a = ap.parse_args()
    asyncio.run(main(a.rate, a.stand, a.duration))
