"""End-to-end MuJoCo tests: the robot must actually walk, track commands and survive pushes."""

import numpy as np
import pytest

from quadlab.controller import Command
from quadlab.sim import Push, QuadrupedSim


def _cmd(gait, vx=0.0, vy=0.0, wz=0.0, t_start=0.5):
    return lambda t: Command(vx=vx, vy=vy, yaw_rate=wz, gait=gait) if t >= t_start else Command(gait="stand")


def test_stand_holds_height_and_pose():
    sim = QuadrupedSim()
    log = sim.run(1.5, Command(gait="stand"))
    assert not sim.fallen
    assert log["pos"][-1, 2] == pytest.approx(0.30, abs=0.01)
    assert np.abs(log["rpy"][-50:, :2]).max() < 0.02


@pytest.mark.parametrize(("gait", "vx"), [("trot", 0.6), ("walk", 0.25)])
def test_gait_reaches_commanded_velocity(gait, vx):
    sim = QuadrupedSim()
    log = sim.run(4.0, _cmd(gait, vx))
    assert not sim.fallen
    m = log["t"] > 2.5
    assert log["vel_body"][m, 0].mean() == pytest.approx(vx, abs=0.08)
    assert abs(log["vel_body"][m, 1].mean()) < 0.08
    contacts = log["contact"][m].sum(axis=1)
    assert contacts.min() >= (1 if gait == "trot" else 2)


def test_trot_turning():
    sim = QuadrupedSim()
    log = sim.run(4.0, _cmd("trot", 0.3, wz=0.8))
    assert not sim.fallen
    assert log["omega"][log["t"] > 2.5, 2].mean() == pytest.approx(0.8, abs=0.12)


def test_push_recovery():
    sim = QuadrupedSim()
    log = sim.run(4.0, _cmd("trot"), pushes=[Push(1.5, 0.1, (0.0, 60.0, 0.0))])
    assert not sim.fallen
    peak = np.abs(log["vel"][:, 1]).max()
    assert peak > 0.25  # the push really moved it
    assert np.abs(log["vel"][log["t"] > 3.3, 1]).mean() < 0.12  # and it recovered


def test_estimator_error_bounded_in_closed_loop():
    sim = QuadrupedSim(use_estimator=True)
    log = sim.run(4.0, _cmd("trot", 0.5))
    assert not sim.fallen
    m = log["t"] > 1.0
    err = np.linalg.norm(log["est_vel"][m] - log["vel"][m], axis=1)
    assert np.sqrt(np.mean(err**2)) < 0.12
    assert np.abs(log["est_pos"][m, 2] - log["pos"][m, 2]).max() < 0.02
    assert log["vel_body"][log["t"] > 2.5, 0].mean() == pytest.approx(0.5, abs=0.1)


def test_motor_limits_enforced():
    sim = QuadrupedSim()
    log = sim.run(2.0, _cmd("trot", 0.8))
    lim = sim.actuator.torque_available(log["qd"])
    assert np.all(np.abs(log["tau"]) <= lim + 1e-6)
