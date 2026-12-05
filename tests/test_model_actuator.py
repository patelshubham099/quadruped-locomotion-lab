import mujoco
import numpy as np
import pytest

from quadlab.actuator import Actuator, Motor, default_actuator, evaluate_ratio
from quadlab.kinematics import foot_positions_body, nominal_joint_angles
from quadlab.model import build_mjcf, build_urdf
from quadlab.params import LEG_NAMES


@pytest.mark.parametrize("scene", ["flat", "rough", "slope", "nav"])
def test_mjcf_compiles(p, scene):
    m = mujoco.MjModel.from_xml_string(build_mjcf(p, scene))
    assert m.nu == 12 and m.nq == 19
    assert m.actuator_ctrlrange[0, 1] == pytest.approx(p.torque_limit)
    assert m.dof_armature[6] == pytest.approx(p.armature)


def test_mjcf_fk_matches_analytic(p, rng):
    m = mujoco.MjModel.from_xml_string(build_mjcf(p))
    d = mujoco.MjData(m)
    for _ in range(10):
        q = nominal_joint_angles(p) + rng.normal(scale=0.3, size=12)
        d.qpos[0:3] = 0
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[7:19] = q
        mujoco.mj_forward(m, d)
        feet = foot_positions_body(q, p)
        for i, n in enumerate(LEG_NAMES):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{n}_foot_site")
            np.testing.assert_allclose(d.site_xpos[sid], feet[i], atol=1e-9)


def test_urdf_loads_in_mujoco_with_same_kinematics(p, tmp_path):
    path = tmp_path / "ql12.urdf"
    path.write_text(build_urdf(p))
    m = mujoco.MjModel.from_xml_path(str(path))
    assert m.njnt == 12
    d = mujoco.MjData(m)
    q = nominal_joint_angles(p) + 0.1
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    feet = foot_positions_body(q, p)
    for i, n in enumerate(LEG_NAMES):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{n}_calf")
        foot = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ np.array([0, 0, -p.l_calf])
        np.testing.assert_allclose(foot, feet[i], atol=1e-6)


def test_actuator_formulas(p):
    act = default_actuator()
    assert act.peak_torque == pytest.approx(p.torque_limit, rel=0.01)
    assert act.no_load_speed == pytest.approx(p.speed_limit, rel=0.01)
    assert act.reflected_inertia == pytest.approx(p.armature)
    assert float(act.torque_available(0.0)) == pytest.approx(act.peak_torque)
    assert float(act.torque_available(act.no_load_speed)) == pytest.approx(0.0, abs=1e-9)
    assert float(act.torque_available(act.corner_speed())) == pytest.approx(act.peak_torque, rel=1e-6)
    assert act.torque_available(25.0) < act.peak_torque


def test_gear_ratio_trade_off():
    motor = Motor()
    lo, hi = evaluate_ratio(motor, 6, 20, 7, 18), evaluate_ratio(motor, 15, 20, 7, 18)
    assert hi["peak_torque"] > lo["peak_torque"] and hi["no_load_speed"] < lo["no_load_speed"]
    assert hi["reflected_inertia"] / lo["reflected_inertia"] == pytest.approx((15 / 6) ** 2)
    assert Actuator(motor, 9).cont_torque < Actuator(motor, 9).peak_torque
