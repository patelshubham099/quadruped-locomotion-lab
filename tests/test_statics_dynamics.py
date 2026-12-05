import mujoco
import numpy as np
import pytest

from quadlab.dynamics import (
    composite_rigid_body,
    control_inertia,
    discretize,
    discretize_srb,
    srb_matrices,
    zmp_from_com,
)
from quadlab.kinematics import leg_gravity_torque, leg_jacobian, leg_link_coms, nominal_joint_angles
from quadlab.model import build_mjcf
from quadlab.statics import foot_force_from_torque, joint_torques_for_force, static_stand_forces


def test_virtual_work(p, rng):
    """tau . dq must equal -F . dp for a small motion (tau = -J^T F)."""
    for _ in range(50):
        q = np.array([rng.uniform(-0.4, 0.4), rng.uniform(0.2, 1.5), rng.uniform(-2.3, -0.8)])
        f = rng.normal(size=3) * 50
        dq = rng.normal(size=3) * 1e-6
        tau = joint_torques_for_force(q, 1.0, f, p)
        dp = leg_jacobian(q, 1.0, p) @ dq
        assert tau @ dq == pytest.approx(-f @ dp, rel=1e-6, abs=1e-12)
        np.testing.assert_allclose(foot_force_from_torque(q, 1.0, tau, p), f, atol=1e-8)


def test_static_stand_forces_balance(p):
    feet = np.array([[0.19, 0.13], [0.19, -0.13], [-0.19, 0.13], [-0.19, -0.13]])
    com = np.array([-0.03, 0.0])
    fz = static_stand_forces(feet, com, 10.0, np.ones(4, bool))
    assert fz.sum() == pytest.approx(98.1)
    np.testing.assert_allclose((feet - com).T @ fz, 0.0, atol=1e-9)
    assert fz[2] > fz[0]  # CoM behind centre -> rear legs carry more


def test_composite_body_matches_mujoco(p):
    m = mujoco.MjModel.from_xml_string(build_mjcf(p))
    d = mujoco.MjData(m)
    q0 = nominal_joint_angles(p)
    d.qpos[0:3] = [0, 0, 1.0]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:19] = q0
    mujoco.mj_forward(m, d)
    mass, com, inertia = composite_rigid_body(q0, p)
    assert mass == pytest.approx(m.body_mass.sum())
    np.testing.assert_allclose(com + np.array([0, 0, 1.0]), d.subtree_com[1], atol=1e-9)
    i_mj = np.zeros((3, 3))
    for b in range(1, m.nbody):
        r = d.ximat[b].reshape(3, 3)
        dd = d.xipos[b] - d.subtree_com[1]
        i_mj += r @ np.diag(m.body_inertia[b]) @ r.T + m.body_mass[b] * (dd @ dd * np.eye(3) - np.outer(dd, dd))
    np.testing.assert_allclose(inertia, i_mj, rtol=1e-5, atol=1e-6)  # MJCF stores 6 significant digits
    ic = control_inertia(q0, p)
    assert np.all(np.diag(ic) < np.diag(inertia)) and np.all(np.diag(ic) > np.diag(p.trunk_inertia()))


def test_gravity_torque_matches_mujoco_bias(p):
    """With zero velocity, MuJoCo's bias force on the leg joints is exactly the gravity torque."""
    m = mujoco.MjModel.from_xml_string(build_mjcf(p))
    d = mujoco.MjData(m)
    m.opt.gravity[:] = [0, 0, -9.81]
    q0 = nominal_joint_angles(p) + 0.2
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:19] = q0
    mujoco.mj_forward(m, d)
    g_body = np.array([0, 0, -9.81])
    for i in range(4):
        tau = leg_gravity_torque(q0[3 * i : 3 * i + 3], p.side[i], g_body, p)
        np.testing.assert_allclose(tau, d.qfrc_bias[6 + 3 * i : 9 + 3 * i], atol=1e-9)
    assert leg_link_coms(q0[:3], 1.0, p).shape == (3, 3)


def test_srb_discretisation_exact(p):
    q0 = nominal_joint_angles(p)
    mass, _, inertia = composite_rigid_body(q0, p)
    r = np.array([[0.2, 0.13, -0.28], [0.2, -0.13, -0.28], [-0.17, 0.13, -0.28], [-0.17, -0.13, -0.28]])
    a, b = srb_matrices(0.4, r, mass, inertia)
    ad1, bd1 = discretize(a, b, 0.024)
    ad2, bd2 = discretize_srb(a, b, 0.024)
    np.testing.assert_allclose(ad1, ad2, atol=1e-12)
    np.testing.assert_allclose(bd1, bd2, atol=1e-12)
    assert np.allclose(np.linalg.matrix_power(a, 3), 0)


def test_srb_free_fall_and_lift(p):
    """With all feet pushing exactly m g the SRB stays still; with no force it falls at g."""
    mass, inertia = 10.0, np.diag([0.05, 0.2, 0.2])
    r = np.array([[0.2, 0.1, -0.3], [0.2, -0.1, -0.3], [-0.2, 0.1, -0.3], [-0.2, -0.1, -0.3]])
    a, b = srb_matrices(0.0, r, mass, inertia)
    x = np.zeros(13)
    x[12] = 9.81
    f = np.tile([0, 0, mass * 9.81 / 4], 4)
    np.testing.assert_allclose(a @ x + b @ f, 0.0, atol=1e-12)
    assert (a @ x)[11] == pytest.approx(-9.81)


def test_zmp_static_equals_com():
    np.testing.assert_allclose(zmp_from_com(np.array([0.1, 0.2, 0.3]), np.zeros(3)), [0.1, 0.2])
    z = zmp_from_com(np.array([0.0, 0.0, 0.3]), np.array([1.0, 0.0, 0.0]))
    assert z[0] == pytest.approx(-0.3 / 9.81)
