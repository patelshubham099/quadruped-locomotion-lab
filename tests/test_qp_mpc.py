import numpy as np
import pytest

from quadlab.balance_qp import BalanceQP
from quadlab.dynamics import composite_rigid_body, control_inertia, discretize_srb, srb_matrices
from quadlab.kinematics import nominal_joint_angles
from quadlab.mpc import ConvexMPC, MPCConfig, make_state
from quadlab.params import GRAVITY


@pytest.fixture(scope="module")
def body(p):
    q0 = nominal_joint_angles(p)
    m, com, _ = composite_rigid_body(q0, p)
    return m, com, control_inertia(q0, p)


def _feet(p, com):
    return p.nominal_foot_offsets() - com


def _check_friction(f, mu, tol=1e-3):
    for fi in f:
        assert fi[2] >= -tol
        assert abs(fi[0]) <= mu * fi[2] + tol
        assert abs(fi[1]) <= mu * fi[2] + tol


def test_mpc_static_hold(p, body):
    m, com, inertia = body
    mpc = ConvexMPC(m, inertia)
    x0 = make_state(np.zeros(3), np.array([0, 0, 0.27]), np.zeros(3), np.zeros(3))
    xr = np.tile(x0, (mpc.cfg.horizon, 1))
    f = mpc.solve(x0, xr, np.ones((mpc.cfg.horizon, 4), bool), _feet(p, com))
    assert f[:, 2].sum() == pytest.approx(m * GRAVITY, rel=0.005)
    np.testing.assert_allclose(f[:, :2], 0, atol=0.5)
    _check_friction(f, mpc.cfg.mu)


def test_mpc_respects_swing_and_friction(p, body):
    m, com, inertia = body
    mpc = ConvexMPC(m, inertia, MPCConfig(mu=0.4))
    x0 = make_state(np.array([0.05, -0.03, 0.0]), np.array([0, 0, 0.26]), np.zeros(3), np.array([0.3, 0, 0]))
    xr = np.tile(make_state(np.zeros(3), np.array([0, 0, 0.27]), np.zeros(3), np.array([0.8, 0, 0])), (12, 1))
    table = np.tile([True, False, False, True], (12, 1))
    f = mpc.solve(x0, xr, table, _feet(p, com))
    np.testing.assert_allclose(f[[1, 2]], 0, atol=1e-6)
    assert f[[0, 3], 0].sum() > 0  # accelerate forwards
    _check_friction(f, 0.4)
    assert mpc.last_plan is not None and mpc.last_plan.shape == (12, 13)


def test_mpc_closed_loop_on_srb_model_converges(p, body):
    m, _, inertia = body
    mpc = ConvexMPC(m, inertia)
    feet_w = p.nominal_foot_offsets() + np.array([0, 0, 0.3])
    x = make_state(np.array([0.1, -0.08, 0.05]), np.array([0, 0, 0.25]), np.zeros(3), np.zeros(3))
    ref = make_state(np.zeros(3), np.array([0, 0, 0.27]), np.zeros(3), np.zeros(3))
    for _ in range(60):
        r = feet_w - x[3:6]
        f = mpc.solve(x, np.tile(ref, (12, 1)), np.ones((12, 4), bool), r)
        a, b = srb_matrices(x[2], r, m, inertia)
        ad, bd = discretize_srb(a, b, mpc.cfg.dt)
        x = ad @ x + bd @ f.ravel()
    assert np.abs(x[0:2]).max() < 0.01
    assert x[5] == pytest.approx(0.27, abs=0.005)


def test_balance_qp_holds_weight_and_rotates(p, body):
    m, com, inertia = body
    qp = BalanceQP(m, inertia)
    r = _feet(p, com)
    eye = np.eye(3)
    f = qp.solve(
        np.zeros(3), np.zeros(3), eye, np.zeros(3), np.zeros(3), np.zeros(3), eye, np.zeros(3), r, np.ones(4, bool)
    )
    assert f[:, 2].sum() == pytest.approx(m * GRAVITY, rel=0.02)
    _check_friction(f, qp.mu)
    roll = np.array([[1, 0, 0], [0, np.cos(0.1), -np.sin(0.1)], [0, np.sin(0.1), np.cos(0.1)]])
    f2 = qp.solve(
        np.zeros(3), np.zeros(3), eye, np.zeros(3), np.zeros(3), np.zeros(3), roll, np.zeros(3), r, np.ones(4, bool)
    )
    assert f2[[0, 2], 2].sum() > f2[[1, 3], 2].sum()  # +roll lifts the left side: left feet push harder
