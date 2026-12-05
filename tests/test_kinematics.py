import numpy as np
import pytest

from quadlab.kinematics import (
    foot_positions_body,
    knee_position,
    leg_fk,
    leg_ik,
    leg_jacobian,
    manipulability,
    nominal_joint_angles,
)


def _random_q(rng, p, n=300):
    out = []
    while len(out) < n:
        q = np.array([rng.uniform(-0.7, 0.7), rng.uniform(-1.0, 2.5), rng.uniform(-2.6, -0.3)])
        # IK domain: foot below the hip in the leg plane
        if -p.l_thigh * np.cos(q[1]) - p.l_calf * np.cos(q[1] + q[2]) < -0.03:
            out.append(q)
    return out


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_fk_ik_round_trip(p, rng, side):
    for q in _random_q(rng, p):
        np.testing.assert_allclose(leg_ik(leg_fk(q, side, p), side, p), q, atol=1e-8)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_jacobian_matches_finite_differences(p, rng, side):
    eps = 1e-6
    for q in _random_q(rng, p, 100):
        num = np.column_stack(
            [(leg_fk(q + eps * e, side, p) - leg_fk(q - eps * e, side, p)) / (2 * eps) for e in np.eye(3)]
        )
        np.testing.assert_allclose(leg_jacobian(q, side, p), num, atol=1e-7)


def test_nominal_pose_puts_feet_at_standing_height(p):
    feet = foot_positions_body(nominal_joint_angles(p), p)
    np.testing.assert_allclose(feet[:, 2], -(p.nominal_height - p.foot_radius), atol=1e-9)
    np.testing.assert_allclose(feet[:, 1], p.side * (p.hip_y + p.l_abd), atol=1e-9)


def test_link_lengths_preserved(p, rng):
    for q in _random_q(rng, p, 50):
        knee = knee_position(q, 1.0, p)
        foot = leg_fk(q, 1.0, p)
        assert np.linalg.norm(foot - knee) == pytest.approx(p.l_calf)


def test_singularity_at_straight_knee(p):
    assert manipulability(np.array([0.0, 0.3, 0.0]), 1.0, p) < 1e-6
    assert manipulability(nominal_joint_angles(p)[:3], 1.0, p) > 1e-3
