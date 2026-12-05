import numpy as np
import pytest

from quadlab.foothold import raibert_foothold
from quadlab.gait import GAITS, GaitScheduler
from quadlab.stability import convex_hull, polygon_area, stability_margin, support_polygon
from quadlab.swing import swing_trajectory

SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


def test_hull_and_area():
    pts = np.vstack([SQUARE, [[0.5, 0.5], [0.2, 0.3]]])
    hull = convex_hull(pts)
    assert len(hull) == 4
    assert polygon_area(hull) == pytest.approx(1.0)


def test_stability_margin_signs():
    assert stability_margin([0.5, 0.5], SQUARE) == pytest.approx(0.5)
    assert stability_margin([0.9, 0.5], SQUARE) == pytest.approx(0.1)
    assert stability_margin([1.2, 0.5], SQUARE) == pytest.approx(-0.2)
    line = SQUARE[[0, 2]]
    assert stability_margin([0.5, 0.5], line) == pytest.approx(0.0, abs=1e-12)
    assert stability_margin([1.0, 0.0], line) < 0


def test_support_polygon_from_contacts():
    feet = np.array([[0.2, 0.1, 0], [0.2, -0.1, 0], [-0.2, 0.1, 0], [-0.2, -0.1, 0]])
    assert len(support_polygon(feet, [1, 1, 1, 1])) == 4
    assert len(support_polygon(feet, [1, 0, 1, 1])) == 3


@pytest.mark.parametrize(("name", "n_down"), [("trot", {2}), ("pace", {2}), ("walk", {3}), ("stand", {4})])
def test_gait_contact_counts(name, n_down):
    g = GaitScheduler("stand")
    g.request(name)
    counts = set()
    for _ in range(int(GAITS[name].period / 0.002) * 2):
        g.step(0.002)
        counts.add(int(g.contact().sum()))
    assert counts <= n_down | {4}
    assert n_down & counts


def test_gait_duty_factor():
    g = GaitScheduler("stand")
    g.request("walk")
    n, stance = 4000, np.zeros(4)
    for _ in range(n):
        stance += g.contact()
        g.step(GAITS["walk"].period / n)
    np.testing.assert_allclose(stance / n, GAITS["walk"].duty, atol=2e-3)


def test_gait_switch_happens_with_all_feet_down():
    g = GaitScheduler("stand")
    g.request("trot")
    for _ in range(100):
        g.step(0.002)
    g.request("walk")
    switched = False
    for _ in range(400):
        before = g.gait.name
        g.step(0.002)
        if g.gait.name != before:
            switched = True
            # at the switch instant the old pattern had every foot on the ground
            assert g.contact().all() or g.leg_phases().min() < 1e-6
            break
    assert switched


def test_contact_table_matches_future():
    g = GaitScheduler("stand")
    g.request("trot")
    table = g.contact_table(12, 0.024)
    for k in range(12):
        assert np.array_equal(table[k], g.contact())
        for _ in range(12):
            g.step(0.002)


def test_swing_trajectory_endpoints_and_apex():
    p0, pf = np.array([0.0, 0.0, 0.02]), np.array([0.15, 0.03, 0.02])
    pos0, vel0 = swing_trajectory(p0, pf, 0.0, 0.08, 0.18)
    pos1, vel1 = swing_trajectory(p0, pf, 1.0, 0.08, 0.18)
    posm, _ = swing_trajectory(p0, pf, 0.5, 0.08, 0.18)
    np.testing.assert_allclose(pos0, p0)
    np.testing.assert_allclose(pos1, pf)
    np.testing.assert_allclose(vel0, 0, atol=1e-12)
    np.testing.assert_allclose(vel1, 0, atol=1e-12)
    assert posm[2] == pytest.approx(0.10)


def test_swing_velocity_is_derivative():
    p0, pf, T = np.array([0.0, 0.0, 0.02]), np.array([0.15, -0.02, 0.05]), 0.2
    for s in np.linspace(0.05, 0.95, 10):
        ds = 1e-6
        num = (swing_trajectory(p0, pf, s + ds, 0.07, T)[0] - swing_trajectory(p0, pf, s - ds, 0.07, T)[0]) / (
            2 * ds * T
        )
        np.testing.assert_allclose(swing_trajectory(p0, pf, s, 0.07, T)[1], num, atol=1e-5)


def test_raibert_foothold():
    off = np.array([0.19, 0.13, -0.28])
    kw = dict(
        body_pos=np.array([1.0, 2.0, 0.3]),
        yaw=0.0,
        foot_offset_body=off,
        t_remaining=0.0,
        stance_time=0.18,
        height=0.3,
        ground_z=0.02,
        yaw_rate_cmd=0.0,
    )
    still = raibert_foothold(vel_world=np.zeros(3), vcmd_world=np.zeros(3), **kw)
    np.testing.assert_allclose(still, [1.19, 2.13, 0.02])
    fwd = raibert_foothold(vel_world=np.array([0.5, 0, 0]), vcmd_world=np.array([0.5, 0, 0]), **kw)
    assert fwd[0] - still[0] == pytest.approx(0.5 * 0.18 / 2)
    slow = raibert_foothold(vel_world=np.array([0.8, 0, 0]), vcmd_world=np.array([0.5, 0, 0]), **kw)
    assert slow[0] > fwd[0]  # moving too fast -> step further ahead to brake
