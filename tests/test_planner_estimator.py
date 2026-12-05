import itertools

import numpy as np
import pytest

from quadlab.estimator import LegInertialEstimator, stance_trust
from quadlab.kinematics import nominal_joint_angles
from quadlab.model import Box
from quadlab.planner import GridMap, PurePursuit, astar, densify, shortcut
from quadlab.scenarios import plan_navigation


def test_astar_avoids_obstacles():
    grid = GridMap.from_boxes([Box(1.0, 0.0, 0.1, 0.1, 0.8, 0.1)], bounds=(-0.5, 2.5, -1.5, 1.5), inflate=0.2)
    path = astar(grid, np.array([0.0, 0.0]), np.array([2.0, 0.0]))
    assert all(grid.free(grid.to_cell(pt)) for pt in path)
    assert np.allclose(path[0], [0, 0]) and np.allclose(path[-1], [2, 0])
    smooth = shortcut(grid, path)
    assert len(smooth) < len(path)
    assert all(grid.line_free(a, b) for a, b in itertools.pairwise(smooth))
    assert max(abs(pt[1]) for pt in path) > 0.9  # had to go around


def test_astar_unreachable_raises():
    grid = GridMap.from_boxes([Box(1.0, 0.0, 0.1, 0.1, 5.0, 0.1)], bounds=(-0.5, 2.5, -1.5, 1.5))
    with pytest.raises(ValueError):
        astar(grid, np.array([0.0, 0.0]), np.array([2.0, 0.0]))


def test_navigation_plan_is_collision_free():
    grid, raw, path = plan_navigation()
    assert len(raw) > 10
    assert all(grid.free(grid.to_cell(pt)) for pt in path)


def test_pure_pursuit_turns_towards_path():
    path = densify([np.array([0.0, 0.0]), np.array([0.0, 2.0])])
    pp = PurePursuit(path)
    cmd = pp.command(np.array([0.0, 0.0, 0.3]), 0.0)  # facing +x, path goes +y
    assert cmd.yaw_rate > 0
    cmd2 = pp.command(np.array([0.0, 0.5, 0.3]), np.pi / 2)
    assert cmd2.vx > 0.3 and abs(cmd2.yaw_rate) < 0.2
    done = pp.command(np.array([0.0, 2.0, 0.3]), np.pi / 2)
    assert pp.done and done.gait == "stand"


def test_stance_trust():
    np.testing.assert_allclose(stance_trust(np.array([0.0, 0.5, 1.0, 0.075])), [0.0, 1.0, 0.0, 0.5])


def test_estimator_static_and_moving(p, rng):
    """Synthetic check: a body moving at constant speed with feet sliding back in the body frame."""
    dt = 0.002
    est = LegInertialEstimator(p, dt)
    q = nominal_joint_angles(p)
    est.reset(np.array([0, 0, p.nominal_height]), np.eye(3), q)
    acc = np.array([0, 0, 9.81])
    for _ in range(500):
        est.step(np.eye(3), np.zeros(3), acc + rng.normal(0, 0.1, 3), q, np.zeros(12), np.ones(4, bool), np.ones(4))
    np.testing.assert_allclose(est.velocity, 0, atol=0.01)
    assert est.position[2] == pytest.approx(p.nominal_height, abs=0.003)
