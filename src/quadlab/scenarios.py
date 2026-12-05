"""Named simulation scenarios used by the CLI, the tests, the media and the dashboard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from quadlab.controller import Command, rot_to_rpy
from quadlab.model import Box, navigation_obstacles
from quadlab.planner import GridMap, PurePursuit, astar, densify, shortcut
from quadlab.sim import Push, QuadrupedSim


@dataclass
class ScenarioResult:
    name: str
    title: str
    log: dict[str, np.ndarray]
    scene: str
    obstacles: list[Box] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)
    sim: QuadrupedSim | None = None


def _staircase(t: float, steps: list[tuple[float, Command]]) -> Command:
    cmd = steps[0][1]
    for t0, c in steps:
        if t >= t0:
            cmd = c
    return cmd


def stand_pose(duration: float = 8.0) -> ScenarioResult:
    """Body pose control while standing."""
    sim = QuadrupedSim()

    def cmd(t: float) -> Command:
        w = 2 * np.pi / 4.0
        if t < 2.0:
            return Command(gait="stand", roll=0.25 * np.sin(w * t))
        if t < 4.0:
            return Command(gait="stand", pitch=0.2 * np.sin(w * (t - 2)))
        if t < 6.0:
            return Command(gait="stand", yaw=0.3 * np.sin(w * (t - 4)))
        return Command(gait="stand", height=0.30 + 0.06 * np.sin(w * (t - 6)))

    log = sim.run(duration, cmd)
    return ScenarioResult("stand", "Stand: body pose control (roll, pitch, yaw, height)", log, "flat", sim=sim)


def walk(duration: float = 10.0, speed: float = 0.3) -> ScenarioResult:
    """Statically stable lateral-sequence walk."""
    sim = QuadrupedSim()
    log = sim.run(
        duration, lambda t: _staircase(t, [(0, Command(gait="stand")), (0.5, Command(vx=speed, gait="walk"))])
    )
    return ScenarioResult("walk", f"Walk: statically-stable crawl at {speed} m/s", log, "flat", sim=sim)


def trot(duration: float = 10.0) -> ScenarioResult:
    """Trot through a speed staircase."""
    sim = QuadrupedSim()
    steps = [
        (0.0, Command(gait="stand")),
        (0.5, Command(vx=0.4, gait="trot")),
        (3.5, Command(vx=0.8, gait="trot")),
        (6.5, Command(vx=1.2, gait="trot")),
    ]
    log = sim.run(duration, lambda t: _staircase(t, steps))
    return ScenarioResult("trot", "Trot: speed staircase 0.4 -> 0.8 -> 1.2 m/s", log, "flat", sim=sim)


def pace(duration: float = 8.0, speed: float = 0.3) -> ScenarioResult:
    """Pace (lateral pairs)."""
    sim = QuadrupedSim()
    log = sim.run(
        duration, lambda t: _staircase(t, [(0, Command(gait="stand")), (0.5, Command(vx=speed, gait="pace"))])
    )
    return ScenarioResult("pace", f"Pace: lateral pairs at {speed} m/s", log, "flat", sim=sim)


def turn(duration: float = 10.0) -> ScenarioResult:
    """Circle, then sidestep while turning."""
    sim = QuadrupedSim()
    steps = [
        (0.0, Command(gait="stand")),
        (0.5, Command(vx=0.4, yaw_rate=0.8, gait="trot")),
        (5.5, Command(vx=0.0, vy=0.25, yaw_rate=-0.6, gait="trot")),
    ]
    log = sim.run(duration, lambda t: _staircase(t, steps))
    return ScenarioResult(
        "turn", "Turn: circle at 0.4 m/s and 0.8 rad/s, then sidestep while turning", log, "flat", sim=sim
    )


PUSHES = [Push(2.0, 0.1, (0.0, 60.0, 0.0)), Push(4.5, 0.1, (80.0, 0.0, 0.0)), Push(7.0, 0.1, (0.0, -60.0, 0.0))]


def push(duration: float = 9.5) -> ScenarioResult:
    """Push recovery while trotting in place."""
    sim = QuadrupedSim()
    log = sim.run(
        duration, lambda t: _staircase(t, [(0, Command(gait="stand")), (0.5, Command(gait="trot"))]), pushes=PUSHES
    )
    return ScenarioResult(
        "push",
        "Push recovery: 6-8 N*s shoves while trotting in place",
        log,
        "flat",
        sim=sim,
        extra={"pushes": [p.__dict__ for p in PUSHES]},
    )


def estimator(duration: float = 10.0) -> ScenarioResult:
    """Closed loop on the Kalman-filter state estimate."""
    sim = QuadrupedSim(use_estimator=True)
    steps = [
        (0.0, Command(gait="stand")),
        (0.5, Command(vx=0.5, gait="trot")),
        (4.0, Command(vx=0.3, vy=0.2, gait="trot")),
        (7.0, Command(vx=0.6, yaw_rate=0.5, gait="trot")),
    ]
    log = sim.run(duration, lambda t: _staircase(t, steps))
    return ScenarioResult(
        "estimator", "Closed loop on estimated state (IMU + leg odometry Kalman filter)", log, "flat", sim=sim
    )


def rough(duration: float = 8.0) -> ScenarioResult:
    """Blind trot over random tiles."""
    sim = QuadrupedSim(scene="rough")
    log = sim.run(duration, lambda t: _staircase(t, [(0, Command(gait="stand")), (0.5, Command(vx=0.5, gait="trot"))]))
    from quadlab.model import rough_terrain

    return ScenarioResult(
        "rough", "Rough terrain: blind trot over 0-3 cm random tiles", log, "rough", rough_terrain(), sim=sim
    )


def slope(duration: float = 9.0) -> ScenarioResult:
    """Climb an 8 degree ramp."""
    sim = QuadrupedSim(scene="slope")
    log = sim.run(duration, lambda t: _staircase(t, [(0, Command(gait="stand")), (0.5, Command(vx=0.5, gait="trot"))]))
    from quadlab.model import slope_terrain

    return ScenarioResult(
        "slope", "Slope: climb an 8 degree ramp onto a 28 cm plateau", log, "slope", slope_terrain(), sim=sim
    )


NAV_START = np.array([0.0, 0.0])
NAV_GOAL = np.array([4.5, 0.3])


def plan_navigation(
    start: np.ndarray = NAV_START, goal: np.ndarray = NAV_GOAL
) -> tuple[GridMap, list[np.ndarray], np.ndarray]:
    grid = GridMap.from_boxes(navigation_obstacles())
    raw = astar(grid, start, goal)
    smooth = shortcut(grid, raw)
    return grid, raw, densify(smooth)


def navigate(duration: float = 16.0) -> ScenarioResult:
    """A* + pure pursuit through an obstacle course."""
    grid, raw, path = plan_navigation()
    sim = QuadrupedSim(scene="nav")
    pp = PurePursuit(path, speed=0.5)
    reached: list[float] = []

    def cmd(t: float) -> Command:
        if t < 0.5:
            return Command(gait="stand")
        st = sim.true_state()
        c = pp.command(st.pos, rot_to_rpy(st.rot)[2])
        if pp.done and not reached:
            reached.append(t)
        return c

    log = sim.run(duration, cmd)
    final = log["pos"][-1, :2]
    return ScenarioResult(
        "navigate",
        "Navigate: A* on an occupancy grid + pure pursuit through an obstacle course",
        log,
        "nav",
        navigation_obstacles(),
        sim=sim,
        extra={
            "path": path.tolist(),
            "raw_path_len": len(raw),
            "goal": NAV_GOAL.tolist(),
            "reached_time": reached[0] if reached else None,
            "final_error": float(np.linalg.norm(final - NAV_GOAL)),
            "grid": {"origin": grid.origin, "res": grid.res, "shape": grid.occ.shape},
        },
    )


def tour(duration: float = 16.0) -> ScenarioResult:
    """Gait tour with transitions."""
    sim = QuadrupedSim()
    steps = [
        (0.0, Command(gait="stand")),
        (0.6, Command(vx=0.25, gait="walk")),
        (4.5, Command(vx=0.6, gait="trot")),
        (8.0, Command(vx=0.5, yaw_rate=0.7, gait="trot")),
        (11.0, Command(vx=0.3, gait="trot")),  # straighten out before the gait switch
        (11.6, Command(vx=0.3, gait="pace")),
        (14.5, Command(gait="stand")),
    ]
    log = sim.run(duration, lambda t: _staircase(t, steps))
    return ScenarioResult("tour", "Gait tour: stand -> walk -> trot -> turn -> pace -> stand", log, "flat", sim=sim)


SCENARIOS: dict[str, Callable[[], ScenarioResult]] = {
    "tour": tour,
    "trot": trot,
    "walk": walk,
    "pace": pace,
    "turn": turn,
    "push": push,
    "stand": stand_pose,
    "estimator": estimator,
    "rough": rough,
    "slope": slope,
    "navigate": navigate,
}


def metrics(res: ScenarioResult) -> dict[str, object]:
    """Headline numbers of a run (used in the README and the dashboard)."""
    log = res.log
    t = log["t"]
    out: dict[str, object] = {
        "name": res.name,
        "title": res.title,
        "duration": float(t[-1]),
        "fallen": bool(log["fallen"]),
        "distance": float(np.linalg.norm(log["pos"][-1, :2] - log["pos"][0, :2])),
        "peak_torque": float(np.abs(log["tau"]).max()),
        "peak_joint_speed": float(np.abs(log["qd"]).max()),
        "mean_power": float(np.mean(np.sum(np.clip(log["tau"] * log["qd"], 0, None), axis=1))),
    }
    moving = np.linalg.norm(log["cmd"], axis=1) > 1e-3
    settled = moving & (np.abs(log["cmd"] - log["cmd_raw"]).max(axis=1) < 1e-6)
    if settled.any():
        err = log["vel_body"][settled, :2] - log["cmd"][settled, :2]
        out["vel_rmse"] = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    ev = log["est_vel"] - log["vel"]
    out["est_vel_rmse"] = float(np.sqrt(np.mean(np.sum(ev[t > 0.5] ** 2, axis=1))))
    out["est_height_rmse"] = float(np.sqrt(np.mean((log["est_pos"][t > 0.5, 2] - log["pos"][t > 0.5, 2]) ** 2)))
    out["roll_std_deg"] = float(np.degrees(np.std(log["rpy"][t > 1.0, 0])))
    out["pitch_std_deg"] = float(np.degrees(np.std(log["rpy"][t > 1.0, 1])))
    out.update({k: v for k, v in res.extra.items() if k in ("reached_time", "final_error")})
    return out
