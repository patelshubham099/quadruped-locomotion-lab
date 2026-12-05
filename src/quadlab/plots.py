"""Matplotlib figures for runs and calculations (headless-safe)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib

if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadlab.actuator import Actuator, default_actuator
from quadlab.params import LEG_NAMES
from quadlab.stability import stability_margin, support_polygon

LEG_COLORS = ("#e4572e", "#29335c", "#f3a712", "#17bebb")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def velocity(log: dict[str, np.ndarray], path: Path, title: str = "") -> Path:
    t = log["t"]
    fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    labels = ("forward v_x [m/s]", "lateral v_y [m/s]", "yaw rate [rad/s]")
    actual = (log["vel_body"][:, 0], log["vel_body"][:, 1], log["omega"][:, 2])
    for k, ax in enumerate(axs):
        ax.plot(t, actual[k], color="#29335c", lw=1, label="actual")
        ax.plot(t, log["cmd"][:, k], color="#e4572e", lw=1.6, ls="--", label="command")
        ax.set_ylabel(labels[k])
    axs[0].legend(loc="upper left")
    axs[0].set_title(title or "Velocity tracking")
    axs[-1].set_xlabel("time [s]")
    return _save(fig, path)


def attitude(log: dict[str, np.ndarray], path: Path) -> Path:
    t = log["t"]
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    for k, n in enumerate(("roll", "pitch", "yaw")):
        axs[0].plot(t, np.degrees(log["rpy"][:, k]), lw=1, label=n)
    axs[0].set_ylabel("angle [deg]")
    axs[0].legend(loc="upper left", ncol=3)
    axs[0].set_title("Body orientation and height")
    axs[1].plot(t, log["pos"][:, 2], color="#29335c", lw=1)
    axs[1].set_ylabel("trunk height [m]")
    axs[1].set_xlabel("time [s]")
    return _save(fig, path)


def torques(log: dict[str, np.ndarray], path: Path, limit: float = 33.5) -> Path:
    t = log["t"]
    fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for j, jn in enumerate(("abduction", "hip", "knee")):
        for i in range(4):
            axs[j].plot(t, log["tau"][:, 3 * i + j], lw=0.8, color=LEG_COLORS[i], label=LEG_NAMES[i])
        axs[j].axhline(limit, color="k", ls=":", lw=0.8)
        axs[j].axhline(-limit, color="k", ls=":", lw=0.8)
        axs[j].set_ylabel(f"{jn} [N m]")
    axs[0].legend(loc="upper left", ncol=4)
    axs[0].set_title("Joint torques (dotted: actuator peak)")
    axs[-1].set_xlabel("time [s]")
    return _save(fig, path)


def gait_diagram(log: dict[str, np.ndarray], path: Path, window: tuple[float, float] | None = None) -> Path:
    t = log["t"]
    m = np.ones_like(t, bool) if window is None else (t >= window[0]) & (t <= window[1])
    fig, axs = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    for i in range(4):
        c = log["contact"][m, i] > 0.5
        axs[0].fill_between(t[m], i - 0.4, i + 0.4, where=c, color=LEG_COLORS[i], step="mid", lw=0)
        axs[1].plot(t[m], log["grf"][m, i, 2], color=LEG_COLORS[i], lw=1, label=LEG_NAMES[i])
    axs[0].set_yticks(range(4), LEG_NAMES)
    axs[0].set_title("Gait diagram (measured contacts) and vertical ground reaction forces")
    axs[1].set_ylabel("F_z [N]")
    axs[1].legend(loc="upper right", ncol=4)
    axs[1].set_xlabel("time [s]")
    return _save(fig, path)


def estimator(log: dict[str, np.ndarray], path: Path) -> Path:
    t = log["t"]
    fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for k, n in enumerate(("v_x", "v_y")):
        axs[k].plot(t, log["vel"][:, k], color="#29335c", lw=1.2, label="ground truth")
        axs[k].plot(t, log["est_vel"][:, k], color="#e4572e", lw=1, ls="--", label="Kalman estimate")
        axs[k].set_ylabel(f"{n} world [m/s]")
    axs[2].plot(t, log["pos"][:, 2], color="#29335c", lw=1.2, label="ground truth")
    axs[2].plot(t, log["est_pos"][:, 2], color="#e4572e", lw=1, ls="--", label="Kalman estimate")
    axs[2].set_ylabel("height [m]")
    axs[0].legend(loc="upper left")
    rmse = np.sqrt(np.mean(np.sum((log["est_vel"] - log["vel"]) ** 2, axis=1)))
    axs[0].set_title(f"State estimation: IMU + leg kinematics (velocity RMSE {rmse:.3f} m/s)")
    axs[-1].set_xlabel("time [s]")
    return _save(fig, path)


def support(log: dict[str, np.ndarray], path: Path, n_snap: int = 6, r_foot: float = 0.02) -> Path:
    """Top view: support polygons, CoM and ZMP over a few gait instants, plus SSM over time."""
    t = log["t"]
    feet = log["points"][:, 3::4, :]
    com = log["com"]
    dt = np.gradient(t)
    acc = np.gradient(np.gradient(com[:, :2], axis=0) / dt[:, None], axis=0) / dt[:, None]
    zmp = com[:, :2] - (com[:, 2:3] / 9.81) * acc
    ssm = np.array(
        [stability_margin(com[k, :2], support_polygon(feet[k], log["contact"][k] > 0.5)) for k in range(len(t))]
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    idx = np.linspace(np.searchsorted(t, 2.0), len(t) - 1, n_snap).astype(int)
    for n, k in enumerate(idx):
        poly = support_polygon(feet[k], log["contact"][k] > 0.5)
        col = plt.cm.viridis(n / max(1, n_snap - 1))
        if len(poly) >= 2:
            closed = np.vstack([poly, poly[:1]])
            axs[0].plot(closed[:, 0], closed[:, 1], color=col, lw=1.2)
        axs[0].plot(com[k, 0], com[k, 1], "o", color=col, ms=5)
    m = t > 1.0
    axs[0].plot(com[m, 0], com[m, 1], color="#29335c", lw=0.8, label="CoM path")
    axs[0].plot(zmp[m, 0], zmp[m, 1], color="#e4572e", lw=0.5, alpha=0.6, label="ZMP (cart-table)")
    axs[0].set_aspect("equal")
    axs[0].set_title("Support polygons (snapshots) with CoM")
    axs[0].legend(loc="upper left")
    axs[0].set_xlabel("x [m]")
    axs[0].set_ylabel("y [m]")
    axs[1].plot(t[m], ssm[m], color="#29335c", lw=1)
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_title("Static stability margin of the CoM")
    axs[1].set_xlabel("time [s]")
    axs[1].set_ylabel("SSM [m]")
    return _save(fig, path)


def torque_speed(logs: list[dict[str, np.ndarray]], path: Path, act: Actuator | None = None) -> Path:
    act = act or default_actuator()
    w = np.linspace(0, act.no_load_speed, 200)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for log in logs:
        ax.plot(np.abs(log["qd"]).ravel(), np.abs(log["tau"]).ravel(), ".", ms=1, alpha=0.15, color="#29335c")
    ax.plot(w, act.torque_available(w), color="#e4572e", lw=2, label=f"actuator envelope (N = {act.gear_ratio:g})")
    ax.plot(w, np.full_like(w, act.cont_torque), color="#f3a712", lw=1.5, ls="--", label="continuous torque")
    ax.set_xlabel("|joint speed| [rad/s]")
    ax.set_ylabel("|joint torque| [N m]")
    ax.set_title("Joint operating points from all runs vs actuator limits")
    ax.legend(loc="upper right")
    return _save(fig, path)


def navigation(
    log: dict[str, np.ndarray],
    grid_occ: np.ndarray,
    origin: tuple[float, float],
    res: float,
    path_xy: np.ndarray,
    boxes: list,
    path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    ny, nx = grid_occ.shape
    ext = (origin[0] - res / 2, origin[0] + (nx - 0.5) * res, origin[1] - res / 2, origin[1] + (ny - 0.5) * res)
    ax.imshow(grid_occ, origin="lower", extent=ext, cmap="Greys", alpha=0.35)
    for b in boxes:
        ax.add_patch(plt.Rectangle((b.x - b.hx, b.y - b.hy), 2 * b.hx, 2 * b.hy, color="#5a6b7d"))
    ax.plot(path_xy[:, 0], path_xy[:, 1], "--", color="#e4572e", lw=1.5, label="A* path (smoothed)")
    ax.plot(log["pos"][:, 0], log["pos"][:, 1], color="#29335c", lw=1.5, label="robot trunk")
    ax.plot(*path_xy[0], "go", ms=8, label="start")
    ax.plot(*path_xy[-1], "r*", ms=12, label="goal")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Navigation: inflated occupancy grid, planned path and executed path")
    ax.legend(loc="lower right")
    return _save(fig, path)


def calc_cycle(cycle: Any, path: Path) -> Path:
    c = cycle
    fig, axs = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    ts = c.t / c.t[-1]
    for j, jn in enumerate(("abd", "hip", "knee")):
        axs[0].plot(ts, np.degrees(c.q[:, j]), label=jn)
        axs[1].plot(ts, c.tau[:, j], label=jn)
        axs[2].plot(ts, c.tau[:, j] * c.qd[:, j], label=jn)
    for ax in axs:
        ax.axvspan(0, c.stance.mean(), color="#17bebb", alpha=0.1)
    axs[0].set_ylabel("q [deg]")
    axs[1].set_ylabel("tau [N m]")
    axs[2].set_ylabel("power [W]")
    axs[0].legend(ncol=3)
    axs[0].set_title("Analytic trot stride at 1 m/s (shaded: stance)")
    axs[-1].set_xlabel("stride phase")
    return _save(fig, path)
