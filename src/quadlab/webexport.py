"""Export runs to compact JSON for the three.js dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quadlab.scenarios import ScenarioResult, metrics


def _r(a: np.ndarray, nd: int = 3) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def export_run(res: ScenarioResult, path: Path, hz: float = 30.0) -> dict[str, object]:
    log = res.log
    t = log["t"]
    idx = np.clip(np.searchsorted(t, np.arange(0.0, t[-1], 1.0 / hz)), 0, len(t) - 1)
    m = metrics(res)
    data = {
        "name": res.name,
        "title": res.title,
        "scene": res.scene,
        "hz": hz,
        "t": _r(t[idx], 3),
        "pos": _r(log["pos"][idx], 4),
        "quat": _r(log["quat"][idx], 4),
        "points": _r(log["points"][idx], 3),
        "contact": (log["contact"][idx] > 0.5).astype(int).tolist(),
        "grf": _r(log["grf"][idx], 1),
        "foothold": _r(log["foothold"][idx], 3),
        "tau": _r(log["tau"][idx], 2),
        "cmd": _r(log["cmd"][idx], 3),
        "vel_body": _r(log["vel_body"][idx], 3),
        "omega_z": _r(log["omega"][idx, 2], 3),
        "rpy": _r(np.degrees(log["rpy"][idx]), 2),
        "vel": _r(log["vel"][idx, :2], 3),
        "est_vel": _r(log["est_vel"][idx, :2], 3),
        "z": _r(log["pos"][idx, 2], 4),
        "est_z": _r(log["est_pos"][idx, 2], 4),
        "com": _r(log["com"][idx], 3),
        "push": _r(log["push"][idx], 0),
        "obstacles": [b.__dict__ for b in res.obstacles],
        "extra": {k: v for k, v in res.extra.items() if k in ("path", "goal", "pushes")},
        "metrics": m,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")))
    return m
