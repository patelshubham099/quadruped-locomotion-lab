"""Run every scenario and produce plots, videos, the dashboard data and the calculation report."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from quadlab import plots
from quadlab.calc import build_report, to_json, to_markdown, validation_run
from quadlab.model import build_mjcf, build_urdf
from quadlab.scenarios import SCENARIOS, ScenarioResult, metrics, plan_navigation

SITE_SRC = Path(__file__).resolve().parents[2] / "site"


def scenario_plots(res: ScenarioResult, out: Path) -> list[Path]:
    log = res.log
    files = [
        plots.velocity(log, out / f"{res.name}_velocity.png", res.title),
        plots.attitude(log, out / f"{res.name}_attitude.png"),
        plots.torques(log, out / f"{res.name}_torques.png"),
        plots.gait_diagram(log, out / f"{res.name}_gait.png", (max(0.0, log["t"][-1] - 2.0), log["t"][-1])),
    ]
    if res.name in ("estimator", "trot", "tour"):
        files.append(plots.estimator(log, out / f"{res.name}_estimator.png"))
    if res.name in ("walk", "stand"):
        files.append(plots.support(log, out / f"{res.name}_support.png"))
    if res.name == "navigate":
        grid, _, path = plan_navigation()
        files.append(
            plots.navigation(log, grid.occ, grid.origin, grid.res, path, res.obstacles, out / "navigate_map.png")
        )
    return files


def scenario_media(res: ScenarioResult, out: Path, fps: int = 30) -> dict[str, str]:
    from quadlab.render import render, save_gif, save_mp4

    xml = build_mjcf(scene=res.scene)
    cam = "overview" if res.name == "navigate" else "track"
    frames, backend = render(xml, res.log, fps=fps, width=640, height=360, camera=cam)
    made: dict[str, str] = {"backend": backend}
    mp4 = save_mp4(frames, out / f"{res.name}.mp4", fps)
    if mp4 is not None:
        made["mp4"] = mp4.name
    if res.name == "tour":
        hero, _ = render(xml, res.log, fps=10, width=480, height=270, camera=cam, t0=4.5, t1=12.5)
        save_gif(hero, out / "hero.gif", 10, colors=64)
        made["gif"] = "hero.gif"
    return made


def run_all(
    out: Path,
    names: list[str] | None = None,
    make_plots: bool = True,
    make_media: bool = True,
    make_web: bool = True,
    calc_doc: Path | None = None,
) -> dict[str, object]:
    from quadlab.webexport import export_run

    out.mkdir(parents=True, exist_ok=True)
    names = names or list(SCENARIOS)
    results: list[dict[str, object]] = []
    logs = []
    media: dict[str, dict[str, str]] = {}
    for name in names:
        t0 = time.time()
        res = SCENARIOS[name]()
        m = metrics(res)
        m["wall_time"] = round(time.time() - t0, 2)
        print(
            f"[{name}] {res.title}: fallen={m['fallen']} distance={m['distance']:.2f} m ({m['wall_time']} s wall)",
            flush=True,
        )
        if make_web:
            export_run(res, out / "data" / f"{name}.json")
        if make_plots:
            scenario_plots(res, out / "plots")
        if make_media:
            media[name] = scenario_media(res, out / "media")
        results.append(m)
        logs.append(res.log)
    if make_plots:
        plots.torque_speed(logs, out / "plots" / "torque_speed.png")
    rep = build_report(sim_validation=validation_run())
    if make_plots and rep.cycle is not None:
        plots.calc_cycle(rep.cycle, out / "plots" / "calc_trot_cycle.png")
    (out / "calc.json").write_text(json.dumps(to_json(rep), indent=1))
    md = to_markdown(rep)
    (out / "calculations.md").write_text(md)
    if calc_doc is not None:
        calc_doc.write_text(md)
    summary: dict[str, object] = {
        "scenarios": results,
        "media": media,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (out / "results.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    return summary


def _json_default(o: object) -> object:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def build_site(out: Path, names: list[str] | None = None, make_media: bool = True) -> dict[str, object]:
    """Static dashboard: site/ assets + fresh simulation data."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SITE_SRC, out)
    summary = run_all(out, names, make_plots=True, make_media=make_media, make_web=True)
    (out / "models").mkdir(exist_ok=True)
    (out / "models" / "ql12.xml").write_text(build_mjcf())
    (out / "models" / "ql12.urdf").write_text(build_urdf())
    build_hardware(out / "hardware")
    (out / ".nojekyll").write_text("")
    return summary


def build_hardware(out: Path) -> None:
    """Hardware numbers, BOM and diagrams for the dashboard. Falls back to the committed diagrams
    in docs/hardware when graphviz/schemdraw are not installed."""
    from quadlab import hw_report

    rep = hw_report.compute(run_sim=True)
    try:
        hw_report.write_outputs(rep, out, diagrams=True)
    except Exception as e:
        print(f"diagram generation unavailable ({e}); copying committed diagrams")
        hw_report.write_outputs(rep, out, diagrams=False)
        committed = SITE_SRC.parent / "docs" / "hardware"
        for f in committed.glob("*.svg"):
            shutil.copy(f, out / f.name)
