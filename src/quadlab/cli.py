"""Command line interface: ``quadlab <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALIASES = {
    "stand": "stand",
    "walk": "walk",
    "trot": "trot",
    "pace": "pace",
    "turn": "turn",
    "push-test": "push",
    "estimate": "estimator",
    "rough": "rough",
    "slope": "slope",
    "navigate": "navigate",
    "tour": "tour",
}


def _run(name: str, out: Path, plots: bool, video: bool, as_json: bool) -> int:
    from quadlab.pipeline import scenario_media, scenario_plots
    from quadlab.scenarios import SCENARIOS, metrics

    res = SCENARIOS[name]()
    m = metrics(res)
    if as_json:
        print(json.dumps(m, indent=1))
    else:
        print(res.title)
        for k, v in m.items():
            if k not in ("name", "title"):
                print(f"  {k:18s} {v:.4g}" if isinstance(v, float) else f"  {k:18s} {v}")
    if plots:
        for f in scenario_plots(res, out):
            print(f"  wrote {f}")
    if video:
        print(f"  media: {scenario_media(res, out)}")
    return 1 if m["fallen"] else 0


def _hardware(args: argparse.Namespace) -> int:
    from quadlab import hw_report

    rep = hw_report.compute(run_sim=not args.no_sim)
    files = hw_report.write_outputs(rep, args.out, diagrams=not args.no_diagrams)
    key = hw_report.key_numbers(rep)
    if args.json:
        print(json.dumps(key, indent=1))
    else:
        for k, v in key.items():
            print(f"  {k:34s} {v:.4g}" if isinstance(v, float) else f"  {k:34s} {v}")
        for f in files:
            print(f"  wrote {f}")
    rc = 0
    if "hw_sim" in rep and any(m["fallen"] for m in rep["hw_sim"]["metrics"].values()):
        print("ERROR: a scenario fell with the hardware profile")
        rc = 1
    if args.check_links:
        res = hw_report.check_links(hw_report.all_urls())
        for r in res:
            print(f"  [{r['verdict']:11s}] {r['status']}  {r['url']}")
        (args.out / "links.json").write_text(json.dumps(res, indent=1))
        if any(r["verdict"] == "broken" for r in res):
            print("ERROR: broken BOM links")
            rc = 1
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quadlab", description="QL-12 quadruped locomotion lab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calc", help="print the engineering calculations")
    c.add_argument("--write", type=Path, help="write the markdown report to this file")
    c.add_argument("--json", type=Path, help="write the tables as JSON")
    c.add_argument("--no-sim", action="store_true", help="skip the MuJoCo validation run")

    r = sub.add_parser("run", help="run a named scenario")
    r.add_argument("scenario")
    for p in [r] + [sub.add_parser(a, help=f"run the '{n}' scenario") for a, n in ALIASES.items()]:
        p.add_argument("--out", type=Path, default=Path("artifacts"))
        p.add_argument("--plots", action="store_true")
        p.add_argument("--video", action="store_true", help="render an MP4 (and the hero GIF for 'tour')")
        p.add_argument("--json", action="store_true", help="print metrics as JSON")

    a = sub.add_parser("all", help="run every scenario with plots, media and dashboard data")
    a.add_argument("--out", type=Path, default=Path("artifacts"))
    a.add_argument("--no-media", action="store_true")
    a.add_argument("--only", nargs="*")

    s = sub.add_parser("build-site", help="build the static dashboard")
    s.add_argument("--out", type=Path, default=Path("public"))
    s.add_argument("--no-media", action="store_true")
    s.add_argument("--only", nargs="*")

    e = sub.add_parser("export-models", help="write the MJCF and URDF models")
    e.add_argument("--out", type=Path, default=Path("models"))

    v = sub.add_parser("view", help="watch a scenario in the interactive MuJoCo viewer (needs a display)")
    v.add_argument("scenario", nargs="?", default="tour")

    sub.add_parser("list", help="list scenarios")

    h = sub.add_parser("hardware", help="hardware design numbers, BOM, harness and diagrams from the sim results")
    h.add_argument("--out", type=Path, default=Path("docs/hardware"), help="output folder")
    h.add_argument("--no-sim", action="store_true", help="skip the hardware-profile simulations (placeholder power)")
    h.add_argument("--no-diagrams", action="store_true", help="skip the graphviz/schemdraw diagrams")
    h.add_argument("--check-links", action="store_true", help="check every BOM link (fails only on 404/410/DNS)")
    h.add_argument("--json", action="store_true", help="print the key numbers as JSON")

    args = ap.parse_args(argv)
    if args.cmd == "calc":
        from quadlab.calc import build_report, to_json, to_markdown, validation_run

        rep = build_report(sim_validation=None if args.no_sim else validation_run())
        for t in rep.tables.values():
            print(t.text())
            print()
        if args.write:
            args.write.parent.mkdir(parents=True, exist_ok=True)
            args.write.write_text(to_markdown(rep))
            print(f"wrote {args.write}")
        if args.json:
            args.json.write_text(json.dumps(to_json(rep), indent=1))
        return 0
    if args.cmd == "list":
        from quadlab.scenarios import SCENARIOS

        for n, f in SCENARIOS.items():
            print(f"{n:10s} {(f.__doc__ or '').strip()}")
        return 0
    if args.cmd == "run" or args.cmd in ALIASES:
        name = args.scenario if args.cmd == "run" else ALIASES[args.cmd]
        return _run(name, args.out, args.plots, args.video, args.json)
    if args.cmd == "all":
        from quadlab.pipeline import run_all

        summary = run_all(args.out, args.only, make_media=not args.no_media)
        return int(any(s["fallen"] for s in summary["scenarios"]))  # type: ignore[attr-defined]
    if args.cmd == "build-site":
        from quadlab.pipeline import build_site

        summary = build_site(args.out, args.only, make_media=not args.no_media)
        return int(any(s["fallen"] for s in summary["scenarios"]))  # type: ignore[attr-defined]
    if args.cmd == "export-models":
        from quadlab.model import build_mjcf, build_urdf

        args.out.mkdir(parents=True, exist_ok=True)
        for scene in ("flat", "rough", "slope", "nav"):
            name = "ql12.xml" if scene == "flat" else f"ql12_{scene}.xml"
            (args.out / name).write_text(build_mjcf(scene=scene))
        (args.out / "ql12.urdf").write_text(build_urdf())
        print(f"wrote models to {args.out}")
        return 0
    if args.cmd == "hardware":
        return _hardware(args)
    if args.cmd == "view":  # pragma: no cover - interactive
        import time

        import mujoco
        import mujoco.viewer

        from quadlab.scenarios import SCENARIOS

        res = SCENARIOS[args.scenario]()
        model = res.sim.model if res.sim else None
        data = mujoco.MjData(model)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            for k in range(len(res.log["t"])):
                data.qpos[0:3], data.qpos[3:7], data.qpos[7:19] = res.log["pos"][k], res.log["quat"][k], res.log["q"][k]
                mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(0.01)
                if not viewer.is_running():
                    break
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
