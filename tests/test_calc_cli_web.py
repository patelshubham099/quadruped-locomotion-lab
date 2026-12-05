import json

import numpy as np
import pytest

from quadlab import cli
from quadlab.calc import build_report, gait_cycle, to_json, to_markdown
from quadlab.controller import Command
from quadlab.gait import GAITS
from quadlab.scenarios import ScenarioResult, metrics
from quadlab.sim import QuadrupedSim
from quadlab.webexport import export_run


def test_report_tables_and_values(p):
    rep = build_report(p)
    for k in ("params", "kinematics", "statics", "gait", "stability", "cycle", "actuator"):
        assert k in rep.tables
    v = rep.values
    assert v["total_mass"] == pytest.approx(p.total_mass)
    assert v["ssm_stand"] > 0.1
    assert 1.0 < v["vmax_trot_kinematic"] < 2.0
    assert v["act_peak"] > v["design_torque"]
    md = to_markdown(rep)
    assert "tau = -J^T f" in md and "Gear-ratio trade study" in md
    json.dumps(to_json(rep))


def test_gait_cycle_impulse_balance(p):
    g = GAITS["trot"]
    cyc = gait_cycle(p, g, 0.8)
    impulse = np.sum(cyc.force[:, 2]) * (cyc.t[1] - cyc.t[0])
    assert impulse == pytest.approx(p.total_mass * 9.81 * g.period / 4, rel=0.01)
    assert cyc.stance.mean() == pytest.approx(g.duty, abs=0.01)


def test_cli_calc_and_export(tmp_path, capsys):
    out = tmp_path / "calc.md"
    assert cli.main(["calc", "--no-sim", "--write", str(out), "--json", str(tmp_path / "c.json")]) == 0
    assert out.read_text().startswith("# Engineering calculations")
    assert cli.main(["export-models", "--out", str(tmp_path / "models")]) == 0
    assert (tmp_path / "models" / "ql12.urdf").exists()
    assert cli.main(["list"]) == 0
    assert "navigate" in capsys.readouterr().out


def test_web_export_roundtrip(tmp_path):
    sim = QuadrupedSim()
    log = sim.run(1.2, Command(gait="stand"))
    res = ScenarioResult("tiny", "Tiny", log, "flat", sim=sim)
    m = metrics(res)
    assert not m["fallen"]
    export_run(res, tmp_path / "tiny.json")
    data = json.loads((tmp_path / "tiny.json").read_text())
    n = len(data["t"])
    assert n > 10 and len(data["points"]) == n and len(data["points"][0]) == 16
    assert len(data["grf"][0]) == 4
