"""Hardware design calculations: actuator, bus, CAN-FD, wiring, power from logs, BOM, diagrams."""

from __future__ import annotations

import csv
import io
import math
import shutil

import numpy as np
import pytest

from quadlab import hardware as hw
from quadlab import hw_parts as parts
from quadlab import hw_report


def test_actuator_meets_sim_requirements():
    act = hw.chosen_actuator()
    assert act.ratio == 9
    assert act.eta == pytest.approx(0.977**2)
    assert act.peak_torque() >= hw.SIM_PEAK_TORQUE
    # must reach the simulated no-load joint speed even with an empty 8S pack
    assert act.no_load_speed(hw.Bus().v_min) >= hw.SIM_NO_LOAD_SPEED


def test_motor_constants_consistent_with_vendor_data():
    m = parts.RO80_LITE
    act = hw.chosen_actuator()
    # back-EMF constant from the vendor no-load point equals 60 / (2 pi Kv)
    assert act.ke() == pytest.approx(60 / (2 * math.pi * m.kv), rel=1e-3)
    # phase current for the sim peak torque: I = tau / (N eta Kt)
    assert act.phase_current(33.5).item() == pytest.approx(33.5 / (9 * 0.977**2 * 0.087), rel=1e-6)
    # copper loss uses the vendor motor constant Km
    tm = 33.5 / (9 * 0.977**2)
    assert float(act.copper_loss(33.5)) == pytest.approx((tm / m.km) ** 2, rel=1e-6)
    assert act.reflected_inertia() == pytest.approx(m.rotor_inertia * 81)


def test_driver_can_supply_peak_phase_current():
    act = hw.chosen_actuator()
    assert act.phase_current(act.peak_torque()).item() <= act.driver.i_peak


def test_torque_speed_envelope():
    act = hw.chosen_actuator()
    v = hw.Bus().v_min
    assert act.torque_at_speed(0.0, v) == pytest.approx(act.peak_torque())
    assert act.torque_at_speed(act.no_load_speed(v), v) == pytest.approx(0.0, abs=1e-9)
    assert act.torque_at_speed(2 * act.no_load_speed(v), v) == 0.0


def test_only_8s_passes_bus_choice():
    rows = {r["cells"]: r for r in hw.battery_choice()}
    assert rows[8]["ok"]
    assert not rows[6]["ok"] and not rows[10]["ok"] and not rows[12]["ok"]
    assert hw.Bus().v_max + 5.0 <= parts.MOTEUS_R411.v_max


def test_trade_study_picks_lightest_passing_option():
    rows = hw.actuator_trade()
    passing = [r for r in rows if r["meets_torque"] and r["meets_speed"]]
    best = min(passing, key=lambda r: r["mass_kg"])
    assert "RO80 KV105 Lite" in str(best["option"])
    ak70 = next(r for r in rows if "AK70" in str(r["option"]))
    assert not ak70["meets_torque"]


def test_canfd_frame_and_bus_load():
    # classic sanity: a longer payload takes longer, data phase faster than arbitration
    assert hw.canfd_frame_time(64) > hw.canfd_frame_time(24) > hw.canfd_frame_time(8)
    t24 = hw.canfd_frame_time(24)
    assert 80e-6 < t24 < 150e-6
    assert hw.can_bus_load(1000, 3) < 0.7  # one bus per leg at 1 kHz fits
    assert hw.can_bus_load(1000, 12) > 1.0  # a single bus for 12 servos cannot do 1 kHz
    assert hw.can_bus_load(500, 3) == pytest.approx(hw.can_bus_load(1000, 3) / 2)


def test_wire_sizing_respects_ampacity_and_drop():
    seg = hw.Segment("test", 0.5, i_cont=20.0, i_peak=60.0, v_ref=24.0)
    w = hw.size_wire(seg)
    assert w["ampacity"] >= 25.0
    assert w["drop_v"] <= 0.02 * 24.0
    thinner = int(w["awg"]) + 2
    if thinner in parts.AWG_TABLE:
        t = hw.wire_at(seg, thinner)
        assert t["ampacity"] < 25.0 or t["drop_v"] > 0.48
    with pytest.raises(ValueError):
        hw.size_wire(hw.Segment("impossible", 10.0, 100.0, 500.0, 24.0))


def _synthetic_log(n: int = 2001, dt: float = 0.005) -> dict[str, np.ndarray]:
    t = np.arange(n) * dt
    tau = np.zeros((n, 12))
    qd = np.zeros((n, 12))
    tau[:, 2::3] = 10.0  # knees hold 10 Nm
    qd[:, 1::3] = 5.0 * np.sin(2 * np.pi * 2 * t)[:, None]  # hips swing, no torque
    tau[:, 1::3] = 4.0 * np.sin(2 * np.pi * 2 * t)[:, None]
    return {"t": t, "tau": tau, "qd": qd}


def test_power_from_log_energy_balance():
    act = hw.chosen_actuator()
    log = _synthetic_log()
    r = hw.power_from_log("synthetic", log, act)
    # knee: pure holding torque -> copper loss only
    p_cu_knee = float(act.copper_loss(10.0))
    # hips: tau*qd = 20 sin^2 -> mean mechanical 10 W per hip
    assert r.stats["p_mech_pos_avg"] == pytest.approx(4 * 10.0, rel=0.02)
    floor = 4 * p_cu_knee / hw.DRIVER_EFF + 12 * hw.DRIVER_IDLE_W + hw.LOGIC_W + hw.AUX_W
    assert r.stats["p_avg"] > floor
    assert r.p_leg.shape == (len(log["t"]), 4)
    assert r.stats["i_phase_peak"] == pytest.approx(act.phase_current(10.0).item())
    assert hw.runtime_minutes(100.0) == pytest.approx(148 * 0.8 / 100 * 60)


def test_thermal_rows():
    rows = hw.thermal_from_log(_synthetic_log())
    knee = rows[2]
    assert knee["joint"] == "FL_knee"
    assert knee["tau_joint_rms"] == pytest.approx(10.0)
    assert knee["winding_temp"] > hw.AMBIENT


def test_precharge_and_regen():
    pc = hw.precharge(c=4000e-6, v=33.6, r=10.0)
    assert pc["tau_ms"] == pytest.approx(40.0)
    assert pc["energy_j"] == pytest.approx(0.5 * 4000e-6 * 33.6**2)
    v = hw.cap_only_regen_voltage(2.0, c=4000e-6, v0=33.6)
    assert v == pytest.approx(math.sqrt(33.6**2 + 1000.0))


def test_gearbox_and_bearing():
    g = hw.gearbox_design(33.5, 4000)
    for st in g.values():
        assert st["ratio"] == 3 and st["assembly_ok"] == 1.0
        assert st["sigma_bending_mpa"] < 400  # through-hardened alloy steel allowable
    b = hw.bearing_check(150.0, 0.2)
    assert b["static_safety"] > 1.5
    assert b["l10_hours_at_rpm"] > 1000


def test_mass_rollup_close_to_sim():
    m = hw.mass_rollup()
    assert abs(m["delta_pct"]) < 10


def test_bom_totals_and_csv():
    rows = hw_report.bom_rows()
    t = hw_report.bom_totals(rows)
    assert t["usd"] == pytest.approx(sum(b.total_usd for b in parts.bom_items()), abs=0.05)
    assert t["inr"] == pytest.approx(t["usd"] * parts.USD_INR)
    assert 0 < t["estimated_usd"] < t["usd"]
    text = hw_report.bom_csv(rows)
    parsed = list(csv.reader(io.StringIO(text)))
    assert parsed[0][:3] == ["group", "part", "qty"]
    assert parsed[-1][0] == "TOTAL"
    for r in rows:
        if r["price_basis"] != "estimate":
            assert r["url"].startswith("https://"), r["part"]
    md = hw_report.bom_markdown(rows)
    assert "approximate" in md and parts.ACCESSED in md


def test_report_without_sim_and_outputs(tmp_path):
    rep = hw_report.compute(run_sim=False)
    diagrams = shutil.which("dot") is not None
    try:
        import graphviz  # noqa: F401
        import schemdraw  # noqa: F401
    except ImportError:
        diagrams = False
    files = hw_report.write_outputs(rep, tmp_path, diagrams=diagrams)
    names = {f.name for f in files}
    assert {"bom.csv", "bom.md", "harness.csv", "hardware.json", "calculations.md"} <= names
    if diagrams:
        for n in ("system_block.svg", "power_distribution.svg", "can_topology.svg", "power_entry_schematic.svg"):
            assert n in names
            assert "<svg" in (tmp_path / n).read_text()[:2000]
    key = hw_report.key_numbers(rep)
    assert key["power_from_sim"] is False
    assert rep["wires"]["main"]["awg"] <= 10
    assert all(c["ok"] for c in rep["connectors"])
    assert rep["fuse"]["v_ok"] and rep["fuse"]["protects_10awg"]
    harness = hw_report.harness(rep)
    assert {"from", "to", "signal", "awg", "connector", "length_m"} <= set(harness[0])


def test_link_checker_classification(monkeypatch):
    import urllib.error

    def fake(req, timeout):
        url = req.full_url
        if "404" in url:
            raise urllib.error.HTTPError(url, 404, "nf", {}, None)
        if "403" in url:
            raise urllib.error.HTTPError(url, 403, "fb", {}, None)

        class R:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return R()

    monkeypatch.setattr(hw_report.urllib.request, "urlopen", fake)
    res = {r["url"]: r["verdict"] for r in hw_report.check_links(["https://a/ok", "https://a/404", "https://a/403"])}
    assert res == {"https://a/ok": "ok", "https://a/404": "broken", "https://a/403": "bot-blocked"}


def test_hardware_profile_keeps_robot_upright():
    from quadlab.hw_sim import run_hardware_suite

    m = run_hardware_suite(["trot"])["trot"]
    assert not m["fallen"]
    assert m["distance"] > 5.0
