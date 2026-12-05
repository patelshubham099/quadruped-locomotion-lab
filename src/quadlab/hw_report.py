"""``quadlab hardware``: every hardware number, computed from the simulation and the parts data.

The report re-runs the scenarios with the *chosen hardware* (see :mod:`quadlab.hw_sim`), turns the
logged joint torques and speeds into electrical power and currents (:func:`quadlab.hardware.power_from_log`),
sizes wires, connectors and fuse, checks motor and driver heating, CAN-FD bus load, pre-charge and
regeneration, and writes the BOM, the wiring-harness table, the diagrams and a markdown report.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from quadlab import hardware as hw
from quadlab import hw_parts as parts

POWER_SCENARIOS = ("stand", "walk", "trot", "turn", "push", "slope", "tour")

# One-way lengths [m] of the power harness (layout ASSUMPTION for a 0.45 m trunk; battery mid-trunk)
L_MAIN = 0.35  # battery -> fuse -> XT90-S -> mjpower-ss, one way
L_BRANCH = 0.35  # mjpower-ss -> first moteus of a leg (abduction, at the trunk corner)
L_DAISY1 = 0.15  # abduction moteus -> hip moteus
L_DAISY2 = 0.25  # hip moteus -> knee moteus (knee actuator sits at the hip, belt/linkage to knee)
L_PHASE = 0.08  # motor phase leads to the moteus mounted on the actuator back


# ---------------------------------------------------------------------------- numbers
def compute(run_sim: bool = True, scenario_names: tuple[str, ...] = POWER_SCENARIOS) -> dict[str, Any]:
    act = hw.chosen_actuator()
    bus = hw.Bus()
    rep: dict[str, Any] = {
        "accessed": parts.ACCESSED,
        "fx": {"usd_inr": parts.USD_INR, "source": parts.FX_SOURCE, "date": parts.ACCESSED},
        "actuator": hw.actuator_summary(act),
        "battery_choice": hw.battery_choice(),
        "trade": hw.actuator_trade(),
        "bus": {"v_nom": bus.v_nom, "v_min": bus.v_min, "v_max": bus.v_max, "cells": bus.cells},
        "can_table": hw.can_table(),
        "can": {
            "frame_us_24b": hw.canfd_frame_time(24) * 1e6,
            "load_1khz": hw.can_bus_load(1000, 3),
            "load_500hz": hw.can_bus_load(500, 3),
            "load_1khz_single": hw.can_bus_load(1000, 12),
        },
        "precharge": hw.precharge(),
        "gearbox": hw.gearbox_design(hw.SIM_PEAK_TORQUE, act.no_load_speed(bus.v_max) * act.ratio * 60 / (2 * np.pi)),
        "bearing": hw.bearing_check(foot_force=150.0, lever=0.2),
        "mass": hw.mass_rollup(),
        "pi3hat": hw.pi3hat_summary(),
    }
    if not run_sim:
        rep["power"] = _nominal_power_placeholder(bus)
        rep["wires"] = _wires(rep["power"], bus)
        rep["connectors"] = hw.connector_check(
            rep["power"]["i_leg_peak"],
            rep["power"]["i_leg_rms"],
            rep["power"]["i_bus_peak"],
            rep["power"]["i_bus_cont"],
        )
        rep["fuse"] = hw.fuse_check(rep["power"]["i_bus_cont"], rep["power"]["i_bus_peak"])
        return rep

    from quadlab.hw_sim import hw_sim_actuator, run_hardware_logs

    logs, mets = run_hardware_logs(list(scenario_names))
    rep["hw_sim"] = {
        "metrics": mets,
        "sim_actuator_peak": hw_sim_actuator().peak_torque,
        "sim_actuator_no_load": hw_sim_actuator().no_load_speed,
    }
    results = {n: hw.power_from_log(n, logs[n], act, bus) for n in scenario_names}
    rows = []
    for n, r in results.items():
        r.stats.update(hw.regen_energy(r))
        st = dict(r.stats)
        st["runtime_min"] = hw.runtime_minutes(st["p_avg"])
        rows.append({"scenario": n, **st})
    rep["power_rows"] = rows
    p_mission = hw.mission_power(results)
    worst = max(results.values(), key=lambda r: r.stats["p_avg"])
    i_leg_peak = max(r.stats["i_leg_peak_min_v"] for r in results.values())
    i_leg_rms = max(r.stats["i_leg_rms_nom"] for r in results.values())
    # downstream currents for the daisy-chain segments (joints after the abduction / after the hip)
    d1_peak = (
        max(float((r.p_joint.reshape(len(r.t), 4, 3)[:, :, 1:].sum(axis=2)).max()) for r in results.values())
        / bus.v_min
    )
    d2_peak = max(float(r.p_joint.reshape(len(r.t), 4, 3)[:, :, 2].max()) for r in results.values()) / bus.v_min
    d1_rms = max(
        float(
            np.sqrt(np.mean((r.p_joint.reshape(len(r.t), 4, 3)[:, :, 1:].sum(axis=2) / bus.v_nom) ** 2, axis=0)).max()
        )
        for r in results.values()
    )
    d2_rms = max(
        float(np.sqrt(np.mean((r.p_joint.reshape(len(r.t), 4, 3)[:, :, 2] / bus.v_nom) ** 2, axis=0)).max())
        for r in results.values()
    )
    i_phase_peak = max(r.stats["i_phase_peak"] for r in results.values())
    i_phase_rms = max(r.stats["i_phase_rms_max"] for r in results.values())
    rep["power"] = {
        "p_mission_avg": p_mission,
        "mission": hw.MISSION,
        "runtime_mission_min": hw.runtime_minutes(p_mission),
        "worst_scenario": worst.name,
        "p_worst_avg": worst.stats["p_avg"],
        "runtime_worst_min": hw.runtime_minutes(worst.stats["p_avg"]),
        "p_peak": max(r.stats["p_peak"] for r in results.values()),
        "i_bus_peak": max(r.stats["i_bus_peak_min_v"] for r in results.values()),
        "i_bus_avg": p_mission / bus.v_nom,
        "i_bus_cont": worst.stats["p_avg"] / bus.v_min,
        "i_leg_peak": i_leg_peak,
        "i_leg_rms": i_leg_rms,
        "i_daisy1_peak": d1_peak,
        "i_daisy1_rms": d1_rms,
        "i_daisy2_peak": d2_peak,
        "i_daisy2_rms": d2_rms,
        "i_phase_peak": i_phase_peak,
        "i_phase_rms": i_phase_rms,
        "regen_peak_w": max(r.stats["peak_regen_w"] for r in results.values()),
        "regen_pulse_j": max(r.stats["largest_pulse_j"] for r in results.values()),
    }
    rep["power"]["cap_only_regen_v"] = hw.cap_only_regen_voltage(rep["power"]["regen_pulse_j"])
    rep["wires"] = _wires(rep["power"], bus)
    rep["connectors"] = hw.connector_check(
        i_leg_peak, i_leg_rms, rep["power"]["i_bus_peak"], rep["power"]["i_bus_cont"]
    )
    rep["fuse"] = hw.fuse_check(rep["power"]["i_bus_cont"], rep["power"]["i_bus_peak"])
    therm: list[dict[str, Any]] = []
    for n in ("trot", "slope", "tour"):
        if n in logs:
            rows_t = hw.thermal_from_log(logs[n], act)
            hot = max(rows_t, key=lambda x: x["p_cu_avg"])
            therm.append(
                {"scenario": n, **hot, "temp_30min_transient": hw.thermal_transient(float(hot["p_cu_avg"]), 30.0)}
            )
    rep["thermal"] = therm
    return rep


def _nominal_power_placeholder(bus: hw.Bus) -> dict[str, float]:
    """Used only by ``--no-sim``: conservative round numbers (not sim-derived)."""
    return {
        "p_mission_avg": 80.0,
        "runtime_mission_min": hw.runtime_minutes(80.0),
        "p_peak": 900.0,
        "i_bus_peak": 900.0 / bus.v_min,
        "i_bus_avg": 80.0 / bus.v_nom,
        "i_bus_cont": 120.0 / bus.v_min,
        "i_leg_peak": 300.0 / bus.v_min,
        "i_leg_rms": 2.0,
        "i_daisy1_peak": 250.0 / bus.v_min,
        "i_daisy1_rms": 1.5,
        "i_daisy2_peak": 200.0 / bus.v_min,
        "i_daisy2_rms": 1.0,
        "i_phase_peak": 46.0,
        "i_phase_rms": 10.0,
    }


def _wires(p: dict[str, float], bus: hw.Bus) -> dict[str, dict[str, Any]]:
    v = bus.v_min
    segs = {
        "main": hw.Segment("battery -> fuse -> XT90-S -> mjpower-ss", L_MAIN, p["i_bus_cont"], p["i_bus_peak"], v),
        "branch": hw.Segment("mjpower-ss -> leg (abduction moteus)", L_BRANCH, p["i_leg_rms"], p["i_leg_peak"], v),
        "daisy1": hw.Segment("abduction moteus -> hip moteus", L_DAISY1, p["i_daisy1_rms"], p["i_daisy1_peak"], v),
        "daisy2": hw.Segment("hip moteus -> knee moteus", L_DAISY2, p["i_daisy2_rms"], p["i_daisy2_peak"], v),
        "phase": hw.Segment("motor phase lead (each of 3)", L_PHASE, p["i_phase_rms"], p["i_phase_peak"], v, 0.02),
    }
    out: dict[str, dict[str, Any]] = {}
    for k, s in segs.items():
        w = hw.size_wire(s)
        w["awg_min"] = w["awg"]
        out[k] = w
    # practical floor: 14 AWG on XT30 power runs (standard XT30 pigtail gauge), 10 AWG on the main run
    # (XT90 cup size, and the wire must be protected by the 40 A fuse -> >= 41 A table ampacity needs 12 AWG; 10 gives margin)
    for k, floor, why in (
        ("branch", 14, "XT30 standard gauge"),
        ("daisy1", 14, "XT30 standard gauge"),
        ("daisy2", 14, "XT30 standard gauge"),
        ("main", 10, "fuse-protected: ampacity must exceed 40 A"),
        ("phase", 16, "margin over the 15 A (1.25 x RMS) need"),
    ):
        if int(out[k]["awg"]) > floor:
            w = hw.wire_at(segs[k], floor)
            out[k] = {**w, "awg_min": out[k]["awg_min"], "note": f"upsized from {out[k]['awg_min']} AWG: {why}"}
    return out


def key_numbers(rep: dict[str, Any]) -> dict[str, Any]:
    a, p = rep["actuator"], rep["power"]
    t = rep.get("bom_totals") or bom_totals(bom_rows())
    return {
        "actuator": "CubeMars RO80 KV105 Lite + 9:1 planetary + moteus r4.11",
        "joint_peak_torque_nm": a["peak_torque"],
        "joint_cont_torque_nm": a["cont_torque"],
        "joint_no_load_speed_24v_rad_s": a["no_load_speed_min"],
        "phase_current_for_33_5nm_a": a["phase_current_for_sim_peak"],
        "battery": "HRB 8S 5000 mAh 100C LiPo (148 Wh)",
        "mission_avg_power_w": p["p_mission_avg"],
        "runtime_mission_min": p["runtime_mission_min"],
        "runtime_worst_min": p.get("runtime_worst_min", float("nan")),
        "peak_bus_power_w": p["p_peak"],
        "peak_bus_current_a_at_24v": p["i_bus_peak"],
        "peak_leg_branch_current_a": p["i_leg_peak"],
        "can_load_1khz_per_leg_bus": rep["can"]["load_1khz"],
        "mass_total_kg": rep["mass"]["total"],
        "bom_total_usd": t["usd"],
        "bom_total_inr": t["inr"],
        "usd_inr": t["usd_inr"],
        "prices_as_of": t["fx_date"],
        "power_from_sim": "hw_sim" in rep,
    }


# ---------------------------------------------------------------------------- harness
def harness(rep: dict[str, Any]) -> list[dict[str, Any]]:
    w = rep["wires"]
    rows: list[dict[str, Any]] = [
        {
            "id": "W1",
            "from": "Battery (+/-)",
            "to": "F1 fuse holder / J1 XT90-S",
            "signal": "VBAT 24-33.6 V",
            "awg": w["main"]["awg"],
            "connector": "XT90H (pack lead) / ring lug M5",
            "length_m": 0.15,
            "qty": 1,
        },
        {
            "id": "W2",
            "from": "F1 fuse holder",
            "to": "J1 XT90-S (anti-spark)",
            "signal": "VBAT fused",
            "awg": w["main"]["awg"],
            "connector": "ring lug / XT90-S",
            "length_m": 0.10,
            "qty": 1,
        },
        {
            "id": "W3",
            "from": "J1 XT90-S",
            "to": "mjpower-ss input",
            "signal": "VBAT switched by J1",
            "awg": w["main"]["awg"],
            "connector": "XT90-S F / XT90 M on board",
            "length_m": 0.10,
            "qty": 1,
        },
        {
            "id": "W4",
            "from": "mjpower-ss XT30 out 1-4",
            "to": "abduction moteus (per leg)",
            "signal": "VBUS leg branch",
            "awg": w["branch"]["awg"],
            "connector": "XT30U-M / XT30PW on moteus",
            "length_m": L_BRANCH,
            "qty": 4,
        },
        {
            "id": "W5",
            "from": "abduction moteus XT30",
            "to": "hip moteus XT30",
            "signal": "VBUS daisy chain",
            "awg": w["daisy1"]["awg"],
            "connector": "XT30U-M both ends",
            "length_m": L_DAISY1,
            "qty": 4,
        },
        {
            "id": "W6",
            "from": "hip moteus XT30",
            "to": "knee moteus XT30",
            "signal": "VBUS daisy chain",
            "awg": w["daisy2"]["awg"],
            "connector": "XT30U-M both ends",
            "length_m": L_DAISY2,
            "qty": 4,
        },
        {
            "id": "W7",
            "from": "mjpower-ss XT30 out 5",
            "to": "pi3hat power input",
            "signal": "VBUS logic",
            "awg": 18,
            "connector": "XT30U-M / pi3hat XT30",
            "length_m": 0.20,
            "qty": 1,
        },
        {
            "id": "W8",
            "from": "mjpower-ss XT30 out 6",
            "to": "D36V50F5 + D36V50F12 inputs",
            "signal": "VBUS aux",
            "awg": 18,
            "connector": "XT30U-M / solder",
            "length_m": 0.20,
            "qty": 1,
        },
        {
            "id": "W9",
            "from": "pi3hat JC1-JC4",
            "to": "abduction moteus CAN in",
            "signal": "CAN-FD H/L/GND",
            "awg": 28,
            "connector": "JST PH-3",
            "length_m": 0.30,
            "qty": 4,
        },
        {
            "id": "W10",
            "from": "moteus CAN out",
            "to": "next moteus CAN in (2 hops per leg)",
            "signal": "CAN-FD H/L/GND",
            "awg": 28,
            "connector": "JST PH-3",
            "length_m": 0.30,
            "qty": 8,
        },
        {
            "id": "W11",
            "from": "knee moteus CAN out",
            "to": "120 ohm terminator",
            "signal": "CAN-FD termination",
            "awg": 28,
            "connector": "JST PH-3",
            "length_m": 0.0,
            "qty": 4,
        },
        {
            "id": "W12",
            "from": "E-stop NC contact",
            "to": "mjpower-ss PH-4 pins 3 (SWG) / 4 (SWP)",
            "signal": "switch loop (closed = run)",
            "awg": 24,
            "connector": "JST PHR-4 / screw terminal",
            "length_m": 0.40,
            "qty": 1,
        },
        {
            "id": "W13",
            "from": "E-stop NO contact",
            "to": "Pi GPIO (via pi3hat header) + GND",
            "signal": "software stop input",
            "awg": 24,
            "connector": "Dupont 2.54 / screw terminal",
            "length_m": 0.40,
            "qty": 1,
        },
        {
            "id": "W14",
            "from": "Foot FSR (FlexiForce A201)",
            "to": "knee moteus AUX1 (ADC + 3.3 V divider)",
            "signal": "foot contact analog",
            "awg": 26,
            "connector": "Molex Pico-SPOX 6 (ENC/AUX1)",
            "length_m": 0.35,
            "qty": 4,
        },
        {
            "id": "W15",
            "from": "NTC on stator",
            "to": "moteus thermistor input",
            "signal": "motor temperature",
            "awg": 28,
            "connector": "moteus TEMP pads",
            "length_m": 0.08,
            "qty": 12,
        },
        {
            "id": "W16",
            "from": "Motor phases A/B/C",
            "to": "moteus phase pads",
            "signal": "3-phase motor",
            "awg": w["phase"]["awg"],
            "connector": "soldered",
            "length_m": L_PHASE,
            "qty": 36,
        },
    ]
    return rows


# ---------------------------------------------------------------------------- BOM
def bom_rows() -> list[dict[str, Any]]:
    out = []
    for b in parts.bom_items():
        out.append(
            {
                "group": b.group,
                "part": b.part,
                "qty": b.qty,
                "unit_usd": round(b.unit_usd, 2),
                "total_usd": round(b.total_usd, 2),
                "total_inr": round(b.total_usd * parts.USD_INR),
                "vendor": b.vendor,
                "url": b.url,
                "price_basis": "estimate" if b.estimate else f"approx. list price {parts.ACCESSED}",
                "note": b.note,
            }
        )
    return out


def bom_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot = sum(r["total_usd"] for r in rows)
    est = sum(r["total_usd"] for r in rows if r["price_basis"] == "estimate")
    groups: dict[str, float] = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0.0) + r["total_usd"]
    return {
        "usd": tot,
        "inr": tot * parts.USD_INR,
        "estimated_usd": est,
        "groups": groups,
        "usd_inr": parts.USD_INR,
        "fx_source": parts.FX_SOURCE,
        "fx_date": parts.ACCESSED,
    }


def bom_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    t = bom_totals(rows)
    buf.write(
        f"TOTAL,,,,{t['usd']:.2f},{t['inr']:.0f},,,"
        f"USD->INR {parts.USD_INR:.4f} ({parts.FX_SOURCE} {parts.ACCESSED}),prices approximate\n"
    )
    return buf.getvalue()


# ---------------------------------------------------------------------------- link check
def check_links(urls: list[str], timeout: float = 20.0) -> list[dict[str, Any]]:
    """HEAD/GET every URL. Only 404/410 and DNS/connection failures count as broken; 401/403/429/503
    are reported as 'bot-blocked' (many vendor CDNs refuse scripted requests but serve browsers)."""
    out = []
    hdr = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    for u in sorted(set(urls)):
        status: int | str
        try:
            req = urllib.request.Request(u, headers=hdr, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
        except urllib.error.HTTPError as e:
            status = e.code
        except Exception as e:
            status = f"error: {type(e).__name__}"
        if isinstance(status, int) and status < 400:
            verdict = "ok"
        elif status in (401, 403, 429, 503):
            verdict = "bot-blocked"
        elif isinstance(status, str) and "Timeout" in status:
            verdict = "timeout"
        else:
            verdict = "broken"
        out.append({"url": u, "status": status, "verdict": verdict})
    return out


def all_urls() -> list[str]:
    return [b.url for b in parts.bom_items() if b.url.startswith("http")]


# ---------------------------------------------------------------------------- output
def _md_table(rows: list[dict[str, Any]], cols: list[tuple[str, str]], fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = ""
    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k, "")
            if v is None:
                v = "n/a"
            elif isinstance(v, bool) and k == "fallen":
                v = "**yes**" if v else "no"
            elif isinstance(v, bool):
                v = "yes" if v else "**no**"
            elif isinstance(v, float) and k in fmt:
                v = format(v, fmt[k])
            elif isinstance(v, float):
                v = f"{v:.3g}"
            cells.append(str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def bom_markdown(rows: list[dict[str, Any]]) -> str:
    t = bom_totals(rows)
    md = (
        f"# QL-12 bill of materials\n\nPrices are **approximate**, read from the vendor pages on {parts.ACCESSED} "
        f"(USD list price, before tax and shipping). Rows marked *estimate* have no single vendor list price "
        f"(custom-machined parts) and are engineering estimates. INR at {parts.USD_INR:.4f} INR/USD "
        f"([open.er-api.com]({parts.FX_SOURCE}), {parts.ACCESSED}).\n\n"
    )
    md += "| Group | Part | Qty | Unit USD | Total USD | Total INR | Basis | Vendor |\n|---|---|---:|---:|---:|---:|---|---|\n"
    for r in rows:
        vend = f"[{r['vendor']}]({r['url']})" if r["url"].startswith("http") else r["vendor"]
        md += (
            f"| {r['group']} | {r['part']} | {r['qty']:g} | {r['unit_usd']:.2f} | {r['total_usd']:.2f} | "
            f"{r['total_inr']:,} | {r['price_basis']} | {vend} |\n"
        )
    md += f"| **Total** | | | | **{t['usd']:,.2f}** | **{t['inr']:,.0f}** | | |\n\n"
    md += "| Group | USD |\n|---|---:|\n" + "".join(f"| {g} | {v:,.2f} |\n" for g, v in t["groups"].items())
    md += f"\nOf the total, ${t['estimated_usd']:,.2f} is estimated (no list price).\n"
    return md


def write_outputs(rep: dict[str, Any], out: Path, diagrams: bool = True) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = []
    rows = bom_rows()
    rep["bom_totals"] = bom_totals(rows)
    rep["bom"] = rows
    rep["harness"] = harness(rep)
    (out / "bom.csv").write_text(bom_csv(rows))
    (out / "bom.md").write_text(bom_markdown(rows))
    (out / "harness.csv").write_text(_csv(rep["harness"]))
    (out / "hardware.json").write_text(json.dumps(rep, indent=1, default=_json_default))
    (out / "calculations.md").write_text(to_markdown(rep))
    files += [out / n for n in ("bom.csv", "bom.md", "harness.csv", "hardware.json", "calculations.md")]
    if diagrams:
        from quadlab.hw_diagrams import build_all

        files += build_all(out, rep)
    return files


def _csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _json_default(o: object) -> object:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def to_markdown(rep: dict[str, Any]) -> str:
    a = rep["actuator"]
    p = rep["power"]
    b = rep["bus"]
    md = [
        "# QL-12 hardware calculations (generated)\n",
        f"Generated by `quadlab hardware` from the parts data in `src/quadlab/hw_parts.py` (vendor pages read "
        f"{rep['accessed']}) and the MuJoCo scenarios re-run with the chosen hardware. Do not edit by hand.\n",
    ]
    md.append("## 1. Actuator: CubeMars RO80 KV105 Lite + 9:1 two-stage planetary + moteus r4.11\n")
    md.append(
        _md_table(
            [
                {
                    "q": "Gear ratio N, efficiency eta",
                    "v": f"{a['ratio']:.0f}:1, {a['eta']:.4f}",
                    "how": "two 3:1 stages (30/15/60 teeth), 0.977 per stage",
                },
                {"q": "Kt (vendor)", "v": f"{a['kt']:.3f} Nm/A", "how": "CubeMars spec table"},
                {
                    "q": "Kv (vendor) and 60/(2 pi Kv)",
                    "v": f"{a['kv']:.0f} rpm/V, {a['kt_ideal_from_kv']:.4f} V s/rad",
                    "how": "ideal Kt; the measured vendor Kt (0.087) is ~4 % lower and is what is used",
                },
                {
                    "q": "ke from vendor no-load speed",
                    "v": f"{a['ke_from_no_load']:.4f} V s/rad",
                    "how": "48 V / (5040 rpm x 2 pi / 60)",
                },
                {"q": "Km (vendor)", "v": f"{a['km']:.3f} Nm/sqrt(W)", "how": "copper loss = (tau_m / Km)^2"},
                {
                    "q": "Joint peak torque",
                    "v": f"{a['peak_torque']:.2f} Nm",
                    "how": "4.0 Nm x 9 x 0.9545 (sim needs 33.5)",
                },
                {"q": "Joint continuous torque", "v": f"{a['cont_torque']:.2f} Nm", "how": "1.3 Nm rated x 9 x 0.9545"},
                {
                    "q": "Phase current for 33.5 Nm at the joint",
                    "v": f"{a['phase_current_for_sim_peak']:.1f} A",
                    "how": "I = tau_j / (N eta Kt)",
                },
                {
                    "q": "Copper loss at 33.5 Nm / at rated",
                    "v": f"{a['copper_loss_at_sim_peak']:.0f} W / {a['copper_loss_at_rated']:.0f} W",
                    "how": "(tau_m/Km)^2; peak is a <0.3 s transient",
                },
                {
                    "q": "No-load joint speed at 24.0 / 29.6 / 33.6 V",
                    "v": f"{a['no_load_speed_min']:.1f} / {a['no_load_speed_nom']:.1f} / {a['no_load_speed_max']:.1f} rad/s",
                    "how": "sim needs 27.4 rad/s",
                },
                {
                    "q": "Reflected rotor inertia J N^2",
                    "v": f"{a['reflected_inertia']:.4f} kg m^2",
                    "how": f"vs {a['sim_armature']:.5f} in the original sim model",
                },
                {
                    "q": "Back-drive torque from cogging",
                    "v": f"{a['backdrive_cogging_nm']:.2f} Nm",
                    "how": "0.0236 Nm x 9 / eta",
                },
                {
                    "q": "Back-driven joint speed where back-EMF hits 44 V",
                    "v": f"{a['backemf_safe_joint_speed']:.1f} rad/s",
                    "how": "driver absolute max input",
                },
            ],
            [("q", "Quantity"), ("v", "Value"), ("how", "How")],
        )
    )
    md.append("\n### Integrated actuator vs DIY (8S bus)\n")
    md.append(
        _md_table(
            rep["trade"],
            [
                ("option", "Option"),
                ("price_usd", "Cost/joint USD"),
                ("mass_kg", "Mass kg"),
                ("peak_torque", "Peak Nm"),
                ("cont_torque", "Cont. Nm"),
                ("no_load_speed_8s", "No-load rad/s @29.6 V"),
                ("backdrive_nm", "Back-drive Nm"),
                ("reflected_inertia", "Refl. inertia kg m^2"),
                ("meets_torque", "Torque ok"),
                ("meets_speed", "Speed ok"),
            ],
            {
                "price_usd": ".2f",
                "mass_kg": ".3f",
                "peak_torque": ".1f",
                "cont_torque": ".1f",
                "no_load_speed_8s": ".1f",
                "backdrive_nm": ".2f",
                "reflected_inertia": ".4f",
            },
        )
    )
    md.append(
        "\n### Gearbox (Lewis bending with Barth factor, Hertz contact; sun-planet mesh, 3 planets, load share 1.2)\n"
    )
    g = rep["gearbox"]
    md.append(
        _md_table(
            [{"stage": k, **v} for k, v in g.items()],
            [
                ("stage", "Stage"),
                ("ratio", "Ratio"),
                ("t_sun", "Sun torque Nm"),
                ("ft_per_mesh", "Ft/mesh N"),
                ("pitch_velocity", "v m/s"),
                ("kv", "Kv"),
                ("sigma_bending_mpa", "Bending MPa"),
                ("sigma_contact_mpa", "Contact MPa"),
            ],
            {
                "ratio": ".0f",
                "t_sun": ".2f",
                "ft_per_mesh": ".0f",
                "pitch_velocity": ".2f",
                "kv": ".2f",
                "sigma_bending_mpa": ".0f",
                "sigma_contact_mpa": ".0f",
            },
        )
    )
    br = rep["bearing"]
    md.append(
        f"\nOutput bearings: 2x SKF 61810-2RS1 (C = 5.4 kN, C0 = 4.15 kN), 16 mm apart. A 150 N foot force on a "
        f"0.2 m lever gives {br['moment_nm']:.0f} Nm tilting moment and {br['bearing_load_n']:.0f} N per bearing: static "
        f"safety {br['static_safety']:.2f}, L10 = {br['l10_mrev']:.1f} Mrev = {br['l10_hours_at_rpm']:,.0f} h at {br['rpm']:.0f} rpm.\n"
    )
    md.append("\n## 2. Bus voltage choice\n")
    md.append(
        _md_table(
            rep["battery_choice"],
            [
                ("cells", "Cells (S)"),
                ("v_min", "V empty"),
                ("v_nom", "V nom"),
                ("v_max", "V full"),
                ("no_load_joint_speed_min", "No-load rad/s @empty"),
                ("regen_margin_v", "Margin to 44 V"),
                ("ok", "OK"),
                ("why", "Why"),
            ],
            {"v_min": ".1f", "v_nom": ".1f", "v_max": ".1f", "no_load_joint_speed_min": ".1f", "regen_margin_v": ".1f"},
        )
    )
    if "hw_sim" in rep:
        md.append("\n## 3. Closed-loop check with the real hardware\n")
        md.append(
            f"All scenarios re-run with rotor inertia 1.6e-4 kg m^2 (reflected {a['reflected_inertia']:.4f}), the "
            f"RO80 torque-speed envelope at the 24 V empty-pack voltage (peak {rep['hw_sim']['sim_actuator_peak']:.1f} Nm, "
            f"no-load {rep['hw_sim']['sim_actuator_no_load']:.1f} rad/s) and swing gains Kp 1500 / Kd 50.\n\n"
        )
        md.append(
            _md_table(
                [{"scenario": k, **v} for k, v in rep["hw_sim"]["metrics"].items()],
                [
                    ("scenario", "Scenario"),
                    ("fallen", "Fell"),
                    ("distance", "Distance m"),
                    ("peak_torque", "Peak Nm"),
                    ("peak_joint_speed", "Peak rad/s"),
                    ("mean_power", "Mech. W"),
                ],
                {"distance": ".2f", "peak_torque": ".1f", "peak_joint_speed": ".1f", "mean_power": ".1f"},
            )
        )
        md.append("\n## 4. Power budget (from the hardware-profile logs)\n")
        md.append(
            _md_table(
                rep["power_rows"],
                [
                    ("scenario", "Scenario"),
                    ("p_avg", "Avg W"),
                    ("p_peak", "Peak W"),
                    ("p_cu_avg", "Copper W"),
                    ("i_bus_peak_min_v", "Peak A @24 V"),
                    ("i_leg_peak_min_v", "Leg peak A"),
                    ("i_phase_peak", "Phase peak A"),
                    ("peak_regen_w", "Regen peak W"),
                    ("runtime_min", "Runtime min"),
                ],
                {
                    "p_avg": ".0f",
                    "p_peak": ".0f",
                    "p_cu_avg": ".1f",
                    "i_bus_peak_min_v": ".1f",
                    "i_leg_peak_min_v": ".1f",
                    "i_phase_peak": ".1f",
                    "peak_regen_w": ".0f",
                    "runtime_min": ".0f",
                },
            )
        )
        md.append(
            f"\nMission mix {p['mission']}: **{p['p_mission_avg']:.0f} W average -> {p['runtime_mission_min']:.0f} min** "
            f"on 148 Wh x 0.8 usable. Worst sustained ({p['worst_scenario']}): {p['p_worst_avg']:.0f} W -> "
            f"{p['runtime_worst_min']:.0f} min. Peak bus power {p['p_peak']:.0f} W = **{p['i_bus_peak']:.0f} A at 24 V**.\n"
        )
        md.append(
            f"\nRegeneration: peak {p['regen_peak_w']:.0f} W, largest continuous pulse {p['regen_pulse_j']:.2f} J. If the "
            f"battery were disconnected and only the 4000 uF of controller capacitance absorbed it, the bus would rise "
            f"from 33.6 V to {p['cap_only_regen_v']:.1f} V, so the battery must stay connected (it is the regen sink).\n"
        )
        md.append("\n### Thermal (hottest joint)\n")
        md.append(
            _md_table(
                rep["thermal"],
                [
                    ("scenario", "Scenario"),
                    ("joint", "Joint"),
                    ("tau_joint_rms", "RMS joint Nm"),
                    ("rated_ratio", "RMS / rated"),
                    ("i_rms", "RMS phase A"),
                    ("p_cu_avg", "Copper W"),
                    ("winding_temp", "Steady winding degC"),
                    ("temp_30min_transient", "After 30 min degC"),
                    ("driver_ok_uncooled", "moteus uncooled ok"),
                ],
                {
                    "tau_joint_rms": ".2f",
                    "rated_ratio": ".2f",
                    "i_rms": ".1f",
                    "p_cu_avg": ".2f",
                    "winding_temp": ".0f",
                    "temp_30min_transient": ".0f",
                },
            )
        )
    md.append(
        f"\n## 5. Wires, connectors, fuse (bus {b['v_min']:.1f}-{b['v_max']:.1f} V, 2 % drop limit at peak, ampacity >= 1.25 x continuous)\n"
    )
    md.append(
        _md_table(
            list(rep["wires"].values()),
            [
                ("segment", "Segment"),
                ("length_m", "One-way m"),
                ("i_cont", "Cont. A"),
                ("i_peak", "Peak A"),
                ("awg_min", "Min AWG"),
                ("awg", "Used AWG"),
                ("ampacity", "Table A"),
                ("drop_v", "Drop V @peak"),
                ("drop_pct", "Drop %"),
                ("note", "Note"),
            ],
            {"length_m": ".2f", "i_cont": ".1f", "i_peak": ".1f", "drop_v": ".3f", "drop_pct": ".2f"},
        )
    )
    md.append("\n")
    md.append(
        _md_table(
            rep["connectors"],
            [
                ("where", "Where"),
                ("connector", "Connector"),
                ("i_cont", "Cont. A"),
                ("i_peak", "Peak A"),
                ("rating", "Rating cont/peak"),
                ("ok", "OK"),
            ],
            {"i_cont": ".1f", "i_peak": ".1f"},
        )
    )
    f = rep["fuse"]
    md.append(
        f"\nFuse: {f['fuse']}: {f['rating']} A, continuous load {f['cont_ratio'] * 100:.0f} % of rating; protects the 10 AWG "
        f"main: {f['protects_10awg']}; below the mjpower-ss 45 A continuous rating: {f['below_mjpower_ss_cont']}; 58 V rating "
        f"covers 33.6 V: {f['v_ok']}. The slow-blow curve rides through the {p['i_bus_peak']:.0f} A peaks (each < 0.5 s).\n"
    )
    c = rep["can"]
    md.append(
        "\n## 6. CAN-FD bus load (1 Mbps arbitration / 5 Mbps data, 29-bit IDs, worst-case stuffing, 24 B command + 24 B reply)\n"
    )
    md.append(f"One 24-byte frame takes {c['frame_us_24b']:.1f} us.\n\n")
    md.append(
        _md_table(
            rep["can_table"],
            [
                ("buses", "Buses"),
                ("servos_per_bus", "Servos/bus"),
                ("rate_hz", "Rate Hz"),
                ("load", "Bus load"),
                ("ok", "<= 70 %"),
            ],
            {"rate_hz": ".0f", "load": ".1%"},
        )
    )
    pc = rep["precharge"]
    md.append(
        f"\n## 7. Pre-charge\n\nC = {pc['c_uF']:.0f} uF (mjpower-ss limit, ~12 moteus), {pc['v']:.1f} V. With an assumed "
        f"{pc['r_ohm']:.0f} ohm pre-charge path: tau = {pc['tau_ms']:.0f} ms, 99 % in {pc['t_99_ms']:.0f} ms, inrush "
        f"{pc['i_peak']:.1f} A, {pc['energy_j']:.2f} J stored. Hot-plugging the same capacitance through ~30 mohm would pull "
        f"~{pc['hot_plug_peak_a_30mohm']:.0f} A, which is why the pack goes through an XT90-S and a pre-charged switch.\n"
    )
    m = rep["mass"]
    md.append(
        "\n## 8. Mass roll-up\n\n| Item | kg |\n|---|---:|\n"
        + "".join(f"| {k} | {v:.3f} |\n" for k, v in m.items() if k not in ("delta_pct",))
    )
    md.append(f"\nDifference from the simulated 11.44 kg: {m['delta_pct']:+.1f} %.\n")
    if "bom_totals" in rep:
        t = rep["bom_totals"]
        md.append(
            f"\n## 9. Cost\n\nTotal **${t['usd']:,.2f} = INR {t['inr']:,.0f}** (at {t['usd_inr']:.4f} INR/USD, {t['fx_date']}); "
            f"${t['estimated_usd']:,.2f} of it is estimated. See `bom.md`.\n"
        )
    return "".join(x if x.endswith("\n") else x + "\n" for x in md)
