"""Hardware diagrams generated in code (so CI can rebuild them).

* ``system_block.svg``      system block diagram (graphviz)
* ``power_distribution.svg`` power tree with currents and wire gauges (graphviz)
* ``can_topology.svg``      CAN-FD wiring, one bus per leg (graphviz)
* ``power_entry_schematic.svg`` schematic-level power entry: battery, fuse, anti-spark
  connector, pre-charge, solid-state switch with e-stop loop, output bus (schemdraw)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

FONT = "Helvetica"


def _graph(name: str, rankdir: str = "LR") -> Any:
    import graphviz

    g = graphviz.Digraph(name, format="svg")
    g.attr(rankdir=rankdir, bgcolor="white", fontname=FONT, fontsize="11", pad="0.3", nodesep="0.35", ranksep="0.55")
    g.attr(
        "node", shape="box", style="rounded,filled", fontname=FONT, fontsize="10", color="#33405e", fillcolor="#eef2f8"
    )
    g.attr("edge", fontname=FONT, fontsize="9", color="#33405e")
    return g


def system_block(out: Path) -> Path:
    g = _graph("system_block")
    with g.subgraph(name="cluster_power") as c:
        c.attr(label="Power", style="rounded", color="#d9822b", fontcolor="#d9822b")
        c.node("bat", "Battery\nHRB 8S 5000 mAh LiPo\n29.6 V nom, 148 Wh", fillcolor="#fde9d9")
        c.node("fuse", "Fuse 40 A\nMAXI 58 V Slo-Blo", fillcolor="#fde9d9")
        c.node("xt90", "XT90-S\nanti-spark disconnect", fillcolor="#fde9d9")
        c.node("pss", "mjpower-ss\npre-charge + solid-state switch\n6x XT30 out", fillcolor="#fde9d9")
        c.node(
            "estop",
            "E-STOP\nlatching mushroom\nNC: switch loop  NO: GPIO",
            shape="octagon",
            fillcolor="#f8d0d0",
            color="#b3261e",
        )
        c.node("dc5", "D36V50F5\n5 V aux", fillcolor="#fde9d9")
        c.node("dc12", "D36V50F12\n12 V aux", fillcolor="#fde9d9")
    with g.subgraph(name="cluster_compute") as c:
        c.attr(label="Compute", style="rounded", color="#2b6cb0", fontcolor="#2b6cb0")
        c.node("pi", "Raspberry Pi 4B\nMPC + estimator + planner", fillcolor="#dbe8f7")
        c.node("hat", "pi3hat r4.5\n5x CAN-FD, 1 kHz IMU/AHRS\n5 V/2.5 A for the Pi", fillcolor="#dbe8f7")
        c.node("op", "Operator laptop / gamepad\n(Wi-Fi)", shape="note", fillcolor="#ffffff")
    for leg in ("FL", "FR", "RL", "RR"):
        with g.subgraph(name=f"cluster_{leg}") as c:
            c.attr(label=f"Leg {leg}", style="rounded", color="#2f855a", fontcolor="#2f855a")
            c.node(f"{leg}_m", "3x moteus r4.11\n(abd, hip, knee)", fillcolor="#dcf0e3")
            c.node(f"{leg}_a", "3x RO80 KV105 Lite\n+ 9:1 planetary", fillcolor="#dcf0e3")
            c.node(f"{leg}_s", "foot FSR (FlexiForce)\n3x NTC thermistor", fillcolor="#ffffff")
            c.edge(f"{leg}_m", f"{leg}_a", label="3-phase")
            c.edge(f"{leg}_s", f"{leg}_m", label="AUX ADC", style="dashed")
    g.edge("bat", "fuse", color="#d9822b", penwidth="2")
    g.edge("fuse", "xt90", color="#d9822b", penwidth="2")
    g.edge("xt90", "pss", color="#d9822b", penwidth="2")
    g.edge("estop", "pss", label="SWP/SWG loop", color="#b3261e", style="bold")
    g.edge("estop", "pi", label="GPIO (NO)", color="#b3261e", style="dashed")
    for leg in ("FL", "FR", "RL", "RR"):
        g.edge("pss", f"{leg}_m", label="XT30", color="#d9822b")
        g.edge("hat", f"{leg}_m", label="CAN-FD", color="#2b6cb0")
    g.edge("pss", "hat", label="XT30", color="#d9822b")
    g.edge("pss", "dc5", color="#d9822b")
    g.edge("pss", "dc12", color="#d9822b")
    g.edge("hat", "pi", label="SPI", dir="both", color="#2b6cb0")
    g.edge("op", "pi", label="Wi-Fi", style="dashed", dir="both")
    return Path(g.render(filename="system_block", directory=str(out), cleanup=True))


def power_distribution(out: Path, numbers: dict[str, Any]) -> Path:
    g = _graph("power_distribution")
    w = numbers["wires"]
    p = numbers["power"]
    g.node(
        "bat",
        f"HRB 8S LiPo\n24.0-33.6 V\npeak {p['i_bus_peak']:.0f} A, avg {p['i_bus_avg']:.1f} A",
        fillcolor="#fde9d9",
    )
    g.node("fuse", "F1 40 A MAXI 58 V", fillcolor="#fde9d9")
    g.node("xt90", "XT90-S (45/90 A)", fillcolor="#fde9d9")
    g.node("pss", "mjpower-ss\n45 A cont / 80 A peak\nC_load <= 4000 uF", fillcolor="#fde9d9")
    main = w["main"]
    g.edge("bat", "fuse", label=f"{main['awg']} AWG", penwidth="3", color="#d9822b")
    g.edge("fuse", "xt90", label=f"{main['awg']} AWG", penwidth="3", color="#d9822b")
    g.edge("xt90", "pss", label=f"{main['awg']} AWG, {main['length_m']:.2f} m one-way", penwidth="3", color="#d9822b")
    br, d1, d2 = w["branch"], w["daisy1"], w["daisy2"]
    for leg in ("FL", "FR", "RL", "RR"):
        g.node(f"{leg}1", f"{leg} abd\nmoteus", fillcolor="#dcf0e3")
        g.node(f"{leg}2", f"{leg} hip\nmoteus", fillcolor="#dcf0e3")
        g.node(f"{leg}3", f"{leg} knee\nmoteus", fillcolor="#dcf0e3")
        g.edge("pss", f"{leg}1", label=f"XT30, {br['awg']} AWG\npk {br['i_peak']:.0f} A", color="#d9822b", penwidth="2")
        g.edge(f"{leg}1", f"{leg}2", label=f"{d1['awg']} AWG", color="#d9822b")
        g.edge(f"{leg}2", f"{leg}3", label=f"{d2['awg']} AWG", color="#d9822b")
    g.node("hat", "pi3hat -> Pi 4\n~8 W", fillcolor="#dbe8f7")
    g.node("aux", "5 V + 12 V aux\nD36V50F5 / F12", fillcolor="#dbe8f7")
    g.edge("pss", "hat", label="XT30, 18 AWG", color="#d9822b")
    g.edge("pss", "aux", label="XT30, 18 AWG", color="#d9822b")
    g.node(
        "gnd",
        "Single-point ground:\nall returns meet at the mjpower-ss output (-)\nCAN GND = reference only, no second power path",
        shape="note",
        fillcolor="#ffffff",
    )
    return Path(g.render(filename="power_distribution", directory=str(out), cleanup=True))


def can_topology(out: Path, numbers: dict[str, Any]) -> Path:
    g = _graph("can_topology")
    can = numbers["can"]
    g.node("hat", "pi3hat r4.5\nJC1-JC4 (120 ohm built in)\nJC5 spare", fillcolor="#dbe8f7", shape="box3d")
    ids = {"FL": 11, "FR": 21, "RL": 31, "RR": 41}
    for k, (leg, base) in enumerate(ids.items(), start=1):
        prev = "hat"
        for j, name in enumerate(("abd", "hip", "knee")):
            n = f"{leg}{j}"
            g.node(n, f"moteus id {base + j}\n{leg} {name}", fillcolor="#dcf0e3")
            label = f"JC{k}  PH-3 30 cm" if prev == "hat" else "PH-3 30 cm"
            g.edge(prev, n, label=label, color="#2b6cb0", dir="both")
            prev = n
        g.node(f"{leg}T", "120 ohm\nterminator (PH-3)", shape="ellipse", fillcolor="#ffffff")
        g.edge(prev, f"{leg}T", color="#2b6cb0")
    g.node(
        "info",
        f"1 Mbps arbitration / 5 Mbps data, 24-byte frames\nbus load at 1 kHz: {100 * can['load_1khz']:.0f} % "
        f"per leg bus\n(all 12 on one bus would need {100 * can['load_1khz_single']:.0f} %)",
        shape="note",
        fillcolor="#ffffff",
    )
    return Path(g.render(filename="can_topology", directory=str(out), cleanup=True))


def power_entry_schematic(out: Path) -> Path:
    """Schematic-level power entry. mjpower-ss is drawn as a functional model (pre-charge
    branch + main MOSFET switch + controller); its internals are not published as a schematic."""
    import schemdraw
    import schemdraw.elements as elm

    schemdraw.use("svg")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "power_entry_schematic.svg"
    red, grey = "#b3261e", "#555555"
    top, bot = 0.0, -5.0
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=11, unit=2.5)
        # battery and ground rail
        d.add(
            elm.Battery()
            .at((0, bot))
            .up()
            .toy(top)
            .label("B1  8S LiPo\nHRB 5000 mAh\n24.0-33.6 V", loc="bottom", ofst=0.5)
        )
        d.add(elm.Line().at((0, bot)).right().tox(19))
        d.add(elm.Ground().at((0, bot)))
        d.add(elm.Line().at((0, top)).right().tox(0.8))
        d.add(elm.Fuse().right().tox(3.3).label("F1  40 A MAXI\n58 V slow-blow", loc="top"))
        d.add(elm.Switch().right().tox(5.8).label("J1  XT90-S\nanti-spark", loc="top"))
        d.add(elm.Line().right().tox(7.0))
        n_in = d.add(elm.Dot())
        # mjpower-ss functional model
        d.add(elm.Rect(corner1=(6.5, 2.6), corner2=(13.5, -3.6)).at((0, 0)).linestyle("--").color(grey))
        d.add(elm.Label().at((10, 2.95)).label("mjpower-ss (functional model)").color(grey))
        d.add(elm.Line().at((7.0, top)).right().tox(8.6))
        d.add(elm.Switch().right().tox(11.4).label("Q1 main MOSFETs", loc="top"))
        d.add(elm.Line().right().tox(12.4))
        d.add(elm.Dot())
        d.add(elm.Line().at(n_in.center).up().toy(1.6))
        d.add(elm.Resistor().right().tox(9.6).label("R_pre", loc="top"))
        d.add(elm.Switch().right().tox(11.6).label("Q2", loc="top"))
        d.add(elm.Line().right().tox(12.4))
        d.add(elm.Line().down().toy(top))
        for (x1, y1), (x2, y2) in (
            ((7.7, -1.5), (12.3, -1.5)),
            ((12.3, -1.5), (12.3, -2.9)),
            ((12.3, -2.9), (7.7, -2.9)),
            ((7.7, -2.9), (7.7, -1.5)),
        ):
            d.add(elm.Line().at((x1, y1)).to((x2, y2)).color(grey))
        d.add(elm.Label().at((10, -2.2)).label("controller: pre-charge via Q2,\nthen close Q1").color(grey))
        d.add(elm.Line().at((9.6, -1.5)).up().toy(-0.25).linestyle(":").color(grey))
        d.add(elm.Line().at((11.0, -1.5)).up().toy(1.3).linestyle(":").color(grey))
        d.add(elm.Line().at((12.4, top)).right().tox(15.0))
        n_bus = d.add(elm.Dot().label("V_BUS", loc="top"))
        d.add(
            elm.Capacitor(polar=True)
            .at(n_bus.center)
            .down()
            .toy(bot)
            .label("C_bus  (12x moteus\ninput caps, <= 4000 uF)", loc="bottom", ofst=0.3)
        )
        d.add(elm.Line().at(n_bus.center).right().tox(19))
        d.add(elm.Rect(corner1=(19, 0.7), corner2=(23, bot - 0.7)).at((0, 0)))
        d.add(
            elm.Label()
            .at((21, -2.2))
            .label("6x XT30 out\n\nFL  FR  RL  RR\n(3 moteus each)\n\npi3hat (-> Pi 4)\n5 V / 12 V DC-DC")
        )
        # e-stop control loop: isolated from the power path, only goes to the switch input
        d.add(elm.Line().at((9.0, -2.9)).down().toy(-3.6).color(red))
        d.add(elm.Dot().color(red))
        d.add(elm.Label().at((7.9, -4.1)).label("SWP\n(PH-4 pin 4)").color(red))
        d.add(elm.Line().at((9.0, -3.6)).down().toy(-6.6).color(red))
        d.add(elm.Line().left().tox(5.6).color(red))
        d.add(
            elm.Button(nc=True)
            .left()
            .tox(3.2)
            .label("S1 E-STOP, NC contact\n(latching mushroom)", loc="bottom")
            .color(red)
        )
        d.add(elm.Line().left().tox(2.4).color(red))
        d.add(elm.Line().up().toy(-5.9).color(red))
        d.add(elm.Line().right().tox(11.0).color(red))
        d.add(elm.Line().up().toy(-3.6).color(red))
        d.add(elm.Dot().color(red))
        d.add(elm.Label().at((12.3, -4.1)).label("SWG\n(PH-4 pin 3)").color(red))
        d.add(elm.Line().at((11.0, -3.6)).up().toy(-2.9).color(red))
        d.add(
            elm.Label()
            .at((16.5, -6.6))
            .label(
                "Loop closed = run.  Press = loop open -> Q1 off.\n"
                "Onboard slide switch is IN PARALLEL with this loop:\nleave it OFF or the e-stop is bypassed.\n"
                "S1 2nd contact (NO) -> Pi GPIO = software stop."
            )
            .color(red)
        )
    d.save(str(path))
    return path


def build_all(out: Path, numbers: dict[str, Any]) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        system_block(out),
        power_distribution(out, numbers),
        can_topology(out, numbers),
        power_entry_schematic(out),
    ]
