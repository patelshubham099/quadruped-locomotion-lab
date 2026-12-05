"""Print the engineering calculation tables (no simulation)."""

from quadlab.calc import build_report

rep = build_report()
for name in ("statics", "gait", "stability", "cycle", "actuator"):
    print(rep.tables[name].text(), end="\n\n")
