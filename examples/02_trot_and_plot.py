"""Trot at 0.6 m/s for 5 s in MuJoCo and save tracking plots."""

from pathlib import Path

from quadlab import plots
from quadlab.controller import Command
from quadlab.sim import QuadrupedSim

sim = QuadrupedSim()
log = sim.run(5.0, lambda t: Command(vx=0.6, gait="trot") if t > 0.5 else Command(gait="stand"))
out = Path("artifacts/examples")
plots.velocity(log, out / "trot_velocity.png", "Trot at 0.6 m/s")
plots.gait_diagram(log, out / "trot_gait.png", (3.0, 5.0))
m = log["t"] > 3.0
print(f"fell: {sim.fallen}, mean forward speed {log['vel_body'][m, 0].mean():.3f} m/s, plots in {out}/")
