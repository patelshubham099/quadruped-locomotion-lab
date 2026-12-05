"""Drive the robot with your own command function and shove it while it trots."""

import numpy as np

from quadlab.controller import Command
from quadlab.sim import Push, QuadrupedSim


def joystick(t: float) -> Command:
    if t < 0.5:
        return Command(gait="stand")
    if t < 3.0:
        return Command(vx=0.5, gait="trot")
    if t < 5.5:
        return Command(vx=0.3, yaw_rate=0.8, gait="trot")
    return Command(vy=0.25, gait="trot")


sim = QuadrupedSim(use_estimator=True)  # control on the Kalman-filter estimate, not ground truth
log = sim.run(8.0, joystick, pushes=[Push(4.0, 0.1, (0.0, 70.0, 0.0))])
err = np.linalg.norm(log["est_vel"] - log["vel"], axis=1)
print(
    f"fell: {sim.fallen}; distance {np.linalg.norm(log['pos'][-1, :2]):.2f} m; "
    f"estimator velocity RMSE {np.sqrt(np.mean(err**2)):.3f} m/s"
)
