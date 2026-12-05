"""quadlab: a 12-DOF quadruped locomotion lab.

Kinematics, dynamics, gait generation, convex MPC, state estimation and
navigation for a robot dog, simulated with real contacts in MuJoCo.
"""

from quadlab.params import LEG_NAMES, RobotParams

__all__ = ["LEG_NAMES", "RobotParams"]
__version__ = "1.0.0"
