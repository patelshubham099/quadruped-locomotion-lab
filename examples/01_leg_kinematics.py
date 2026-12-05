"""Forward/inverse kinematics, the foot Jacobian and tau = -J^T f for one leg."""

import numpy as np

from quadlab import RobotParams
from quadlab.kinematics import leg_fk, leg_ik, leg_jacobian, nominal_joint_angles
from quadlab.statics import joint_torques_for_force

p = RobotParams()
q = nominal_joint_angles(p)[:3]
foot = leg_fk(q, side=1.0, p=p)
print("nominal FL joint angles [deg]:", np.degrees(q).round(1))
print("foot position rel. hip [m]:   ", foot.round(4))
print("IK round trip error:          ", np.abs(leg_ik(foot, 1.0, p) - q).max())
print("Jacobian:\n", leg_jacobian(q, 1.0, p).round(4))
f = np.array([0.0, 0.0, p.total_mass * 9.81 / 2])  # half the weight, as in a trot
print("torques to hold half the weight [N m]:", joint_torques_for_force(q, 1.0, f, p).round(2))
