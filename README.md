# Quadruped Locomotion Lab — QL-12

[![CI](https://github.com/patelshubham099/quadruped-locomotion-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/patelshubham099/quadruped-locomotion-lab/actions/workflows/ci.yml)
[![Simulate & render](https://github.com/patelshubham099/quadruped-locomotion-lab/actions/workflows/simulate.yml/badge.svg)](https://github.com/patelshubham099/quadruped-locomotion-lab/actions/workflows/simulate.yml)
[![Pages](https://github.com/patelshubham099/quadruped-locomotion-lab/actions/workflows/pages.yml/badge.svg)](https://patelshubham099.github.io/quadruped-locomotion-lab/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A 12-DOF quadruped robot dog, modelled, sized and controlled from first principles and simulated in
[MuJoCo](https://mujoco.org). Everything is written from scratch in Python: leg kinematics, statics, centroidal
dynamics, a **convex model-predictive controller** (MIT Cheetah-style), a gait scheduler with Bézier swing legs
and Raibert footholds, a **Kalman-filter state estimator**, an **A\* + pure-pursuit navigator**, and an actuator
sizing study that picks the motor and gear ratio from the simulated torque–speed demand.

**▶ Live 3D dashboard: https://patelshubham099.github.io/quadruped-locomotion-lab/** — replay every scenario in
three.js with foot forces, footholds, MPC forces and live charts, plus every engineering calculation table.

![QL-12 walking, trotting, turning and pacing in MuJoCo](docs/media/hero.gif)

## Why

Legged robots tie together nearly every topic in robotics: kinematics, rigid-body dynamics, contact, optimisation,
estimation, planning and actuator design. This repo is a compact, tested, reproducible lab where each layer is
derived on paper first ([docs/calculations.md](docs/calculations.md)), implemented, and then checked against the
physics engine.

## Architecture

```mermaid
flowchart LR
    CMD["Command<br/>vx, vy, yaw rate, gait, pose"] --> GS["Gait scheduler<br/>walk / trot / pace"]
    NAV["A* planner + pure pursuit"] --> CMD
    GS --> FH["Raibert foothold<br/>+ capture term"]
    GS --> MPC["Convex MPC<br/>SRB, 12-step horizon, OSQP"]
    FH --> SW["Bézier swing<br/>Cartesian PD"]
    MPC --> TAU["tau = -J^T f + gravity comp."]
    SW --> TAU
    TAU --> ACT["Actuator model<br/>torque-speed limit"]
    ACT --> SIM["MuJoCo 12-DOF model<br/>(MJCF / URDF)"]
    SIM -->|IMU + encoders| KF["Kalman filter<br/>18-state, leg odometry"]
    KF --> MPC
    KF --> FH
    SIM --> LOG["Logs → plots, MP4, GIF,<br/>three.js dashboard"]
```

| Module (`src/quadlab/`) | What it does |
|---|---|
| `params.py`, `model.py` | Robot parameters; generates MJCF (flat / rough / slope / obstacle scenes) and URDF |
| `kinematics.py` | Leg FK, analytic IK, Jacobian, manipulability, link-CoM Jacobians, gravity torques |
| `statics.py`, `stability.py` | `tau = -J^T f`, force distribution, support polygon, static stability margin, ZMP |
| `dynamics.py` | Composite rigid-body inertia, single-rigid-body (SRB) model, exact discretisation |
| `gait.py`, `swing.py`, `foothold.py` | Phase-based gait scheduler, Bézier swing trajectories, Raibert foot placement |
| `mpc.py`, `balance_qp.py`, `qp.py` | Condensed convex MPC (friction cones, force limits) and stance balance QP on OSQP |
| `estimator.py` | Linear Kalman filter fusing IMU acceleration with leg kinematics (Bledt et al. 2018) |
| `actuator.py` | BLDC + planetary model: torque–speed envelope, gear-ratio sweep, thermal check |
| `planner.py` | Occupancy grid, A\*, line-of-sight shortcutting, pure-pursuit tracking |
| `controller.py`, `sim.py` | Locomotion controller and the MuJoCo loop (sensor noise, pushes, logging) |
| `calc.py` | All hand calculations as tables → `docs/calculations.md` and the dashboard |
| `render.py`, `plots.py`, `webexport.py`, `pipeline.py`, `cli.py` | Media, plots, dashboard data, CLI |

## The robot

| | |
|---|---|
| Mass | 11.44 kg (5.2 kg trunk + 4 × 1.56 kg legs) |
| Legs | 3 DOF each (abduction, hip, knee); thigh = calf = 0.213 m; abduction offset 0.08 m |
| Standing height | 0.30 m; leg Jacobian condition number 2.46 at nominal stance |
| Actuator | BLDC, kt = 0.0975 N·m/A, 40 A peak, 24 V, 9:1 planetary (η = 0.955) |
| Joint envelope | 33.5 N·m peak, 27.4 rad/s no-load, 19.1 rad/s corner speed, reflected rotor inertia 0.0049 kg·m² |

## Engineering calculations

Every number below is computed by `quadlab calc` (full derivations and tables in
[docs/calculations.md](docs/calculations.md)):

- **Statics.** Standing, each rear leg carries 32.2 N and each front leg 23.9 N (CoM sits 2.8 cm behind centre);
  the knee needs 5.2 N·m. In a trot, two feet carry the weight and the quasi-static knee torque rises to 9.0 N·m.
- **Stability.** Static stability margin 0.127 m standing; the crawl gait runs at a margin of −0.016 m at worst,
  so the walk relies on dynamic (MPC) balance for brief moments.
- **Gait cycle.** Trot at 1.0 m/s: kinematic speed limit 1.56 m/s, peak vertical foot force 88 N (analytic) vs
  147 N (simulated, impact peaks), peak knee torque 14.4 N·m, cost of transport 0.11.
- **Actuator sizing.** Design point = max(analytic, simulated) × safety factor → 21.5 N·m at 18.5 rad/s.
  Sweeping the gear ratio, **N = 9 is the only ratio that meets both torque and speed**; lower ratios lack torque,
  higher ones lack speed.

<p align="center"><img src="docs/images/torque_speed.png" width="48%"/> <img src="docs/images/calc_trot_cycle.png" width="48%"/></p>

## Results (MuJoCo, 500 Hz physics, MPC at ~42 Hz)

All 11 scenarios run end to end with **no falls**, regenerated on every push by the *Simulate & render* workflow.

| Scenario | Command | Result |
|---|---|---|
| Trot staircase | 0.4 → 0.8 → 1.2 m/s | 0.43 → 0.85 → 1.14 m/s achieved, 7.8 m in 10 s |
| Walk (crawl) | 0.3 m/s | 0.31 m/s, roll σ 1.7°, pitch σ 0.7° |
| Pace | 0.3 m/s | 0.33 m/s |
| Turn | 0.4 m/s + 0.8 rad/s, then 0.25 m/s sidestep − 0.6 rad/s | 0.42 m/s at 0.75 rad/s; sidestep 0.30 m/s at −0.59 rad/s |
| Push recovery | 60 N lateral, 80 N forward, 60 N lateral (0.1 s each) | All recovered while trotting in place |
| Pose control | stand, roll / pitch / yaw / height | up to 17.5° roll, 12.1° pitch, 17.6° yaw, 0.30–0.36 m height |
| Estimator in the loop | controller uses only the KF estimate | velocity RMSE 0.048 m/s, height RMSE 1 mm, 4.7 m travelled |
| Rough terrain | blind trot over 0–3 cm tiles | 3.9 m, no falls |
| Slope | 8° ramp onto a 0.28 m plateau | climbed and kept trotting, 4.1 m |
| Navigation | A\* through an obstacle course | goal reached at 12.3 s, final error 0.12 m |
| Gait tour | stand → walk → trot → turn → pace → stand | 4.2 m, peak joint torque 32.6 N·m (inside the 33.5 N·m limit) |

The whole suite (≈ 115 s of simulated time) runs in about 55 s of wall time on an 8-vCPU cloud VM (single-threaded) (≈ 2× real time).

<p align="center"><img src="docs/images/trot_velocity.png" width="48%"/> <img src="docs/images/trot_gait.png" width="48%"/></p>
<p align="center"><img src="docs/images/tour_estimator.png" width="48%"/> <img src="docs/images/navigate_map.png" width="48%"/></p>
<p align="center"><img src="docs/images/push_attitude.png" width="48%"/> <img src="docs/images/walk_support.png" width="48%"/></p>

## Hardware: build it for real

A complete, buildable hardware design sized from the simulation's own torque/speed logs — real parts, vendor links,
datasheet-cited specs. Full write-up: **[docs/hardware.md](docs/hardware.md)**; every number is regenerated by
`quadlab hardware` ([calculations](docs/hardware/calculations.md), [BOM](docs/hardware/bom.md), [harness](docs/hardware/harness.csv)).

| | |
|---|---|
| Actuator | CubeMars **RO80 KV105 Lite** frameless motor + 9:1 two-stage planetary (30/15/60 T, m 1.0) + **mjbots moteus r4.11** |
| Joint torque / speed | 34.4 Nm peak (44.8 A phase for 33.5 Nm), 29.3 rad/s no-load even at the 24 V empty pack |
| Compute | Raspberry Pi 4B + mjbots pi3hat r4.5 (4 CAN-FD buses, one per leg: 68 % load at 1 kHz; 1 kHz IMU) |
| Battery | HRB **8S 5000 mAh** LiPo (148 Wh) — 6S too slow, 10S leaves no regen headroom under the 44 V driver limit |
| Power | 90 W mission average → **79 min** runtime (48 min worst case, slope); **29 A** peak battery current |
| Power entry | XT90-S anti-spark → 40 A / 58 V MAXI fuse → mjbots mjpower-ss (pre-charge + switch, hardware e-stop loop) → 6× XT30 |
| Wiring | 10 AWG main, 14 AWG leg branches and daisy chains, 16 AWG phases, JST PH-3 CAN-FD |
| Closed loop | all 11 scenarios re-run with the real rotor inertia, 24 V torque-speed limit and retuned swing gains: no falls |
| BOM | **$5,521 ≈ INR 5,13,839** (93.07 INR/USD, 2026-12-05; $1,270 of it estimated custom parts) |

<p align="center"><img src="docs/hardware/system_block.svg" width="95%"/></p>
<p align="center"><img src="docs/hardware/power_entry_schematic.svg" width="48%"/> <img src="docs/hardware/can_topology.svg" width="48%"/></p>

[`firmware/`](firmware) holds the moteus configuration and a Pi + pi3hat control-loop example. **Read the LiPo and
e-stop safety notes in [docs/hardware.md](docs/hardware.md#5-safety) before powering anything.**

## Run it

```bash
git clone https://github.com/patelshubham099/quadruped-locomotion-lab.git
cd quadruped-locomotion-lab
python -m pip install -e ".[dev]"

quadlab list                 # scenarios
quadlab calc                 # engineering calculations (add --write docs/calculations.md)
quadlab trot                 # run one scenario and print its metrics
quadlab push-test            # push recovery
quadlab navigate             # A* + pure pursuit
quadlab view tour            # interactive MuJoCo viewer (needs a display)
quadlab all --out artifacts  # every scenario: plots, MP4s, GIF, dashboard data
quadlab build-site --out public && python -m http.server -d public 8000   # dashboard locally
quadlab export-models --out models   # MJCF + URDF
quadlab hardware --check-links       # hardware numbers, BOM, harness, diagrams (needs .[hw] + graphviz)

pytest -q                    # 73 tests
ruff check . && mypy src
```

Headless rendering uses EGL (`MUJOCO_GL=egl`); without a GPU/EGL the renderer falls back to matplotlib frames.
Examples live in [`examples/`](examples) (leg kinematics, trot + plots, custom pushes, navigation, calculations).

## CI / CD

- **CI** — ruff (lint + format), mypy, pytest on Python 3.10 / 3.11 / 3.12, and every example script.
- **Simulate & render** — runs all scenarios in headless MuJoCo and uploads plots, MP4s, GIF and `results.json`.
- **Pages** — re-simulates and deploys the three.js dashboard to GitHub Pages.

## Honest limitations

- The hardware design is not built yet. The simulator's default motor is a generic BLDC; the real-part design (RO80 + 9:1)
  is checked in simulation via `quadlab.hw_sim.hardware_profile()`. Gear-set, housing and frame costs/masses are estimates.
- The **bound** gait was tried and removed — it consistently fell with this controller. Pace works but is the
  least robust gait (it needs a shorter period and higher swing, and switching into it mid-turn was unstable,
  so the tour straightens out first).
- The MPC uses a single-rigid-body model whose inertia includes 25 % of the thigh/calf mass; that fraction was
  chosen by a parameter sweep, not derived.
- Terrain is handled **blind** (no perception); ground height is inferred from touchdown positions.
- The estimator takes orientation from the simulated IMU attitude and assumes locally flat ground for its
  foot-height measurement, so its height error grows on rough/sloped terrain (0.14–0.24 m RMSE there).
- Analytic vs simulated peaks differ (e.g. foot force 88 vs 147 N) because the hand calculation ignores impacts.

## Roadmap

- ROS 2 interface (`/cmd_vel`, `/joint_states`, `/odom`) and a Gazebo/Isaac port
- Whole-body control on top of the MPC; bound and pronk gaits
- Terrain perception (height map) for footstep planning on stairs
- Reinforcement-learning policy trained against the MPC baseline
- Build the actuator prototype and measure its thermal resistance, efficiency and backlash against the model

## References

1. J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, S. Kim, “Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control,” IROS 2018.
2. M. H. Raibert, *Legged Robots That Balance*, MIT Press, 1986.
3. G. Bledt, M. J. Powell, B. Katz, J. Di Carlo, P. M. Wensing, S. Kim, “MIT Cheetah 3: Design and Control of a Robust, Dynamic Quadruped Robot,” IROS 2018, doi:10.1109/IROS.2018.8593885.
4. M. Focchi, A. del Prete, I. Havoutis, R. Featherstone, D. G. Caldwell, C. Semini, “High-slope terrain locomotion for torque-controlled quadruped robots,” *Autonomous Robots* 41(1):259–272, 2017.
5. E. Todorov, T. Erez, Y. Tassa, “MuJoCo: A physics engine for model-based control,” IROS 2012.
6. B. Stellato, G. Banjac, P. Goulart, A. Bemporad, S. Boyd, “OSQP: An Operator Splitting Solver for Quadratic Programs,” *Mathematical Programming Computation* 12:637–672, 2020.
7. P. E. Hart, N. J. Nilsson, B. Raphael, “A Formal Basis for the Heuristic Determination of Minimum Cost Paths,” *IEEE Trans. SSC* 4(2):100–107, 1968.
8. R. C. Coulter, “Implementation of the Pure Pursuit Path Tracking Algorithm,” CMU-RI-TR-92-01, 1992.
9. B. Katz, J. Di Carlo, S. Kim, “Mini Cheetah: A Platform for Pushing the Limits of Dynamic Quadruped Control,” ICRA 2019.
10. M. Bloesch et al., “State Estimation for Legged Robots — Consistent Fusion of Leg Kinematics and IMU,” RSS 2012.
11. D. E. Orin, A. Goswami, S.-H. Lee, “Centroidal dynamics of a humanoid robot,” *Autonomous Robots* 35:161–176, 2013.
12. P. M. Wensing, A. Wang, S. Seok, D. Otten, J. Lang, S. Kim, “Proprioceptive Actuator Design in the MIT Cheetah,” *IEEE T-RO* 33(3):509–522, 2017, doi:10.1109/TRO.2016.2640183.
13. R. B. McGhee, A. A. Frank, “On the stability properties of quadruped creeping gaits,” *Mathematical Biosciences* 3:331–351, 1968.
14. M. Vukobratović, B. Borovac, “Zero-Moment Point — Thirty Five Years of Its Life,” *Int. J. Humanoid Robotics* 1(1):157–173, 2004.

## License

MIT © 2026 Shubham Patel
