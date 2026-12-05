# firmware/: talking to the real QL-12 hardware

There is no custom microcontroller firmware: the motor controllers run the stock
[moteus](https://github.com/mjbots/moteus) firmware, and the pi3hat handles CAN-FD timing and the IMU.
What lives here is the configuration and the host-side control loop for a Raspberry Pi 4.

| File | What it is |
|---|---|
| `moteus_config.cfg` | Per-servo settings (`conf set` lines) derived from `quadlab hardware`: 9:1 ratio, current, voltage and thermal limits, watchdog. |
| `pi3hat_control_loop.py` | Minimal Python loop: 4 CAN-FD buses (one per leg), position + feed-forward torque commands to all 12 servos, IMU read, e-stop input, watchdog. |
| `control_loop_pseudocode.md` | The full controller loop (estimator, MPC, swing, joint commands) as it maps from the simulation code to the hardware. |

## Bring-up order (do not skip)

1. Bench, one actuator, current-limited bench supply (30 V, 2 A limit), no battery. Use the
   `mjcanfd-usb-1x` adapter and `python -m moteus_gui.tview --target 11`.
2. `python -m moteus.moteus_tool --target 11 --calibrate` with the output unloaded (motor free to spin).
3. Load `moteus_config.cfg` for that servo id, `conf write`.
4. Verify direction, zero offset and the position limits by hand at `kp_scale = 0.1`.
5. Only then: battery, mjpower-ss, e-stop loop, all 12 servos, robot hanging on a stand with feet off the ground.

Install on the Pi (64-bit Raspberry Pi OS): `pip install moteus moteus-pi3hat` (see the
[pi3hat docs](https://github.com/mjbots/pi3hat)). `pi3hat_control_loop.py` must run as root (SPI and
real-time scheduling) and pins its busy loop to CPU 3; isolate that core with `isolcpus=3` on the kernel command line.

This code has not been run on physical hardware (the hardware has not been built yet). It uses only the
documented moteus / moteus_pi3hat Python API, and it was checked against that API, not against a robot.
