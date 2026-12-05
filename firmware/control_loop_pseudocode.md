# Hardware control loop (pseudo-code)

This is the simulation controller (`src/quadlab/controller.py`, `mpc.py`, `estimator.py`) mapped onto the
real hardware. The structure is the same; only the I/O changes.

```text
init:
    servos   <- 12x moteus over pi3hat CAN-FD, buses 1-4 = legs FL, FR, RL, RR (ids 11..43)
    imu      <- pi3hat attitude (quaternion, gyro, accel) at 1 kHz
    contact  <- foot FSR voltage via knee moteus AUX1 analog input (threshold + hysteresis)
    estop_sw <- GPIO26 (e-stop NO contact)        # hardware NC loop already cuts power
    calibrate: zero each joint with the leg hanging; check soft limits; kp_scale ramp 0 -> 1 over 3 s

loop at 500 Hz (2 ms; CAN load 34 % per leg bus, 68 % at 1 kHz):
    t0 <- now()
    if estop_sw or any servo fault or any motor temp > 100 C or v_bus < 24.0 V:
        send make_stop() to all servos; break
    q, qd, tau_meas, temp, fault <- replies of last cycle (joint side, rotor_to_output_ratio = 1/9)
    quat, gyro, acc               <- imu
    contact[4]                    <- fsr > threshold  (or the MPC schedule when an FSR is unhealthy)

    # state estimate: same Kalman filter as quadlab.estimator (IMU process model + leg odometry)
    x_hat <- KF.predict(acc, gyro, dt); KF.update(leg_kinematics(q, qd), contact)
    # yaw drifts slowly (pi3hat has no magnetometer): fine for velocity control, not for absolute heading

    every 10th cycle (50 Hz), in its own thread:
        f_ground[4x3] <- convex MPC(x_hat, command, gait schedule)     # OSQP, 10-step horizon, as in mpc.py

    for each leg:
        if stance:  tau_ff <- -J(q)^T R^T f_ground                    # joint torques from contact forces
                    kp, kd <- small (posture only)
        if swing:   p_des, v_des <- Bezier swing to Raibert foothold
                    tau_ff <- J^T (Kp (p_des - p) + Kd (v_des - v))   # Kp 1500, Kd 50: hardware-profile gains
        q_des <- IK(p_des)

    send make_position(position=q_des, velocity=qd_des, feedforward_torque=clip(tau_ff, 34.4),
                       kp_scale, kd_scale, maximum_torque=34.4, query=True) to all 12, one cycle()
    log everything; sleep until t0 + 2 ms (busy-wait on the isolated CPU 3)
```

Timing budget at 500 Hz: CAN transaction for 3 servos on each of 4 parallel buses ~0.68 ms
(3 x (112.6 us command + 112.6 us reply)), estimator < 0.1 ms, leaves > 1 ms of margin. The MPC runs at
50 Hz in a separate thread, the same rate as in the simulation.
