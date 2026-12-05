# QL-12 hardware design: actuators, electronics, power, wiring

This is the buildable version of the simulated robot: real parts you can order today, sized from the
simulation's own torque and speed logs. Every number below is recomputed by

```bash
pip install -e ".[hw]"          # schemdraw + graphviz (and `apt install graphviz` for the dot binary)
quadlab hardware --out docs/hardware --check-links
```

which re-runs the scenarios with the real motor model, writes [`docs/hardware/calculations.md`](hardware/calculations.md)
(all tables), [`bom.csv`](hardware/bom.csv) / [`bom.md`](hardware/bom.md), [`harness.csv`](hardware/harness.csv),
[`hardware.json`](hardware/hardware.json) and the four diagrams. Parts data, prices and the datasheet
source of every spec live in [`src/quadlab/hw_parts.py`](../src/quadlab/hw_parts.py). Prices are approximate, read on
**2026-12-05**.

**Design targets from the simulation** (11.44 kg, 12 joints): 33.5 Nm peak joint torque, 27.4 rad/s
joint no-load speed, 9:1 reduction with 95.5 % efficiency.

| Key number | Value |
|---|---|
| Actuator | CubeMars RO80 KV105 Lite frameless motor + 9:1 two-stage planetary + mjbots moteus r4.11 |
| Joint peak / continuous torque | 34.4 Nm / 11.2 Nm |
| Phase current for 33.5 Nm | 44.8 A (moteus r4.11: 100 A peak) |
| Joint no-load speed | 29.3 rad/s at 24.0 V (empty pack), 36.2 at 29.6 V, 41.1 at 33.6 V |
| Battery | HRB 8S 5000 mAh 100C LiPo, 148 Wh, 962 g |
| Average power (mission mix) | 90 W, giving **79 min** runtime; worst sustained (slope climb) 148 W, giving 48 min |
| Peak battery current | **29 A** (698 W at the 24 V empty-pack voltage) |
| Peak leg branch current | 22 A |
| CAN-FD | 4 buses (one per leg), 68 % load at 1 kHz, 34 % at 500 Hz |
| Mass roll-up | 11.36 kg (sim 11.44 kg, -0.7 %) |
| BOM total | **$5,521 = INR 5,13,839** (93.068 INR/USD, 2026-12-05); $1,270 of it is estimated (custom parts) |

![System block diagram](hardware/system_block.svg)

## 1. Actuators and motors

### Integrated actuator vs DIY

The vendor figures come from the CubeMars product pages (links in `hw_parts.py`). Speeds are at the 8S nominal 29.6 V.

| Option | USD per joint | Mass | Peak Nm | No-load rad/s | Result |
|---|---:|---:|---:|---:|---|
| CubeMars AK70-10 (integrated, 10:1) | 398.90 | 0.621 kg | 24.8 | 31.0 | **fails torque** (needs 33.5) |
| CubeMars AK10-9 V3 (integrated, 9:1) | 698.90 | 0.940 kg | 53.0 | 20.7 | **fails speed** at 8S, heavy, 2x cost |
| **DIY: RO80 KV105 Lite + 9:1 + moteus** | **353.77** | **0.634 kg** | **34.4** | **36.2** | **meets both, lightest passing option** |
| DIY: RO80 KV105 Standard (Hall) | 363.77 | 0.721 kg | 34.4 | 36.2 | passes, 87 g heavier, 63 % more rotor inertia |
| DIY: RI80 KV75 inrunner | 381.77 | 0.780 kg | 35.2 | 21.2 | fails speed |
| DIY: RI100 KV105 inrunner | 397.77 | 0.869 kg | 42.5 | 31.3 | passes, 235 g heavier per joint (2.8 kg per robot) |

The DIY cost includes the motor, the moteus at its 10+ price, two output bearings, an NTC, and estimates for
the gear set ($45) and the housing ($40). Back-drive torque from cogging is 0.0236 Nm x 9 / 0.9545 = 0.22 Nm at
the joint (AK70-10: 0.48 Nm measured by CubeMars), so the leg stays transparent enough for proprioceptive
impact sensing.

### Motor calculations (CubeMars RO80 KV105 Lite datasheet values)

The datasheet gives Kt = 0.087 Nm/A, Km = 0.25 Nm/√W, R(line-line) = 0.120 Ω, 4.0 Nm / 50 A peak,
1.3 Nm / 15 A rated, 5040 rpm no-load at 48 V, rotor inertia 1600 g·cm², 265 g, 21 pole pairs.

* **Kv and Kt.** ke = 48 V / (5040 rpm x 2π/60) = 0.0909 V·s/rad = 60/(2π·105), so the vendor
  no-load point and Kv agree. The vendor Kt (0.087) is 4 % below the ideal value; the measured value is used.
* **Phase current for the simulated peak.** τ_motor = 33.5 / (9 x 0.9545) = 3.90 Nm, so I = 3.90 / 0.087 = **44.8 A**,
  inside both the motor's 50 A peak and the moteus r4.11's 100 A peak.
* **Copper loss.** P = (τ_m / Km)² = (3.90 / 0.25)² = **243 W** at the simulated peak. That is a sub-second transient;
  at the rated 1.3 Nm it is 27 W.
* **Thermal over the gait duty cycle.** The hottest joint in every scenario is the knee. Its RMS motor torque
  is 0.67x rated when trotting and 0.80x rated on the slope climb. RMS phase current is 10.1 A and 12.0 A,
  against the moteus's 12 A uncooled and 32 A cooled ratings. Using an *assumed* thermal resistance from
  the rating (75 K rise at the rated 27 W, so 2.8 K/W), the steady winding temperature is 64 °C (trot) and
  78 °C (slope) at 30 °C ambient, well under the 120 °C design limit. **Fit an aluminium heat spreader on the
  knee moteus boards**: the slope case sits exactly at the 12 A uncooled limit.
* **Reflected inertia.** J·N² = 1.6e-4 x 81 = **0.0130 kg·m²** per joint, 2.7x the 0.0049 kg·m² the original
  sim assumed. With the original swing gains (Kp 700, Kd 18), the sim robot falls once the rotor inertia
  exceeds about 1.2e-4 kg·m². With the retuned hardware gains **Kp 1500 N/m, Kd 50 N·s/m**, every scenario
  passes (section 3). This is the one place where the hardware forced a controller change.
* **Unpowered back-driving.** If someone pushes an unpowered leg, back-EMF reaches the moteus's 44 V absolute
  maximum at 53.8 rad/s at the joint, 2x the fastest simulated joint speed.

### Actuator mechanical design (gear and bearing numbers)

```
   output flange (to the thigh/calf) ─┐
          2x SKF 61810-2RS1, back-to-back, 16 mm apart ──┐
   stage-2 carrier = output  ◄── 3 planets (15 T) ◄── stage-2 sun (30 T) = stage-1 carrier
                                                        ◄── 3 planets (15 T) ◄── stage-1 sun (30 T) on the rotor hub
   fixed ring gears 60 T (one per stage), pressed into the housing
   RO80 Lite rotor (outrunner, Ø88.6 x 17.7 mm) ─ diametric magnet on the rotor axis ─ moteus r4.11 on the back cover
```

* **Gears.** Two identical 3:1 stages: sun 30 / planet 15 / ring 60 teeth, module 1.0, 20° pressure angle.
  Ring pitch diameter is 60 mm, so it fits inside the motor's 88.6 mm envelope. The assembly condition
  holds: (30 + 60)/3 is an integer, and 60 = 30 + 2x15. Efficiency is 0.977 per stage, 0.9545 overall,
  which equals the simulator's value.
* **Stress at 33.5 Nm** (sun-planet mesh, 3 planets, 1.2 load-share factor, Barth velocity factor, Lewis Y for 15 teeth):

  | Stage | Face width | Sun torque | Tangential force per mesh | Bending | Hertz contact |
  |---|---|---|---|---|---|
  | 1 (input) | 6 mm | 3.90 Nm | 104 N | 114 MPa | 861 MPa |
  | 2 (output) | 8 mm | 11.4 Nm | 305 N | 171 MPa | 1055 MPa |

  Stage 2 needs case-hardened gear steel (for example carburised 16MnCr5 / 20MnCr5). Typical allowables for
  that class are well above these numbers. Stage 1 could be through-hardened 42CrMo4. Treat these as
  first-pass hand calculations (Lewis/Hertz), not an ISO 6336 rating.
* **Output bearings.** Two thin-section SKF 61810-2RS1 (50 x 65 x 7 mm, C = 5.4 kN, C0 = 4.15 kN; the current
  SKF page is used because it is lower than older catalogue values). A 150 N foot force on a 0.2 m lever
  gives a 30 Nm tilting moment, which the 16 mm bearing spacing turns into 1950 N per bearing: static safety
  2.13, L10 = 21 Mrev = 11,800 h at 30 rpm.
* **Encoder.** The moteus r4.11 has an on-board magnetic encoder centred under a diametric magnet on the rotor axis.
  It commutates the motor and gives output position through the 9:1 ratio
  (`motor_position.rotor_to_output_ratio = 1/9`). Because one rotor turn equals 1/9 of an output turn, output
  position is ambiguous at power-up. **Home each joint at boot** against a hard stop or in a known folded pose.
  Optionally, add an absolute output-side magnetic encoder on the moteus AUX port.
* **Temperature.** The Lite motor has no sensor, so a 10 kΩ NTC (Adafruit 372) is epoxied to the stator and wired
  to the moteus thermistor input (`servo.enable_motor_temperature 1`, `servo.motor_thermistor_ohm 10000`,
  fault at 110 °C, see [`firmware/moteus_config.cfg`](../firmware/moteus_config.cfg)).

## 2. Electronics architecture

| Function | Part | Why |
|---|---|---|
| Main computer | Raspberry Pi 4B 4 GB | runs the existing Python MPC/estimator; the pi3hat supports Pi 4B/3B+ (**not Pi 5**) |
| CAN-FD + IMU | mjbots pi3hat r4.5 | 5 CAN-FD ports, 1 kHz IMU/AHRS, powers the Pi (5 V 2.5 A) from the 8-54 V bus |
| Motor drivers | 12x mjbots moteus r4.11 | 10-44 V, 100 A peak, CAN-FD 5 Mbps, FOC, on-board encoder, 14.2 g |
| Foot contact | 4x FlexiForce A201 100 lb (445 N) | read by the knee moteus AUX1 analog input (Pico-SPOX 6 header must be populated); the 0.3-10 N hobby FSRs are far too low |
| E-stop | 22 mm latching mushroom, 1NO + 1NC | NC contact in the mjpower-ss switch loop (hardware cut), NO contact to a Pi GPIO (software stop) |
| Bench | mjcanfd-usb-1x | calibration and configuration of single controllers |

**No extra microcontroller is needed.** The pi3hat does the CAN-FD timing and the IMU on its own MCU.
The moteus controllers digitise the foot sensors and thermistors.

**CAN-FD bus load** (ISO 11898-1 frame layout, worst-case bit stuffing, 1 Mbps arbitration / 5 Mbps data, 29-bit IDs):
a 24-byte frame takes 112.6 µs. One command plus one reply per servo per cycle:

| Topology | 500 Hz | 1 kHz |
|---|---:|---:|
| 1 bus, 12 servos | 135 % | 270 % |
| 2 buses, 6 servos each | 68 % | 135 % |
| **4 buses, 3 servos each (chosen)** | **34 %** | **68 %** |

So one bus per leg is required for 1 kHz. Run at 500 Hz for margin; the MPC runs at 50 Hz either way.
Termination: the pi3hat has a permanent 120 Ω terminator on each port, and a JST PH-3 120 Ω terminator
goes on the far (knee) end of each leg bus.

![CAN-FD topology](hardware/can_topology.svg)

## 3. Closed-loop check with the real hardware

`quadlab.hw_sim.hardware_profile()` swaps the simulator's actuator for the chosen one: rotor inertia 1.6e-4 kg·m²,
vendor Kt, the 4.0 Nm peak (34.4 Nm at the joint), and the torque-speed line at the **24 V empty-pack**
voltage (29.3 rad/s no-load, the worst case). It also uses the retuned swing gains.
**All 11 scenarios run without a fall**: stand, walk, trot (7.9 m), pace, turn, push recovery, estimator,
rough terrain, slope, navigation and the gait tour. The slope climb is the hardest case: peak 34.0 Nm and 29.1 rad/s,
both right at the hardware limit, and 3.05 m covered versus 4.1 m with the idealised actuator.
Full table: `calculations.md` section 3.

## 4. Power system

### Battery: 8S LiPo

| Pack | V empty / nom / full | Joint no-load speed when empty | Headroom to 44 V | Verdict |
|---|---|---:|---:|---|
| 6S | 18.0 / 22.2 / 25.2 | 22.0 rad/s | 18.8 V | too slow (needs 27.4) |
| **8S** | **24.0 / 29.6 / 33.6** | **29.3 rad/s** | **10.4 V** | **fast enough even when empty; moteus wants max_voltage ≥ 5 V above supply** |
| 10S | 30.0 / 37.0 / 42.0 | 36.7 rad/s | 2.0 V | no regen headroom |
| 12S | 36.0 / 44.4 / 50.4 | 44.0 rad/s | -6.4 V | exceeds the moteus 44 V limit |

**LiPo vs Li-ion.** An 18650/21700 Li-ion pack stores about 1.3-1.5x more energy per kg (this LiPo: 154 Wh/kg), but the 29 A peak
(about 6C on 5 Ah) and the impact loads favour a high-C LiPo. The chosen HRB 8S 5000 mAh 100C pack runs at
under 6C peak and 0.6C average. Li-ion is the upgrade path once runtime matters more than peak current.
Note that 148 Wh is above the 100 Wh airline carry-on limit, so flying with it needs airline approval.

### Power budget (from the hardware-profile simulation logs)

The model: electrical power = mechanical power / (gear efficiency x inverter efficiency 0.97), plus copper loss,
plus 1 W idle per moteus, plus 8 W for the Pi and pi3hat, plus 4 W aux. Negative power is regeneration.

| Scenario | Avg W | Peak W | Peak A at 24 V | Runtime |
|---|---:|---:|---:|---:|
| stand | 42 | 99 | 4.1 | 169 min |
| walk | 70 | 216 | 9.0 | 101 min |
| trot | 117 | 530 | 22.1 | 61 min |
| turn | 87 | 255 | 10.6 | 82 min |
| slope | 148 | 698 | 29.1 | 48 min |
| **mission mix** (50 % trot, 20 % walk, 20 % stand, 10 % turn) | **90** | | | **79 min** |

Runtime uses 148 Wh x 0.8 usable. Real robots usually draw more than the simulation (foot impacts, friction,
cable losses); **plan on 40-55 min** (1.5x the simulated power).

### Distribution, wires, connectors, fuse

![Power distribution](hardware/power_distribution.svg)

Wire sizing uses PowerStream "chassis wiring" ampacity with 1.25x the continuous current, a 2 % voltage drop
at peak current on a 24 V bus, round trip:

| Segment | Length | Cont. / peak A | Minimum | **Used** | Drop at peak |
|---|---:|---:|---|---|---:|
| battery → fuse → XT90-S → mjpower-ss | 0.35 m | 6.2 / 29.1 | 18 AWG | **10 AWG** (must exceed the 40 A fuse) | 0.28 % |
| mjpower-ss → abduction moteus (per leg) | 0.35 m | 2.7 / 22.4 | 18 AWG | **14 AWG** (XT30 standard) | 0.54 % |
| abduction → hip moteus | 0.15 m | 2.5 / 22.3 | 22 AWG | **14 AWG** | 0.23 % |
| hip → knee moteus | 0.25 m | 1.5 / 13.6 | 22 AWG | **14 AWG** | 0.24 % |
| motor phase leads | 0.08 m | 12.0 / 46.0 | 18 AWG | **16 AWG** | <0.5 % |

* **Connectors.** Each leg branch uses XT30 (15/30 A Amass rating; 22 A peak). The battery uses an XT90H-M
  plug mating an **XT90S-F anti-spark** connector (45/90 A, built-in pre-charge resistor). mjbots documents
  daisy-chaining power through up to 3 moteus, which is exactly one leg.
* **Fuse.** Littelfuse 0999040.ZXN MAXI 40 A slow-blow, **rated 58 V**, interrupting 1000 A. It sits in an
  OptiFuse LPX-01 holder (125 V DC). Common MAXI holders and MIDI fuses are rated 32 V, below the 33.6 V full
  charge, so those were rejected. The fuse runs at 15 % of rating continuously and rides through the 29 A peaks.
  It protects the 10 AWG main (55 A table ampacity) and sits below the mjpower-ss 45 A continuous rating.
* **Main switch and pre-charge: mjbots mjpower-ss** (10-54 V, 45 A continuous / 80 A peak, pre-charges up to
  4000 µF, 6x XT30 outputs). The 12 moteus present about 4000 µF. With an assumed 10 Ω pre-charge path,
  τ = 40 ms, 99 % charge in 184 ms, 3.4 A inrush. Hot-plugging the same capacitance through about 30 mΩ
  would pull about 1100 A. The mjbots power_dist board was rejected for the e-stop role because its switch
  can be overridden over CAN.
* **Regeneration.** The simulated peak is 166 W, and the largest single pulse is 1.8 J. If the battery
  were disconnected, the controllers' 4000 µF alone would rise from 33.6 V to 44.8 V, past the moteus 44 V
  limit. So **the battery is the regen sink and must stay connected**, and there is no brake resistor.
  For margin: keep the state of charge below about 90 % when doing hard stops, set `servo.max_voltage 38.6`
  (5 V above full charge), use flux braking (`servo.flux_brake_margin_voltage 3`, so it starts at 35.6 V and
  dumps energy in the windings), and cap `servo.max_regen_power_W 100` per joint.
* **DC-DC.** Pololu D36V50F5 (5 V, 5.5 A, 5.5-50 V input) and D36V50F12 (12 V, 4.5 A, 13.3-50 V input), both covering the 8S range, power
  accessories (fans, LEDs, a camera). The Pi is powered by the pi3hat, not by these.
* **Grounding.** Star ground at the mjpower-ss output negative. Every power return runs back along its own
  XT30 pair. The CAN cable ground is a signal reference, never a power return. Logic (Pi, pi3hat) shares
  the battery negative through the pi3hat input. There is no chassis-ground bond, and the carbon frame is
  insulated from all conductors.

### Power entry schematic

![Power entry schematic](hardware/power_entry_schematic.svg)

### Wiring harness

The full table, with from, to, signal, AWG, connector, length and quantity, is in
[`docs/hardware/harness.csv`](hardware/harness.csv). Summary: W1-W3 form the 10 AWG power entry; W4-W6 are
the 14 AWG leg branches and daisy chains (12 cables); W7-W8 are 18 AWG logic and aux; W9-W11 are CAN-FD
JST PH-3 (12 cables + 4 terminators); W12-W13 are the e-stop loop and its GPIO; W14 is the foot FSRs;
W15 is the NTCs; W16 is the motor phases.

## 5. Safety

### LiPo handling (non-negotiable)

* Charge only with a balance charger (ToolkitRC M8P, LiPo 8S mode, ≤ 1C = 5 A), on a non-flammable surface,
  **inside a LiPo bag or metal box, never unattended**.
* Never discharge below 3.0 V per cell (24.0 V for the pack). The control loop stops at 26.4 V (3.3 V per cell under load).
* Store at 3.8 V per cell (30.4 V) using the charger's storage mode. Never leave a pack full for days.
* Retire a pack that is swollen, punctured, crashed hard or warm at rest. Move it somewhere fire-safe, discharge it
  as your local battery recycler instructs, and recycle it. Do not bin it.
* Transport in a LiPo bag. 148 Wh needs airline approval (100-160 Wh class), and spares must be in carry-on.

### E-stop

* **The mjpower-ss onboard slide switch is wired in parallel with the external switch loop. It must stay
  OFF**, otherwise the e-stop is bypassed. Tape it, or remove the actuator.
* The NC contact of the latching mushroom is the only thing closing the SWP-SWG loop. Pressing it, or a broken
  wire, opens the loop and turns the output MOSFETs off. It fails safe.
* The NO contact goes to Pi GPIO 26, so the software also stops commanding (make_stop) and logs the event.
  The moteus watchdog (`servo.default_timeout_s 0.05`) stops each joint within 50 ms if the Pi crashes.
* Never use any software "force on" or override of the power switch. Never bypass the e-stop for testing.
* **This is not a certified safety function.** The mjpower-ss is a MOSFET switch, and a shorted MOSFET would
  leave power on. The XT90-S battery disconnect is the last resort. Pull it if the robot does not stop.
  Treat the robot like a power tool: test inside a fence or on a gantry, with the e-stop in hand.

### First power-up procedure

1. Every joint calibrated individually on a current-limited bench supply (see [`firmware/README.md`](../firmware/README.md)).
2. Robot on a stand, feet off the ground. Battery at storage voltage. Check the e-stop loop with a meter.
3. Plug in the battery (anti-spark XT90-S), check that the e-stop is released, release the onboard switch (OFF), confirm
   pre-charge, then run `pi3hat_control_loop.py --stand` at 20 Nm maximum torque.
4. Press the e-stop: all 12 joints must go limp. Repeat with the Pi killed (watchdog test).
5. Only then the ground, at reduced kp_scale, with someone holding the e-stop.

## 6. Bill of materials

Full list: [`docs/hardware/bom.md`](hardware/bom.md) and [`bom.csv`](hardware/bom.csv). The total is
**$5,521 = INR 5,13,839** (93.068061 INR/USD from open.er-api.com on 2026-12-05). Prices are approximate
list prices, before tax and shipping. **$1,270 is estimated**: the planetary gear sets, housings, frame,
links, fuse and holder, and consumables. The actuators are $4,245 (77 %).

Every vendor link is checked by `quadlab hardware --check-links`. Only 404/410/DNS failures count as broken;
littelfuse.com refuses scripted requests (403) and was verified manually.

## 7. Assumptions and uncertainties

* **Thermal model.** The thermal resistance is inferred from the vendor rating (75 K at rated current). The 600 s
  time constant is assumed. Measure both on the first actuator.
* **Gear and housing costs and masses** (0.14 kg, 0.10 kg, $45, $40 per joint) are engineering estimates.
  So are the frame and links (1.3 kg, 1.0 kg).
* **Inverter efficiency** (0.97) and driver idle power (1 W) are not published by mjbots and are assumed.
* **Controller retune.** The real reflected inertia (2.7x the original sim) needed Kp 1500 / Kd 50 swing gains.
  This was validated in simulation only.
* **Bearing ratings.** SKF's current page gives C = 5.4 kN, while an older catalogue gives 6.76 kN. The lower value is used.
* **IMU yaw drift.** The pi3hat AHRS has no magnetometer, so heading drifts. Velocity control is unaffected.
* **Foot sensing.** FlexiForce sensors drift and creep. The MPC contact schedule stays primary, and the FSRs confirm it.
* **The firmware example is untested on hardware.** It was written against the documented moteus / moteus_pi3hat API.
