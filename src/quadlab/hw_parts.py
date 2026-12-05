"""Datasheet values of the real, purchasable parts used by the hardware design.

Every number here is copied from the vendor page or datasheet in ``source`` (checked on
:data:`ACCESSED`). Nothing is invented: when a value is not published it is either left out
or marked as an *assumption* in :mod:`quadlab.hardware`, never stored here as a spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACCESSED = "2026-12-05"
USD_INR = 93.068061  # open.er-api.com, USD base, updated 2026-12-05 00:02 UTC
USD_EUR = 0.923803  # same source; used to convert EUR list prices to USD
FX_SOURCE = "https://open.er-api.com/v6/latest/USD"


@dataclass(frozen=True)
class MotorSpec:
    """BLDC motor (motor-side values, before any reduction)."""

    name: str
    source: str
    price_usd: float
    kv: float  # rpm/V (vendor)
    kt: float  # N*m/A (vendor)
    km: float  # N*m/sqrt(W) (vendor motor constant)
    r_ll: float  # phase-to-phase resistance [ohm]
    l_ll: float  # phase-to-phase inductance [H]
    tau_peak: float  # [N*m]
    i_peak: float  # [A]
    tau_rated: float  # continuous [N*m]
    i_rated: float  # continuous [A]
    no_load_rpm: float  # at v_spec
    v_spec: float  # voltage of the no-load figure [V]
    rotor_inertia: float  # [kg*m^2]
    mass: float  # [kg]
    pole_pairs: int
    dims: str
    cogging: float = 0.0  # [N*m]
    notes: str = ""


@dataclass(frozen=True)
class IntegratedActuator:
    """Off-the-shelf actuator (motor + gearbox + driver in one housing), output-side values."""

    name: str
    source: str
    price_usd: float
    ratio: float
    tau_peak: float
    tau_rated: float
    no_load_rpm_out: float
    v_spec: float
    mass: float
    rotor_inertia: float  # motor side [kg*m^2]
    backdrive: float | None  # N*m to back-drive the output (vendor), None if unpublished
    backlash_deg: float | None
    notes: str = ""


@dataclass(frozen=True)
class DriverSpec:
    name: str
    source: str
    price_usd: float
    price_usd_qty10: float
    v_min: float
    v_max: float
    i_peak: float
    i_cont: float  # without thermal management
    i_cont_cooled: float
    p_peak: float
    mass: float
    can: str
    connectors: str


@dataclass(frozen=True)
class BatterySpec:
    name: str
    source: str
    price_usd: float
    cells: int
    capacity_ah: float
    c_rate: float
    energy_wh: float
    mass: float
    dims: str
    charge_c_max: float
    connector: str


@dataclass(frozen=True)
class BearingSpec:
    name: str
    source: str
    price_eur: float
    d: float  # bore [mm]
    D: float  # outside [mm]
    B: float  # width [mm]
    C: float  # basic dynamic load rating [N]
    C0: float  # basic static load rating [N]
    mass: float  # [kg]
    limiting_rpm: float


# ----------------------------------------------------------------------------- motors
RO80_LITE = MotorSpec(
    name="CubeMars RO80 KV105 Lite (frameless outrunner)",
    source="https://www.cubemars.com/product/ro80-kv105-lite-without-hall-frameless-torque-motor.html",
    price_usd=104.90,
    kv=105.0,
    kt=0.087,
    km=0.25,
    r_ll=0.120,
    l_ll=103e-6,
    tau_peak=4.0,
    i_peak=50.0,
    tau_rated=1.3,
    i_rated=15.0,
    no_load_rpm=5040.0,
    v_spec=48.0,
    rotor_inertia=1600e-7,  # 1600 g*cm^2 (Lite version column)
    mass=0.265,
    pole_pairs=21,
    dims="Ø88.6 × 17.7 mm",
    cogging=0.0236,
    notes="Lite = no Hall/temperature sensors; insulation class F; delta winding",
)

RO80_STD = MotorSpec(
    name="CubeMars RO80 KV105 Standard (with Hall)",
    source="https://www.cubemars.com/product/ro80-kv105-standard-with-hall-frameless-torque-motor.html",
    price_usd=114.90,
    kv=105.0,
    kt=0.087,
    km=0.25,
    r_ll=0.120,
    l_ll=103e-6,
    tau_peak=4.0,
    i_peak=50.0,
    tau_rated=1.3,
    i_rated=15.0,
    no_load_rpm=5040.0,
    v_spec=48.0,
    rotor_inertia=2612e-7,
    mass=0.352,
    pole_pairs=21,
    dims="Ø92.6 × 26.4 mm",
    cogging=0.0236,
)

RI80_KV75 = MotorSpec(
    name="CubeMars RI80 V2.0 KV75 (frameless inrunner)",
    source="https://www.cubemars.com/product/ri80-v2-0-kv75-frameless-inrunner-torque-motor.html",
    price_usd=132.90,
    kv=75.0,
    kt=0.155,
    km=0.2698,
    r_ll=0.330,
    l_ll=0.0,
    tau_peak=4.1,
    i_peak=27.6,
    tau_rated=1.45,
    i_rated=9.4,
    no_load_rpm=2960.0,
    v_spec=48.0,
    rotor_inertia=212.49e-7,
    mass=0.411,
    pole_pairs=0,
    dims="Ø85 × 27 mm",
)

RI100_KV105 = MotorSpec(
    name="CubeMars RI100 KV105 (frameless inrunner)",
    source="https://www.cubemars.com/product/ri100-kv105-frameless-inrunner-torque-motor.html",
    price_usd=148.90,
    kv=105.0,
    kt=0.129,
    km=0.3634,
    r_ll=0.126,
    l_ll=0.0,
    tau_peak=4.95,
    i_peak=38.6,
    tau_rated=1.76,
    i_rated=13.6,
    no_load_rpm=4368.0,
    v_spec=48.0,
    rotor_inertia=215.5e-7,
    mass=0.500,
    pole_pairs=0,
    dims="Ø100 mm class",
)

# Hobby motors without published Kt/Km/inertia: kept for the mass/price comparison only.
HOBBY_MOTORS = [
    {
        "name": "T-Motor Antigravity MN8014 KV100 (8014 drone outrunner)",
        "source": "https://store.tmotor.com/product/mn8014-motor-antigravity-type.html",
        "mass": 0.392,
        "kv": 100.0,
        "r_ll": 0.065,
        "i_max": 52.0,
        "note": "52 A for 180 s; drone motor, no published Kt, Km or rotor inertia",
    },
    {
        "name": "Flipsky 6374 190KV (e-skate outrunner)",
        "source": "https://flipsky.net/products/flipsky-bldc-belt-motor-battle-hardened-6374-140kv-170kv-190kv-3500w-for-electric-skateboard",
        "mass": 0.98,
        "kv": 190.0,
        "r_ll": 0.05,
        "i_max": 85.0,
        "note": "8 N*m max, 980 g: too heavy for 12 joints of an 11 kg robot",
    },
]

# ----------------------------------------------------------------------------- integrated
AK70_10 = IntegratedActuator(
    name="CubeMars AK70-10 KV100",
    source="https://www.cubemars.com/product/ak70-10-kv100-robotic-actuator.html",
    price_usd=398.90,
    ratio=10.0,
    tau_peak=24.8,
    tau_rated=8.3,
    no_load_rpm_out=480.0,
    v_spec=48.0,
    mass=0.621,
    rotor_inertia=753.4788e-7,
    backdrive=0.48,
    backlash_deg=0.2,
    notes="integrated driver, CAN, 14-bit motor-side encoder",
)

AK10_9_V3 = IntegratedActuator(
    name="CubeMars AK10-9 V3.0 KV60",
    source="https://www.cubemars.com/product/ak10-9-v3-0-kv60-robotic-actuator.html",
    price_usd=698.90,
    ratio=9.0,
    tau_peak=53.0,
    tau_rated=18.0,
    no_load_rpm_out=320.0,
    v_spec=48.0,
    mass=0.940,
    rotor_inertia=1002e-7,
    backdrive=None,
    backlash_deg=None,
    notes="integrated driver, dual (input + output) encoders",
)

# ----------------------------------------------------------------------------- electronics
MOTEUS_R411 = DriverSpec(
    name="mjbots moteus r4.11",
    source="https://mjbots.com/products/moteus-r4-11",
    price_usd=94.00,
    price_usd_qty10=86.00,
    v_min=10.0,
    v_max=44.0,
    i_peak=100.0,
    i_cont=12.0,
    i_cont_cooled=32.0,
    p_peak=900.0,
    mass=0.0142,
    can="5 Mbps CAN-FD",
    connectors="2x XT30PW-M (power daisy chain), 2x JST PH-3 (CAN daisy chain)",
)

PI3HAT: dict[str, Any] = {
    "name": "mjbots pi3hat r4.5",
    "source": "https://mjbots.com/products/mjbots-pi3hat-r4-5",
    "price_usd": 149.00,
    "v_in": (8.0, 54.0),
    "can_buses": 5,
    "can_rate": 5e6,
    "imu_rate": 1000.0,
    "pi_5v_current": 2.5,
    "notes": "Raspberry Pi 4B or 3B+ only (NOT Pi 5); each CAN port has a permanent 120 ohm terminator; "
    "attitude reference only (no magnetometer, yaw drifts)",
}

MJPOWER_SS: dict[str, Any] = {
    "name": "mjbots mjpower-ss",
    "source": "https://mjbots.com/products/mjpower-ss",
    "price_usd": 84.00,
    "v_in": (10.0, 54.0),
    "i_cont": 45.0,
    "i_peak": 80.0,
    "c_max": 4000e-6,
    "outputs": "6x XT30-F",
    "input": "XT90-M",
    "mass": 0.034,
    "notes": "pre-charge + solid-state switch; onboard slide switch is in PARALLEL with the external "
    "switch connector (JST PH-4, pins 3 SWG / 4 SWP)",
}

HRB_8S = BatterySpec(
    name="HRB 8S 5000 mAh 100C LiPo",
    source="https://hrb-power.com/products/hrb-8s-5000mah-100c-lipo-battery",
    price_usd=96.99,
    cells=8,
    capacity_ah=5.0,
    c_rate=100.0,
    energy_wh=148.0,
    mass=0.962,
    dims="155 × 48 × 59 mm",
    charge_c_max=1.0,
    connector="8 mm bullet (XT90 option offered)",
)

SKF_61810 = BearingSpec(
    name="SKF 61810-2RS1 thin-section deep groove ball bearing",
    source="https://www.skf.com/group/products/rolling-bearings/ball-bearings/deep-groove-ball-bearings/productid-61810-2RS1",
    price_eur=34.12,
    d=50.0,
    D=65.0,
    B=7.0,
    C=5400.0,
    C0=4150.0,
    mass=0.0472,
    limiting_rpm=6000.0,
)

FUSE_40A: dict[str, Any] = {
    "name": "Littelfuse 0999040.ZXN MAXI 58 V 40 A Slo-Blo",
    "source": "https://www.littelfuse.com/products/fuses-overcurrent-protection/fuses/automotive-fuses/blade-fuses-shunt/maxi/999/0999040-zxn",
    "rating_a": 40.0,
    "v_max": 58.0,
    "i2t": 8500.0,
    "interrupt": "1000 A @ 58 V DC",
    "cold_resistance": 1.4e-3,
}

FUSE_HOLDER: dict[str, Any] = {
    "name": "OptiFuse LPX-01 MAXI in-line holder (125 V DC, 8 AWG leads, up to 50 A)",
    "source": "https://www.optifuse.com/fuse-holders-blocks-and-accessories/automotive-blade-fuses-4/in-line-fuse-holder-5/35/",
}

# Amass connector ratings as listed by mjbots (genuine Amass parts)
CONNECTORS: dict[str, Any] = {
    "XT30": {"cont": 15.0, "peak": 30.0, "source": "https://mjbots.com/products/xt30u-m"},
    "XT90-S": {"cont": 45.0, "peak": 90.0, "source": "https://mjbots.com/products/xt90s-f", "anti_spark": True},
    "XT90H": {"cont": 45.0, "peak": 90.0, "source": "https://mjbots.com/products/xt90h-m"},
}

# PowerStream AWG table ("Maximum amps for chassis wiring", ohms per km), copper
AWG_TABLE: dict[int, dict[str, float]] = {
    10: {"amps": 55.0, "ohm_per_km": 3.276392, "mm2": 5.26},
    12: {"amps": 41.0, "ohm_per_km": 5.20864, "mm2": 3.31},
    14: {"amps": 32.0, "ohm_per_km": 8.282, "mm2": 2.08},
    16: {"amps": 22.0, "ohm_per_km": 13.17248, "mm2": 1.31},
    18: {"amps": 16.0, "ohm_per_km": 20.9428, "mm2": 0.823},
    20: {"amps": 11.0, "ohm_per_km": 33.292, "mm2": 0.519},
    22: {"amps": 7.0, "ohm_per_km": 52.9392, "mm2": 0.327},
    24: {"amps": 3.5, "ohm_per_km": 84.1976, "mm2": 0.205},
    26: {"amps": 2.2, "ohm_per_km": 133.8568, "mm2": 0.128},
}
AWG_SOURCE = "https://www.powerstream.com/Wire_Size.htm"


@dataclass
class BomItem:
    group: str
    part: str
    qty: float
    unit_usd: float
    vendor: str
    url: str
    note: str = ""
    estimate: bool = False  # True = no list price on a vendor page; engineering estimate
    tags: list[str] = field(default_factory=list)

    @property
    def total_usd(self) -> float:
        return self.qty * self.unit_usd


def eur(v: float) -> float:
    return round(v / USD_EUR, 2)


def bom_items() -> list[BomItem]:
    """The bill of materials for one QL-12 robot (prices approximate, as of :data:`ACCESSED`)."""
    i = BomItem
    return [
        # actuators (x12)
        i("Actuators", RO80_LITE.name, 12, RO80_LITE.price_usd, "CubeMars", RO80_LITE.source),
        i(
            "Actuators",
            "mjbots moteus r4.11 controller (10+ price)",
            12,
            MOTEUS_R411.price_usd_qty10,
            "mjbots",
            MOTEUS_R411.source,
            "includes XT30 mates, PH-3 housings, encoder magnet",
        ),
        i(
            "Actuators",
            SKF_61810.name,
            24,
            eur(SKF_61810.price_eur),
            "Eurobearing",
            "https://www.eurobearing.de/en/shop/skf-61810-2rs1-kugellager-50x65x7-37917",
            f"EUR {SKF_61810.price_eur} each; 2 per actuator",
        ),
        i(
            "Actuators",
            "10K 3950 NTC epoxy thermistor (motor winding temperature)",
            12,
            4.00,
            "Adafruit",
            "https://www.adafruit.com/product/372",
            "Lite motor has no built-in sensor",
        ),
        i(
            "Actuators",
            "Two-stage 3:1 x 3:1 planetary set, steel, m = 1.0 (sun 30 / planet 15 / ring 60)",
            12,
            45.00,
            "fabricated",
            "",
            "hobbed/wire-EDM job-shop estimate",
            estimate=True,
        ),
        i(
            "Actuators",
            "Actuator housing + carrier, 6061-T6 CNC",
            12,
            40.00,
            "fabricated",
            "",
            "job-shop estimate",
            estimate=True,
        ),
        # compute + sensing
        i(
            "Compute & sensing",
            "Raspberry Pi 4 Model B 4 GB",
            1,
            120.00,
            "Adafruit",
            "https://www.adafruit.com/product/4296",
            "pi3hat is not compatible with Pi 5",
        ),
        i(
            "Compute & sensing",
            "mjbots pi3hat r4.5 (5x CAN-FD + 1 kHz IMU/AHRS + 5 V for the Pi)",
            1,
            PI3HAT["price_usd"],
            "mjbots",
            PI3HAT["source"],
        ),
        i(
            "Compute & sensing",
            "FlexiForce A201 100 lb force sensor (foot contact)",
            4,
            22.95,
            "SparkFun",
            "https://www.sparkfun.com/flexiforce-pressure-sensor-100lbs.html",
        ),
        i(
            "Compute & sensing",
            "mjcanfd-usb-1x (bench CAN-FD adapter for setup/calibration)",
            1,
            39.00,
            "mjbots",
            "https://mjbots.com/products/mjcanfd-usb-1x",
        ),
        # CAN wiring
        i(
            "CAN-FD wiring",
            "JST PH-3 twisted CAN cable, 30 cm",
            12,
            4.00,
            "mjbots",
            "https://mjbots.com/products/jst-ph3-cable",
        ),
        i(
            "CAN-FD wiring",
            "JST PH-3 CAN-FD split terminator (far end of each leg bus)",
            4,
            5.00,
            "mjbots",
            "https://mjbots.com/products/jst-ph3-can-fd-terminator",
        ),
        # power
        i(
            "Power",
            HRB_8S.name,
            2,
            HRB_8S.price_usd,
            "HRB",
            HRB_8S.source,
            "one in the robot, one charging; order the XT90 plug option",
        ),
        i(
            "Power",
            MJPOWER_SS["name"] + " (pre-charge + switch + 6x XT30 outputs)",
            1,
            MJPOWER_SS["price_usd"],
            "mjbots",
            MJPOWER_SS["source"],
            "includes 6 XT30U-M and 1 XT90S-F",
        ),
        i(
            "Power",
            FUSE_40A["name"],
            2,
            4.00,
            "Littelfuse (distributor)",
            FUSE_40A["source"],
            "1 fitted + 1 spare",
            estimate=True,
        ),
        i(
            "Power",
            FUSE_HOLDER["name"],
            1,
            12.00,
            "OptiFuse",
            FUSE_HOLDER["source"],
            "no list price on page",
            estimate=True,
        ),
        i(
            "Power",
            "Emergency stop, 22 mm latching mushroom, 1NO + 1NC",
            1,
            8.40,
            "Harfington",
            "https://www.harfington.com/products/p-1014520",
            "NC -> mjpower-ss switch loop, NO -> Pi GPIO",
        ),
        i(
            "Power",
            "Pololu D36V50F5 5 V 5.5 A step-down (aux 5 V rail)",
            1,
            44.95,
            "Pololu",
            "https://www.pololu.com/product/4091",
        ),
        i(
            "Power",
            "Pololu D36V50F12 12 V 4.5 A step-down (aux 12 V rail)",
            1,
            44.95,
            "Pololu",
            "https://www.pololu.com/product/4095",
        ),
        i("Power", "Amass XT90H-M (battery-side plug, one per pack)", 2, 2.50, "mjbots", CONNECTORS["XT90H"]["source"]),
        i(
            "Power",
            "Amass XT90S-F anti-spark (robot-side battery disconnect; the 2nd comes with mjpower-ss)",
            1,
            4.00,
            "mjbots",
            CONNECTORS["XT90-S"]["source"],
        ),
        i("Power", "Amass XT30U-F (spare/branch cables)", 10, 1.50, "mjbots", "https://mjbots.com/products/xt30u-f"),
        i("Power", "Amass XT30U-M (spare/branch cables)", 10, 1.50, "mjbots", "https://mjbots.com/products/xt30u-m"),
        i(
            "Power",
            "JST PHR-4 housing (e-stop -> mjpower-ss switch)",
            2,
            1.00,
            "mjbots",
            "https://mjbots.com/products/phr-4",
        ),
        i("Power", "JST PH crimp terminal", 10, 0.50, "mjbots", "https://mjbots.com/products/jst-ph-terminal"),
        i(
            "Power",
            "10 AWG silicone wire, 3 ft red/black (main feed)",
            1,
            10.99,
            "Atlanta Hobby",
            "https://www.atlantahobby.com/products/silicone-wire-10-awg-3-ft-red-black",
        ),
        i(
            "Power",
            "14 AWG silicone wire, 3 ft red (leg branches)",
            3,
            4.99,
            "Atlanta Hobby",
            "https://www.atlantahobby.com/products/14-guage-silicone-wire-3-red",
        ),
        i(
            "Power",
            "14 AWG silicone wire, 3 ft black (leg branches)",
            3,
            4.99,
            "Atlanta Hobby",
            "https://www.atlantahobby.com/products/14-guage-silicone-wire-3-blk",
        ),
        i(
            "Power",
            "ToolkitRC M8P 1-8S 500 W DC balance charger",
            1,
            49.99,
            "ToolkitRC",
            "https://www.toolkitrc.com/product/m8p/",
            "DC-input charger (7-35 V); vendor site timed out on 2026-12-05, price from its listing",
        ),
        i(
            "Power",
            "ToolkitRC ADP200 AC-DC supply for the charger (19.5 V, 10.3 A, 200 W)",
            1,
            44.99,
            "HeliDirect",
            "https://www.helidirect.com/products/toolkitrc-adp200-200w-power-supply-w-xt60-output",
            "enough for a 1C (5 A, ~170 W) charge of the 8S pack",
        ),
        i(
            "Power",
            "Consumables: 18-28 AWG hook-up wire, heat-shrink, solder, cable ties",
            1,
            20.00,
            "any",
            "",
            "estimate",
            estimate=True,
        ),
        # structure
        i(
            "Structure",
            "Trunk frame: carbon-fibre plates + 6061 standoffs/brackets",
            1,
            150.00,
            "fabricated",
            "",
            "estimate",
            estimate=True,
        ),
        i(
            "Structure",
            "Thigh/calf tubes, feet (TPU), fasteners",
            1,
            60.00,
            "fabricated",
            "",
            "estimate",
            estimate=True,
        ),
    ]
