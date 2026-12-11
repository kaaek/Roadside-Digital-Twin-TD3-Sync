"""Default parameters of the simulated highway segment.

The configuration dataclasses in ``leader_dt.config`` use these values as defaults.
"""
from __future__ import annotations

EPSILON: float = 1.0e-12
REFERENCE_DISTANCE_METER: float = 1.0

# ---- Time and traffic ----------------------------------------------------------------------
SLOT_DURATION_SECONDS: float = 1.0
# The leader enters the defective zone at slot 0 and leaves it after HORIZON_SLOTS slots,
# so the zone length is LEADER_SPEED * HORIZON_SLOTS * SLOT_DURATION = 23 * 40 * 1 = 920 m.
HORIZON_SLOTS: int = 40
LEADER_SPEED_METER_PER_SECOND: float = 23.0
ZONE_START_METER: float = 0.0
ZONE_END_METER: float = ZONE_START_METER + LEADER_SPEED_METER_PER_SECOND * HORIZON_SLOTS * SLOT_DURATION_SECONDS
# Vehicles present at slot 0, including the leader (vehicle 0).
VEHICLE_COUNT: int = 20
# Mean traffic speed; every other vehicle drives at a speed drawn uniformly in mean +/- spread.
TRAFFIC_SPEED_METER_PER_SECOND: float = 23.0
TRAFFIC_SPEED_SPREAD_METER_PER_SECOND: float = 4.0
# A new vehicle enters the zone in each slot with this probability (19 vehicles per 40 slots).
VEHICLE_ENTRY_PROBABILITY: float = 0.475

# ---- Sensors and data ----------------------------------------------------------------------
SENSOR_TYPE_COUNT: int = 8
SENSORS_PER_VEHICLE: int = 4
# Every sensor generates a new sample in a slot with this probability; a new sample replaces
# an unsent one, and an upload consumes it.
SAMPLE_GENERATION_PROBABILITY: float = 0.30
# Minimum fraction of a sample that an upload must deliver.
ACCURACY_THRESHOLD: float = 0.80

# Sensor types, ordered by sensor type id: priority weight w_s, processing cost (CPU cycles per
# bit), sensing delay (slots), sample size D_s (bits) and maximum tolerable AoI tau_s (slots).
SENSOR_TYPES: tuple[dict, ...] = (
    {"name": "Front camera", "priority_weight": 10.0, "cpu_cycles_per_bit": 500.0,
     "sensing_delay_slots": 0.033, "sample_size_bits": 3_000_000.0, "max_aoi_slots": 5.0},
    {"name": "Radar", "priority_weight": 6.0, "cpu_cycles_per_bit": 100.0,
     "sensing_delay_slots": 0.05, "sample_size_bits": 400_000.0, "max_aoi_slots": 5.0},
    {"name": "Engine temperature", "priority_weight": 4.0, "cpu_cycles_per_bit": 20.0,
     "sensing_delay_slots": 0.01, "sample_size_bits": 8_000.0, "max_aoi_slots": 15.0},
    {"name": "Battery (BMS)", "priority_weight": 3.0, "cpu_cycles_per_bit": 30.0,
     "sensing_delay_slots": 0.01, "sample_size_bits": 16_000.0, "max_aoi_slots": 10.0},
    {"name": "Tyre pressure", "priority_weight": 2.0, "cpu_cycles_per_bit": 10.0,
     "sensing_delay_slots": 0.01, "sample_size_bits": 1_000.0, "max_aoi_slots": 30.0},
    {"name": "IMU", "priority_weight": 1.5, "cpu_cycles_per_bit": 50.0,
     "sensing_delay_slots": 0.01, "sample_size_bits": 10_000.0, "max_aoi_slots": 5.0},
    {"name": "Ambient weather", "priority_weight": 1.2, "cpu_cycles_per_bit": 10.0,
     "sensing_delay_slots": 0.01, "sample_size_bits": 1_000.0, "max_aoi_slots": 30.0},
    {"name": "Fuel level", "priority_weight": 1.0, "cpu_cycles_per_bit": 10.0,
     "sensing_delay_slots": 0.01, "sample_size_bits": 250.0, "max_aoi_slots": 30.0},
)

# ---- Vehicle-to-leader channel (3GPP TR 37.885, highway line of sight, 5.9 GHz) -------------
# Path loss PL_dB = 32.4 + 20 log10(f_GHz) + 10 alpha log10(d / d0).
CARRIER_FREQUENCY_GHZ: float = 5.9
PATHLOSS_EXPONENT: float = 2.0
# One LTE-V2X sub-channel (10 resource blocks).
UPLINK_BANDWIDTH_HZ: float = 1_800_000.0
TRANSMIT_POWER_WATT: float = 0.2  # 23 dBm
# Thermal noise -174 dBm/Hz plus a 9 dB receiver noise figure.
NOISE_PSD_WATT_PER_HZ: float = 10.0 ** ((-174.0 + 9.0) / 10.0) / 1000.0
# Optional log-normal shadowing (dB), off by default.
SHADOWING_STD_DB: float = 0.0

# ---- Leader processing -----------------------------------------------------------------------
LEADER_CPU_CYCLES_PER_SECOND: float = 2.0e9

# ---- Learned scheduler -------------------------------------------------------------------------
# The network input has one row per sensor type, padded to this many rows, so one network
# layout serves any number of sensor types up to it.
OBSERVATION_SENSOR_ROWS: int = 16
# Forecast length (slots) of the upload-quality features.
FORECAST_SLOTS: int = 4
HIDDEN_LAYERS: tuple[int, int] = (128, 128)
