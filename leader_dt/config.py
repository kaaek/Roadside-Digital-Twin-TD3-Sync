"""Simulation configuration.

``SimulationConfig()`` is the default highway segment.  ``with_setting`` applies the
parameter changes used in the sweeps, e.g. ``with_setting(config, "sample_probability=0.2")``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from leader_dt import constants


@dataclass(frozen=True)
class SystemConfig:
    horizon_slots: int = constants.HORIZON_SLOTS
    slot_duration_seconds: float = constants.SLOT_DURATION_SECONDS
    vehicle_count: int = constants.VEHICLE_COUNT
    sensor_type_count: int = constants.SENSOR_TYPE_COUNT
    sensors_per_vehicle: int = constants.SENSORS_PER_VEHICLE
    accuracy_threshold: float = constants.ACCURACY_THRESHOLD
    leader_cpu_cycles_per_second: float = constants.LEADER_CPU_CYCLES_PER_SECOND
    # Maximum tolerable AoI per sensor type (slots); None uses the values in constants.SENSOR_TYPES.
    max_aoi_by_type: tuple | None = None

    def max_aoi_array(self) -> np.ndarray:
        """Maximum tolerable AoI tau_s of every sensor type in use."""
        values = (self.max_aoi_by_type if self.max_aoi_by_type is not None
                  else [sensor["max_aoi_slots"] for sensor in constants.SENSOR_TYPES])
        values = np.asarray(values, dtype=np.float64)
        if values.size < self.sensor_type_count:
            raise ValueError(f"{values.size} maximum AoI values for {self.sensor_type_count} sensor types.")
        return values[: self.sensor_type_count]

    @property
    def slot_cpu_capacity(self) -> float:
        """CPU cycles the leader processes in one slot."""
        return self.leader_cpu_cycles_per_second * self.slot_duration_seconds


@dataclass(frozen=True)
class CommunicationConfig:
    uplink_bandwidth_hz: float = constants.UPLINK_BANDWIDTH_HZ
    transmit_power_watt: float = constants.TRANSMIT_POWER_WATT
    noise_psd_watt_per_hz: float = constants.NOISE_PSD_WATT_PER_HZ
    pathloss_exponent: float = constants.PATHLOSS_EXPONENT
    reference_distance_meter: float = constants.REFERENCE_DISTANCE_METER
    carrier_frequency_ghz: float = constants.CARRIER_FREQUENCY_GHZ
    shadowing_std_db: float = constants.SHADOWING_STD_DB


@dataclass(frozen=True)
class RoadConfig:
    zone_start_meter: float = constants.ZONE_START_METER
    zone_end_meter: float = constants.ZONE_END_METER
    leader_speed_meter_per_second: float = constants.LEADER_SPEED_METER_PER_SECOND
    traffic_speed_meter_per_second: float = constants.TRAFFIC_SPEED_METER_PER_SECOND
    traffic_speed_spread_meter_per_second: float = constants.TRAFFIC_SPEED_SPREAD_METER_PER_SECOND
    vehicle_entry_probability: float = constants.VEHICLE_ENTRY_PROBABILITY


@dataclass(frozen=True)
class DataConfig:
    sample_generation_probability: float = constants.SAMPLE_GENERATION_PROBABILITY
    # Sample sizes are drawn uniformly in D_s * [1 - spread, 1 + spread]; 0 = fixed size per type.
    sample_size_spread: float = 0.0


@dataclass(frozen=True)
class SimulationConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    road: RoadConfig = field(default_factory=RoadConfig)
    data: DataConfig = field(default_factory=DataConfig)
    seed: int | None = None

    def leader_exit_slot(self) -> int:
        """Number of slots the leader needs to cross the defective zone."""
        zone_length = self.road.zone_end_meter - self.road.zone_start_meter
        meters_per_slot = self.road.leader_speed_meter_per_second * self.system.slot_duration_seconds
        return int(math.ceil(zone_length / meters_per_slot - 1.0e-9))

    def with_horizon_at_leader_exit(self) -> "SimulationConfig":
        """Copy whose horizon ends when the leader leaves the defective zone."""
        return replace(self, system=replace(self.system, horizon_slots=self.leader_exit_slot()))


# Parameters that the sweeps change: name -> (config group, field, type).
SETTINGS = {
    "sample_probability": ("data", "sample_generation_probability", float),
    "sensors_per_vehicle": ("system", "sensors_per_vehicle", int),
    "vehicle_speed": ("road", "traffic_speed_meter_per_second", float),
}


def with_setting(config: SimulationConfig, setting: str | None) -> SimulationConfig:
    """Apply settings such as ``"sensors_per_vehicle=2"``; several are separated by ``;`` or ``,``.

    ``vehicle_speed`` changes the mean speed of the other vehicles; the leader keeps its speed.
    """
    for item in str(setting or "").replace(";", ",").split(","):
        if not item.strip():
            continue
        name, value = (part.strip() for part in item.split("="))
        if name not in SETTINGS:
            raise ValueError(f"Unknown setting {name!r}; use one of {sorted(SETTINGS)}.")
        group, field_name, cast = SETTINGS[name]
        config = replace(config, **{group: replace(getattr(config, group), **{field_name: cast(float(value))})})
    return config.with_horizon_at_leader_exit()
