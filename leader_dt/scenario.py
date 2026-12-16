"""Random scenarios: vehicles, the sensors they carry, sample generation and channel shadowing.

A scenario holds everything exogenous to the scheduler for one crossing of the defective zone.
The same seed always produces the same scenario.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leader_dt import constants
from leader_dt.config import SimulationConfig


@dataclass(frozen=True)
class SensorType:
    name: str
    priority_weight: float
    cpu_cycles_per_bit: float
    sensing_delay_slots: float
    sample_size_bits: float


@dataclass(frozen=True)
class Scenario:
    """One episode.  Vehicle 0 is the leader; a "pair" is one sensor on one vehicle.

    Arrays indexed by pair: ``pair_vehicle``, ``pair_sensor_type`` and the per-type properties
    projected on the pairs.  Arrays indexed by (slot, pair): ``sample_size_bits`` (size of the
    sample generated at that slot) and ``sample_generated`` (whether a sample is generated).
    """

    sensor_types: list[SensorType]
    initial_positions_meter: np.ndarray       # per vehicle
    speeds_meter_per_second: np.ndarray       # per vehicle
    pair_vehicle: np.ndarray                  # per pair
    pair_sensor_type: np.ndarray              # per pair
    sample_size_bits: np.ndarray              # (slot, pair)
    sample_generated: np.ndarray              # (slot, pair), 0/1
    initial_sample_generation_slot: np.ndarray  # per pair; <= 0, the slot of the sample held at slot 0
    shadowing_db: np.ndarray                  # (slot, vehicle)

    @property
    def pair_count(self) -> int:
        return int(self.pair_vehicle.size)

    @property
    def sensor_type_count(self) -> int:
        return len(self.sensor_types)

    @property
    def vehicle_count(self) -> int:
        return int(self.initial_positions_meter.size)

    def priority_weights(self) -> np.ndarray:
        """Priority weight w_s of every sensor type."""
        return np.array([sensor.priority_weight for sensor in self.sensor_types], dtype=np.float64)

    def type_sample_sizes(self) -> np.ndarray:
        """Nominal sample size D_s of every sensor type (bits)."""
        return np.array([sensor.sample_size_bits for sensor in self.sensor_types], dtype=np.float64)

    def pair_cpu_cycles_per_bit(self) -> np.ndarray:
        return np.array([self.sensor_types[s].cpu_cycles_per_bit for s in self.pair_sensor_type], dtype=np.float64)

    def pair_sensing_delay_slots(self) -> np.ndarray:
        return np.array([self.sensor_types[s].sensing_delay_slots for s in self.pair_sensor_type], dtype=np.float64)


class ScenarioGenerator:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def generate(self, seed: int | None = None) -> Scenario:
        """New scenario; ``seed`` restarts the random stream, ``None`` continues it."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        positions, speeds = self._vehicles()
        sensor_types = self._sensor_types()
        ownership = self._sensor_ownership(positions.size, len(sensor_types))
        pair_vehicle, pair_sensor_type = np.nonzero(ownership)  # vehicle-major order
        horizon = self.config.system.horizon_slots
        sample_size_bits = self._sample_sizes(sensor_types, pair_sensor_type, horizon)
        probability = float(self.config.data.sample_generation_probability)
        sample_generated = (self.rng.random((horizon, pair_vehicle.size)) < probability).astype(np.int64)
        # Sensors run before the leader arrives: a sensor without a new sample at slot 0 holds one
        # generated k >= 1 slots earlier, with k geometric (probability p (1 - p)^(k - 1)).
        ages = self.rng.geometric(probability, size=pair_vehicle.size).astype(np.float64)
        initial_generation = np.where(sample_generated[0] > 0, 0.0, -ages)
        shadowing_db = self.rng.normal(0.0, self.config.communication.shadowing_std_db, size=(horizon, positions.size))
        return Scenario(
            sensor_types=sensor_types,
            initial_positions_meter=positions,
            speeds_meter_per_second=speeds,
            pair_vehicle=pair_vehicle.astype(np.int64),
            pair_sensor_type=pair_sensor_type.astype(np.int64),
            sample_size_bits=sample_size_bits,
            sample_generated=sample_generated,
            initial_sample_generation_slot=initial_generation,
            shadowing_db=shadowing_db,
        )

    def _traffic_speeds(self, count: int) -> np.ndarray:
        road = self.config.road
        mean, spread = road.traffic_speed_meter_per_second, road.traffic_speed_spread_meter_per_second
        return np.maximum(self.rng.uniform(mean - spread, mean + spread, size=count), 0.1)

    def _vehicles(self) -> tuple[np.ndarray, np.ndarray]:
        """Initial positions and speeds.  Vehicles present at slot 0 are spread over the zone; the
        leader starts at its entry.  In each later slot a new vehicle enters with the entry
        probability; it is placed upstream so that it reaches the entry exactly at that slot."""
        road = self.config.road
        system = self.config.system
        positions = self.rng.uniform(road.zone_start_meter, road.zone_end_meter, size=system.vehicle_count)
        positions[0] = road.zone_start_meter
        speeds = self._traffic_speeds(system.vehicle_count)
        speeds[0] = road.leader_speed_meter_per_second
        if road.vehicle_entry_probability > 0.0:
            entry_slots = np.where(self.rng.random(system.horizon_slots) < road.vehicle_entry_probability)[0]
            entry_slots = entry_slots[entry_slots >= 1]
            entry_speeds = self._traffic_speeds(entry_slots.size)
            positions = np.concatenate([positions, road.zone_start_meter - entry_speeds * entry_slots * system.slot_duration_seconds])
            speeds = np.concatenate([speeds, entry_speeds])
        return positions, speeds

    def _sensor_types(self) -> list[SensorType]:
        count = int(self.config.system.sensor_type_count)
        if not 0 < count <= len(constants.SENSOR_TYPES):
            raise ValueError(f"sensor_type_count must be between 1 and {len(constants.SENSOR_TYPES)}.")
        return [
            SensorType(
                name=str(sensor["name"]),
                priority_weight=float(sensor["priority_weight"]),
                cpu_cycles_per_bit=float(sensor["cpu_cycles_per_bit"]),
                sensing_delay_slots=float(sensor["sensing_delay_slots"]),
                sample_size_bits=float(sensor["sample_size_bits"]),
            )
            for sensor in constants.SENSOR_TYPES[:count]
        ]

    def _sensor_ownership(self, vehicle_count: int, sensor_type_count: int) -> np.ndarray:
        """Each vehicle carries ``sensors_per_vehicle`` distinct sensor types, drawn at random;
        redrawn until every sensor type is carried by at least one vehicle."""
        per_vehicle = min(self.config.system.sensors_per_vehicle, sensor_type_count)
        if per_vehicle <= 0:
            raise ValueError("sensors_per_vehicle must be positive.")
        for _ in range(10_000):
            ownership = np.zeros((vehicle_count, sensor_type_count), dtype=np.int32)
            for vehicle in range(vehicle_count):
                ownership[vehicle, self.rng.choice(np.arange(sensor_type_count), size=per_vehicle, replace=False)] = 1
            if np.all(ownership.sum(axis=0) > 0):
                return ownership
        raise RuntimeError("Could not give every sensor type a carrier; increase the number of vehicles or sensors.")

    def _sample_sizes(self, sensor_types: list[SensorType], pair_sensor_type: np.ndarray, horizon: int) -> np.ndarray:
        spread = self.config.data.sample_size_spread
        sizes = np.zeros((horizon, pair_sensor_type.size), dtype=np.float64)
        for pair, sensor_type in enumerate(pair_sensor_type):
            nominal = sensor_types[sensor_type].sample_size_bits
            sizes[:, pair] = self.rng.uniform((1.0 - spread) * nominal, (1.0 + spread) * nominal, size=horizon)
        return sizes
