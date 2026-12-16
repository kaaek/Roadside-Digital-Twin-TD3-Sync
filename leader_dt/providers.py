"""Provider selection for a chosen sensor type.

Uploading exactly ``accuracy_threshold`` of a sample is enough: more data only lengthens the
upload and adds CPU work.  Once a sensor type is chosen, the best provider is the feasible pair
with the smallest AoI reset value r = sample age + sensing delay + upload time, among the pairs
whose CPU work can still be processed before the leader leaves the zone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leader_dt.simulator import Simulator, State


@dataclass(frozen=True)
class Provider:
    pair: int
    sensor_type: int
    reset_aoi: float      # AoI of the sensor type right after the upload (slots)
    added_cycles: float   # CPU work of the upload


def best_providers(simulator: Simulator, state: State) -> dict[int, Provider]:
    """Best provider of every sensor type that can be refreshed in this slot."""
    feasible = simulator.feasible_pairs(state)
    if not feasible:
        return {}
    system = simulator.config.system
    eta = system.accuracy_threshold
    rate = simulator.uplink_rate(state)
    age = simulator.sample_age(state)
    cpu_budget = system.slot_cpu_capacity * (system.horizon_slots - state.slot)
    best: dict[int, Provider] = {}
    for pair in feasible:
        bits = eta * state.pending_size[pair]
        added_cycles = float(simulator.pair_cpu_cycles_per_bit[pair] * bits)
        if state.cpu_backlog + added_cycles > cpu_budget + 1.0e-6:
            continue
        reset = float(age[pair] + simulator.pair_sensing_delay[pair] + bits / (rate[pair] * system.slot_duration_seconds))
        sensor_type = int(simulator.scenario.pair_sensor_type[pair])
        current = best.get(sensor_type)
        if current is None or reset < current.reset_aoi:
            best[sensor_type] = Provider(int(pair), sensor_type, reset, added_cycles)
    return best


def refresh_benefit(weight: float, aoi: float, reset_aoi: float) -> float:
    """Weighted benefit of refreshing a sensor type now rather than later: w [(A+1)(A+2) - r(r+1)].

    It grows with the square of the AoI the type would reach without a refresh, minus what it has
    after one, so long-unserved and heavily weighted types score highest.
    """
    next_aoi = aoi + 1.0
    return float(weight * (next_aoi * (next_aoi + 1.0) - reset_aoi * (reset_aoi + 1.0)))


def slots_until_last_carrier_exits(simulator: Simulator, state: State) -> np.ndarray:
    """Per sensor type: slots until the last in-zone vehicle carrying it leaves the zone (0 if none)."""
    scenario = simulator.scenario
    in_zone = simulator.in_zone(state)
    slot_seconds = simulator.config.system.slot_duration_seconds
    zone_end = simulator.config.road.zone_end_meter
    exit_slots = np.zeros(scenario.sensor_type_count, dtype=np.float64)
    for vehicle, sensor_type in zip(scenario.pair_vehicle, scenario.pair_sensor_type):
        if vehicle == 0 or not in_zone[vehicle]:
            continue
        slots_left = max(zone_end - state.vehicle_positions[vehicle], 0.0) / max(
            scenario.speeds_meter_per_second[vehicle] * slot_seconds, 1.0e-9)
        exit_slots[sensor_type] = max(exit_slots[sensor_type], slots_left)
    return exit_slots
