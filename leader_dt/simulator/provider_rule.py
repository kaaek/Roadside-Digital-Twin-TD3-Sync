"""Provider selection for a chosen sensor type (Results 1 and 2 of the solution framework).

Result 1: uploading exactly eta_acc * delta_i(t) bits is optimal for Problem (4),
because more data only lengthens the upload and adds CPU work.
Result 2: once a sensor type is chosen, the best provider is the feasible pair
with the smallest reset value r_i(t) = a_i(t) + g_i + eta_acc * delta_i(t) / (R_i(t) * zeta),
(a_i(t): age of the sample pair i holds),
among those whose upload keeps the CPU backlog drainable before T_exit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProviderCandidate:
    pair_index: int
    sensor_type_index: int
    reset_aoi_slots: float
    added_cycles: float


def best_provider_by_sensor_type(environment, cpu_guard: bool = True) -> dict[int, ProviderCandidate]:
    """Return, for each sensor type that can be refreshed now, its best provider."""
    config = environment.simulation_config
    dynamics = environment.dynamics
    state = environment.state
    scenario = environment.scenario
    feasible_pair_indices = dynamics.get_feasible_pair_indices(state)
    if not feasible_pair_indices:
        return {}
    eta = config.system.accuracy_threshold
    slot_seconds = config.system.slot_duration_seconds
    rate = dynamics.compute_uplink_rate_array_by_pair(state)
    size = dynamics.get_available_data_size_bits_array(state)
    sensing_delay = scenario.sensing_delay_slots_array_by_pair()
    sample_age = dynamics.get_pending_sample_age_slots_array(state)
    cycles_per_bit = scenario.cpu_cycles_per_bit_array_by_pair()
    sensor_type_by_pair = scenario.sensor_type_index_array_by_pair()
    slot_capacity = config.system.leader_cpu_frequency_cycles_per_second * slot_seconds
    remaining_slots = config.system.time_horizon_slots - state.time_slot_index
    best: dict[int, ProviderCandidate] = {}
    for pair_index in feasible_pair_indices:
        collected_bits = eta * size[pair_index]
        added_cycles = float(cycles_per_bit[pair_index] * collected_bits)
        if cpu_guard and state.cpu_backlog_cycles_float + added_cycles > slot_capacity * remaining_slots + 1.0e-6:
            continue
        reset_value = float(sample_age[pair_index] + sensing_delay[pair_index] + collected_bits / (rate[pair_index] * slot_seconds))
        sensor_type = int(sensor_type_by_pair[pair_index])
        current = best.get(sensor_type)
        if current is None or reset_value < current.reset_aoi_slots:
            best[sensor_type] = ProviderCandidate(int(pair_index), sensor_type, reset_value, added_cycles)
    return best


def whittle_index(priority_weight: float, current_aoi_slots: float, reset_aoi_slots: float) -> float:
    """Whittle-type AoI index: w [(A + 1)(A + 2) - r (r + 1)].

    It grows with the square of the AoI the type would reach if not refreshed,
    minus what it would have after a refresh, so long-unserved and heavily
    weighted types are served first.
    """
    next_aoi = current_aoi_slots + 1.0
    return float(priority_weight * (next_aoi * (next_aoi + 1.0) - reset_aoi_slots * (reset_aoi_slots + 1.0)))


def last_carrier_exit_slots_by_sensor_type(environment) -> np.ndarray:
    """Slots until the last in-zone vehicle carrying each sensor type leaves Zone B (0 if none)."""
    config = environment.simulation_config
    scenario = environment.scenario
    state = environment.state
    zone_end = config.road.defective_zone_end_meter
    in_zone = environment.dynamics.get_in_zone_vehicle_mask(state)
    positions = state.vehicle_positions_meter_array
    speeds = scenario.vehicle_speed_meter_per_second_array
    slot_seconds = config.system.slot_duration_seconds
    exit_slots = np.zeros(scenario.sensor_type_count, dtype=np.float64)
    for pair in scenario.sensor_pair_index.pairs:
        vehicle = int(pair.vehicle_id)
        if vehicle == 0 and not config.system.include_leader_as_provider:
            continue
        if not in_zone[vehicle]:
            continue
        slots_left = max(zone_end - positions[vehicle], 0.0) / max(speeds[vehicle] * slot_seconds, 1.0e-9)
        exit_slots[int(pair.sensor_type_id)] = max(exit_slots[int(pair.sensor_type_id)], slots_left)
    return exit_slots
