"""Whittle-type index baseline: the strongest rule-based scheduler for this problem."""
from __future__ import annotations

from leader_dt.simulator.action import PairSchedulingRequest
from leader_dt.simulator.provider_rule import best_provider_by_sensor_type, whittle_index


class WhittleIndexPolicy:
    """Refresh the sensor type with the largest Whittle-type index.

    The provider is the CPU-safe feasible pair with the smallest reset value and
    the upload is exactly eta_acc of its data (Results 1 and 2).
    """

    def __init__(self, cpu_guard: bool = True) -> None:
        self.cpu_guard = bool(cpu_guard)

    def select_action(self, environment) -> PairSchedulingRequest:
        accuracy = environment.simulation_config.system.accuracy_threshold
        candidates = best_provider_by_sensor_type(environment, cpu_guard=self.cpu_guard)
        if not candidates:
            return PairSchedulingRequest(None, accuracy)
        weights = environment.scenario.priority_weight_array_by_sensor_type()
        aoi = environment.state.sensor_type_aoi_slots_array
        chosen = max(
            candidates.values(),
            key=lambda c: whittle_index(weights[c.sensor_type_index], aoi[c.sensor_type_index], c.reset_aoi_slots),
        )
        return PairSchedulingRequest(chosen.pair_index, accuracy)


class DeadlineAwareWhittlePolicy:
    """Whittle index, except that sensor types whose AoI would exceed tau_max in the next slot
    are served first (the most overdue of them, relative to its own tau_max).  A strong rule-based scheduler for (4b)."""

    def select_action(self, environment) -> PairSchedulingRequest:
        system = environment.simulation_config.system
        accuracy = system.accuracy_threshold
        candidates = best_provider_by_sensor_type(environment, cpu_guard=True)
        if not candidates:
            return PairSchedulingRequest(None, accuracy)
        weights = environment.scenario.priority_weight_array_by_sensor_type()
        aoi = environment.state.sensor_type_aoi_slots_array
        tau = system.freshness_threshold_array(len(aoi))
        urgent = [c for c in candidates.values() if aoi[c.sensor_type_index] + 1.0 > tau[c.sensor_type_index]]
        if urgent:
            chosen = max(urgent, key=lambda c: (aoi[c.sensor_type_index] - tau[c.sensor_type_index], -c.reset_aoi_slots))
        else:
            chosen = max(candidates.values(),
                         key=lambda c: whittle_index(weights[c.sensor_type_index], aoi[c.sensor_type_index], c.reset_aoi_slots))
        return PairSchedulingRequest(chosen.pair_index, accuracy)
