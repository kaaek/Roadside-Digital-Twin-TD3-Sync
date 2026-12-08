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
