"""Greedy baselines.  Both decide with the plain (unweighted) AoI; the priority weights are used
only in the objective on which every method is evaluated.

Both serve first the sensor types whose AoI would exceed their maximum tolerable AoI tau_s in
the next slot, and upload exactly ``accuracy_threshold`` of the chosen sample.
"""
from __future__ import annotations

from leader_dt.simulator import Request


def _cpu_safe_feasible_pairs(environment) -> list[int]:
    """Sensors that can be polled now and whose CPU work fits in the capacity left before the leader exits."""
    system = environment.config.system
    simulator, state = environment.simulator, environment.state
    capacity_left = system.slot_cpu_capacity * (system.horizon_slots - state.slot) - state.cpu_backlog
    return [p for p in simulator.feasible_pairs(state)
            if system.accuracy_threshold * state.pending_size[p] * simulator.pair_cpu_cycles_per_bit[p] <= capacity_left + 1.0e-6]


class MaxAoiGreedy:
    """Refresh the sensor type with the largest AoI, polled on the closest vehicle that carries it.
    Types about to exceed tau_s come first, the most overdue first.  As in the proximity greedy,
    only sensors whose CPU work can still be processed before the leader leaves are considered."""

    def select_action(self, environment) -> Request:
        system = environment.config.system
        simulator, state, scenario = environment.simulator, environment.state, environment.scenario
        accuracy = system.accuracy_threshold
        feasible = _cpu_safe_feasible_pairs(environment)
        if not feasible:
            return Request(None, accuracy)
        sensor_type = scenario.pair_sensor_type
        aoi = state.type_aoi
        tau = system.max_aoi_array()[: len(aoi)]
        types = {int(sensor_type[p]) for p in feasible}
        urgent = [s for s in types if aoi[s] + 1.0 > tau[s]]
        if urgent:
            chosen_type = max(urgent, key=lambda s: (aoi[s] - tau[s], -s))
        else:
            chosen_type = max(types, key=lambda s: (aoi[s], -s))
        distance = simulator.distance_to_leader(state)
        chosen = min((p for p in feasible if sensor_type[p] == chosen_type), key=lambda p: distance[p])
        return Request(int(chosen), accuracy)


class ProximityGreedy:
    """Poll the closest vehicle whose sensor can be uploaded now and whose CPU work can still be
    processed before the leader leaves the zone.  If some sensor types are about to exceed tau_s,
    the closest vehicle carrying one of them is polled instead."""

    def select_action(self, environment) -> Request:
        system = environment.config.system
        simulator, state, scenario = environment.simulator, environment.state, environment.scenario
        accuracy = system.accuracy_threshold
        feasible = _cpu_safe_feasible_pairs(environment)
        if not feasible:
            return Request(None, accuracy)
        distance = simulator.distance_to_leader(state)
        sensor_type = scenario.pair_sensor_type
        aoi = state.type_aoi
        tau = system.max_aoi_array()[: len(aoi)]
        urgent = [p for p in feasible if aoi[sensor_type[p]] + 1.0 > tau[sensor_type[p]]]
        chosen = min(urgent or feasible, key=lambda p: (distance[p], -aoi[sensor_type[p]]))
        return Request(int(chosen), accuracy)
