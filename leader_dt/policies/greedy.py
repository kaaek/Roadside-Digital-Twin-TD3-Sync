"""Greedy baselines.  Both decide with the plain (unweighted) AoI; the priority weights are used
only in the objective on which every method is evaluated.

Both serve first the sensor types whose AoI would exceed their maximum tolerable AoI tau_s in
the next slot, and upload exactly ``accuracy_threshold`` of the chosen sample.
"""
from __future__ import annotations

from leader_dt.providers import best_providers
from leader_dt.simulator import Request


class MaxAoiGreedy:
    """Refresh the sensor type with the largest AoI through its best provider (freshest sample,
    fastest upload).  Types about to exceed tau_s come first, the most overdue first."""

    def select_action(self, environment) -> Request:
        system = environment.config.system
        accuracy = system.accuracy_threshold
        candidates = best_providers(environment.simulator, environment.state)
        if not candidates:
            return Request(None, accuracy)
        aoi = environment.state.type_aoi
        tau = system.max_aoi_array()[: len(aoi)]
        urgent = [c for c in candidates.values() if aoi[c.sensor_type] + 1.0 > tau[c.sensor_type]]
        if urgent:
            chosen = max(urgent, key=lambda c: (aoi[c.sensor_type] - tau[c.sensor_type], -c.reset_aoi))
        else:
            chosen = max(candidates.values(), key=lambda c: (aoi[c.sensor_type], -c.reset_aoi))
        return Request(chosen.pair, accuracy)


class ProximityGreedy:
    """Poll the closest vehicle whose sensor can be uploaded now and whose CPU work can still be
    processed before the leader leaves the zone.  If some sensor types are about to exceed tau_s,
    the closest vehicle carrying one of them is polled instead."""

    def select_action(self, environment) -> Request:
        system = environment.config.system
        simulator, state, scenario = environment.simulator, environment.state, environment.scenario
        accuracy = system.accuracy_threshold
        size = state.pending_size
        cycles_per_bit = simulator.pair_cpu_cycles_per_bit
        capacity_left = system.slot_cpu_capacity * (system.horizon_slots - state.slot) - state.cpu_backlog
        feasible = [p for p in simulator.feasible_pairs(state)
                    if accuracy * size[p] * cycles_per_bit[p] <= capacity_left + 1.0e-6]
        if not feasible:
            return Request(None, accuracy)
        distance = simulator.distance_to_leader(state)
        sensor_type = scenario.pair_sensor_type
        aoi = state.type_aoi
        tau = system.max_aoi_array()[: len(aoi)]
        urgent = [p for p in feasible if aoi[sensor_type[p]] + 1.0 > tau[sensor_type[p]]]
        chosen = min(urgent or feasible, key=lambda p: (distance[p], -aoi[sensor_type[p]]))
        return Request(int(chosen), accuracy)
