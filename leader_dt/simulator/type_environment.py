"""Sensor-type scheduling environment: the agent picks which sensor type to refresh.

The decision at each slot is reduced to "which sensor type, or idle" (Results 1
and 2 of the solution framework): the provider is the CPU-safe feasible pair
with the smallest reset value, and the upload is exactly eta_acc of its data, so
constraints 4c-4g hold for every action.  Types that cannot be refreshed are
masked (``action_masks``), for ``sb3_contrib.MaskablePPO``.

The environment is a drop-in superset of ``LeaderSynchronizationEnv``: the
dynamics, reward and metrics are identical, and it still accepts the old
feature-weight vectors and ``PairSchedulingRequest`` objects, so every policy
can be evaluated in it on the same scenarios.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from leader_dt import constants
from leader_dt.config import SimulationConfig
from leader_dt.simulator.action import PairSchedulingRequest
from leader_dt.simulator.environment import LeaderSynchronizationEnv
from leader_dt.simulator.provider_rule import (
    best_provider_by_sensor_type,
    last_carrier_exit_slots_by_sensor_type,
    whittle_index,
)

# Padded so one network works for any sensor_type_count up to the configured definitions.
MAX_SENSOR_TYPES: int = len(constants.DEFAULT_SENSOR_DEFINITIONS)
IDLE_ACTION: int = MAX_SENSOR_TYPES
PER_TYPE_FEATURE_COUNT: int = 8
GLOBAL_FEATURE_COUNT: int = 3


class SensorTypeSchedulingEnv(LeaderSynchronizationEnv):
    """Discrete action: index of the sensor type to refresh, or ``IDLE_ACTION``.

    Observation (all in [0, 1]), per sensor type, padded to ``MAX_SENSOR_TYPES``:
      0 AoI / (3 tau)                       4 CPU cost of the best provider / slot capacity (clipped at 1)
      1 priority weight / max weight         5 feasible providers / 10 (clipped at 1)
      2 can be refreshed now (mask)          6 slots until the last carrier leaves Zone B / T
      3 best reset value (slots, clipped)    7 Whittle-type index, log-scaled
    Global: time progress t / T, CPU backlog / slot capacity (clipped),
    drainable margin (CPU capacity left before T_exit minus backlog) / total capacity.
    """

    def __init__(self, simulation_config: SimulationConfig | None = None) -> None:
        super().__init__(simulation_config)
        if self.scenario.sensor_type_count > MAX_SENSOR_TYPES:
            raise ValueError(f"At most {MAX_SENSOR_TYPES} sensor types are supported.")
        self.action_space = spaces.Discrete(MAX_SENSOR_TYPES + 1)
        dimension = MAX_SENSOR_TYPES * PER_TYPE_FEATURE_COUNT + GLOBAL_FEATURE_COUNT
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(dimension,), dtype=np.float32)
        self._candidate_cache = None

    # ----- action handling -------------------------------------------------
    def _candidates(self):
        key = (id(self.scenario), self.state.time_slot_index, self.state.cpu_backlog_cycles_float)
        if self._candidate_cache is None or self._candidate_cache[0] != key:
            self._candidate_cache = (key, best_provider_by_sensor_type(self, cpu_guard=True))
        return self._candidate_cache[1]

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(MAX_SENSOR_TYPES + 1, dtype=bool)
        for sensor_type in self._candidates():
            mask[sensor_type] = True
        mask[IDLE_ACTION] = True
        return mask

    def sensor_type_action_to_request(self, sensor_type_action: int) -> PairSchedulingRequest:
        accuracy = self.simulation_config.system.accuracy_threshold
        candidate = self._candidates().get(int(sensor_type_action))
        if int(sensor_type_action) == IDLE_ACTION or candidate is None:
            return PairSchedulingRequest(None, accuracy)
        return PairSchedulingRequest(candidate.pair_index, accuracy)

    def pair_request_to_sensor_type_action(self, request: PairSchedulingRequest) -> int:
        """Label for imitation learning: the sensor type a pair-level decision refreshes."""
        if request.pair_index is None:
            return IDLE_ACTION
        sensor_type = int(self.scenario.sensor_pair_index.get_pair(int(request.pair_index)).sensor_type_id)
        return sensor_type if sensor_type in self._candidates() else IDLE_ACTION

    def step(self, action):
        if isinstance(action, PairSchedulingRequest):
            return super().step(action)
        array = np.asarray(action)
        if array.size == 1 and np.issubdtype(array.dtype, np.integer):
            return super().step(self.sensor_type_action_to_request(int(array.reshape(-1)[0])))
        if isinstance(action, (int, np.integer)):
            return super().step(self.sensor_type_action_to_request(int(action)))
        return super().step(action)  # legacy feature-weight vector

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._candidate_cache = None
        return super().reset(seed=seed, options=options)

    # ----- observation ------------------------------------------------------
    def _build_observation(self) -> np.ndarray:
        config = self.simulation_config
        system = config.system
        tau = float(system.freshness_threshold_slots)
        horizon = float(system.time_horizon_slots)
        slot_capacity = system.leader_cpu_frequency_cycles_per_second * system.slot_duration_seconds
        type_count = self.scenario.sensor_type_count
        weights = self.scenario.priority_weight_array_by_sensor_type()
        aoi = np.asarray(self.state.sensor_type_aoi_slots_array, dtype=np.float64)
        candidates = self._candidates()
        feasible = self.dynamics.get_feasible_pair_indices(self.state)
        provider_count = np.bincount(
            self.scenario.sensor_type_index_array_by_pair()[np.asarray(feasible, dtype=int)],
            minlength=type_count,
        ) if feasible else np.zeros(type_count)
        exit_slots = last_carrier_exit_slots_by_sensor_type(self)
        index_scale = np.log1p(float(np.max(weights)) * (3.0 * tau + 1.0) * (3.0 * tau + 2.0))
        features = np.zeros((MAX_SENSOR_TYPES, PER_TYPE_FEATURE_COUNT), dtype=np.float64)
        for s in range(type_count):
            features[s, 0] = aoi[s] / (3.0 * tau)
            features[s, 1] = weights[s] / float(np.max(weights))
            features[s, 5] = provider_count[s] / 10.0
            features[s, 6] = exit_slots[s] / horizon
            candidate = candidates.get(s)
            if candidate is not None:
                features[s, 2] = 1.0
                features[s, 3] = candidate.reset_aoi_slots
                features[s, 4] = candidate.added_cycles / slot_capacity
                features[s, 7] = np.log1p(max(whittle_index(weights[s], aoi[s], candidate.reset_aoi_slots), 0.0)) / index_scale
        remaining_capacity = slot_capacity * (horizon - self.state.time_slot_index)
        global_features = np.array([
            self.state.time_slot_index / horizon,
            self.state.cpu_backlog_cycles_float / slot_capacity,
            0.5 + 0.5 * (remaining_capacity - self.state.cpu_backlog_cycles_float) / (slot_capacity * horizon),
        ])
        return np.clip(np.concatenate([features.ravel(), global_features]), 0.0, 1.0).astype(np.float32)
