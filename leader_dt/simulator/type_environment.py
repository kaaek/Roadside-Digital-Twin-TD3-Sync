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


ACTION_MODES: tuple[str, ...] = ("type", "rank")


class SensorTypeSchedulingEnv(LeaderSynchronizationEnv):
    """Discrete action over sensor types, in one of two modes.

    ``action_mode="type"``: action s refreshes sensor type s; ``IDLE_ACTION`` idles.
    ``action_mode="rank"`` (hybrid with the Whittle-type index): the refreshable
    types are ranked by their index, and action k refreshes the k-th ranked type,
    so action 0 is exactly the Whittle index policy.  The observation lists the
    types in the same ranked order.

    Observation (all in [0, 1]), one row per sensor type, padded to ``MAX_SENSOR_TYPES``:
      0 AoI / (3 tau)                       4 CPU cost of the best provider / slot capacity (clipped at 1)
      1 priority weight / max weight         5 feasible providers / 10 (clipped at 1)
      2 can be refreshed now (mask)          6 slots until the last carrier leaves Zone B / T
      3 best reset value (slots, clipped)    7 Whittle-type index, log-scaled
    Global: time progress t / T, CPU backlog / slot capacity (clipped),
    drainable margin (CPU capacity left before T_exit minus backlog) / total capacity.

    Evaluation wrappers call the ``*_for(mode)`` methods, so models trained in
    either mode can be evaluated in the same environment instance.
    """

    def __init__(self, simulation_config: SimulationConfig | None = None, action_mode: str = "type") -> None:
        super().__init__(simulation_config)
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        if self.scenario.sensor_type_count > MAX_SENSOR_TYPES:
            raise ValueError(f"At most {MAX_SENSOR_TYPES} sensor types are supported.")
        self.action_mode = action_mode
        self.action_space = spaces.Discrete(MAX_SENSOR_TYPES + 1)
        dimension = MAX_SENSOR_TYPES * PER_TYPE_FEATURE_COUNT + GLOBAL_FEATURE_COUNT
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(dimension,), dtype=np.float32)
        self._candidate_cache = None

    # ----- candidates and ranking -------------------------------------------
    def _candidates(self):
        key = (id(self.scenario), self.state.time_slot_index, self.state.cpu_backlog_cycles_float)
        if self._candidate_cache is None or self._candidate_cache[0] != key:
            self._candidate_cache = (key, best_provider_by_sensor_type(self, cpu_guard=True))
        return self._candidate_cache[1]

    def _whittle_values(self) -> dict[int, float]:
        weights = self.scenario.priority_weight_array_by_sensor_type()
        aoi = self.state.sensor_type_aoi_slots_array
        return {s: whittle_index(weights[s], aoi[s], c.reset_aoi_slots) for s, c in self._candidates().items()}

    def ranked_sensor_types(self) -> list[int]:
        """Refreshable types by decreasing Whittle-type index (ties by type id)."""
        values = self._whittle_values()
        return sorted(values, key=lambda s: (-values[s], s))

    def _row_order(self, mode: str) -> list[int]:
        type_count = self.scenario.sensor_type_count
        if mode == "type":
            return list(range(type_count))
        ranked = self.ranked_sensor_types()
        return ranked + [s for s in range(type_count) if s not in ranked]

    # ----- actions ------------------------------------------------------------
    def action_masks_for(self, mode: str) -> np.ndarray:
        mask = np.zeros(MAX_SENSOR_TYPES + 1, dtype=bool)
        if mode == "type":
            for sensor_type in self._candidates():
                mask[sensor_type] = True
        else:
            mask[: len(self._candidates())] = True
        mask[IDLE_ACTION] = True
        return mask

    def action_masks(self) -> np.ndarray:
        return self.action_masks_for(self.action_mode)

    def action_to_request(self, action: int, mode: str) -> PairSchedulingRequest:
        accuracy = self.simulation_config.system.accuracy_threshold
        action = int(action)
        if action == IDLE_ACTION:
            return PairSchedulingRequest(None, accuracy)
        if mode == "rank":
            ranked = self.ranked_sensor_types()
            if action >= len(ranked):
                return PairSchedulingRequest(None, accuracy)
            action = ranked[action]
        candidate = self._candidates().get(action)
        if candidate is None:
            return PairSchedulingRequest(None, accuracy)
        return PairSchedulingRequest(candidate.pair_index, accuracy)

    def sensor_type_action_to_request(self, sensor_type_action: int) -> PairSchedulingRequest:
        return self.action_to_request(sensor_type_action, "type")

    def request_to_action(self, request: PairSchedulingRequest, mode: str) -> int:
        """Label for imitation learning: the action that reproduces a pair-level decision."""
        if request.pair_index is None:
            return IDLE_ACTION
        sensor_type = int(self.scenario.sensor_pair_index.get_pair(int(request.pair_index)).sensor_type_id)
        if sensor_type not in self._candidates():
            return IDLE_ACTION
        if mode == "type":
            return sensor_type
        return self.ranked_sensor_types().index(sensor_type)

    def pair_request_to_sensor_type_action(self, request: PairSchedulingRequest) -> int:
        return self.request_to_action(request, "type")

    def step(self, action):
        if isinstance(action, PairSchedulingRequest):
            return super().step(action)
        array = np.asarray(action)
        if isinstance(action, (int, np.integer)) or (array.size == 1 and np.issubdtype(array.dtype, np.integer)):
            return super().step(self.action_to_request(int(array.reshape(-1)[0]), self.action_mode))
        return super().step(action)  # legacy feature-weight vector

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._candidate_cache = None
        return super().reset(seed=seed, options=options)

    # ----- observation ----------------------------------------------------------
    def _build_observation(self) -> np.ndarray:
        return self.build_observation_for(self.action_mode)

    def build_observation_for(self, mode: str) -> np.ndarray:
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
        for row, s in enumerate(self._row_order(mode)):
            features[row, 0] = aoi[s] / (3.0 * tau)
            features[row, 1] = weights[s] / float(np.max(weights))
            features[row, 5] = provider_count[s] / 10.0
            features[row, 6] = exit_slots[s] / horizon
            candidate = candidates.get(s)
            if candidate is not None:
                features[row, 2] = 1.0
                features[row, 3] = candidate.reset_aoi_slots
                features[row, 4] = candidate.added_cycles / slot_capacity
                features[row, 7] = np.log1p(max(whittle_index(weights[s], aoi[s], candidate.reset_aoi_slots), 0.0)) / index_scale
        remaining_capacity = slot_capacity * (horizon - self.state.time_slot_index)
        global_features = np.array([
            self.state.time_slot_index / horizon,
            self.state.cpu_backlog_cycles_float / slot_capacity,
            0.5 + 0.5 * (remaining_capacity - self.state.cpu_backlog_cycles_float) / (slot_capacity * horizon),
        ])
        return np.clip(np.concatenate([features.ravel(), global_features]), 0.0, 1.0).astype(np.float32)
