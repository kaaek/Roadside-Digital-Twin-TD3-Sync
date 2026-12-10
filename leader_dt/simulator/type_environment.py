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
# Optional deadline features (deadline_features=True): per type, appended after the lookahead
# block, and two extra global features.  Their presence changes the observation size modulo
# MAX_SENSOR_TYPES (5 instead of 3 global features), which lets wrappers recognise the layout.
DEADLINE_FEATURE_COUNT: int = 3
DEADLINE_GLOBAL_FEATURE_COUNT: int = 2
DEADLINE_HORIZON_SLOTS: int = 8


ACTION_MODES: tuple[str, ...] = ("type", "rank", "drank")
RANKED_MODES: tuple[str, ...] = ("rank", "drank")


class SensorTypeSchedulingEnv(LeaderSynchronizationEnv):
    """Discrete action over sensor types, in one of two modes.

    ``action_mode="type"``: action s refreshes sensor type s; ``IDLE_ACTION`` idles.
    ``action_mode="rank"`` (hybrid with the Whittle-type index): the refreshable
    types are ranked by their index, and action k refreshes the k-th ranked type,
    so action 0 is exactly the Whittle index policy.  The observation lists the
    types in the same ranked order.
    ``action_mode="drank"`` (deadline-aware ranking): the same, except that types whose
    AoI would exceed their tau_max in the next slot are ranked first (most overdue first),
    so action 0 is exactly the deadline-aware Whittle policy.

    Observation (all in [0, 1]), one row per sensor type, padded to ``MAX_SENSOR_TYPES``:
      0 AoI / (3 tau)                       4 CPU cost of the best provider / slot capacity (clipped at 1)
      1 priority weight / max weight         5 feasible providers / 10 (clipped at 1)
      2 can be refreshed now (mask)          6 slots until the last carrier leaves Zone B / T
      3 best reset value (slots, clipped)    7 Whittle-type index, log-scaled
    Global: time progress t / T, CPU backlog / slot capacity (clipped),
    drainable margin (CPU capacity left before T_exit minus backlog) / total capacity.

    ``lookahead_slots = L > 0`` appends, per sensor type, the quality of its best
    upload in each of the next L slots (1 - min(reset value, 5) / 5, 0 if none), from the
    known vehicle motion and the expected data size: the information MPC plans
    with.  Imitation of MPC needs it (L = 4 recommended).

    ``deadline_features=True`` appends, per sensor type, the slots left before its AoI
    exceeds tau_max (/10), an overdue-next-slot flag, and the first slot within the next 8 at
    which one of its providers can be polled; and, globally, the shares of types within two
    slots of their deadline and overdue next slot.

    Evaluation wrappers call the ``*_for(mode)`` methods, so models trained in
    either mode, and with any lookahead, can be evaluated in the same environment.
    """

    def __init__(
        self,
        simulation_config: SimulationConfig | None = None,
        action_mode: str = "type",
        lookahead_slots: int = 0,
        deadline_features: bool = False,
    ) -> None:
        super().__init__(simulation_config)
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        if self.scenario.sensor_type_count > MAX_SENSOR_TYPES:
            raise ValueError(f"At most {MAX_SENSOR_TYPES} sensor types are supported.")
        self.action_mode = action_mode
        self.lookahead_slots = int(lookahead_slots)
        self.deadline_features = bool(deadline_features)
        self.action_space = spaces.Discrete(MAX_SENSOR_TYPES + 1)
        dimension = self.observation_size(self.lookahead_slots, self.deadline_features)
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

    def ranked_sensor_types(self, mode: str = "rank") -> list[int]:
        """Refreshable types by decreasing Whittle-type index (ties by type id).

        mode="drank": types whose AoI would exceed their tau_max in the next slot come first,
        most overdue (AoI - tau_max) first; the others follow by decreasing index.
        """
        values = self._whittle_values()
        if mode != "drank":
            return sorted(values, key=lambda s: (-values[s], s))
        aoi = self.state.sensor_type_aoi_slots_array
        tau = self.simulation_config.system.freshness_threshold_array(self.scenario.sensor_type_count)
        candidates = self._candidates()
        def key(s):
            urgent = aoi[s] + 1.0 > tau[s]
            return (0, -(aoi[s] - tau[s]), candidates[s].reset_aoi_slots, s) if urgent else (1, -values[s], 0.0, s)
        return sorted(values, key=key)

    def _row_order(self, mode: str) -> list[int]:
        type_count = self.scenario.sensor_type_count
        if mode == "type":
            return list(range(type_count))
        ranked = self.ranked_sensor_types(mode)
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
        if mode in RANKED_MODES:
            ranked = self.ranked_sensor_types(mode)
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
        return self.ranked_sensor_types(mode).index(sensor_type)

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

    @staticmethod
    def observation_size(lookahead_slots: int, deadline_features: bool) -> int:
        per_type = PER_TYPE_FEATURE_COUNT + int(lookahead_slots) + (DEADLINE_FEATURE_COUNT if deadline_features else 0)
        globals_ = GLOBAL_FEATURE_COUNT + (DEADLINE_GLOBAL_FEATURE_COUNT if deadline_features else 0)
        return MAX_SENSOR_TYPES * per_type + globals_

    @staticmethod
    def observation_layout_for_size(observation_size: int) -> tuple[int, bool]:
        """(lookahead length, deadline features) a model was trained with, from its observation size."""
        size = int(observation_size)
        for deadline in (False, True):
            globals_ = GLOBAL_FEATURE_COUNT + (DEADLINE_GLOBAL_FEATURE_COUNT if deadline else 0)
            if (size - globals_) % MAX_SENSOR_TYPES == 0:
                lookahead = (size - globals_) // MAX_SENSOR_TYPES - PER_TYPE_FEATURE_COUNT - (DEADLINE_FEATURE_COUNT if deadline else 0)
                if lookahead >= 0:
                    return lookahead, deadline
        raise ValueError(f"Observation size {observation_size} does not match SensorTypeSchedulingEnv.")

    @staticmethod
    def lookahead_slots_for_observation_size(observation_size: int) -> int:
        """Recover the lookahead length a model was trained with from its observation size."""
        return SensorTypeSchedulingEnv.observation_layout_for_size(observation_size)[0]

    def _forecast_upload_quality(self, lookahead_slots: int) -> np.ndarray:
        """Per type and future slot k = 1..L: quality of its best upload, 1 - min(reset, 5) / 5 (0 = none).

        Uses the known vehicle motion, the expected data size and, with Bernoulli sample
        generation, the expected age of each sensor's latest sample: the same information MPC
        plans with.  Quality = 1 - min(reset value, 5) / 5.
        """
        config = self.simulation_config
        scenario = self.scenario
        dynamics = self.dynamics
        eta = config.system.accuracy_threshold
        slot_seconds = config.system.slot_duration_seconds
        data = config.data_generation
        type_by_pair = scenario.sensor_type_index_array_by_pair()
        nominal = np.array([sensor.nominal_data_size_bits for sensor in scenario.sensor_types])
        expected_size = nominal[type_by_pair] * 0.5 * (data.low_multiplier + data.high_multiplier)
        sensing_delay = scenario.sensing_delay_slots_array_by_pair()
        quality = np.zeros((scenario.sensor_type_count, lookahead_slots))
        probability = getattr(data, "sample_generation_probability_per_slot", None)
        size_now = dynamics.get_available_data_size_bits_array(self.state)
        has_now = (size_now > 0) & ~np.isnan(self.state.pending_sample_generation_slot_array)
        age_now = np.where(has_now, dynamics.get_pending_sample_age_slots_array(self.state), 0.0)
        for k in range(1, lookahead_slots + 1):
            if self.state.time_slot_index + k >= config.system.time_horizon_slots:
                break
            future = self.state.copy()
            future.time_slot_index = self.state.time_slot_index + k
            future.vehicle_positions_meter_array = (
                self.state.vehicle_positions_meter_array + scenario.vehicle_speed_meter_per_second_array * slot_seconds * k
            )
            if probability is None:
                # Original model: a fresh sample of the expected size at every slot.
                expected_age = np.zeros(scenario.pair_count)
                available = np.ones(scenario.pair_count, dtype=bool)
                sizes = expected_size.copy()
            else:
                # Same certainty equivalent as MPC: a new sample arrives within k slots with
                # probability 1 - q^k and is then of age j < k with probability p q^j; otherwise
                # the sample held now (if any) has aged by k slots.
                q = 1.0 - probability
                partial = sum(j * probability * q ** j for j in range(k))
                arrive = 1.0 - q ** k
                expected_age = np.where(has_now, partial + q ** k * (age_now + k), partial / max(arrive, 1e-12))
                available = has_now | (arrive >= 0.5)
                sizes = np.where(has_now, size_now, expected_size)
            future.pending_sample_size_bits_array = np.where(available, sizes, 0.0)
            future.pending_sample_generation_slot_array = np.where(available, future.time_slot_index - expected_age, np.nan)
            rate = dynamics.compute_uplink_rate_array_by_pair(future)
            for pair in dynamics.get_feasible_pair_indices(future):
                reset_value = expected_age[pair] + sensing_delay[pair] + eta * sizes[pair] / (rate[pair] * slot_seconds)
                sensor_type = type_by_pair[pair]
                # 1 for an immediate fresh upload, 0 for a reset value of 5 slots or more.
                quality[sensor_type, k - 1] = max(quality[sensor_type, k - 1], 1.0 - min(reset_value, 5.0) / 5.0)
        return quality

    def build_observation_for(self, mode: str, lookahead_slots: int | None = None, deadline_features: bool | None = None) -> np.ndarray:
        config = self.simulation_config
        system = config.system
        tau_by_type = system.freshness_threshold_array(self.scenario.sensor_type_count)
        tau = float(np.max(tau_by_type))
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
        lookahead = self.lookahead_slots if lookahead_slots is None else int(lookahead_slots)
        deadline = self.deadline_features if deadline_features is None else bool(deadline_features)
        extra = DEADLINE_FEATURE_COUNT if deadline else 0
        features = np.zeros((MAX_SENSOR_TYPES, PER_TYPE_FEATURE_COUNT + lookahead + extra), dtype=np.float64)
        forecast_slots = max(lookahead, DEADLINE_HORIZON_SLOTS if deadline else 0)
        forecast = self._forecast_upload_quality(forecast_slots) if forecast_slots else None
        for row, s in enumerate(self._row_order(mode)):
            if lookahead:
                features[row, PER_TYPE_FEATURE_COUNT:PER_TYPE_FEATURE_COUNT + lookahead] = forecast[s][:lookahead]
            if deadline:
                # Deadline features: slots left before AoI exceeds tau_max (/10); whether the type
                # becomes overdue next slot; and the first slot (0 = now, k/H for k slots ahead,
                # 1 = none within H) at which a provider of the type can be polled.
                base = PER_TYPE_FEATURE_COUNT + lookahead
                features[row, base] = (tau_by_type[s] - aoi[s]) / 10.0
                features[row, base + 1] = 1.0 if aoi[s] + 1.0 > tau_by_type[s] else 0.0
                if s in candidates:
                    first = 0.0
                else:
                    ahead = np.nonzero(forecast[s][:DEADLINE_HORIZON_SLOTS] > 0.0)[0]
                    first = (ahead[0] + 1) / DEADLINE_HORIZON_SLOTS if ahead.size else 1.0
                features[row, base + 2] = first
            features[row, 0] = aoi[s] / (3.0 * tau_by_type[s])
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
        if deadline:
            slack = tau_by_type - aoi
            global_features = np.concatenate([global_features, [
                np.sum(slack <= 2.0) / type_count,       # types within two slots of their deadline
                np.sum(aoi + 1.0 > tau_by_type) / type_count,   # types overdue next slot
            ]])
        return np.clip(np.concatenate([features.ravel(), global_features]), 0.0, 1.0).astype(np.float32)
