"""Greedy exact-pair baselines for leader-assisted DT synchronization.

The primary Greedy policy is CPU-aware: it uses weighted AoI as the urgency
term and subtracts a normalized CPU-backlog penalty.  The Greedy variants also
maintain an episode-level supplier blacklist.  If a selected vehicle-sensor
pair requires at least as much service time as the carrier vehicle has left in
Zone B, that vehicle is no longer accepted as a supplier for that specific
sensor type for the rest of the episode.
"""
from __future__ import annotations

import numpy as np

from leader_dt import constants
from leader_dt.domain.sensor_pairs import SensorVehiclePair
from leader_dt.simulator.action import PairSchedulingRequest
from leader_dt.simulator.environment import LeaderSynchronizationEnv


class _EpisodeSupplierBlacklistMixin:
    """Track vehicle-sensor supplier exclusions for one rollout episode."""

    def _initialize_supplier_blacklist(self) -> None:
        self._blacklisted_vehicle_sensor_pairs: set[tuple[int, int]] = set()
        self._active_environment_id: int | None = None
        self._last_seen_time_slot_index: int | None = None

    def _prepare_episode_state(self, environment: LeaderSynchronizationEnv) -> None:
        """Clear persistent exclusions when a new episode/environment starts."""
        if environment.state is None:
            raise RuntimeError("Environment must be reset before selecting an action.")

        environment_id = id(environment)
        time_slot_index = int(environment.state.time_slot_index)
        is_new_environment = self._active_environment_id != environment_id
        is_episode_restart = (
            time_slot_index == 0
            and self._last_seen_time_slot_index is not None
            and self._last_seen_time_slot_index != 0
        )

        if is_new_environment or is_episode_restart:
            self._blacklisted_vehicle_sensor_pairs.clear()

        self._active_environment_id = environment_id
        self._last_seen_time_slot_index = time_slot_index

    def _is_pair_blacklisted(self, pair: SensorVehiclePair) -> bool:
        return (int(pair.vehicle_id), int(pair.sensor_type_id)) in self._blacklisted_vehicle_sensor_pairs

    def _blacklist_pair_for_rest_of_episode(self, pair: SensorVehiclePair) -> None:
        self._blacklisted_vehicle_sensor_pairs.add((int(pair.vehicle_id), int(pair.sensor_type_id)))

    def _filter_blacklisted_pairs(
        self,
        environment: LeaderSynchronizationEnv,
        feasible_pair_indices: list[int],
    ) -> list[int]:
        """Remove vehicle-sensor pairs blacklisted by previous failed service checks."""
        eligible_pair_indices: list[int] = []
        for pair_index in feasible_pair_indices:
            pair = environment.scenario.sensor_pair_index.get_pair(int(pair_index))
            if not self._is_pair_blacklisted(pair):
                eligible_pair_indices.append(int(pair_index))
        return eligible_pair_indices

    def _blacklist_if_selected_pair_cannot_finish_before_exit(
        self,
        environment: LeaderSynchronizationEnv,
        selected_pair_index: int,
        requested_accuracy_fraction: float,
        available_data_size_bits_array: np.ndarray,
        uplink_capacity_bits_array: np.ndarray,
        uplink_rate_bits_per_second_array: np.ndarray,
        cpu_cycles_per_bit_array: np.ndarray,
    ) -> None:
        """Persistently exclude the selected supplier if service time is too long.

        The current selected refresh attempt is still returned to the simulator.
        The exclusion affects only future time slots in the same episode.
        """
        selected_pair_index = int(selected_pair_index)
        collected_bits_float = self._estimate_collected_bits_for_pair(
            pair_index=selected_pair_index,
            requested_accuracy_fraction=requested_accuracy_fraction,
            available_data_size_bits_array=available_data_size_bits_array,
            uplink_capacity_bits_array=uplink_capacity_bits_array,
        )
        if collected_bits_float <= 0.0:
            return

        pair = environment.scenario.sensor_pair_index.get_pair(selected_pair_index)
        if self._service_time_exceeds_or_matches_time_until_zone_exit(
            environment=environment,
            pair=pair,
            pair_index=selected_pair_index,
            collected_bits_float=collected_bits_float,
            uplink_rate_bits_per_second_array=uplink_rate_bits_per_second_array,
            cpu_cycles_per_bit_array=cpu_cycles_per_bit_array,
        ):
            self._blacklist_pair_for_rest_of_episode(pair)

    @staticmethod
    def _estimate_collected_bits_for_pair(
        pair_index: int,
        requested_accuracy_fraction: float,
        available_data_size_bits_array: np.ndarray,
        uplink_capacity_bits_array: np.ndarray,
    ) -> float:
        requested_bits_float = float(
            requested_accuracy_fraction * available_data_size_bits_array[int(pair_index)]
        )
        return float(
            min(
                requested_bits_float,
                float(available_data_size_bits_array[int(pair_index)]),
                float(uplink_capacity_bits_array[int(pair_index)]),
            )
        )

    @staticmethod
    def _service_time_exceeds_or_matches_time_until_zone_exit(
        environment: LeaderSynchronizationEnv,
        pair: SensorVehiclePair,
        pair_index: int,
        collected_bits_float: float,
        uplink_rate_bits_per_second_array: np.ndarray,
        cpu_cycles_per_bit_array: np.ndarray,
    ) -> bool:
        vehicle_id = int(pair.vehicle_id)
        vehicle_position_meter = float(environment.state.vehicle_positions_meter_array[vehicle_id])
        vehicle_speed_meter_per_second = float(environment.scenario.vehicle_speed_meter_per_second_array[vehicle_id])
        distance_to_zone_exit_meter = max(
            0.0,
            float(environment.simulation_config.road.defective_zone_end_meter) - vehicle_position_meter,
        )
        if vehicle_speed_meter_per_second <= constants.EPSILON_FLOAT:
            time_until_vehicle_exits_zone_float = float("inf")
        else:
            time_until_vehicle_exits_zone_float = distance_to_zone_exit_meter / vehicle_speed_meter_per_second

        uplink_rate_bits_per_second_float = max(
            float(uplink_rate_bits_per_second_array[int(pair_index)]),
            constants.EPSILON_FLOAT,
        )
        upload_time_seconds_float = collected_bits_float / uplink_rate_bits_per_second_float

        cpu_cycles_per_bit_float = max(float(cpu_cycles_per_bit_array[int(pair_index)]), constants.EPSILON_FLOAT)
        processing_capacity_bits_per_second_float = (
            float(environment.simulation_config.system.leader_cpu_frequency_cycles_per_second)
            / cpu_cycles_per_bit_float
        )
        processing_time_seconds_float = collected_bits_float / max(
            processing_capacity_bits_per_second_float,
            constants.EPSILON_FLOAT,
        )
        service_time_seconds_float = upload_time_seconds_float + processing_time_seconds_float
        return service_time_seconds_float >= time_until_vehicle_exits_zone_float


class GreedyWeightedAoiPolicy(_EpisodeSupplierBlacklistMixin):
    """Select a feasible pair using CPU-aware weighted-AoI urgency.

    For each feasible sensor-vehicle pair ``i`` at slot ``t``, the policy
    computes

    ``score(i,t) = w_s A_s(t) - lambda_cpu * max(0, B(t)+C_i(t)-F*Delta) / (F*Delta)``

    where ``w_s`` is the priority weight of the sensor type, ``A_s(t)`` is the
    sensor-type AoI in slots, ``B(t)`` is the current CPU backlog in cycles,
    ``C_i(t)`` is the estimated added CPU cycles for the candidate upload, and
    ``F*Delta`` is the per-slot CPU capacity in cycles.  If the selected pair's
    service time is at least the time left before its carrier exits Zone B, that
    vehicle-sensor pair is blacklisted for the rest of the episode.
    """

    def __init__(
        self,
        lambda_cpu: float = constants.DEFAULT_GREEDY_CPU_LAMBDA,
        requested_accuracy_fraction: float = constants.DEFAULT_GREEDY_REQUESTED_ACCURACY_FRACTION,
    ) -> None:
        """Create a CPU-aware Greedy policy."""
        self.lambda_cpu = float(lambda_cpu)
        self.requested_accuracy_fraction = float(np.clip(requested_accuracy_fraction, 0.0, 1.0))
        self._initialize_supplier_blacklist()

    def select_action(self, environment: LeaderSynchronizationEnv) -> PairSchedulingRequest:
        """Return the CPU-aware Greedy decision for the current environment state."""
        self._prepare_episode_state(environment)

        feasible_pair_indices = environment.dynamics.get_feasible_pair_indices(environment.state)
        eligible_pair_indices = self._filter_blacklisted_pairs(environment, feasible_pair_indices)

        if not eligible_pair_indices or self.requested_accuracy_fraction <= 0.0:
            return self._fallback_request(feasible_pair_indices)

        shared_arrays = self._build_shared_scoring_arrays(environment)
        scores = np.full(environment.scenario.pair_count, -np.inf, dtype=np.float64)
        for pair_index in eligible_pair_indices:
            scores[int(pair_index)] = self._score_pair(
                environment=environment,
                pair_index=int(pair_index),
                **shared_arrays,
            )

        eligible_pair_indices_array = np.asarray(eligible_pair_indices, dtype=int)
        selected_pair_index = int(eligible_pair_indices_array[np.argmax(scores[eligible_pair_indices_array])])
        self._blacklist_if_selected_pair_cannot_finish_before_exit(
            environment=environment,
            selected_pair_index=selected_pair_index,
            requested_accuracy_fraction=self.requested_accuracy_fraction,
            available_data_size_bits_array=shared_arrays["available_data_size_bits_array"],
            uplink_capacity_bits_array=shared_arrays["uplink_capacity_bits_array"],
            uplink_rate_bits_per_second_array=shared_arrays["uplink_rate_bits_per_second_array"],
            cpu_cycles_per_bit_array=shared_arrays["cpu_cycles_per_bit_array"],
        )
        return PairSchedulingRequest(selected_pair_index, self.requested_accuracy_fraction)

    def _fallback_request(self, feasible_pair_indices: list[int]) -> PairSchedulingRequest:
        """Decision when no eligible pair remains.

        Matches the earlier one-hot action encoding, whose all-zero pair scores
        made the decoder schedule the first feasible pair even if blacklisted.
        """
        if not feasible_pair_indices or self.requested_accuracy_fraction <= 0.0:
            return PairSchedulingRequest(None, self.requested_accuracy_fraction)
        return PairSchedulingRequest(int(feasible_pair_indices[0]), self.requested_accuracy_fraction)

    def _build_shared_scoring_arrays(self, environment: LeaderSynchronizationEnv) -> dict[str, np.ndarray | float]:
        uplink_rate_bits_per_second_array = environment.dynamics.compute_uplink_rate_array_by_pair(environment.state)
        return {
            "priority_weight_array_by_sensor_type": environment.scenario.priority_weight_array_by_sensor_type(),
            "sensor_type_aoi_slots_array": environment.state.sensor_type_aoi_slots_array,
            "available_data_size_bits_array": environment.dynamics.get_available_data_size_bits_array(environment.state),
            "uplink_rate_bits_per_second_array": uplink_rate_bits_per_second_array,
            "uplink_capacity_bits_array": uplink_rate_bits_per_second_array
            * environment.simulation_config.system.slot_duration_seconds,
            "cpu_cycles_per_bit_array": environment.scenario.cpu_cycles_per_bit_array_by_pair(),
            "slot_cpu_capacity_cycles_float": self._compute_slot_cpu_capacity_cycles(environment),
            "current_cpu_backlog_cycles_float": float(environment.state.cpu_backlog_cycles_float),
        }

    def _score_pair(
        self,
        environment: LeaderSynchronizationEnv,
        pair_index: int,
        priority_weight_array_by_sensor_type: np.ndarray,
        sensor_type_aoi_slots_array: np.ndarray,
        available_data_size_bits_array: np.ndarray,
        uplink_rate_bits_per_second_array: np.ndarray,
        uplink_capacity_bits_array: np.ndarray,
        cpu_cycles_per_bit_array: np.ndarray,
        slot_cpu_capacity_cycles_float: float,
        current_cpu_backlog_cycles_float: float,
    ) -> float:
        pair = environment.scenario.sensor_pair_index.get_pair(pair_index)
        sensor_type_id = int(pair.sensor_type_id)
        urgency_score_float = (
            priority_weight_array_by_sensor_type[sensor_type_id]
            * sensor_type_aoi_slots_array[sensor_type_id]
        )
        estimated_added_cycles_float = self._estimate_added_cpu_cycles_for_pair(
            pair_index=pair_index,
            requested_accuracy_fraction=self.requested_accuracy_fraction,
            available_data_size_bits_array=available_data_size_bits_array,
            uplink_capacity_bits_array=uplink_capacity_bits_array,
            cpu_cycles_per_bit_array=cpu_cycles_per_bit_array,
        )
        normalized_predicted_backlog_float = max(
            0.0,
            current_cpu_backlog_cycles_float
            + estimated_added_cycles_float
            - slot_cpu_capacity_cycles_float,
        ) / max(slot_cpu_capacity_cycles_float, constants.EPSILON_FLOAT)
        return float(urgency_score_float - self.lambda_cpu * normalized_predicted_backlog_float)

    @staticmethod
    def _compute_slot_cpu_capacity_cycles(environment: LeaderSynchronizationEnv) -> float:
        """Return the number of CPU cycles available during one scheduling slot."""
        system_config = environment.simulation_config.system
        return float(
            system_config.leader_cpu_frequency_cycles_per_second
            * system_config.slot_duration_seconds
        )

    @staticmethod
    def _estimate_added_cpu_cycles_for_pair(
        pair_index: int,
        requested_accuracy_fraction: float,
        available_data_size_bits_array: np.ndarray,
        uplink_capacity_bits_array: np.ndarray,
        cpu_cycles_per_bit_array: np.ndarray,
    ) -> float:
        """Estimate CPU cycles added if ``pair_index`` is scheduled now."""
        estimated_collected_bits_float = _EpisodeSupplierBlacklistMixin._estimate_collected_bits_for_pair(
            pair_index=pair_index,
            requested_accuracy_fraction=requested_accuracy_fraction,
            available_data_size_bits_array=available_data_size_bits_array,
            uplink_capacity_bits_array=uplink_capacity_bits_array,
        )
        return float(estimated_collected_bits_float * cpu_cycles_per_bit_array[int(pair_index)])


class ProximityGreedyPolicy:
    """Poll the closest sensor that satisfies the constraints.

    Among the pairs that can be scheduled now (carrier in Zone B, holding a sample, link
    carrying eta_acc of it: 4d, 4f, 4g) and whose CPU work can still be processed before
    T_exit (4e), pick the one whose vehicle is closest to the leader.  To respect the
    freshness constraint (4b), sensor types whose AoI would exceed tau_max in the next
    slot are served first: if any exist, the closest pair among those types is chosen.
    Uploads eta_acc of the sample.
    """

    def select_action(self, environment) -> PairSchedulingRequest:
        system = environment.simulation_config.system
        state = environment.state
        dynamics = environment.dynamics
        scenario = environment.scenario
        accuracy = system.accuracy_threshold
        feasible = dynamics.get_feasible_pair_indices(state)
        size = dynamics.get_available_data_size_bits_array(state)
        cycles_per_bit = scenario.cpu_cycles_per_bit_array_by_pair()
        capacity_left = (system.leader_cpu_frequency_cycles_per_second * system.slot_duration_seconds
                         * (system.time_horizon_slots - state.time_slot_index) - state.cpu_backlog_cycles_float)
        feasible = [p for p in feasible if accuracy * size[p] * cycles_per_bit[p] <= capacity_left + 1.0e-6]
        if not feasible:
            return PairSchedulingRequest(None, accuracy)
        distance = dynamics.compute_distance_array_by_pair(state)
        sensor_type = scenario.sensor_type_index_array_by_pair()
        aoi = state.sensor_type_aoi_slots_array
        tau = system.freshness_threshold_array(len(aoi))
        urgent = [p for p in feasible if aoi[sensor_type[p]] + 1.0 > tau[sensor_type[p]]]
        pool = urgent or feasible
        chosen = min(pool, key=lambda p: (distance[p], -aoi[sensor_type[p]]))
        return PairSchedulingRequest(int(chosen), accuracy)


class GreedyMaxAoiPolicy:
    """Select a feasible pair of the sensor type with the largest AoI (first such pair found)
    and upload eta_acc of its sample."""

    def select_action(self, environment: LeaderSynchronizationEnv) -> PairSchedulingRequest:
        """Return the max-AoI Greedy decision for the current environment state."""
        if environment.state is None:
            raise RuntimeError("Environment must be reset before selecting an action.")
        feasible = environment.dynamics.get_feasible_pair_indices(environment.state)
        if not feasible:
            return PairSchedulingRequest(None, environment.simulation_config.system.accuracy_threshold)
        sensor_type_aoi = environment.state.sensor_type_aoi_slots_array
        scores = np.zeros(environment.scenario.pair_count, dtype=np.float64)
        for pair in environment.scenario.sensor_pair_index.pairs:
            scores[int(pair.pair_id)] = sensor_type_aoi[int(pair.sensor_type_id)]
        selected_pair = int(feasible[int(np.argmax(scores[feasible]))])
        return PairSchedulingRequest(selected_pair, environment.simulation_config.system.accuracy_threshold)


class GreedyMaxAoiBestProviderPolicy:
    """Refresh the sensor type with the largest AoI through its best provider: the CPU-safe
    feasible pair with the smallest reset value (freshest sample, fastest upload)."""

    def select_action(self, environment) -> PairSchedulingRequest:
        from leader_dt.simulator.provider_rule import best_provider_by_sensor_type
        accuracy = environment.simulation_config.system.accuracy_threshold
        candidates = best_provider_by_sensor_type(environment, cpu_guard=True)
        if not candidates:
            return PairSchedulingRequest(None, accuracy)
        aoi = environment.state.sensor_type_aoi_slots_array
        chosen = max(candidates.values(), key=lambda c: (aoi[c.sensor_type_index], -c.reset_aoi_slots))
        return PairSchedulingRequest(chosen.pair_index, accuracy)


class WeightedGreedyBestProviderPolicy:
    """Refresh the sensor type with the largest w_s * A_s through its best provider (the CPU-safe
    feasible pair with the smallest reset value: freshest sample, fastest upload).

    deadline_aware=True: sensor types whose AoI would exceed their tau_max in the next slot are
    served first (the most overdue relative to its own tau_max).
    """

    def __init__(self, deadline_aware: bool = False) -> None:
        self.deadline_aware = bool(deadline_aware)

    def select_action(self, environment) -> PairSchedulingRequest:
        from leader_dt.simulator.provider_rule import best_provider_by_sensor_type
        system = environment.simulation_config.system
        accuracy = system.accuracy_threshold
        candidates = best_provider_by_sensor_type(environment, cpu_guard=True)
        if not candidates:
            return PairSchedulingRequest(None, accuracy)
        weights = environment.scenario.priority_weight_array_by_sensor_type()
        aoi = environment.state.sensor_type_aoi_slots_array
        if self.deadline_aware:
            tau = system.freshness_threshold_array(len(aoi))
            urgent = [c for c in candidates.values() if aoi[c.sensor_type_index] + 1.0 > tau[c.sensor_type_index]]
            if urgent:
                chosen = max(urgent, key=lambda c: (aoi[c.sensor_type_index] - tau[c.sensor_type_index], -c.reset_aoi_slots))
                return PairSchedulingRequest(chosen.pair_index, accuracy)
        chosen = max(candidates.values(), key=lambda c: (weights[c.sensor_type_index] * aoi[c.sensor_type_index], -c.reset_aoi_slots))
        return PairSchedulingRequest(chosen.pair_index, accuracy)
