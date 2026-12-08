"""Parameter sensitivity experiment interface."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from leader_dt.config import SimulationConfig
from leader_dt.evaluation.monte_carlo import MonteCarloEvaluator, MonteCarloResult

@dataclass(frozen=True)
class SensitivityPointResult:
    parameter_name: str
    parameter_value: object
    policy_results: dict

class SensitivityEvaluator:
    def __init__(self, base_simulation_config) -> None:
        self.base_simulation_config = base_simulation_config

    def run_sweep(self, parameter_name: str, parameter_values: list, policy_dictionary: dict[str, object]) -> list[SensitivityPointResult]:
        return self.run_sweep_with_trials(
            parameter_name=parameter_name,
            parameter_values=parameter_values,
            policy_dictionary=policy_dictionary,
            trial_count=1,
            seed_start=1,
        )

    def run_sweep_with_trials(
        self,
        parameter_name: str,
        parameter_values: list,
        policy_dictionary: dict[str, object],
        trial_count: int,
        seed_start: int = 1,
    ) -> list[SensitivityPointResult]:
        results: list[SensitivityPointResult] = []
        for parameter_value in parameter_values:
            simulation_config = self.build_config_with_parameter_value(parameter_name, parameter_value)
            environment_factory = self.make_environment_factory(simulation_config)
            monte_carlo_evaluator = MonteCarloEvaluator(trial_count=trial_count, seed_start=seed_start)
            policy_results = monte_carlo_evaluator.evaluate_policy_dictionary(policy_dictionary, environment_factory)
            results.append(
                SensitivityPointResult(
                    parameter_name=parameter_name,
                    parameter_value=parameter_value,
                    policy_results=policy_results,
                )
            )
        return results

    def make_environment_factory(self, simulation_config: SimulationConfig):
        from leader_dt.simulator.type_environment import SensorTypeSchedulingEnv

        # Same dynamics as LeaderSynchronizationEnv; accepts every policy's actions.
        def environment_factory() -> SensorTypeSchedulingEnv:
            return SensorTypeSchedulingEnv(simulation_config)

        return environment_factory

    def build_config_with_parameter_value(self, parameter_name: str, parameter_value: Any) -> SimulationConfig:
        name = self._normalize_parameter_name(parameter_name)
        config = self.base_simulation_config
        if name.startswith("system."):
            field_name = name.split(".", 1)[1]
            return replace(config, system=replace(config.system, **{field_name: parameter_value}))
        if name.startswith("communication."):
            field_name = name.split(".", 1)[1]
            return replace(config, communication=replace(config.communication, **{field_name: parameter_value}))
        if name.startswith("road."):
            field_name = name.split(".", 1)[1]
            updated_config = replace(config, road=replace(config.road, **{field_name: parameter_value}))
            # A new speed changes when the leader exits Zone B, so the horizon follows.
            return updated_config.with_horizon_at_leader_exit()
        if name.startswith("data_generation."):
            field_name = name.split(".", 1)[1]
            return replace(config, data_generation=replace(config.data_generation, **{field_name: parameter_value}))
        if name == "zone_size_meter":
            # The leader still enters at the zone start; the horizon becomes its exit slot.
            start_meter = config.road.defective_zone_start_meter
            return replace(
                config,
                road=replace(
                    config.road,
                    defective_zone_end_meter=start_meter + float(parameter_value),
                    lane_length_meter=max(config.road.lane_length_meter, start_meter + float(parameter_value)),
                ),
            ).with_horizon_at_leader_exit()
        raise ValueError(f"Unsupported sensitivity parameter: {parameter_name}")

    def _normalize_parameter_name(self, parameter_name: str) -> str:
        alias_dictionary = {
            "vehicle_count": "system.vehicle_count",
            "sensor_type_count": "system.sensor_type_count",
            "sensors_per_vehicle": "system.sensors_per_vehicle",
            "time_horizon_slots": "system.time_horizon_slots",
            "freshness_threshold_slots": "system.freshness_threshold_slots",
            "accuracy_threshold": "system.accuracy_threshold",
            "uplink_bandwidth_hz": "communication.uplink_bandwidth_hz",
            "vehicle_speed_meter_per_second": "road.vehicle_speed_meter_per_second",
            "zone_size_meter": "zone_size_meter",
            "data_size_low_multiplier": "data_generation.low_multiplier",
            "data_size_high_multiplier": "data_generation.high_multiplier",
            "sample_arrival_rate": "data_generation.sample_arrival_rate_per_slot",
        }
        return alias_dictionary.get(parameter_name, parameter_name)
