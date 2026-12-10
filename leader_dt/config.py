"""Configuration dataclasses for the simulator."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from leader_dt import constants

@dataclass(frozen=True)
class SystemConfig:
    time_horizon_slots: int = constants.DEFAULT_TIME_HORIZON_SLOTS
    slot_duration_seconds: float = constants.DEFAULT_SLOT_DURATION_SECONDS
    vehicle_count: int = constants.DEFAULT_VEHICLE_COUNT
    sensor_type_count: int = constants.DEFAULT_SENSOR_TYPE_COUNT
    sensors_per_vehicle: int = constants.DEFAULT_SENSORS_PER_VEHICLE
    freshness_threshold_slots: int = constants.DEFAULT_FRESHNESS_THRESHOLD_SLOTS
    # Optional maximum AoI per sensor type (slots), in sensor-type order.  None (default):
    # freshness_threshold_slots for every type, i.e. the original model.
    freshness_threshold_by_type: tuple | None = None

    def freshness_threshold_array(self, type_count: int):
        """tau_max of every sensor type as an array of length type_count."""
        import numpy as np
        if self.freshness_threshold_by_type is None:
            return np.full(int(type_count), float(self.freshness_threshold_slots))
        values = np.asarray(self.freshness_threshold_by_type, dtype=np.float64)
        if values.size < type_count:
            raise ValueError(f"freshness_threshold_by_type has {values.size} values; {type_count} sensor types are used.")
        return values[: int(type_count)]
    accuracy_threshold: float = constants.DEFAULT_ACCURACY_THRESHOLD
    leader_cpu_frequency_cycles_per_second: float = constants.DEFAULT_LEADER_CPU_FREQUENCY_CYCLES_PER_SECOND
    include_leader_as_provider: bool = False

@dataclass(frozen=True)
class CommunicationConfig:
    uplink_bandwidth_hz: float = constants.DEFAULT_UPLINK_BANDWIDTH_HZ
    max_transmit_power_watt: float = constants.DEFAULT_V2L_MAX_TRANSMIT_POWER_WATT
    noise_power_spectral_density_watt_per_hz: float = constants.DEFAULT_NOISE_POWER_SPECTRAL_DENSITY_WATT_PER_HZ
    pathloss_exponent: float = constants.DEFAULT_UPLINK_PATHLOSS_EXPONENT
    reference_distance_meter: float = constants.REFERENCE_DISTANCE_METER
    carrier_frequency_ghz: float = constants.DEFAULT_CARRIER_FREQUENCY_GHZ
    shadowing_std_db: float = constants.DEFAULT_SHADOWING_STD_DB

@dataclass(frozen=True)
class RoadConfig:
    lane_length_meter: float = constants.DEFAULT_LANE_LENGTH_METER
    defective_zone_start_meter: float = constants.DEFAULT_DEFECTIVE_ZONE_START_METER
    defective_zone_end_meter: float = constants.DEFAULT_DEFECTIVE_ZONE_END_METER
    vehicle_speed_meter_per_second: float = constants.DEFAULT_VEHICLE_SPEED_METER_PER_SECOND
    vehicle_speed_jitter_std_meter_per_second: float = constants.DEFAULT_VEHICLE_SPEED_JITTER_STD_METER_PER_SECOND
    vehicle_entry_probability_per_slot: float = constants.DEFAULT_VEHICLE_ENTRY_PROBABILITY_PER_SLOT

@dataclass(frozen=True)
class DataGenerationConfig:
    low_multiplier: float = constants.DEFAULT_DATA_SIZE_LOW_MULTIPLIER
    high_multiplier: float = constants.DEFAULT_DATA_SIZE_HIGH_MULTIPLIER
    sample_arrival_rate_per_slot: float | None = constants.DEFAULT_SAMPLE_ARRIVAL_RATE_PER_SLOT
    sample_generation_probability_per_slot: float | None = constants.DEFAULT_SAMPLE_GENERATION_PROBABILITY_PER_SLOT

@dataclass(frozen=True)
class SimulationConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    road: RoadConfig = field(default_factory=RoadConfig)
    data_generation: DataGenerationConfig = field(default_factory=DataGenerationConfig)
    random_seed: int | None = None

    def leader_exit_slot(self) -> int:
        """Slot T_exit at which the leader leaves Zone B.

        The leader starts at the zone entry and drives at the nominal speed, so
        T_exit = ceil(zone length / (v * zeta)).
        """
        zone_length_meter = self.road.defective_zone_end_meter - self.road.defective_zone_start_meter
        meters_per_slot = self.road.vehicle_speed_meter_per_second * self.system.slot_duration_seconds
        return int(math.ceil(zone_length_meter / meters_per_slot - 1.0e-9))

    def with_horizon_at_leader_exit(self) -> "SimulationConfig":
        """Return a copy whose horizon |T| equals the leader's exit slot T_exit."""
        return replace(self, system=replace(self.system, time_horizon_slots=self.leader_exit_slot()))

@dataclass(frozen=True)
class Td3TrainingConfig:
    """Stable-Baselines3 TD3 hyperparameters and logging controls."""

    total_timesteps: int = constants.DEFAULT_TOTAL_TIMESTEPS
    learning_rate: float = constants.DEFAULT_LEARNING_RATE
    learning_starts: int = constants.DEFAULT_LEARNING_STARTS
    buffer_size: int = constants.DEFAULT_BUFFER_SIZE
    batch_size: int = constants.DEFAULT_BATCH_SIZE
    gamma: float = constants.DEFAULT_GAMMA
    tau: float = constants.DEFAULT_TAU
    policy_delay: int = constants.DEFAULT_POLICY_DELAY
    train_frequency_steps: int = constants.DEFAULT_TRAIN_FREQUENCY_STEPS
    gradient_steps: int = constants.DEFAULT_GRADIENT_STEPS
    action_noise_sigma: float = constants.DEFAULT_ACTION_NOISE_SIGMA
    target_policy_noise: float = constants.DEFAULT_TARGET_POLICY_NOISE
    target_noise_clip: float = constants.DEFAULT_TARGET_NOISE_CLIP
    tensorboard_log_directory: str = constants.DEFAULT_TENSORBOARD_LOG_DIRECTORY
    monitor_log_directory: str = constants.DEFAULT_MONITOR_LOG_DIRECTORY
    checkpoint_frequency_steps: int = constants.DEFAULT_TD3_CHECKPOINT_FREQUENCY_STEPS
    checkpoint_output_directory: str = constants.DEFAULT_TD3_CHECKPOINT_OUTPUT_DIRECTORY
    actor_hidden_layers: tuple[int, int] = constants.DEFAULT_ACTOR_HIDDEN_LAYERS
    critic_hidden_layers: tuple[int, int] = constants.DEFAULT_CRITIC_HIDDEN_LAYERS
    device: str = constants.DEFAULT_DEVICE


@dataclass(frozen=True)
class Td3ConvergenceTrainingConfig:
    """Controls evaluation-driven TD3 training and early stopping.

    The values live in ``leader_dt.constants`` so training scripts can be
    changed from one place without scattering experiment parameters.
    """

    eval_frequency_steps: int = constants.DEFAULT_TD3_CONVERGENCE_EVAL_FREQUENCY_STEPS
    evaluation_episode_count: int = constants.DEFAULT_TD3_CONVERGENCE_EVALUATION_EPISODES
    patience_evaluation_count: int = constants.DEFAULT_TD3_CONVERGENCE_PATIENCE_EVALUATIONS
    minimum_training_timesteps: int = constants.DEFAULT_TD3_CONVERGENCE_MINIMUM_TIMESTEPS
    maximum_training_timesteps: int = constants.DEFAULT_TD3_CONVERGENCE_MAXIMUM_TIMESTEPS
    minimum_reward_improvement_float: float = constants.DEFAULT_TD3_CONVERGENCE_MINIMUM_REWARD_IMPROVEMENT
    evaluation_seed_start: int = constants.DEFAULT_TD3_CONVERGENCE_EVALUATION_SEED_START
    sb3_log_interval: int = constants.DEFAULT_TD3_CONVERGENCE_SB3_LOG_INTERVAL
    output_directory: str = constants.DEFAULT_TD3_CONVERGENCE_OUTPUT_DIRECTORY
    best_model_name: str = constants.DEFAULT_TD3_CONVERGENCE_BEST_MODEL_NAME
    latest_model_name: str = constants.DEFAULT_TD3_CONVERGENCE_LATEST_MODEL_NAME
    checkpoint_frequency_steps: int = constants.DEFAULT_TD3_CHECKPOINT_FREQUENCY_STEPS

@dataclass(frozen=True)
class PpoTrainingConfig:
    """Stable-Baselines3 PPO hyperparameters and logging controls."""

    total_timesteps: int = constants.DEFAULT_PPO_TOTAL_TIMESTEPS
    learning_rate: float = constants.DEFAULT_PPO_LEARNING_RATE
    n_steps: int = constants.DEFAULT_PPO_N_STEPS
    batch_size: int = constants.DEFAULT_PPO_BATCH_SIZE
    n_epochs: int = constants.DEFAULT_PPO_N_EPOCHS
    gamma: float = constants.DEFAULT_PPO_GAMMA
    gae_lambda: float = constants.DEFAULT_PPO_GAE_LAMBDA
    clip_range: float = constants.DEFAULT_PPO_CLIP_RANGE
    ent_coef: float = constants.DEFAULT_PPO_ENT_COEF
    vf_coef: float = constants.DEFAULT_PPO_VF_COEF
    max_grad_norm: float = constants.DEFAULT_PPO_MAX_GRAD_NORM
    log_std_init: float = constants.DEFAULT_PPO_LOG_STD_INIT
    tensorboard_log_directory: str = constants.DEFAULT_PPO_TENSORBOARD_LOG_DIRECTORY
    monitor_log_directory: str = constants.DEFAULT_PPO_MONITOR_LOG_DIRECTORY
    checkpoint_frequency_steps: int = constants.DEFAULT_PPO_CHECKPOINT_FREQUENCY_STEPS
    checkpoint_output_directory: str = constants.DEFAULT_PPO_CHECKPOINT_OUTPUT_DIRECTORY
    actor_hidden_layers: tuple[int, int] = constants.DEFAULT_ACTOR_HIDDEN_LAYERS
    critic_hidden_layers: tuple[int, int] = constants.DEFAULT_CRITIC_HIDDEN_LAYERS
    device: str = constants.DEFAULT_DEVICE


@dataclass(frozen=True)
class PpoConvergenceTrainingConfig:
    """Controls evaluation-driven PPO training and early stopping."""

    eval_frequency_steps: int = constants.DEFAULT_PPO_CONVERGENCE_EVAL_FREQUENCY_STEPS
    evaluation_episode_count: int = constants.DEFAULT_PPO_CONVERGENCE_EVALUATION_EPISODES
    patience_evaluation_count: int = constants.DEFAULT_PPO_CONVERGENCE_PATIENCE_EVALUATIONS
    minimum_training_timesteps: int = constants.DEFAULT_PPO_CONVERGENCE_MINIMUM_TIMESTEPS
    maximum_training_timesteps: int = constants.DEFAULT_PPO_CONVERGENCE_MAXIMUM_TIMESTEPS
    minimum_reward_improvement_float: float = constants.DEFAULT_PPO_CONVERGENCE_MINIMUM_REWARD_IMPROVEMENT
    evaluation_seed_start: int = constants.DEFAULT_PPO_CONVERGENCE_EVALUATION_SEED_START
    sb3_log_interval: int = constants.DEFAULT_PPO_CONVERGENCE_SB3_LOG_INTERVAL
    output_directory: str = constants.DEFAULT_PPO_CONVERGENCE_OUTPUT_DIRECTORY
    best_model_name: str = constants.DEFAULT_PPO_CONVERGENCE_BEST_MODEL_NAME
    latest_model_name: str = constants.DEFAULT_PPO_CONVERGENCE_LATEST_MODEL_NAME
    checkpoint_frequency_steps: int = constants.DEFAULT_PPO_CHECKPOINT_FREQUENCY_STEPS


@dataclass(frozen=True)
class MonteCarloConfig:
    trial_count: int = constants.DEFAULT_MONTE_CARLO_TRIAL_COUNT
    seed_start: int = constants.DEFAULT_SEED_START

@dataclass(frozen=True)
class SensitivityConfig:
    trial_count_per_point: int = constants.DEFAULT_TRIAL_COUNT_PER_SLOT


def with_freshness_thresholds(simulation_config: "SimulationConfig", thresholds: str | None) -> "SimulationConfig":
    """Return the config with per-sensor-type tau_max from a comma-separated string
    (e.g. "5,5,15,10,30,5,30,30"); None or "" leaves it unchanged (same tau_max for all types)."""
    from dataclasses import replace as _replace
    if not thresholds:
        return simulation_config
    values = tuple(float(value) for value in str(thresholds).split(",") if value.strip())
    return _replace(simulation_config, system=_replace(simulation_config.system, freshness_threshold_by_type=values))
