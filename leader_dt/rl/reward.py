"""Training reward aligned with the paper's objective (4a) and constraints (4b), (4e).

r(t) = - weighted AoI / tau_max                                   (objective 4a)
       - c_f * sum_s w_s (max(0, A_s - tau_max) / tau_max)^2 / W  (constraint 4b)
       - c_C * log(1 + undrainable backlog / (f_L^max zeta))       (constraint 4e)

The undrainable backlog is the part of C(t) that the CPU can no longer process
in the slots left before T_exit, max(0, C(t) - f_L^max zeta (T - t)).  It is zero
while the backlog can still be cleared and equals C(T) at the last slot, so the
agent is warned as soon as constraint 4e becomes impossible, not only at the end.
Constraints 4c, 4d, 4f and 4g hold by construction (see ``simulator/action.py``
and ``LeaderSynchronizationDynamics.get_feasible_pair_indices``), so they need
no penalty.  Reported metrics stay count-based and are not affected.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from leader_dt import constants
from leader_dt.config import SimulationConfig
from leader_dt.evaluation.penalized_objective import (
    DEFAULT_SMOOTH_REWARD_PENALTY_WEIGHTS,
    SmoothRewardPenaltyWeights,
    log1p_backlog_penalty,
)
from leader_dt.simulator.action import SchedulingAction
from leader_dt.simulator.state import SimulationState


@dataclass(frozen=True)
class RewardComponents:
    """Additive reward components used only for training-time feedback."""

    weighted_aoi_penalty: float
    freshness_slack_penalty: float
    undrainable_cpu_penalty: float

    @property
    def total_reward(self) -> float:
        return -self.weighted_aoi_penalty - self.freshness_slack_penalty - self.undrainable_cpu_penalty


class RewardCalculator:
    """Compute the training reward; reporting metrics are computed elsewhere."""

    def __init__(
        self,
        simulation_config: SimulationConfig,
        smooth_penalty_weights: SmoothRewardPenaltyWeights = DEFAULT_SMOOTH_REWARD_PENALTY_WEIGHTS,
    ) -> None:
        self.simulation_config = simulation_config
        self.smooth_penalty_weights = smooth_penalty_weights

    def _weighted_freshness_slack(self, state_after_action: SimulationState, priority_weight_array: np.ndarray) -> float:
        threshold = max(float(self.simulation_config.system.freshness_threshold_slots), constants.EPSILON_FLOAT)
        weights = np.asarray(priority_weight_array, dtype=np.float64)
        aoi_array = np.asarray(state_after_action.sensor_type_aoi_slots_array, dtype=np.float64)
        normalized_excess = np.maximum(0.0, aoi_array - threshold) / threshold
        return float(np.sum(weights * normalized_excess**2) / max(float(np.sum(weights)), constants.EPSILON_FLOAT))

    def undrainable_backlog_ratio(self, state_after_action: SimulationState) -> float:
        """Backlog that cannot be processed before T_exit, in slots of CPU capacity."""
        system = self.simulation_config.system
        slot_capacity_cycles = max(
            system.leader_cpu_frequency_cycles_per_second * system.slot_duration_seconds,
            constants.EPSILON_FLOAT,
        )
        remaining_slots = max(system.time_horizon_slots - state_after_action.time_slot_index, 0)
        undrainable_cycles = max(0.0, state_after_action.cpu_backlog_cycles_float - slot_capacity_cycles * remaining_slots)
        return float(undrainable_cycles / slot_capacity_cycles)

    def compute_reward_components(
        self,
        state_after_action: SimulationState,
        action: SchedulingAction,
        achieved_accuracy_float: float,
        priority_weight_array: np.ndarray,
        weighted_aoi_float: float,
        freshness_violation_count_integer: int,
        accuracy_violation_count_integer: int,
        terminal_cpu_violation_count_integer: int,
    ) -> RewardComponents:
        del action, achieved_accuracy_float, freshness_violation_count_integer
        del accuracy_violation_count_integer, terminal_cpu_violation_count_integer
        weights = self.smooth_penalty_weights
        threshold = max(float(self.simulation_config.system.freshness_threshold_slots), constants.EPSILON_FLOAT)
        return RewardComponents(
            weighted_aoi_penalty=float(weighted_aoi_float) / threshold,
            freshness_slack_penalty=weights.freshness_slack_weight
            * self._weighted_freshness_slack(state_after_action, priority_weight_array),
            undrainable_cpu_penalty=weights.undrainable_cpu_backlog_weight
            * log1p_backlog_penalty(self.undrainable_backlog_ratio(state_after_action)),
        )

    def compute_reward(self, **kwargs) -> float:
        return self.compute_reward_components(**kwargs).total_reward
