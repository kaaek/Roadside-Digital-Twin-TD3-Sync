"""Action representation and decoding."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SchedulingAction:
    scheduled_pair_index: int | None
    collected_bits_float: float
    requested_accuracy_fraction_float: float
    is_feasible_pair_boolean: bool


@dataclass(frozen=True)
class PairSchedulingRequest:
    """Heuristic decision: upload ``requested_accuracy_fraction`` of pair ``pair_index``'s
    pending sample, or stay idle when ``pair_index`` is None.

    Heuristic baselines return this instead of an RL action vector, so they behave
    the same under every RL action mode.
    """

    pair_index: int | None
    requested_accuracy_fraction: float


def build_scheduling_action(
    selected_pair: int | None,
    requested_accuracy: float,
    feasible_pair_indices: list[int],
    available_data_size_bits_array: np.ndarray,
    uplink_capacity_bits_array: np.ndarray,
    minimum_accuracy: float = 0.0,
) -> SchedulingAction:
    """Turn a pair choice and accuracy request into collected bits, or an idle slot.

    The request is clipped to [eta_acc, 1] (constraint 4g).  Feasible pairs can
    carry at least eta_acc of their data in one slot (4d with 4g), so the
    collected bits x = min(request * delta, R * zeta) always satisfy 4d, 4f and 4g.
    """
    requested_accuracy = float(np.clip(requested_accuracy, minimum_accuracy, 1.0))
    if selected_pair is None or requested_accuracy <= 0.0 or int(selected_pair) not in feasible_pair_indices:
        return SchedulingAction(None, 0.0, requested_accuracy, False)
    selected_pair = int(selected_pair)
    requested_bits = requested_accuracy * available_data_size_bits_array[selected_pair]
    collected_bits = min(requested_bits, uplink_capacity_bits_array[selected_pair], available_data_size_bits_array[selected_pair])
    return SchedulingAction(selected_pair, float(collected_bits), requested_accuracy, True)


class ActionDecoder:
    """Decode ``[feature weights..., accuracy]`` in [-1, 1] into one feasible pair.

    The first ``feature_count`` values are the feature weights w_k in [-1, 1].
    Every feasible pair i is scored as sum_k w_k f_k(i), and the highest-scored
    pair is scheduled.  The last value a is mapped to the requested accuracy
    eta_acc + (1 - eta_acc) (a + 1) / 2 in [eta_acc, 1], so every scheduled
    upload meets constraint 4g.  The action size does not depend on the number
    of vehicles or on how pair slots are assigned in an episode.
    """

    def __init__(self, feature_count: int, minimum_accuracy: float = 0.0) -> None:
        self.feature_count = int(feature_count)
        self.minimum_accuracy = float(minimum_accuracy)

    @property
    def action_dimension(self) -> int:
        return self.feature_count + 1

    def decode_feature_weights(self, raw_action_array: np.ndarray) -> np.ndarray:
        action = np.asarray(raw_action_array, dtype=np.float64).ravel()
        return np.clip(action[: self.feature_count], -1.0, 1.0)

    def decode_requested_accuracy(self, raw_action_array: np.ndarray) -> float:
        action_value = float(np.clip(np.asarray(raw_action_array, dtype=np.float64).ravel()[self.feature_count], -1.0, 1.0))
        return self.minimum_accuracy + (1.0 - self.minimum_accuracy) * 0.5 * (action_value + 1.0)

    def decode_rl_action(
        self,
        raw_action_array: np.ndarray,
        feasible_pair_indices: list[int],
        pair_feature_matrix: np.ndarray,
        available_data_size_bits_array: np.ndarray,
        uplink_capacity_bits_array: np.ndarray,
    ) -> SchedulingAction:
        action = np.asarray(raw_action_array, dtype=np.float64).ravel()
        if action.shape[0] != self.action_dimension:
            raise ValueError(f"Expected action dimension {self.action_dimension}, got {action.shape[0]}")
        requested_accuracy = self.decode_requested_accuracy(action)
        if len(feasible_pair_indices) == 0:
            return SchedulingAction(None, 0.0, requested_accuracy, False)
        feasible_pair_indices_array = np.asarray(feasible_pair_indices, dtype=int)
        scores = np.asarray(pair_feature_matrix, dtype=np.float64)[feasible_pair_indices_array] @ self.decode_feature_weights(action)
        selected_pair = int(feasible_pair_indices_array[np.argmax(scores)])
        return build_scheduling_action(
            selected_pair,
            requested_accuracy,
            feasible_pair_indices_array.tolist(),
            available_data_size_bits_array,
            uplink_capacity_bits_array,
            minimum_accuracy=self.minimum_accuracy,
        )
