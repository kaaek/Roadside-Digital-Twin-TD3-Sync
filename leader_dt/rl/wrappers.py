"""Policy wrappers and environment-unwrapping helpers."""
from __future__ import annotations

from typing import Any

import numpy as np

from leader_dt.simulator.environment import LeaderSynchronizationEnv


def unwrap_leader_environment(environment: Any) -> LeaderSynchronizationEnv:
    """Return the underlying ``LeaderSynchronizationEnv`` from wrapper stacks.

    Stable-Baselines3 ``Monitor`` and similar Gymnasium wrappers expose the
    wrapped environment through an ``env`` attribute. Evaluation code and
    handcrafted policies need access to simulator-specific methods such as
    ``_build_observation`` and ``episode_record``, so this helper peels wrappers
    until it reaches the base leader environment.
    """
    current_environment = environment
    visited_object_ids: set[int] = set()
    while not isinstance(current_environment, LeaderSynchronizationEnv):
        object_id = id(current_environment)
        if object_id in visited_object_ids or not hasattr(current_environment, "env"):
            raise TypeError(
                "Could not unwrap environment to LeaderSynchronizationEnv. "
                f"Last object type: {type(current_environment)!r}."
            )
        visited_object_ids.add(object_id)
        current_environment = current_environment.env
    return current_environment


class StableBaselinesPolicyWrapper:
    """Expose any Stable-Baselines3 model through the project policy API.

    The simulator and evaluation modules expect policies to implement
    ``select_action(environment)``. TD3 and PPO both produce continuous actions
    with the same shape, so they can share this wrapper.
    """

    def __init__(self, model: Any, deterministic: bool = True) -> None:
        """Store an SB3 model and deterministic/stochastic prediction mode."""
        self.model = model
        self.deterministic = deterministic

    def select_action(self, environment: LeaderSynchronizationEnv) -> np.ndarray:
        """Predict one action from the current simulator observation."""
        base_environment = unwrap_leader_environment(environment)
        # Always the feature-weight observation these models were trained on, even
        # inside SensorTypeSchedulingEnv, which overrides _build_observation.
        observation = LeaderSynchronizationEnv._build_observation(base_environment)
        action_array, _ = self.model.predict(observation, deterministic=self.deterministic)
        return np.asarray(action_array, dtype=np.float32)


class Td3PolicyWrapper(StableBaselinesPolicyWrapper):
    """Backward-compatible named wrapper for TD3 policies."""


class PpoPolicyWrapper(StableBaselinesPolicyWrapper):
    """Named wrapper for PPO policies."""


class MaskablePpoPolicyWrapper:
    """Expose an ``sb3_contrib.MaskablePPO`` model trained on ``SensorTypeSchedulingEnv``.

    ``action_mode`` must be the mode the model was trained in ("type" or "rank").
    The wrapper returns a pair-level request, so models of both modes (and every
    other policy) can be evaluated in the same environment.
    """

    def __init__(self, model: Any, deterministic: bool = True, action_mode: str = "type") -> None:
        self.model = model
        self.deterministic = deterministic
        self.action_mode = action_mode
        from leader_dt.simulator.type_environment import SensorTypeSchedulingEnv

        # The lookahead length and deadline features are read from the model's observation size.
        self.lookahead_slots, self.deadline_features = SensorTypeSchedulingEnv.observation_layout_for_size(
            model.observation_space.shape[0])

    def select_action(self, environment):
        base_environment = unwrap_leader_environment(environment)
        observation = base_environment.build_observation_for(self.action_mode, self.lookahead_slots, self.deadline_features)
        action, _ = self.model.predict(
            observation,
            action_masks=base_environment.action_masks_for(self.action_mode),
            deterministic=self.deterministic,
        )
        return base_environment.action_to_request(int(np.asarray(action).reshape(-1)[0]), self.action_mode)
