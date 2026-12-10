"""Shared helpers for the MaskablePPO (sensor-type action) scripts."""
from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from leader_dt.config import SimulationConfig, with_freshness_thresholds  # noqa: E402
from leader_dt.simulator.type_environment import SensorTypeSchedulingEnv  # noqa: E402

DEFAULT_NET_ARCH = [128, 128]


def mask_function(environment):
    return environment.unwrapped.action_masks()


def make_training_env(rank: int, seed: int, action_mode: str = "type", lookahead_slots: int = 0, thresholds: str | None = None,
                      deadline_features: bool = False):
    """Factory for one training environment (top-level so SubprocVecEnv can pickle it on Windows)."""

    def _init():
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor

        environment = SensorTypeSchedulingEnv(
            with_freshness_thresholds(SimulationConfig(random_seed=seed * 1000 + rank), thresholds),
            action_mode=action_mode,
            lookahead_slots=lookahead_slots,
            deadline_features=deadline_features,
        )
        environment.reset(seed=seed * 1000 + rank)
        return ActionMasker(Monitor(environment), mask_function)

    return _init


def build_vec_env(n_envs: int, seed: int, action_mode: str = "type", lookahead_slots: int = 0, thresholds: str | None = None,
                  deadline_features: bool = False):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    factories = [make_training_env(rank, seed, action_mode, lookahead_slots, thresholds, deadline_features) for rank in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories)


def build_model(vec_env, seed: int, learning_rate: float = 3.0e-4, n_steps: int = 512, batch_size: int = 256,
                n_epochs: int = 10, gamma: float = 0.99, gae_lambda: float = 0.95, clip_range: float = 0.2,
                ent_coef: float = 0.01, net_arch: list[int] | None = None):
    import torch
    from sb3_contrib import MaskablePPO

    layers = list(net_arch or DEFAULT_NET_ARCH)
    return MaskablePPO(
        "MlpPolicy",
        vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        policy_kwargs=dict(net_arch=dict(pi=layers, vf=layers), activation_fn=torch.nn.ReLU),
        seed=seed,
        device="cpu",
        verbose=0,
    )


def evaluate(model, seed_start: int, episodes: int, action_mode: str = "type", thresholds: str | None = None) -> dict[str, float]:
    """Deterministic evaluation on held-out seeds with the project's metrics."""
    from leader_dt.evaluation.monte_carlo import MonteCarloEvaluator
    from leader_dt.rl.wrappers import MaskablePpoPolicyWrapper

    evaluator = MonteCarloEvaluator(trial_count=episodes, seed_start=seed_start)
    result = evaluator.evaluate_policy(
        "MaskablePPO",
        MaskablePpoPolicyWrapper(model, deterministic=True, action_mode=action_mode),
        lambda: SensorTypeSchedulingEnv(with_freshness_thresholds(SimulationConfig(), thresholds)),
    )
    return dict(result.metric_mean_dictionary)
