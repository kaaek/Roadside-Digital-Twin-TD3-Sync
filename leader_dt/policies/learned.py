"""The learned scheduler: a masked policy network that picks the sensor type to refresh.

The network is stored as an ``sb3_contrib.MaskablePPO`` model, which provides the masked
categorical policy and saving/loading.  It is trained by behaviour cloning of MPC decisions
(``scripts/train_scheduler.py``), not by PPO.
"""
from __future__ import annotations

import numpy as np

from leader_dt import constants
from leader_dt.environment import OBSERVATION_SIZE


def build_network(environment, seed: int):
    """Untrained policy network (two hidden ReLU layers) for ``environment``'s spaces."""
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.vec_env import DummyVecEnv

    layers = list(constants.HIDDEN_LAYERS)
    vec_env = DummyVecEnv([lambda: ActionMasker(environment, lambda env: env.unwrapped.action_masks())])
    return MaskablePPO(
        "MlpPolicy", vec_env, learning_rate=3.0e-4, n_steps=512, batch_size=256, n_epochs=10, gamma=0.99,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=layers, vf=layers), activation_fn=torch.nn.ReLU),
        seed=seed, device="cpu", verbose=0,
    )


class LearnedScheduler:
    def __init__(self, model) -> None:
        if model.observation_space.shape[0] != OBSERVATION_SIZE:
            raise ValueError(f"The model expects {model.observation_space.shape[0]} inputs; "
                             f"the environment provides {OBSERVATION_SIZE}.")
        self.model = model

    @classmethod
    def load(cls, path: str) -> "LearnedScheduler":
        from sb3_contrib import MaskablePPO
        return cls(MaskablePPO.load(path, device="cpu"))

    def select_action(self, environment):
        action, _ = self.model.predict(environment.observation(), action_masks=environment.action_masks(),
                                       deterministic=True)
        return environment.action_to_request(int(np.asarray(action).reshape(-1)[0]))
