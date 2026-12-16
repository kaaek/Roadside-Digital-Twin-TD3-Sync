"""Run a policy on a set of scenarios."""
from __future__ import annotations

import numpy as np

from leader_dt.config import SimulationConfig
from leader_dt.environment import SchedulingEnv


def run_episode(policy, config: SimulationConfig, seed: int) -> dict[str, float]:
    """Run ``policy`` on the scenario of ``seed`` and return the episode metrics."""
    environment = SchedulingEnv(config)
    environment.reset(seed=seed)
    done = False
    while not done:
        _, _, done, _, _ = environment.step(policy.select_action(environment))
    return environment.metrics()


def evaluate(policy, config: SimulationConfig, seeds) -> dict[str, float]:
    """Metrics averaged over the scenarios of ``seeds``."""
    episodes = [run_episode(policy, config, int(seed)) for seed in seeds]
    return {key: float(np.mean([episode[key] for episode in episodes])) for key in episodes[0]}
