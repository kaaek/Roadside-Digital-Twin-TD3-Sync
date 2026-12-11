"""Gymnasium environment for the learned scheduler.

Action: the sensor type to refresh, or ``IDLE``.  The upload then goes through the type's best
provider (``leader_dt.providers``), so every action respects the channel, accuracy and CPU
constraints.  Types without a provider are masked (``action_masks``, for MaskablePPO).

Observation (all values in [0, 1]), one row per sensor type, padded to
``constants.OBSERVATION_SENSOR_ROWS`` rows:
   0  AoI / (3 tau_s)                        6  slots until the last carrier leaves the zone / T
   1  priority weight / largest weight       7  refresh benefit (log-scaled)
   2  can be refreshed now                   8..11  quality of the type's best upload in each of
   3  reset value of the best provider               the next 4 slots: 1 - min(reset, 5) / 5,
   4  CPU work of the best provider / slot capacity    0 if no provider (forecast from the known
   5  feasible providers / 10                          vehicle motion and expected sample ages)
followed by three global values: t / T, CPU backlog / slot capacity, and the CPU capacity left
before the leader exits minus the backlog, scaled to [0, 1].

Policies that are not learned pass a ``Request`` (a pair and an accuracy) to ``step`` instead of
an action, so every method runs in the same environment on the same scenarios.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from leader_dt import constants
from leader_dt.config import SimulationConfig
from leader_dt.providers import Provider, best_providers, refresh_benefit, slots_until_last_carrier_exits
from leader_dt.scenario import ScenarioGenerator
from leader_dt.simulator import Request, Simulator, SlotResult

ROWS = constants.OBSERVATION_SENSOR_ROWS
IDLE = ROWS
TYPE_FEATURES = 8
GLOBAL_FEATURES = 3
OBSERVATION_SIZE = ROWS * (TYPE_FEATURES + constants.FORECAST_SLOTS) + GLOBAL_FEATURES


class SchedulingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: SimulationConfig | None = None) -> None:
        super().__init__()
        self.config = config or SimulationConfig()
        if self.config.system.sensor_type_count > ROWS:
            raise ValueError(f"At most {ROWS} sensor types are supported.")
        self.generator = ScenarioGenerator(self.config)
        self.action_space = spaces.Discrete(ROWS + 1)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32)
        self.scenario = None
        self.simulator = None
        self.state = None
        self.history: list[SlotResult] = []
        self._providers_cache = None

    # ---- episode -------------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """New scenario; the same seed always gives the same scenario, ``None`` draws the next one."""
        super().reset(seed=seed)
        self.scenario = self.generator.generate(seed=seed)
        self.simulator = Simulator(self.config, self.scenario)
        self.state = self.simulator.initial_state()
        self.history = []
        self._providers_cache = None
        return self.observation(), {}

    def step(self, action):
        request = action if isinstance(action, Request) else self.action_to_request(int(np.asarray(action).reshape(-1)[0]))
        self.state, result = self.simulator.step(self.state, request)
        self.history.append(result)
        terminated = self.state.slot >= self.config.system.horizon_slots
        return self.observation(), -result.weighted_aoi, terminated, False, {"result": result}

    def metrics(self) -> dict[str, float]:
        """Episode metrics: AoI averaged over the slots, violations summed."""
        return {
            "weighted_aoi": float(np.mean([r.weighted_aoi for r in self.history])),
            "freshness_violations": int(sum(r.freshness_violations for r in self.history)),
            "terminal_cpu_violations": int(self.history[-1].terminal_cpu_violation),
        }

    # ---- actions -------------------------------------------------------------------------------
    def providers(self) -> dict[int, Provider]:
        key = (id(self.scenario), self.state.slot, self.state.cpu_backlog)
        if self._providers_cache is None or self._providers_cache[0] != key:
            self._providers_cache = (key, best_providers(self.simulator, self.state))
        return self._providers_cache[1]

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(ROWS + 1, dtype=bool)
        for sensor_type in self.providers():
            mask[sensor_type] = True
        mask[IDLE] = True
        return mask

    def action_to_request(self, action: int) -> Request:
        provider = self.providers().get(int(action)) if int(action) != IDLE else None
        return Request(None if provider is None else provider.pair, self.config.system.accuracy_threshold)

    def request_to_action(self, request: Request) -> int:
        """The action that refreshes the same sensor type as ``request`` (training labels)."""
        if request.pair is None:
            return IDLE
        sensor_type = int(self.scenario.pair_sensor_type[int(request.pair)])
        return sensor_type if sensor_type in self.providers() else IDLE

    # ---- observation ---------------------------------------------------------------------------
    def forecast_upload_quality(self, slots: int) -> np.ndarray:
        """Per type and future slot k = 1..``slots``: quality of its best upload, 1 - min(reset, 5) / 5.

        The leader knows the vehicle motion but not which samples will be generated, so a sensor's
        sample in k slots is described by its expected age under Bernoulli(p) generation: a new
        sample arrives within k slots with probability 1 - q^k (q = 1 - p) and then has age j < k
        with probability p q^j; otherwise the sample held now has aged by k slots.  A sensor that
        holds nothing now counts as holding a sample once one is more likely than not.
        """
        config, scenario, simulator, state = self.config, self.scenario, self.simulator, self.state
        eta = config.system.accuracy_threshold
        slot_seconds = config.system.slot_duration_seconds
        expected_size = scenario.type_sample_sizes()[scenario.pair_sensor_type]
        p = float(config.data.sample_generation_probability)
        q = 1.0 - p
        size_now = state.pending_size
        has_now = (size_now > 0) & ~np.isnan(state.pending_generation)
        age_now = np.where(has_now, simulator.sample_age(state), 0.0)
        quality = np.zeros((scenario.sensor_type_count, slots))
        for k in range(1, slots + 1):
            if state.slot + k >= config.system.horizon_slots:
                break
            partial = sum(j * p * q ** j for j in range(k))
            arrive = 1.0 - q ** k
            expected_age = np.where(has_now, partial + q ** k * (age_now + k), partial / max(arrive, 1e-12))
            available = has_now | (arrive >= 0.5)
            sizes = np.where(has_now, size_now, expected_size)
            future = state.copy()
            future.slot = state.slot + k
            future.vehicle_positions = state.vehicle_positions + scenario.speeds_meter_per_second * slot_seconds * k
            future.pending_size = np.where(available, sizes, 0.0)
            future.pending_generation = np.where(available, future.slot - expected_age, np.nan)
            rate = simulator.uplink_rate(future)
            for pair in simulator.feasible_pairs(future):
                reset = expected_age[pair] + simulator.pair_sensing_delay[pair] + eta * sizes[pair] / (rate[pair] * slot_seconds)
                sensor_type = scenario.pair_sensor_type[pair]
                quality[sensor_type, k - 1] = max(quality[sensor_type, k - 1], 1.0 - min(reset, 5.0) / 5.0)
        return quality

    def observation(self) -> np.ndarray:
        system = self.config.system
        scenario, state = self.scenario, self.state
        type_count = scenario.sensor_type_count
        max_aoi = system.max_aoi_array()[:type_count]
        horizon = float(system.horizon_slots)
        capacity = system.slot_cpu_capacity
        weights = scenario.priority_weights()
        aoi = np.asarray(state.type_aoi, dtype=np.float64)
        providers = self.providers()
        feasible = self.simulator.feasible_pairs(state)
        provider_count = (np.bincount(scenario.pair_sensor_type[np.asarray(feasible, dtype=int)], minlength=type_count)
                          if feasible else np.zeros(type_count))
        exit_slots = slots_until_last_carrier_exits(self.simulator, state)
        largest_max_aoi = float(np.max(max_aoi))
        benefit_scale = np.log1p(float(np.max(weights)) * (3.0 * largest_max_aoi + 1.0) * (3.0 * largest_max_aoi + 2.0))
        forecast = self.forecast_upload_quality(constants.FORECAST_SLOTS)
        features = np.zeros((ROWS, TYPE_FEATURES + constants.FORECAST_SLOTS), dtype=np.float64)
        for s in range(type_count):
            features[s, TYPE_FEATURES:] = forecast[s]
            features[s, 0] = aoi[s] / (3.0 * max_aoi[s])
            features[s, 1] = weights[s] / float(np.max(weights))
            features[s, 5] = provider_count[s] / 10.0
            features[s, 6] = exit_slots[s] / horizon
            provider = providers.get(s)
            if provider is not None:
                features[s, 2] = 1.0
                features[s, 3] = provider.reset_aoi
                features[s, 4] = provider.added_cycles / capacity
                features[s, 7] = np.log1p(max(refresh_benefit(weights[s], aoi[s], provider.reset_aoi), 0.0)) / benefit_scale
        capacity_left = capacity * (horizon - state.slot)
        global_features = np.array([
            state.slot / horizon,
            state.cpu_backlog / capacity,
            0.5 + 0.5 * (capacity_left - state.cpu_backlog) / (capacity * horizon),
        ])
        return np.clip(np.concatenate([features.ravel(), global_features]), 0.0, 1.0).astype(np.float32)
