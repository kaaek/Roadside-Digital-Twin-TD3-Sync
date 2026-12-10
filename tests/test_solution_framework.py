"""Tests for the MILP benchmark, the Whittle-type index and the sensor-type environment."""
from dataclasses import replace

import numpy as np
import pytest

from leader_dt.config import SimulationConfig
from leader_dt.baselines.index_policy import WhittleIndexPolicy
from leader_dt.simulator.provider_rule import whittle_index
from leader_dt.simulator.type_environment import IDLE_ACTION, SensorTypeSchedulingEnv


def short_config(slots: int = 12) -> SimulationConfig:
    config = SimulationConfig()
    zone_end = config.road.vehicle_speed_meter_per_second * slots * config.system.slot_duration_seconds
    return replace(
        config,
        system=replace(config.system, time_horizon_slots=slots),
        road=replace(config.road, defective_zone_end_meter=zone_end, lane_length_meter=zone_end),
    )


def run_episode(environment, policy, seed):
    environment.reset(seed=seed)
    done = False
    weighted_aoi = []
    violations = 0
    while not done:
        _, _, done, _, info = environment.step(policy.select_action(environment))
        weighted_aoi.append(info["weighted_aoi_float"])
        violations += info["freshness_violation_count_integer"]
    info = dict(info, total_freshness_violations=violations)
    return float(np.mean(weighted_aoi)), info


def test_leader_exits_zone_at_horizon():
    config = SimulationConfig()
    assert config.leader_exit_slot() == config.system.time_horizon_slots


def test_milp_schedule_replays_to_its_objective():
    pytest.importorskip("scipy")
    from leader_dt.optimization.milp_policies import MilpOraclePolicy

    environment = SensorTypeSchedulingEnv(short_config())
    policy = MilpOraclePolicy(time_limit_seconds=30)
    replayed_aoi, info = run_episode(environment, policy, seed=50000)
    assert policy.last_solution.found_solution_boolean
    assert replayed_aoi == pytest.approx(policy.last_solution.objective_weighted_aoi_float, rel=1e-6)
    assert info["terminal_cpu_violation_count_integer"] == 0


def test_milp_is_no_worse_than_whittle_index():
    pytest.importorskip("scipy")
    from leader_dt.optimization.milp_policies import MilpOraclePolicy

    environment = SensorTypeSchedulingEnv(short_config())
    milp_aoi, milp_info = run_episode(environment, MilpOraclePolicy(time_limit_seconds=30), seed=50001)
    index_aoi, index_info = run_episode(environment, WhittleIndexPolicy(), seed=50001)
    # (4b) is near-hard in the MILP: it first minimizes violations, then the weighted AoI.
    assert milp_info["total_freshness_violations"] <= index_info["total_freshness_violations"]
    if milp_info["total_freshness_violations"] == index_info["total_freshness_violations"]:
        assert milp_aoi <= index_aoi + 1e-6


def test_type_actions_reproduce_the_whittle_index_policy():
    class WhittleByType:
        def select_action(self, environment):
            candidates = environment._candidates()
            if not candidates:
                return IDLE_ACTION
            weights = environment.scenario.priority_weight_array_by_sensor_type()
            aoi = environment.state.sensor_type_aoi_slots_array
            return max(candidates, key=lambda s: whittle_index(weights[s], aoi[s], candidates[s].reset_aoi_slots))

    environment = SensorTypeSchedulingEnv(short_config())
    by_pair, _ = run_episode(environment, WhittleIndexPolicy(), seed=3)
    by_type, _ = run_episode(environment, WhittleByType(), seed=3)
    assert by_type == pytest.approx(by_pair)


def test_masks_observations_and_uploads_are_valid():
    environment = SensorTypeSchedulingEnv(short_config())
    observation, _ = environment.reset(seed=5)
    random_generator = np.random.default_rng(0)
    done = False
    while not done:
        assert observation.shape == environment.observation_space.shape
        assert observation.min() >= 0.0 and observation.max() <= 1.0
        mask = environment.action_masks()
        assert mask[IDLE_ACTION]
        action = int(random_generator.choice(np.flatnonzero(mask)))
        observation, _, done, _, info = environment.step(action)
        if action != IDLE_ACTION:
            assert info["refresh_success_boolean"]


def test_rank_action_zero_is_the_whittle_index_policy():
    environment = SensorTypeSchedulingEnv(short_config(), action_mode="rank")

    class AlwaysTopRank:
        def select_action(self, env):
            return 0 if env.action_masks()[0] else IDLE_ACTION

    rank_aoi, _ = run_episode(environment, AlwaysTopRank(), seed=7)
    index_aoi, _ = run_episode(SensorTypeSchedulingEnv(short_config()), WhittleIndexPolicy(), seed=7)
    assert rank_aoi == pytest.approx(index_aoi)


def test_lookahead_features_extend_the_observation():
    environment = SensorTypeSchedulingEnv(short_config(), action_mode="rank", lookahead_slots=4)
    observation, _ = environment.reset(seed=11)
    assert observation.shape == environment.observation_space.shape
    assert SensorTypeSchedulingEnv.lookahead_slots_for_observation_size(observation.shape[0]) == 4
    assert SensorTypeSchedulingEnv.lookahead_slots_for_observation_size(
        SensorTypeSchedulingEnv(short_config()).observation_space.shape[0]
    ) == 0
    assert observation.min() >= 0.0 and observation.max() <= 1.0
