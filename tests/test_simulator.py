import numpy as np

from leader_dt.config import SimulationConfig, with_setting
from leader_dt.scenario import ScenarioGenerator
from leader_dt.simulator import Request, Simulator


def make(seed=50000, setting=""):
    config = with_setting(SimulationConfig(), setting)
    scenario = ScenarioGenerator(config).generate(seed=seed)
    return config, scenario, Simulator(config, scenario)


def test_default_horizon_is_the_leader_crossing():
    config = SimulationConfig()
    assert config.leader_exit_slot() == config.system.horizon_slots == 40


def test_same_seed_same_scenario():
    a = ScenarioGenerator(SimulationConfig()).generate(seed=7)
    b = ScenarioGenerator(SimulationConfig()).generate(seed=7)
    assert np.array_equal(a.initial_positions_meter, b.initial_positions_meter)
    assert np.array_equal(a.sample_generated, b.sample_generated)
    assert np.array_equal(a.pair_sensor_type, b.pair_sensor_type)


def test_every_sensor_type_is_carried_and_vehicles_carry_the_set_number():
    config, scenario, _ = make(setting="sensors_per_vehicle=2")
    assert set(scenario.pair_sensor_type) == set(range(scenario.sensor_type_count))
    assert np.all(np.bincount(scenario.pair_vehicle) == 2)
    assert scenario.initial_positions_meter[0] == config.road.zone_start_meter


def test_vehicle_speed_setting_keeps_the_leader_speed():
    config = with_setting(SimulationConfig(), "vehicle_speed=15")
    scenario = ScenarioGenerator(config).generate(seed=1)
    assert scenario.speeds_meter_per_second[0] == config.road.leader_speed_meter_per_second
    assert config.system.horizon_slots == 40
    assert np.all(np.abs(scenario.speeds_meter_per_second[1:] - 15.0) <= 4.0)


def test_idle_slot_ages_every_type():
    _, _, simulator = make()
    state = simulator.initial_state()
    next_state, result = simulator.step(state, Request(None, 0.8))
    assert np.allclose(next_state.type_aoi, state.type_aoi + 1.0)
    assert result.pair is None and next_state.cpu_backlog == 0.0


def test_upload_resets_aoi_consumes_the_sample_and_loads_the_cpu():
    config, scenario, simulator = make()
    state = simulator.initial_state()
    pair = simulator.feasible_pairs(state)[0]
    sensor_type = scenario.pair_sensor_type[pair]
    bits = 0.8 * state.pending_size[pair]
    expected_reset = (simulator.sample_age(state)[pair] + simulator.pair_sensing_delay[pair]
                      + bits / simulator.uplink_rate(state)[pair])
    next_state, result = simulator.step(state, Request(pair, 0.8))
    assert result.pair == pair and np.isclose(result.collected_bits, bits)
    assert np.isclose(next_state.type_aoi[sensor_type], expected_reset)
    added = bits * simulator.pair_cpu_cycles_per_bit[pair]
    assert np.isclose(next_state.cpu_backlog, max(0.0, added - config.system.slot_cpu_capacity))
    if not scenario.sample_generated[1, pair]:
        assert next_state.pending_size[pair] == 0.0


def test_infeasible_request_idles_and_leader_is_never_polled():
    _, scenario, simulator = make()
    state = simulator.initial_state()
    leader_pairs = np.flatnonzero(scenario.pair_vehicle == 0)
    assert not set(leader_pairs) & set(simulator.feasible_pairs(state))
    _, result = simulator.step(state, Request(int(leader_pairs[0]), 1.0))
    assert result.pair is None
