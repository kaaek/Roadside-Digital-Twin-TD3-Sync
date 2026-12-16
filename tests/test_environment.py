import numpy as np

from leader_dt.environment import IDLE, OBSERVATION_SIZE, SchedulingEnv
from leader_dt.simulator import Request


def test_observation_and_masks():
    environment = SchedulingEnv()
    observation, _ = environment.reset(seed=50000)
    assert observation.shape == (OBSERVATION_SIZE,) == (195,)
    done = False
    while not done:
        observation = environment.observation()
        assert observation.min() >= 0.0 and observation.max() <= 1.0
        mask = environment.action_masks()
        assert mask[IDLE]
        assert set(np.flatnonzero(mask[:IDLE])) == set(environment.providers())
        action = int(np.flatnonzero(mask)[0])
        request = environment.action_to_request(action)
        assert environment.request_to_action(request) == action
        _, reward, done, _, _ = environment.step(action)
        assert reward < 0.0
    metrics = environment.metrics()
    assert metrics["terminal_cpu_violations"] == 0
    assert environment.state.slot == environment.config.system.horizon_slots


def test_requests_and_actions_run_the_same_dynamics():
    a, b = SchedulingEnv(), SchedulingEnv()
    a.reset(seed=3)
    b.reset(seed=3)
    for _ in range(10):
        action = max(a.providers(), default=IDLE)
        a.step(action)
        b.step(b.action_to_request(action))
    assert np.array_equal(a.state.type_aoi, b.state.type_aoi)
