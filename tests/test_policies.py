import numpy as np
import pytest

from leader_dt.config import SimulationConfig
from leader_dt.environment import SchedulingEnv
from leader_dt.evaluation import evaluate, run_episode
from leader_dt.policies import MaxAoiGreedy, Mpc, OfflineMilp, ProximityGreedy


@pytest.mark.parametrize("policy", [MaxAoiGreedy(), ProximityGreedy()])
def test_greedy_episodes(policy):
    metrics = evaluate(policy, SimulationConfig(), range(50000, 50003))
    assert 1.0 < metrics["weighted_aoi"] < 20.0
    assert metrics["terminal_cpu_violations"] == 0


def test_greedy_decisions_are_feasible():
    environment = SchedulingEnv()
    environment.reset(seed=11)
    for _ in range(20):
        for policy in (MaxAoiGreedy(), ProximityGreedy()):
            request = policy.select_action(environment)
            assert request.pair is None or request.pair in environment.simulator.feasible_pairs(environment.state)
        environment.step(MaxAoiGreedy().select_action(environment))


def test_offline_milp_matches_its_replay_and_beats_the_greedy(short_config):
    milp = OfflineMilp(time_limit_seconds=120, max_candidates=None)
    environment = SchedulingEnv(short_config)
    environment.reset(seed=5)
    done = False
    while not done:
        _, _, done, _, _ = environment.step(milp.select_action(environment))
    assert milp.last_solution.found
    assert np.isclose(environment.metrics()["weighted_aoi"], milp.last_solution.objective, atol=1e-4)
    greedy = run_episode(MaxAoiGreedy(), short_config, 5)["weighted_aoi"]
    assert environment.metrics()["weighted_aoi"] <= greedy + 1e-6


def test_mpc_decision_is_feasible():
    environment = SchedulingEnv()
    environment.reset(seed=2)
    request = Mpc().select_action(environment)
    assert request.pair is None or request.pair in environment.simulator.feasible_pairs(environment.state)


def test_learned_scheduler_runs():
    pytest.importorskip("sb3_contrib")
    from leader_dt.policies.learned import LearnedScheduler, build_network

    scheduler = LearnedScheduler(build_network(SchedulingEnv(), seed=1))
    metrics = run_episode(scheduler, SimulationConfig(), 50000)
    assert metrics["weighted_aoi"] > 0.0
