"""Policies built on the MILP: the offline oracle (benchmark) and rolling-horizon MPC."""
from __future__ import annotations

from leader_dt.baselines.index_policy import WhittleIndexPolicy
from leader_dt.optimization.milp_solver import MilpScheduler
from leader_dt.simulator.action import PairSchedulingRequest


class MilpOraclePolicy:
    """Replay the optimal full-knowledge schedule. Not deployable: it uses the future data."""

    def __init__(self, time_limit_seconds: float = 60.0) -> None:
        self.scheduler = MilpScheduler(time_limit_seconds=time_limit_seconds)
        self._scenario_id = None
        self.last_solution = None

    def select_action(self, environment) -> PairSchedulingRequest:
        if self._scenario_id != id(environment.scenario) or environment.state.time_slot_index == 0:
            self.last_solution = self.scheduler.solve(environment)
            self._scenario_id = id(environment.scenario)
        pair = self.last_solution.schedule_pair_by_slot.get(int(environment.state.time_slot_index))
        return PairSchedulingRequest(pair, environment.simulation_config.system.accuracy_threshold)


class MpcPolicy:
    """Rolling-horizon MILP: plan ``window_slots`` ahead from the current state with
    expected future data sizes, apply the first decision, repeat every slot."""

    def __init__(self, window_slots: int = 8, time_limit_seconds: float = 5.0) -> None:
        self.window_slots = int(window_slots)
        self.scheduler = MilpScheduler(time_limit_seconds=time_limit_seconds)
        self.fallback = WhittleIndexPolicy()

    def select_action(self, environment) -> PairSchedulingRequest:
        solution = self.scheduler.solve(
            environment,
            start_state=environment.state,
            window_slots=self.window_slots,
            data_mode="expected",
        )
        if not solution.found_solution_boolean:
            return self.fallback.select_action(environment)
        pair = solution.schedule_pair_by_slot.get(int(environment.state.time_slot_index))
        return PairSchedulingRequest(pair, environment.simulation_config.system.accuracy_threshold)
