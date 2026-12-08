"""Exact MILP of Problem (4) with per-sensor-type AoI, solved with HiGHS (bundled with SciPy).

Two uses:
- Offline oracle (``solve`` from slot 0 over the whole horizon with the actual
  future data): the optimal schedule with full knowledge, i.e. the benchmark.
- Rolling horizon / MPC (``solve`` from the current state over a short window
  with expected future data): a policy that only uses what the leader can know.

Formulation (slots t = t0 .. t_end - 1, sensor types s, feasible pairs i at t):
  min  1/(T W) sum_t sum_s w_s A_s(t+1) + (rho/T) sum_t sum_s e_s(t+1)
  s.t. sum_i b_i(t) <= 1                                   (4c, idle allowed)
       A_s(t+1) >= A_s(t) + 1 - M sum_{i in s} b_i(t)       (Eq. 2, no refresh)
       A_s(t+1) >= sum_{i in s} r_i(t) b_i(t)               (Eq. 2, refresh)
       e_s(t+1) >= A_s(t+1) - tau_max,  e >= 0              (4b, soft)
       C(t+1) >= C(t) + sum_i kappa_i x_i(t) b_i(t) - f zeta, C >= 0   (Eq. 3)
       C(T_exit) = 0                                        (4e)
  with x_i(t) = eta * delta_i(t) (optimal by Result 1) and only pairs that
  satisfy 4d and 4g as variables, r_i(t) = g_i + x_i(t) / (R_i(t) zeta).
Because A, e and C are minimized and the dynamics are monotone, the inequalities
are tight at the optimum, so the conditional in Eq. (2) and the max in Eq. (3)
need no big-M equalities.  A window that ends before T_exit instead requires the
backlog left at its end to be drainable in the remaining slots.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import scipy.sparse as sparse
from scipy.optimize import Bounds, LinearConstraint, milp

DEFAULT_FRESHNESS_SLACK_PENALTY: float = 10.0


@dataclass(frozen=True)
class MilpSolution:
    schedule_pair_by_slot: dict[int, int]
    objective_weighted_aoi_float: float
    status_string: str
    mip_gap_float: float | None
    solve_time_seconds_float: float
    binary_variable_count: int
    found_solution_boolean: bool = True
    planned_sensor_type_by_slot: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Candidate:
    slot: int
    pair_index: int
    sensor_type_index: int
    reset_aoi_slots: float
    added_cycles: float


def _candidate_table(environment, start_state, end_slot: int, data_mode: str) -> list[_Candidate]:
    """Feasible (slot, pair) choices between the start state and ``end_slot``."""
    config = environment.simulation_config
    dynamics = environment.dynamics
    scenario = environment.scenario
    eta = config.system.accuracy_threshold
    slot_seconds = config.system.slot_duration_seconds
    start_slot = int(start_state.time_slot_index)
    sensing_delay = scenario.sensing_delay_slots_array_by_pair()
    cycles_per_bit = scenario.cpu_cycles_per_bit_array_by_pair()
    sensor_type_by_pair = scenario.sensor_type_index_array_by_pair()
    data = config.data_generation
    nominal_by_type = np.array([sensor.nominal_data_size_bits for sensor in scenario.sensor_types], dtype=np.float64)
    expected_size_by_pair = nominal_by_type[sensor_type_by_pair] * 0.5 * (data.low_multiplier + data.high_multiplier)
    table: list[_Candidate] = []
    for slot in range(start_slot, end_slot):
        state = start_state.copy()
        state.time_slot_index = slot
        state.vehicle_positions_meter_array = (
            start_state.vehicle_positions_meter_array
            + scenario.vehicle_speed_meter_per_second_array * slot_seconds * (slot - start_slot)
        )
        if slot == start_slot:
            sizes = dynamics.get_available_data_size_bits_array(start_state).copy()
        elif data_mode == "actual":
            sizes = scenario.available_data_size_bits_matrix[slot].copy()
        elif data_mode == "expected":
            sizes = expected_size_by_pair.copy()
        else:
            raise ValueError(f"Unknown data_mode {data_mode!r}; use 'actual' or 'expected'.")
        state.pending_sample_size_bits_array = sizes
        rate = dynamics.compute_uplink_rate_array_by_pair(state)
        for pair_index in dynamics.get_feasible_pair_indices(state):
            collected_bits = eta * sizes[pair_index]
            table.append(
                _Candidate(
                    slot=slot,
                    pair_index=int(pair_index),
                    sensor_type_index=int(sensor_type_by_pair[pair_index]),
                    reset_aoi_slots=float(sensing_delay[pair_index] + collected_bits / (rate[pair_index] * slot_seconds)),
                    added_cycles=float(cycles_per_bit[pair_index] * collected_bits),
                )
            )
    return table


class MilpScheduler:
    """Build and solve Problem (4) from a given state over a window of slots."""

    def __init__(
        self,
        time_limit_seconds: float = 60.0,
        relative_gap: float = 1.0e-4,
        freshness_slack_penalty: float = DEFAULT_FRESHNESS_SLACK_PENALTY,
    ) -> None:
        self.time_limit_seconds = float(time_limit_seconds)
        self.relative_gap = float(relative_gap)
        self.freshness_slack_penalty = float(freshness_slack_penalty)

    def solve(self, environment, start_state=None, window_slots: int | None = None, data_mode: str = "actual") -> MilpSolution:
        config = environment.simulation_config
        if data_mode == "actual" and config.data_generation.sample_arrival_rate_per_slot is not None:
            raise NotImplementedError("The MILP assumes data is available at every slot (sample_arrival_rate_per_slot=None).")
        start_state = start_state if start_state is not None else environment.dynamics.initialize_state()
        horizon = config.system.time_horizon_slots
        start_slot = int(start_state.time_slot_index)
        end_slot = horizon if window_slots is None else min(horizon, start_slot + int(window_slots))
        slot_count = end_slot - start_slot
        tau = float(config.system.freshness_threshold_slots)
        slot_capacity = config.system.leader_cpu_frequency_cycles_per_second * config.system.slot_duration_seconds
        weights = environment.scenario.priority_weight_array_by_sensor_type()
        type_count = len(weights)
        big_m = float(horizon + tau + 2.0)
        table = _candidate_table(environment, start_state, end_slot, data_mode)
        binary_count = len(table)

        # Variable layout: b (one per candidate) | A[s, k] | e[s, k] | C[k], k = 1..slot_count.
        def aoi_col(s, k): return binary_count + s * slot_count + (k - 1)
        def slack_col(s, k): return binary_count + type_count * slot_count + s * slot_count + (k - 1)
        def cpu_col(k): return binary_count + 2 * type_count * slot_count + (k - 1)
        variable_count = binary_count + 2 * type_count * slot_count + slot_count

        cost = np.zeros(variable_count)
        for s in range(type_count):
            for k in range(1, slot_count + 1):
                cost[aoi_col(s, k)] = weights[s] / (horizon * weights.sum())
                cost[slack_col(s, k)] = self.freshness_slack_penalty / horizon

        rows, cols, vals, lower, upper = [], [], [], [], []

        def add_row(entries, low, high):
            row = len(lower)
            for col, val in entries:
                rows.append(row); cols.append(col); vals.append(val)
            lower.append(low); upper.append(high)

        by_slot: dict[int, list[int]] = {k: [] for k in range(slot_count)}
        by_slot_type: dict[tuple[int, int], list[int]] = {}
        for index, candidate in enumerate(table):
            k = candidate.slot - start_slot
            by_slot[k].append(index)
            by_slot_type.setdefault((k, candidate.sensor_type_index), []).append(index)
        start_aoi = np.asarray(start_state.sensor_type_aoi_slots_array, dtype=np.float64)
        for k in range(slot_count):
            if by_slot[k]:
                add_row([(index, 1.0) for index in by_slot[k]], -np.inf, 1.0)
            for s in range(type_count):
                chosen = by_slot_type.get((k, s), [])
                entries = [(aoi_col(s, k + 1), 1.0)] + [(index, big_m) for index in chosen]
                if k == 0:
                    add_row(entries, start_aoi[s] + 1.0, np.inf)
                else:
                    add_row(entries + [(aoi_col(s, k), -1.0)], 1.0, np.inf)
                if chosen:
                    add_row([(aoi_col(s, k + 1), 1.0)] + [(index, -table[index].reset_aoi_slots) for index in chosen], 0.0, np.inf)
                add_row([(slack_col(s, k + 1), 1.0), (aoi_col(s, k + 1), -1.0)], -tau, np.inf)
            entries = [(cpu_col(k + 1), 1.0)] + [(index, -table[index].added_cycles) for index in by_slot[k]]
            if k == 0:
                add_row(entries, start_state.cpu_backlog_cycles_float - slot_capacity, np.inf)
            else:
                add_row(entries + [(cpu_col(k), -1.0)], -slot_capacity, np.inf)

        lower_bounds = np.zeros(variable_count)
        upper_bounds = np.full(variable_count, np.inf)
        upper_bounds[:binary_count] = 1.0
        upper_bounds[cpu_col(slot_count)] = slot_capacity * (horizon - end_slot)  # 0 at T_exit (4e)
        integrality = np.zeros(variable_count)
        integrality[:binary_count] = 1
        constraint_matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(lower), variable_count))
        started = time.perf_counter()
        result = milp(
            cost,
            constraints=LinearConstraint(constraint_matrix, lower, upper),
            integrality=integrality,
            bounds=Bounds(lower_bounds, upper_bounds),
            options={"time_limit": self.time_limit_seconds, "mip_rel_gap": self.relative_gap, "disp": False},
        )
        elapsed = time.perf_counter() - started
        if result.x is None:
            return MilpSolution({}, float("nan"), str(result.message), None, elapsed, binary_count, False)
        schedule = {}
        planned_types = {}
        for index, candidate in enumerate(table):
            if result.x[index] > 0.5:
                schedule[candidate.slot] = candidate.pair_index
                planned_types[candidate.slot] = candidate.sensor_type_index
        weighted_aoi = sum(
            weights[s] * result.x[aoi_col(s, k)] for s in range(type_count) for k in range(1, slot_count + 1)
        ) / (horizon * weights.sum())
        return MilpSolution(
            schedule_pair_by_slot=schedule,
            objective_weighted_aoi_float=float(weighted_aoi),
            status_string=str(result.message),
            mip_gap_float=getattr(result, "mip_gap", None),
            solve_time_seconds_float=elapsed,
            binary_variable_count=binary_count,
            planned_sensor_type_by_slot=planned_types,
        )
