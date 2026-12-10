"""Exact MILP of Problem (4) with per-sensor-type AoI, solved with HiGHS (bundled with SciPy).

Two uses:
- Offline oracle (``solve`` from slot 0 over the whole horizon with the actual
  future data and sample arrivals): the optimal schedule with full knowledge, i.e. the benchmark.
- Rolling horizon / MPC (``solve`` from the current state over a short window):
  a policy that only uses what the leader can know: the samples sensors hold now and,
  for later slots, the expected age of each sensor's latest sample under Bernoulli(p)
  generation (certainty equivalent), with at most one upload per sensor per window.

Formulation (slots t = t0 .. t_end - 1, sensor types s, candidate pairs i at t):
  min  1/(T W) sum_t sum_s w_s A_s(t+1) + (rho/T) sum_t sum_s e_s(t+1)
  s.t. sum_i b_i(t) <= 1                                         (4c, idle allowed)
       eta delta_i b_i(t) <= x_i(t) <= min(delta_i, R_i(t) zeta) b_i(t)   (4d, 4f, 4g)
       A_s(t+1) >= A_s(t) + 1 - M sum_{i in s} b_i(t)             (Eq. 2, no refresh)
       A_s(t+1) >= sum_{i in s} [(a_i(t) + g_i) b_i(t) + x_i(t) / (R_i(t) zeta)]   (Eq. 2, refresh)
       e_s(t+1) >= A_s(t+1) - tau_s,  e >= 0                      (4b, soft, large rho; tau_s per type)
       C(t+1) >= C(t) + sum_i kappa_i x_i(t) - f zeta, C >= 0      (Eq. 3)
       C(T_exit) = 0                                              (4e)
       sum_{t : sample of i at t is the same} b_i(t) <= 1         (an upload consumes the sample)
  where a_i(t) is the age of the sample pair i holds at t (generation time).  A pair is a
  candidate at t only if its vehicle is in Zone B, it holds a sample and R_i(t) zeta >= eta delta_i.
  The upload amount x is a decision variable: accuracy is free in [eta, 1].
Because A, e and C are minimized and the dynamics are monotone, the inequalities
are tight at the optimum, so the conditional in Eq. (2) and the max in Eq. (3)
need no big-M equalities.  A window that ends before T_exit instead requires the
backlog left at its end to be drainable in the remaining slots.  rho is large, so
(4b) is met whenever it can be; it is soft only so the problem stays feasible
when some type has no reachable sample for a while.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import scipy.sparse as sparse
from scipy.optimize import Bounds, LinearConstraint, milp

DEFAULT_FRESHNESS_SLACK_PENALTY: float = 1000.0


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
    planned_accuracy_by_slot: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Candidate:
    slot: int
    pair_index: int
    sensor_type_index: int
    reset_aoi_slots: float      # age + g + eta delta / (R zeta): reset at the minimum upload
    added_cycles: float         # CPU work at the minimum upload
    fixed_delay_slots: float = 0.0     # age + g
    slots_per_bit: float = 0.0         # 1 / (R zeta)
    cycles_per_bit: float = 0.0
    min_bits: float = 0.0              # eta delta
    max_bits: float = 0.0              # min(delta, R zeta)
    sample_key: tuple = ()             # (pair, generation slot): one upload per sample


def _candidate_table(environment, start_state, end_slot: int, data_mode: str) -> list[_Candidate]:
    """Feasible (slot, pair) choices between the start state and ``end_slot``.

    data_mode "actual": the sample each pair holds at every slot follows the scenario's
    arrivals (offline oracle).  "expected": only what the leader knows at the start --
    the samples sensors hold now, which age and can be uploaded once; no new arrivals.
    """
    config = environment.simulation_config
    dynamics = environment.dynamics
    scenario = environment.scenario
    eta = config.system.accuracy_threshold
    slot_seconds = config.system.slot_duration_seconds
    start_slot = int(start_state.time_slot_index)
    sensing_delay = scenario.sensing_delay_slots_array_by_pair()
    cycles_per_bit = scenario.cpu_cycles_per_bit_array_by_pair()
    sensor_type_by_pair = scenario.sensor_type_index_array_by_pair()
    vehicle_by_pair = scenario.vehicle_index_array_by_pair()
    if data_mode not in ("actual", "expected"):
        raise ValueError(f"Unknown data_mode {data_mode!r}; use 'actual' or 'expected'.")
    legacy = (getattr(config.data_generation, "sample_generation_probability_per_slot", None) is None
              and config.data_generation.sample_arrival_rate_per_slot is None)
    data = config.data_generation
    nominal_by_type = np.array([sensor.nominal_data_size_bits for sensor in scenario.sensor_types], dtype=np.float64)
    expected_size_by_pair = nominal_by_type[sensor_type_by_pair] * 0.5 * (data.low_multiplier + data.high_multiplier)
    # Sample held at the start: size and generation slot (NaN = none).
    size_now = dynamics.get_available_data_size_bits_array(start_state).copy()
    generation_now = np.asarray(start_state.pending_sample_generation_slot_array, dtype=np.float64).copy()
    start_sizes, start_generation = size_now.copy(), generation_now.copy()
    probability = getattr(data, "sample_generation_probability_per_slot", None) if data_mode == "expected" else None
    table: list[_Candidate] = []
    for slot in range(start_slot, end_slot):
        state = start_state.copy()
        state.time_slot_index = slot
        state.vehicle_positions_meter_array = (
            start_state.vehicle_positions_meter_array
            + scenario.vehicle_speed_meter_per_second_array * slot_seconds * (slot - start_slot)
        )
        if legacy:
            # Original model: a fresh sample at every slot.
            if slot == start_slot:
                sizes = size_now.copy()
            else:
                sizes = (scenario.available_data_size_bits_matrix[slot] if data_mode == "actual" else expected_size_by_pair).copy()
            generation = np.full(sizes.shape, float(slot))
        elif slot > start_slot and data_mode == "actual":
            arrived = scenario.sample_arrival_count_matrix[slot] > 0
            size_now = np.where(arrived, scenario.available_data_size_bits_matrix[slot], size_now)
            generation_now = np.where(arrived, float(slot), generation_now)
            sizes, generation = size_now.copy(), generation_now.copy()
        elif slot > start_slot and probability is not None:
            # Certainty equivalent of Bernoulli(p) generation, Delta = slot - start slots ahead:
            # a new sample arrives with probability 1 - q^Delta (q = 1 - p), and the latest one
            # then has age k < Delta with probability p q^k.  A sensor holding a sample now keeps
            # it otherwise, so its expected age is sum_k k p q^k + q^Delta (a + Delta).  A sensor
            # with nothing now is planned for only once a sample is more likely than not.
            delta = slot - start_slot
            q = 1.0 - probability
            partial = sum(k * probability * q ** k for k in range(delta))
            has_now = (start_sizes > 0) & ~np.isnan(start_generation)
            age_now = np.where(has_now, start_slot - np.nan_to_num(start_generation), 0.0)
            arrive = 1.0 - q ** delta
            expected_age = np.where(has_now, partial + q ** delta * (age_now + delta), partial / max(arrive, 1e-12))
            available = has_now | (arrive >= 0.5)
            sizes = np.where(available, np.where(has_now, start_sizes, expected_size_by_pair), 0.0)
            generation = np.where(available, slot - expected_age, np.nan)
        else:
            sizes, generation = size_now.copy(), generation_now.copy()
        state.pending_sample_size_bits_array = sizes
        rate = dynamics.compute_uplink_rate_array_by_pair(state)
        in_zone = dynamics.get_in_zone_vehicle_mask(state)
        for pair_index in range(scenario.pair_count):
            if not in_zone[vehicle_by_pair[pair_index]] or sizes[pair_index] <= 0.0 or np.isnan(generation[pair_index]):
                continue
            if (not config.system.include_leader_as_provider) and int(vehicle_by_pair[pair_index]) == 0:
                continue
            capacity = rate[pair_index] * slot_seconds
            if capacity < eta * sizes[pair_index]:
                continue
            age = float(slot - generation[pair_index]) if not legacy else 0.0
            min_bits = eta * sizes[pair_index]
            fixed = float(age + sensing_delay[pair_index])
            table.append(
                _Candidate(
                    slot=slot,
                    pair_index=int(pair_index),
                    sensor_type_index=int(sensor_type_by_pair[pair_index]),
                    reset_aoi_slots=fixed + min_bits / capacity,
                    added_cycles=float(cycles_per_bit[pair_index] * min_bits),
                    fixed_delay_slots=fixed,
                    slots_per_bit=1.0 / capacity,
                    cycles_per_bit=float(cycles_per_bit[pair_index]),
                    min_bits=float(min_bits),
                    max_bits=float(min(sizes[pair_index], capacity)),
                    # Expected mode: the leader cannot tell which future sample it will get, so it
                    # plans at most one upload per sensor within the window.
                    sample_key=((int(pair_index), float(slot)) if legacy
                                else (int(pair_index), "window") if probability is not None
                                else (int(pair_index), float(generation[pair_index]))),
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
        max_candidates_per_type_slot: int | None = None,
    ) -> None:
        self.max_candidates_per_type_slot = max_candidates_per_type_slot
        self.time_limit_seconds = float(time_limit_seconds)
        self.relative_gap = float(relative_gap)
        self.freshness_slack_penalty = float(freshness_slack_penalty)

    def solve(self, environment, start_state=None, window_slots: int | None = None, data_mode: str = "actual") -> MilpSolution:
        config = environment.simulation_config
        start_state = start_state if start_state is not None else environment.dynamics.initialize_state()
        horizon = config.system.time_horizon_slots
        start_slot = int(start_state.time_slot_index)
        end_slot = horizon if window_slots is None else min(horizon, start_slot + int(window_slots))
        slot_count = end_slot - start_slot
        slot_capacity = config.system.leader_cpu_frequency_cycles_per_second * config.system.slot_duration_seconds
        weights = environment.scenario.priority_weight_array_by_sensor_type()
        type_count = len(weights)
        tau_by_type = config.system.freshness_threshold_array(type_count)
        tau = float(np.max(tau_by_type))
        table = _candidate_table(environment, start_state, end_slot, data_mode)
        if self.max_candidates_per_type_slot:
            # Keep, for each slot and sensor type, the K candidates with the smallest reset value
            # (freshest sample, fastest upload).  The others are near-duplicates that blow up the
            # search; check the effect with max_candidates_per_type_slot=None.
            groups: dict[tuple[int, int], list[_Candidate]] = {}
            for candidate in table:
                groups.setdefault((candidate.slot, candidate.sensor_type_index), []).append(candidate)
            table = [c for key in sorted(groups) for c in
                     sorted(groups[key], key=lambda c: (c.reset_aoi_slots, c.added_cycles))[: self.max_candidates_per_type_slot]]
        binary_count = len(table)
        start_aoi = np.asarray(start_state.sensor_type_aoi_slots_array, dtype=np.float64)
        max_reset = max([c.fixed_delay_slots + c.max_bits * c.slots_per_bit for c in table], default=0.0)
        big_m = float(max(start_aoi.max(initial=0.0) + slot_count, max_reset) + tau + 2.0)
        # CPU work in units of one slot of capacity (keeps coefficients near 1).
        cpu_scale = slot_capacity

        # Variable layout: b (one per candidate) | x (bits / 1e6, one per candidate) | A[s, k] | e[s, k] | C[k].
        bit_scale = 1.0e6
        def x_col(index): return binary_count + index
        base = 2 * binary_count
        def aoi_col(s, k): return base + s * slot_count + (k - 1)
        def slack_col(s, k): return base + type_count * slot_count + s * slot_count + (k - 1)
        def cpu_col(k): return base + 2 * type_count * slot_count + (k - 1)
        variable_count = base + 2 * type_count * slot_count + slot_count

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
        for index, candidate in enumerate(table):
            # eta delta b <= x <= min(delta, R zeta) b   (4d, 4f, 4g)
            add_row([(x_col(index), 1.0), (index, -candidate.min_bits / bit_scale)], 0.0, np.inf)
            add_row([(x_col(index), 1.0), (index, -candidate.max_bits / bit_scale)], -np.inf, 0.0)
        by_sample: dict[tuple, list[int]] = {}
        for index, candidate in enumerate(table):
            by_sample.setdefault(candidate.sample_key, []).append(index)
        for indices in by_sample.values():
            if len(indices) > 1:
                add_row([(index, 1.0) for index in indices], -np.inf, 1.0)  # one upload per sample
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
                    refresh = [(aoi_col(s, k + 1), 1.0)]
                    for index in chosen:
                        refresh += [(index, -table[index].fixed_delay_slots),
                                    (x_col(index), -table[index].slots_per_bit * bit_scale)]
                    add_row(refresh, 0.0, np.inf)
                add_row([(slack_col(s, k + 1), 1.0), (aoi_col(s, k + 1), -1.0)], -tau_by_type[s], np.inf)
            entries = [(cpu_col(k + 1), 1.0)] + [(x_col(index), -table[index].cycles_per_bit * bit_scale / cpu_scale) for index in by_slot[k]]
            if k == 0:
                add_row(entries, start_state.cpu_backlog_cycles_float / cpu_scale - 1.0, np.inf)
            else:
                add_row(entries + [(cpu_col(k), -1.0)], -1.0, np.inf)

        # ---- Valid inequalities (strengthen the LP bound; the exact rows above are kept) ----
        # A_s(m) is at least the value of type s's most recent refresh: if type s was last
        # refreshed in slot j < m, A_s(m) >= rmin_{s,j} + (m - 1 - j), where rmin is the smallest
        # reset value among the type-s candidates of slot j.  A continuous assignment y picks
        # that slot (y <= sum of the type-s binaries of j); refreshes older than L slots, or
        # none since the start, give A_s(m) >= min(L, A_s(start) + m).
        lookback = min(int(tau) + 2, slot_count + 1)
        y_entries = []
        extra = variable_count
        rmin = {}
        for (k, s), chosen in by_slot_type.items():
            rmin[(k, s)] = min(table[index].reset_aoi_slots for index in chosen)
        for s in range(type_count):
            for m in range(1, slot_count + 1):
                sources = []
                for j in range(max(0, m - lookback), m):
                    if (j, s) in rmin:
                        y = extra; extra += 1
                        add_row([(y, 1.0)] + [(index, -1.0) for index in by_slot_type[(j, s)]], -np.inf, 0.0)
                        sources.append((y, rmin[(j, s)] + (m - 1 - j)))
                y_old = extra; extra += 1
                sources.append((y_old, float(min(lookback, start_aoi[s] + m))))
                add_row([(y, 1.0) for y, _ in sources], 1.0, 1.0)
                add_row([(aoi_col(s, m), 1.0)] + [(y, -value) for y, value in sources], 0.0, np.inf)
                y_entries += [y for y, _ in sources]
        if extra > variable_count:
            cost = np.concatenate([cost, np.zeros(extra - variable_count)])
            variable_count = extra
        lower_bounds = np.zeros(variable_count)
        upper_bounds = np.full(variable_count, np.inf)
        upper_bounds[:binary_count] = 1.0
        upper_bounds[y_entries] = 1.0
        upper_bounds[cpu_col(slot_count)] = float(horizon - end_slot)  # 0 at T_exit (4e), in slots of capacity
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
        planned_accuracy = {}
        for index, candidate in enumerate(table):
            if result.x[index] > 0.5:
                schedule[candidate.slot] = candidate.pair_index
                planned_types[candidate.slot] = candidate.sensor_type_index
                size = candidate.min_bits / environment.simulation_config.system.accuracy_threshold
                eta = environment.simulation_config.system.accuracy_threshold
                # solver tolerances can leave x a hair under eta delta: never request less than eta
                planned_accuracy[candidate.slot] = float(np.clip(result.x[x_col(index)] * bit_scale / size, eta, 1.0))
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
            planned_accuracy_by_slot=planned_accuracy,
        )
