"""Mixed-integer linear program of the scheduling problem, solved with HiGHS (through SciPy).

Two policies use it:
- ``OfflineMilp``: one solve from slot 0 over the whole horizon with the actual future samples.
  It knows the future, so it is a benchmark (the optimum), not a deployable scheduler.
- ``Mpc``: model predictive control.  Every slot, solve a short window from the current state with
  what the leader can know: the samples sensors hold now and, for later slots, the expected age of
  each sensor's latest sample (certainty equivalent of Bernoulli(p) generation), with at most one
  upload per sensor in the window.  Apply the first decision and repeat.

Formulation over slots t = t0 .. t1 - 1, sensor types s and candidate uploads i (a pair at a slot):
  min  1/(T W) sum_t sum_s w_s A_s(t+1) + (rho/T) sum_t sum_s e_s(t+1)
  s.t. sum_{i at t} b_i <= 1                                       one upload per slot
       eta D_i b_i <= x_i <= min(D_i, R_i zeta) b_i                 accuracy and link capacity
       A_s(t+1) >= A_s(t) + 1 - M sum_{i of s at t} b_i             no refresh: AoI grows
       A_s(t+1) >= sum_{i of s at t} [(a_i + g_i) b_i + x_i / (R_i zeta)]   refresh: reset value
       e_s(t+1) >= A_s(t+1) - tau_s, e >= 0                          maximum AoI (soft, large rho)
       C(t+1) >= C(t) + sum_{i at t} kappa_i x_i - f zeta, C >= 0      CPU backlog
       C(t1) <= f zeta (T - t1)   (= 0 when the window ends at the leader's exit)
       sum of b_i over the uploads of one sample <= 1                an upload consumes the sample
with b binary, a_i the age of the sample and g_i the sensing delay.  A, e and C are minimized and
the dynamics are monotone, so the inequalities are tight at the optimum.  The maximum-AoI
constraint is soft only so that the problem stays feasible when some type cannot be reached.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from leader_dt.providers import best_providers, refresh_benefit
from leader_dt.simulator import Request, State

FRESHNESS_SLACK_PENALTY: float = 1000.0


@dataclass(frozen=True)
class MilpSolution:
    pair_by_slot: dict[int, int]
    accuracy_by_slot: dict[int, float]
    objective: float
    status: str
    mip_gap: float | None
    solve_seconds: float
    binary_count: int
    found: bool = True
    sensor_type_by_slot: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Candidate:
    slot: int
    pair: int
    sensor_type: int
    reset_aoi: float        # (a + g) + eta D / (R zeta): reset value at the minimum upload
    fixed_delay: float      # a + g
    slots_per_bit: float    # 1 / (R zeta)
    cycles_per_bit: float
    min_bits: float         # eta D
    max_bits: float         # min(D, R zeta)
    sample_key: tuple       # uploads with the same key use the same sample


def _candidates(environment, start: State, end_slot: int, expected: bool) -> list[_Candidate]:
    """Feasible (slot, pair) uploads between the start state and ``end_slot``.

    expected=False: the samples follow the scenario (full knowledge of the future).
    expected=True: only what the leader knows at the start (see ``Mpc``).
    """
    config, simulator, scenario = environment.config, environment.simulator, environment.scenario
    eta = config.system.accuracy_threshold
    slot_seconds = config.system.slot_duration_seconds
    start_slot = int(start.slot)
    expected_size = scenario.type_sample_sizes()[scenario.pair_sensor_type]
    size_now = start.pending_size.copy()
    generation_now = start.pending_generation.copy()
    p = float(config.data.sample_generation_probability)
    table: list[_Candidate] = []
    for slot in range(start_slot, end_slot):
        state = start.copy()
        state.slot = slot
        state.vehicle_positions = start.vehicle_positions + scenario.speeds_meter_per_second * slot_seconds * (slot - start_slot)
        if slot > start_slot and not expected:
            generated = scenario.sample_generated[slot] > 0
            size_now = np.where(generated, scenario.sample_size_bits[slot], size_now)
            generation_now = np.where(generated, float(slot), generation_now)
            sizes, generation = size_now.copy(), generation_now.copy()
        elif slot > start_slot:
            # Expected age of the latest sample after delta slots (see the environment's forecast).
            delta = slot - start_slot
            q = 1.0 - p
            partial = sum(k * p * q ** k for k in range(delta))
            has_now = (start.pending_size > 0) & ~np.isnan(start.pending_generation)
            age_now = np.where(has_now, start_slot - np.nan_to_num(start.pending_generation), 0.0)
            arrive = 1.0 - q ** delta
            expected_age = np.where(has_now, partial + q ** delta * (age_now + delta), partial / max(arrive, 1e-12))
            available = has_now | (arrive >= 0.5)
            sizes = np.where(available, np.where(has_now, start.pending_size, expected_size), 0.0)
            generation = np.where(available, slot - expected_age, np.nan)
        else:
            sizes, generation = size_now.copy(), generation_now.copy()
        state.pending_size = sizes
        rate = simulator.uplink_rate(state)
        in_zone = simulator.in_zone(state)
        for pair in range(scenario.pair_count):
            vehicle = int(scenario.pair_vehicle[pair])
            if not in_zone[vehicle] or sizes[pair] <= 0.0 or np.isnan(generation[pair]) or vehicle == 0:
                continue
            capacity = rate[pair] * slot_seconds
            if capacity < eta * sizes[pair]:
                continue
            min_bits = eta * sizes[pair]
            fixed = float(float(slot - generation[pair]) + simulator.pair_sensing_delay[pair])
            table.append(_Candidate(
                slot=slot,
                pair=pair,
                sensor_type=int(scenario.pair_sensor_type[pair]),
                reset_aoi=fixed + min_bits / capacity,
                fixed_delay=fixed,
                slots_per_bit=1.0 / capacity,
                cycles_per_bit=float(simulator.pair_cpu_cycles_per_bit[pair]),
                min_bits=float(min_bits),
                max_bits=float(min(sizes[pair], capacity)),
                # With expected data the leader cannot tell which future sample it will get, so it
                # plans at most one upload per sensor in the window.
                sample_key=(pair, "window") if expected else (pair, float(generation[pair])),
            ))
    return table


class MilpScheduler:
    def __init__(self, time_limit_seconds: float = 60.0, relative_gap: float = 1.0e-4,
                 max_candidates: int | None = None) -> None:
        """``max_candidates``: keep only the K uploads with the smallest reset value per slot and
        sensor type (a reduced model that solves much faster); None keeps every upload."""
        self.time_limit_seconds = float(time_limit_seconds)
        self.relative_gap = float(relative_gap)
        self.max_candidates = max_candidates

    def solve(self, environment, start: State | None = None, window_slots: int | None = None,
              expected: bool = False) -> MilpSolution:
        config = environment.config
        start = start if start is not None else environment.simulator.initial_state()
        horizon = config.system.horizon_slots
        start_slot = int(start.slot)
        end_slot = horizon if window_slots is None else min(horizon, start_slot + int(window_slots))
        slot_count = end_slot - start_slot
        weights = environment.scenario.priority_weights()
        type_count = len(weights)
        tau_by_type = config.system.max_aoi_array()[:type_count]
        tau = float(np.max(tau_by_type))
        table = _candidates(environment, start, end_slot, expected)
        if self.max_candidates:
            groups: dict[tuple[int, int], list[_Candidate]] = {}
            for candidate in table:
                groups.setdefault((candidate.slot, candidate.sensor_type), []).append(candidate)
            table = [c for key in sorted(groups)
                     for c in sorted(groups[key], key=lambda c: (c.reset_aoi, c.min_bits * c.cycles_per_bit))[: self.max_candidates]]
        binary_count = len(table)
        start_aoi = np.asarray(start.type_aoi, dtype=np.float64)
        max_reset = max([c.fixed_delay + c.max_bits * c.slots_per_bit for c in table], default=0.0)
        big_m = float(max(start_aoi.max(initial=0.0) + slot_count, max_reset) + tau + 2.0)
        cpu_scale = config.system.slot_cpu_capacity   # CPU work in slots of capacity
        bit_scale = 1.0e6                              # x in megabits

        # Variables: b (binary, one per candidate) | x | A[s, k] | e[s, k] | C[k], k = 1..slot_count.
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
                cost[slack_col(s, k)] = FRESHNESS_SLACK_PENALTY / horizon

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
            by_slot_type.setdefault((k, candidate.sensor_type), []).append(index)
        for index, candidate in enumerate(table):
            add_row([(x_col(index), 1.0), (index, -candidate.min_bits / bit_scale)], 0.0, np.inf)
            add_row([(x_col(index), 1.0), (index, -candidate.max_bits / bit_scale)], -np.inf, 0.0)
        by_sample: dict[tuple, list[int]] = {}
        for index, candidate in enumerate(table):
            by_sample.setdefault(candidate.sample_key, []).append(index)
        for indices in by_sample.values():
            if len(indices) > 1:
                add_row([(index, 1.0) for index in indices], -np.inf, 1.0)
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
                        refresh += [(index, -table[index].fixed_delay), (x_col(index), -table[index].slots_per_bit * bit_scale)]
                    add_row(refresh, 0.0, np.inf)
                add_row([(slack_col(s, k + 1), 1.0), (aoi_col(s, k + 1), -1.0)], -tau_by_type[s], np.inf)
            entries = [(cpu_col(k + 1), 1.0)] + [(x_col(index), -table[index].cycles_per_bit * bit_scale / cpu_scale)
                                                 for index in by_slot[k]]
            if k == 0:
                add_row(entries, start.cpu_backlog / cpu_scale - 1.0, np.inf)
            else:
                add_row(entries + [(cpu_col(k), -1.0)], -1.0, np.inf)

        # Valid inequalities that tighten the LP relaxation (the rows above stay exact): if type s
        # was last refreshed in slot j < m, A_s(m) >= rmin(j, s) + (m - 1 - j), with rmin the smallest
        # reset value of its uploads at j.  A continuous assignment y picks that slot; refreshes
        # older than the lookback, or none, give A_s(m) >= min(lookback, A_s(start) + m).
        lookback = min(int(tau) + 2, slot_count + 1)
        y_columns = []
        extra = variable_count
        rmin = {key: min(table[index].reset_aoi for index in chosen) for key, chosen in by_slot_type.items()}
        for s in range(type_count):
            for m in range(1, slot_count + 1):
                sources = []
                for j in range(max(0, m - lookback), m):
                    if (j, s) in rmin:
                        y = extra; extra += 1
                        add_row([(y, 1.0)] + [(index, -1.0) for index in by_slot_type[(j, s)]], -np.inf, 0.0)
                        sources.append((y, rmin[(j, s)] + (m - 1 - j)))
                y_none = extra; extra += 1
                sources.append((y_none, float(min(lookback, start_aoi[s] + m))))
                add_row([(y, 1.0) for y, _ in sources], 1.0, 1.0)
                add_row([(aoi_col(s, m), 1.0)] + [(y, -value) for y, value in sources], 0.0, np.inf)
                y_columns += [y for y, _ in sources]
        if extra > variable_count:
            cost = np.concatenate([cost, np.zeros(extra - variable_count)])
            variable_count = extra
        lower_bounds = np.zeros(variable_count)
        upper_bounds = np.full(variable_count, np.inf)
        upper_bounds[:binary_count] = 1.0
        upper_bounds[y_columns] = 1.0
        upper_bounds[cpu_col(slot_count)] = float(horizon - end_slot)
        integrality = np.zeros(variable_count)
        integrality[:binary_count] = 1
        matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(lower), variable_count))
        started = time.perf_counter()
        result = milp(cost, constraints=LinearConstraint(matrix, lower, upper), integrality=integrality,
                      bounds=Bounds(lower_bounds, upper_bounds),
                      options={"time_limit": self.time_limit_seconds, "mip_rel_gap": self.relative_gap, "disp": False})
        elapsed = time.perf_counter() - started
        if result.x is None:
            return MilpSolution({}, {}, float("nan"), str(result.message), None, elapsed, binary_count, False)
        eta = config.system.accuracy_threshold
        pairs, accuracies, types = {}, {}, {}
        for index, candidate in enumerate(table):
            if result.x[index] > 0.5:
                pairs[candidate.slot] = candidate.pair
                types[candidate.slot] = candidate.sensor_type
                # Solver tolerances can leave x a hair below eta D: never request less than eta.
                accuracies[candidate.slot] = float(np.clip(result.x[x_col(index)] * bit_scale / (candidate.min_bits / eta), eta, 1.0))
        objective = sum(weights[s] * result.x[aoi_col(s, k)] for s in range(type_count)
                        for k in range(1, slot_count + 1)) / (horizon * weights.sum())
        return MilpSolution(pairs, accuracies, float(objective), str(result.message),
                            getattr(result, "mip_gap", None), elapsed, binary_count, True, types)


class OfflineMilp:
    """Replay the optimal full-knowledge schedule of each scenario (benchmark)."""

    def __init__(self, time_limit_seconds: float = 900.0, max_candidates: int | None = 3) -> None:
        self.scheduler = MilpScheduler(time_limit_seconds=time_limit_seconds, max_candidates=max_candidates)
        self._scenario = None
        self.last_solution: MilpSolution | None = None

    def select_action(self, environment) -> Request:
        if self._scenario is not environment.scenario or environment.state.slot == 0:
            self.last_solution = self.scheduler.solve(environment)
            self._scenario = environment.scenario
        slot = int(environment.state.slot)
        return Request(self.last_solution.pair_by_slot.get(slot),
                       self.last_solution.accuracy_by_slot.get(slot, environment.config.system.accuracy_threshold))


class Mpc:
    """Model predictive control over ``window_slots`` slots (the teacher of the learned scheduler).

    If the solver returns no solution within its time limit, the sensor type with the largest
    refresh benefit is refreshed through its best provider instead.
    """

    def __init__(self, window_slots: int = 8, time_limit_seconds: float = 5.0) -> None:
        self.window_slots = int(window_slots)
        self.scheduler = MilpScheduler(time_limit_seconds=time_limit_seconds)

    def select_action(self, environment) -> Request:
        accuracy = environment.config.system.accuracy_threshold
        solution = self.scheduler.solve(environment, start=environment.state, window_slots=self.window_slots, expected=True)
        if solution.found:
            slot = int(environment.state.slot)
            return Request(solution.pair_by_slot.get(slot), solution.accuracy_by_slot.get(slot, accuracy))
        candidates = best_providers(environment.simulator, environment.state)
        if not candidates:
            return Request(None, accuracy)
        weights, aoi = environment.scenario.priority_weights(), environment.state.type_aoi
        chosen = max(candidates.values(), key=lambda c: refresh_benefit(weights[c.sensor_type], aoi[c.sensor_type], c.reset_aoi))
        return Request(chosen.pair, accuracy)
