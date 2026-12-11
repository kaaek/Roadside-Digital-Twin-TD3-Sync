"""Slot-by-slot dynamics of the defective zone: vehicle motion, uplink rates, sample
generation, per-sensor-type AoI and the leader's CPU backlog.

In each slot the leader polls at most one sensor (one vehicle-sensor pair) and uploads part of
its latest unsent sample.  A pair can be polled when its vehicle is in the zone, it holds a sample
and its link carries at least ``accuracy_threshold`` of that sample within one slot.  The leader
itself is never polled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leader_dt import constants
from leader_dt.config import SimulationConfig
from leader_dt.scenario import Scenario


@dataclass
class State:
    slot: int
    vehicle_positions: np.ndarray       # meters, per vehicle
    type_aoi: np.ndarray                # AoI of every sensor type (slots)
    cpu_backlog: float                  # cycles waiting on the leader's CPU
    pending_size: np.ndarray            # bits of each pair's unsent sample (0 = none)
    pending_generation: np.ndarray      # generation slot of that sample (NaN = none)

    def copy(self) -> "State":
        return State(self.slot, self.vehicle_positions.copy(), self.type_aoi.copy(), float(self.cpu_backlog),
                     self.pending_size.copy(), self.pending_generation.copy())


@dataclass(frozen=True)
class Request:
    """A scheduling decision: upload ``accuracy`` (fraction) of pair ``pair``'s sample, or idle."""

    pair: int | None
    accuracy: float


@dataclass(frozen=True)
class SlotResult:
    pair: int | None
    collected_bits: float
    weighted_aoi: float           # sum_s w_s A_s(t+1) / sum_s w_s
    freshness_violations: int     # sensor types with A_s(t+1) > tau_s
    terminal_cpu_violation: bool  # backlog left when the leader leaves the zone


class Simulator:
    def __init__(self, config: SimulationConfig, scenario: Scenario) -> None:
        self.config = config
        self.scenario = scenario
        self.weights = scenario.priority_weights()
        self.max_aoi = config.system.max_aoi_array()[: scenario.sensor_type_count]
        self.pair_cpu_cycles_per_bit = scenario.pair_cpu_cycles_per_bit()
        self.pair_sensing_delay = scenario.pair_sensing_delay_slots()

    # ---- state -------------------------------------------------------------------------------
    def initial_state(self) -> State:
        """Slot 0: every sensor holds its latest sample, of known age; every AoI is 1."""
        scenario = self.scenario
        return State(
            slot=0,
            vehicle_positions=scenario.initial_positions_meter.copy(),
            type_aoi=np.ones(scenario.sensor_type_count, dtype=np.float64),
            cpu_backlog=0.0,
            pending_size=np.asarray(scenario.sample_size_bits[0], dtype=np.float64).copy(),
            pending_generation=np.asarray(scenario.initial_sample_generation_slot, dtype=np.float64).copy(),
        )

    def sample_age(self, state: State) -> np.ndarray:
        """Age (slots) of each pair's unsent sample; 0 if it holds none."""
        return np.where(np.isnan(state.pending_generation), 0.0, float(state.slot) - state.pending_generation)

    def in_zone(self, state: State) -> np.ndarray:
        """Vehicles inside the defective zone (1 micrometer tolerance for accumulated positions)."""
        road = self.config.road
        positions = state.vehicle_positions
        return (positions >= road.zone_start_meter - 1.0e-6) & (positions <= road.zone_end_meter + 1.0e-6)

    # ---- channel -----------------------------------------------------------------------------
    def distance_to_leader(self, state: State) -> np.ndarray:
        positions = state.vehicle_positions[self.scenario.pair_vehicle]
        return np.maximum(np.abs(positions - float(state.vehicle_positions[0])),
                          self.config.communication.reference_distance_meter)

    def uplink_rate(self, state: State) -> np.ndarray:
        """Shannon rate (bit/s) of each pair's link to the leader."""
        channel = self.config.communication
        distance = np.maximum(self.distance_to_leader(state), channel.reference_distance_meter)
        pathloss_db = (32.4 + 20.0 * np.log10(channel.carrier_frequency_ghz)
                       + 10.0 * channel.pathloss_exponent * np.log10(distance / channel.reference_distance_meter))
        slot = min(int(state.slot), self.scenario.shadowing_db.shape[0] - 1)
        gain_db = -pathloss_db + self.scenario.shadowing_db[slot][self.scenario.pair_vehicle]
        snr = (channel.transmit_power_watt * 10.0 ** (gain_db / 10.0)) / max(
            channel.noise_psd_watt_per_hz * channel.uplink_bandwidth_hz, 1e-30)
        return np.asarray(channel.uplink_bandwidth_hz * np.log2(1.0 + snr), dtype=np.float64)

    def uplink_capacity(self, state: State) -> np.ndarray:
        """Bits each pair can upload within one slot."""
        return self.uplink_rate(state) * self.config.system.slot_duration_seconds

    def feasible_pairs(self, state: State) -> list[int]:
        """Pairs that can be polled now (see the module docstring), in increasing pair order."""
        size = state.pending_size
        feasible = (self.in_zone(state)[self.scenario.pair_vehicle]
                    & (size > 0.0)
                    & (self.uplink_capacity(state) >= self.config.system.accuracy_threshold * size)
                    & (self.scenario.pair_vehicle != 0))
        return np.flatnonzero(feasible).astype(int).tolist()

    # ---- one slot ----------------------------------------------------------------------------
    def collected_bits(self, state: State, request: Request) -> tuple[int | None, float]:
        """Bits uploaded for ``request``: the requested fraction, clipped to [accuracy threshold, 1],
        of the pair's sample, within the slot's link capacity.  Infeasible requests idle."""
        accuracy = float(np.clip(request.accuracy, self.config.system.accuracy_threshold, 1.0))
        if request.pair is None or accuracy <= 0.0 or int(request.pair) not in self.feasible_pairs(state):
            return None, 0.0
        pair = int(request.pair)
        size = state.pending_size[pair]
        return pair, float(min(accuracy * size, self.uplink_capacity(state)[pair], size))

    def step(self, state: State, request: Request) -> tuple[State, SlotResult]:
        system = self.config.system
        pair, collected = self.collected_bits(state, request)
        pending_size = state.pending_size.copy()
        pending_generation = state.pending_generation.copy()
        type_aoi = np.asarray(state.type_aoi, dtype=np.float64).copy() + 1.0
        added_cycles = 0.0
        if pair is not None and collected > 0.0:
            accuracy = collected / max(state.pending_size[pair], constants.EPSILON)
            age = float(self.sample_age(state)[pair])
            # The upload consumes the sample.
            pending_size[pair] = 0.0
            pending_generation[pair] = np.nan
            upload_slots = collected / max(self.uplink_rate(state)[pair] * system.slot_duration_seconds, constants.EPSILON)
            added_cycles = float(collected * self.pair_cpu_cycles_per_bit[pair])
            if accuracy >= system.accuracy_threshold - 1.0e-9:
                # AoI reset: age of the sample + sensing delay + upload time.
                type_aoi[int(self.scenario.pair_sensor_type[pair])] = float(age + self.pair_sensing_delay[pair] + upload_slots)
        cpu_backlog = max(0.0, state.cpu_backlog + added_cycles - system.slot_cpu_capacity)
        next_slot = state.slot + 1
        if next_slot < system.horizon_slots:
            # New samples replace the unsent ones.
            generated = self.scenario.sample_generated[next_slot] > 0
            pending_size[generated] = self.scenario.sample_size_bits[next_slot][generated]
            pending_generation[generated] = float(next_slot)
        next_state = State(
            slot=next_slot,
            vehicle_positions=state.vehicle_positions + self.scenario.speeds_meter_per_second * system.slot_duration_seconds,
            type_aoi=type_aoi,
            cpu_backlog=float(cpu_backlog),
            pending_size=pending_size,
            pending_generation=pending_generation,
        )
        result = SlotResult(
            pair=pair,
            collected_bits=collected,
            weighted_aoi=float(np.sum(self.weights * type_aoi) / max(np.sum(self.weights), constants.EPSILON)),
            freshness_violations=int(np.sum(type_aoi > self.max_aoi)),
            terminal_cpu_violation=bool(next_slot >= system.horizon_slots and cpu_backlog > 1.0e-9),
        )
        return next_state, result
