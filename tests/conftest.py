from dataclasses import replace

import pytest

from leader_dt.config import RoadConfig, SimulationConfig


@pytest.fixture
def short_config() -> SimulationConfig:
    """A zone the leader crosses in 8 slots, small enough for an exact MILP solve in tests."""
    config = SimulationConfig()
    road = replace(RoadConfig(), zone_end_meter=config.road.leader_speed_meter_per_second * 8)
    return replace(config, road=road).with_horizon_at_leader_exit()
