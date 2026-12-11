"""Scheduling policies.  Every policy has ``select_action(environment) -> Request``."""
from __future__ import annotations

from leader_dt.policies.greedy import MaxAoiGreedy, ProximityGreedy
from leader_dt.policies.milp import Mpc, OfflineMilp

POLICIES = ("milp", "learned_scheduler", "mpc", "max_aoi_greedy", "proximity_greedy")
# Names written by earlier versions of the scripts, read as the current ones.
LEGACY_NAMES = {"learned_type": "learned_scheduler", "maxaoi_unweighted": "max_aoi_greedy",
                "proximity_unweighted": "proximity_greedy"}

__all__ = ["MaxAoiGreedy", "ProximityGreedy", "Mpc", "OfflineMilp", "POLICIES", "LEGACY_NAMES"]
